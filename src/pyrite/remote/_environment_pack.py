"""Offline dependency packs and separately staged checkout wheels for SSH queues."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from ..paths import cache_dir
from . import config, transport
from .reporting import report

# Bump when this module changes what a ROCm dependency pack contains (pixi-pack
# flags, injected wheels or their verification). The wheel build and SDK
# activation scripts are hashed directly; hashing this whole module rebuilt
# multi-GB AMD packs for unrelated edits.
_ROCM_PACK_SCHEMA = b"rocm-pack-schema=1\n"
_FERRITE_WHEEL_ENV = "PYRITE_FERRITE_WHEEL"


@dataclass(frozen=True)
class PackIdentity:
    lock_hash: str
    environment: str
    platform: str
    code_digest: str
    build_digest: str = ""
    ferrite_wheel_digest: str = ""

    @property
    def key(self) -> str:
        digest = self.lock_hash
        if self.build_digest:
            # Conda's binary relocation has a fixed-size prefix placeholder.
            digest = hashlib.sha256(f"{digest}:{self.build_digest}".encode()).hexdigest()
        return f"v1/{digest}/{self.environment}/{self.platform}"

    @property
    def rocm_arch(self) -> str | None:
        if self.environment.startswith("runtime-amd-gfx"):
            return self.environment.removeprefix("runtime-amd-")
        return None

    @property
    def profiler(self) -> PackIdentity:
        return PackIdentity(self.lock_hash, "rocm-profiler", self.platform, self.code_digest)

    @property
    def wheel_key(self) -> str:
        key = f"{self.key}/code/{self.code_digest}"
        if self.ferrite_wheel_digest:
            return f"{key}/ferrite/{self.ferrite_wheel_digest}"
        return key

    @property
    def dependency_prefix_key(self) -> str:
        return f"{self.key}/dependency-prefix-v1"

    @property
    def project_prefix_key(self) -> str:
        return f"{self.wheel_key}/project-venv-v1"


def lock_selection(lock_bytes: bytes, environment: str) -> tuple[str, str]:
    """Resolve the Linux lock row and reject every omitted non-project dependency."""
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit(
            "pack mode requires PyYAML on the submitter; use the Pixi default env"
        ) from exc
    lock = yaml.safe_load(lock_bytes)
    try:
        rows = lock["environments"][environment]["packages"]
    except KeyError as exc:
        raise SystemExit(f"no locked pixi environment {environment!r}") from exc
    platforms = [name for name in ("linux-64", "linux-64-cuda") if name in rows]
    if len(platforms) != 1:
        raise SystemExit(f"pack mode needs one Linux x86-64 lock row for {environment!r}")
    platform = platforms[0]
    pypi_index = {p["pypi"]: p for p in lock["packages"] if "pypi" in p}
    packages = {
        pypi_index[row["pypi"]]["name"]: pypi_index[row["pypi"]]
        for row in rows[platform]
        if "pypi" in row
    }
    local_project = packages.get("pyrite-mc", {}).get("pypi") in (".", "./")
    replaced = {"pyrite-mc"} if local_project else set()
    if environment.startswith("runtime-amd-gfx"):
        _validate_rocm_lock(environment, packages)
        replaced.add("rocm")
    skipped = [
        f"{name} ({package['pypi']})"
        for name, package in packages.items()
        if name not in replaced and not urlsplit(package["pypi"]).path.endswith(".whl")
    ]
    if skipped:
        raise SystemExit(
            "pack mode cannot omit locked non-wheel dependencies: " + ", ".join(skipped)
        )
    return hashlib.sha256(lock_bytes).hexdigest(), platform


def _validate_rocm_lock(environment: str, packages: dict) -> None:
    rocm = packages.get("rocm", {})
    version = rocm.get("version")
    source = f"https://repo.amd.com/rocm/whl-multi-arch/rocm-{version}.tar.gz"
    device = environment.removeprefix("runtime-amd-")
    sdk_packages = {
        name: package["version"]
        for name, package in packages.items()
        if name.startswith("rocm-sdk-")
    }
    expected = dict.fromkeys(
        ("rocm-sdk-core", "rocm-sdk-devel", "rocm-sdk-libraries", f"rocm-sdk-device-{device}"),
        version,
    )
    if rocm.get("pypi", "").removeprefix("direct+") != source or sdk_packages != expected:
        raise SystemExit(f"{environment!r} needs the matching single-target ROCm SDK lock")


def _ferrite_wheel() -> Path | None:
    value = os.environ.get(_FERRITE_WHEEL_ENV)
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.name.startswith("pyrite_ferrite-") or path.suffix != ".whl" or not path.is_file():
        raise SystemExit(f"{_FERRITE_WHEEL_ENV} must point to a built pyrite-ferrite wheel")
    return path


def pack_identity() -> PackIdentity:
    environment = config.remote_environment()
    lock = config.LOCAL_ROOT / "pixi.lock"
    if not lock.is_file():
        raise SystemExit("pack mode requires a source checkout containing pixi.lock")
    lock_hash, platform = lock_selection(lock.read_bytes(), environment)
    entries = (
        transport._sync_entries(tracked_only=True)
        if config.PINNED_REVISION.get() is not None
        else transport._sync_entries()
    )
    code_digest = transport._payload_digest(entries)
    build_digest = ""
    if environment.startswith("runtime-amd-gfx"):
        if config.remote_gpu_vendor() != "amd":
            raise SystemExit(f"{environment!r} requires gpu_vendor=amd")
        scripts = config.LOCAL_ROOT / "src/pyrite/remote"
        build_digest = hashlib.sha256(
            (scripts / "rocm_wheel_build.sh").read_bytes()
            + (scripts / "rocm_wheel_env.sh").read_bytes()
            + _ROCM_PACK_SCHEMA
        ).hexdigest()
    wheel = _ferrite_wheel()
    digest = transport._local_sha256(wheel) if wheel is not None else ""
    if digest is None:
        raise SystemExit("Ferrite wheel disappeared while reading its digest; retry submission")
    return PackIdentity(lock_hash, environment, platform, code_digest, build_digest, digest)


def _remote_cache(*parts: str) -> str:
    return config.remote_path("cache", "environment-packs", *parts)


def _local_cache(*parts: str) -> Path:
    return cache_dir() / "environment-packs" / Path(*parts)


def _rocm_wheels(arch: str) -> list[str]:
    cache = _local_cache("rocm-wheels").resolve()
    # Use the same single-target SDK feature and Python minor as the runtime lock.
    try:
        result = subprocess.run(
            [
                "pixi",
                "run",
                "--locked",
                "-e",
                f"rocm-wheel-{arch}",
                "rocm-build-wheel",
                str(cache),
                "--pack",
            ],
            cwd=config.LOCAL_ROOT,
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"pack mode: rocm-build-wheel for {arch} failed with exit code {exc.returncode}; "
            "see its stderr above"
        ) from exc
    wheels = [Path(line) for line in result.stdout.splitlines()]
    if len(wheels) != 2 or any(
        not wheel.name.startswith(prefix)
        or wheel.suffix != ".whl"
        or not wheel.is_relative_to(cache)
        or not wheel.is_file()
        for wheel, prefix in zip(wheels, ("cupy-", "rocm-"), strict=True)
    ):
        raise SystemExit("expected a verified CuPy-HIP wheel and ROCm SDK helper wheel")
    return [str(wheel) for wheel in wheels]


def _build_dependencies(identity: PackIdentity, output: Path) -> None:
    if shutil.which("pixi-pack") is None:
        raise SystemExit(
            "pack mode requires pixi-pack on the submitter's PATH; "
            "install it with `pixi global install pixi-pack`"
        )
    arch = identity.rocm_arch
    wheels = _rocm_wheels(arch) if arch else []
    inject = ["--inject", *wheels] if wheels else []
    downloads = _local_cache("downloads")
    downloads.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "pixi-pack",
            "-e",
            identity.environment,
            "-p",
            identity.platform,
            "--ignore-pypi-non-wheel",
            "--use-cache",
            str(downloads),
            "--output-file",
            str(output),
            str(config.LOCAL_ROOT / "pyproject.toml"),
            *inject,
        ],
        check=True,
    )
    if wheels:
        _verify_injected_wheels(output, wheels)
    actual_hash = hashlib.sha256((config.LOCAL_ROOT / "pixi.lock").read_bytes()).hexdigest()
    if actual_hash != identity.lock_hash:
        raise SystemExit("pixi.lock changed while packing; retry submission")


def _verify_injected_wheels(archive: Path, wheels: list[str]) -> None:
    with tarfile.open(archive) as pack:
        for source in map(Path, wheels):
            try:
                member = pack.extractfile(f"pypi/{source.name}")
            except KeyError as exc:
                raise SystemExit(f"pack is missing injected wheel {source.name}") from exc
            if member is None:
                raise SystemExit(f"pack has no wheel data for {source.name}")
            hasher = hashlib.sha256()
            with member:
                while chunk := member.read(1 << 20):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            if digest != transport._local_sha256(source):
                raise SystemExit(f"pack embedded a different wheel for {source.name}")


def _build_wheel(identity: PackIdentity, output: Path) -> None:
    # Check the distribution: a checkout's build/ directory also imports as `build`.
    try:
        distribution("build")
    except PackageNotFoundError as exc:
        raise SystemExit(
            "pack mode requires the `build` package on the submitter; use the Pixi default env"
        ) from exc
    with tempfile.TemporaryDirectory(prefix="pyrite-wheel-") as temp:
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", temp],
            cwd=config.LOCAL_ROOT,
            check=True,
        )
        wheels = list(Path(temp).glob("*.whl"))
        if len(wheels) != 1 or not wheels[0].name.endswith("-py3-none-any.whl"):
            raise SystemExit("expected one platform-independent PyRITE wheel")
        if transport._payload_digest(transport._sync_entries()) != identity.code_digest:
            raise SystemExit("checkout changed while building its wheel; retry submission")
        if identity.ferrite_wheel_digest:
            source = _ferrite_wheel()
            if source is None:
                raise SystemExit("Ferrite wheel selection changed; retry submission")
            copy = Path(temp) / source.name
            shutil.copyfile(source, copy)
            if transport._local_sha256(copy) != identity.ferrite_wheel_digest:
                raise SystemExit("Ferrite wheel changed while staging it; retry submission")
            wheels.append(copy)
        with tarfile.open(output, "w") as archive:
            for wheel in wheels:
                archive.add(wheel, arcname=wheel.name)


def _cache_file(local: Path, build) -> None:
    if local.is_file() and local.stat().st_size:
        return
    local.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local.parent) as temp:
        output = Path(temp) / local.name
        start = time.monotonic()
        build(output)
        if not output.is_file() or not output.stat().st_size:
            raise SystemExit(f"environment artifact builder produced no {local.name}")
        report(
            f"built {local.name}: {output.stat().st_size} bytes in {time.monotonic() - start:.1f} s",
            file=sys.stderr,
        )
        os.replace(output, local)


def _stage_artifact(local: Path, remote: str, build) -> None:
    host = config.transfer_host()
    quoted = config.shell_word(remote)
    present = transport._ssh_capture(
        f"if test -s {quoted}; then echo present; fi", host=host
    ).strip()
    if present == "present":
        return
    _cache_file(local, build)
    directory = config.shell_word(str(PurePosixPath(remote).parent))
    # Remote paths are POSIX, even when the submitter is on Windows.
    temporary = f"{remote}.{uuid.uuid4().hex}.part"
    temp_word = config.shell_word(temporary)
    transport._ssh_capture(f"mkdir -p {directory}", host=host)
    try:
        transport._run(
            config.scp_argv(str(local), config.scp_remote_path(temporary)),
            label=f"Uploading {local.name}...",
        )
        digest = transport._local_sha256(local)
        transport._ssh_capture(
            f'test "$(sha256sum {temp_word} | cut -d " " -f 1)" = {digest}'
            f" && mv -f -- {temp_word} {quoted}",
            host=host,
        )
    finally:
        # Best-effort cleanup must not hide the original upload failure.
        with contextlib.suppress(OSError, SystemExit):
            transport._ssh_capture(f"rm -f -- {temp_word}", host=host)


def job_tool_probe(missing_mark: str) -> tuple[str, str]:
    """Login-host probe for the tool a queued job runs, and the refusal without it.

    Install-mode jobs run ``pixi``. Pack-mode jobs only run ``pixi-unpack``,
    found on ``PATH`` or in ``~/.pixi/bin`` as the job script looks it up. The
    probe echoes ``missing_mark`` when the tool is absent.
    """
    host = config.remote_host()
    if config.remote_env_transfer() == "pack":
        probe = 'command -v pixi-unpack >/dev/null 2>&1 || test -x "$HOME/.pixi/bin/pixi-unpack"'
        refusal = (
            f"refusing to sync: pixi-unpack not found on {host} (PATH or ~/.pixi/bin).\n"
            "  fix: install it there with `pixi global install pixi-unpack`, "
            "or copy a pixi-unpack binary to ~/.pixi/bin/"
        )
    else:
        probe = f"command -v {config.shell_remote_pixi()} >/dev/null 2>&1"
        refusal = (
            f"refusing to sync: pixi not found on {host} at {config.remote_pixi()}.\n"
            "  fix: ssh to the host and run: curl -fsSL https://pixi.sh/install.sh | bash\n"
            "  or point the target at an existing pixi: pyrite remote target edit NAME --pixi PATH"
        )
    return f"{probe} || echo {missing_mark}", refusal


def stage_pack() -> None:
    """Stage immutable dependency and checkout artifacts before reserving a job."""
    identity = pack_identity()
    stamp = config.shell_remote_path(config.SYNC_STAMP_NAME)
    lock = config.shell_remote_path("pixi.lock")
    transport._ssh_capture(
        f"test \"$(sed -n 's/^code_digest: //p' {stamp})\" = {identity.code_digest}"
        f' && test "$(sha256sum {lock} | cut -d " " -f 1)" = {identity.lock_hash}'
        ' || { echo "pack mode requires the matching synced checkout; run remote sync" >&2; exit 1; }'
    )
    layers = [
        (identity, identity.key, "dependencies.tar", _build_dependencies),
        (identity, identity.wheel_key, "project-wheel.tar", _build_wheel),
    ]
    if identity.rocm_arch:
        profiler = identity.profiler
        # pixi-pack drops sdists silently; fail before packing the profiler too.
        lock_selection((config.LOCAL_ROOT / "pixi.lock").read_bytes(), profiler.environment)
        layers.append((profiler, profiler.key, "dependencies.tar", _build_dependencies))
    for layer, key, name, builder in layers:
        _stage_artifact(
            _local_cache(key, name),
            _remote_cache(key, name),
            lambda output, builder=builder, layer=layer: builder(layer, output),
        )


def host_pack_launcher() -> str:
    """Launch a host helper from the shared prefix without polluting its stdout.

    The whole wrapper runs under host_exec when configured. The temporary job
    log is only for provisioning; command stdout remains a data stream.
    """
    bootstrap = (
        r"""JOBDIR=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/pyrite-host.XXXXXXXX") || exit 1
trap 'rc=$?; if [ "$rc" -ne 0 ]; then
  cat "$JOBDIR/log" >&2 2>/dev/null || true
fi; rm -rf -- "$JOBDIR"; exit "$rc"' EXIT
: > "$JOBDIR/log" || exit 1
{
"""
        + unpack_block()
        + '\n} >&2\n"$@"'
    )
    return f"bash -c {config.shell_arg(bootstrap)} pyrite-host"


def _project_probe(identity: PackIdentity) -> str:
    probe = (
        "import pyrite, pathlib, sys; prefix = pathlib.Path(sys.prefix).resolve(); "
        "assert pathlib.Path(pyrite.__file__).resolve().is_relative_to(prefix)"
    )
    if identity.ferrite_wheel_digest:
        probe += (
            "; from pyrite._native_cpu import load_native_cpu; native = load_native_cpu(force=True); "
            "assert pathlib.Path(native.__file__).resolve().is_relative_to(prefix); "
            f"print('Ferrite CPU wheel sha256={identity.ferrite_wheel_digest}', "
            "'ABI', native.abi_version())"
        )
    return config.shell_arg(probe)


def unpack_block(*, verify_gpu: bool = False) -> str:
    """Render shared-prefix creation and activation, with no online fallback."""
    identity = pack_identity()
    archive = config.shell_word(_remote_cache(identity.key, "dependencies.tar"))
    wheel = config.shell_word(_remote_cache(identity.wheel_key, "project-wheel.tar"))
    dependency = config.shell_word(_remote_cache(identity.dependency_prefix_key))
    prefix = config.shell_word(_remote_cache(identity.project_prefix_key))
    stamp = config.shell_remote_path(config.SYNC_STAMP_NAME)
    lock = config.shell_remote_path("pixi.lock")
    rocm = _rocm_unpack(identity, verify_gpu) if identity.rocm_arch else ""
    rocm_timing = (
        "printf 'timing: pack rocm %d ms\\n' "
        '"$((($(date +%s%N) - rocm_start_ns) / 1000000))" >> "$JOBDIR/log"\n'
        if rocm
        else ""
    )
    dependencies = _unpack_layer(archive, "PYRITE_PACK_DEPENDENCY_PREFIX")
    project_probe = _project_probe(identity)
    bundle_report = (
        'export PYRITE_GPU_KERNEL_BUNDLE_REPORT="$JOBDIR/gpu-kernel-bundle"\n' if verify_gpu else ""
    )
    if verify_gpu and os.environ.get("PYRITE_GPU_KERNEL_BUNDLE") == "off":
        bundle_report += "export PYRITE_GPU_KERNEL_BUNDLE=off\n"
    ferrite_install = (
        '    set -- "$1" "$work"/pyrite_ferrite-*.whl\n'
        '    [ "$#" -eq 2 ] && [ -f "$2" ] || exit 1\n'
        if identity.ferrite_wheel_digest
        else ""
    )
    return f'''export PYRITE_PACK_PREFIX={prefix}
export PYRITE_PACK_DEPENDENCY_PREFIX={dependency}
pyrite_pack_failed() {{
  echo "FAILED (pixi unpack) $(date -Is)" > "$JOBDIR/state"
  echo "pack provisioning failed: $*" >> "$JOBDIR/log"
  exit 1
}}
[ "$(sha256sum {lock} | cut -d ' ' -f 1)" = {identity.lock_hash} ] || pyrite_pack_failed "lock hash mismatch"
[ "$(sed -n 's/^code_digest: //p' {stamp})" = {identity.code_digest} ] || pyrite_pack_failed "synced code mismatch"
[ -s {archive} ] && [ -s {wheel} ] || pyrite_pack_failed "missing dependency pack or project wheel"
mkdir -p "$(dirname "$PYRITE_PACK_PREFIX")" || pyrite_pack_failed "cache directory"
pack_start_ns=$(date +%s%N)
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1
# Pixi global binaries are user-local; SLURM need not inherit interactive PATH.
export PATH="$PATH:$HOME/.pixi/bin"
{dependencies}
printf 'timing: pack dependencies %d ms\\n' "$((($(date +%s%N) - pack_start_ns) / 1000000))" >> "$JOBDIR/log"
set +u
source "$PYRITE_PACK_DEPENDENCY_PREFIX/activate.sh" >> "$JOBDIR/log" 2>&1 || pyrite_pack_failed "activation failed"
set -u
rocm_start_ns=$(date +%s%N)
{rocm}{rocm_timing}project_start_ns=$(date +%s%N)
(
  flock -w 3600 -x 9 || exit 1
  if [ ! -f "$PYRITE_PACK_PREFIX/.ready" ]; then
    rm -rf -- "$PYRITE_PACK_PREFIX" || exit 1
    mkdir -p "$PYRITE_PACK_PREFIX" || exit 1
    work=$(mktemp -d "${{SLURM_TMPDIR:-${{TMPDIR:-/tmp}}}}/pyrite-wheel.XXXXXXXX") || exit 1
    trap 'rm -rf -- "$work"' EXIT
    tar -xf {wheel} -C "$work" || exit 1
    # CPython bootstraps pip into the project venv from its bundled wheel, offline.
    "$PYRITE_PACK_DEPENDENCY_PREFIX/env/bin/python" -I -m venv --system-site-packages "$PYRITE_PACK_PREFIX/env" || exit 1
    set -- "$work"/*-py3-none-any.whl
    [ "$#" -eq 1 ] && [ -f "$1" ] || exit 1
{ferrite_install}    PIP_CONFIG_FILE=/dev/null "$PYRITE_PACK_PREFIX/env/bin/python" -I -m pip --isolated install --no-index --no-deps --no-cache-dir --disable-pip-version-check --ignore-installed --no-compile "$@" || exit 1
    "$PYRITE_PACK_PREFIX/env/bin/python" -I -c {project_probe} || exit 1
    : > "$PYRITE_PACK_PREFIX/.ready" || exit 1
  else
    echo "reusing project virtual environment"
  fi
) 9>"$PYRITE_PACK_PREFIX.lock" >> "$JOBDIR/log" 2>&1 || pyrite_pack_failed "project install failed; see log"
printf 'timing: pack project %d ms\\n' "$((($(date +%s%N) - project_start_ns) / 1000000))" >> "$JOBDIR/log"
export VIRTUAL_ENV="$PYRITE_PACK_PREFIX/env"
export PATH="$VIRTUAL_ENV/bin:$PATH"
{bundle_report}"$PYRITE_PACK_PREFIX/env/bin/python" -I -c {project_probe} >> "$JOBDIR/log" 2>&1 || pyrite_pack_failed "project import failed"
printf 'environment: pack lock=%s env=%s platform=%s code=%s\\n' {identity.lock_hash} {identity.environment} {identity.platform} {identity.code_digest} >> "$JOBDIR/log"
printf 'timing: pixi unpack %d ms\\n' "$((($(date +%s%N) - pack_start_ns) / 1000000))" >> "$JOBDIR/log"'''


def _unpack_layer(archive: str, variable: str) -> str:
    prefix = f"${variable}"
    return f'''mkdir -p "$(dirname "{prefix}")" || pyrite_pack_failed "cache directory"
(
  flock -w 3600 -x 9 || exit 1
  if [ ! -f "{prefix}/.ready" ]; then
    [ -s {archive} ] || {{ echo "missing dependency archive {archive}"; exit 1; }}
    command -v pixi-unpack >/dev/null || {{ echo "pixi-unpack is not on PATH"; exit 1; }}
    rm -rf -- "{prefix}" || exit 1
    mkdir -p "{prefix}" || exit 1
    work=$(mktemp -d "${{SLURM_TMPDIR:-${{TMPDIR:-/tmp}}}}/pyrite-pack.XXXXXXXX") || exit 1
    trap 'rm -rf -- "$work"' EXIT
    tar -xf {archive} -C "$work" || exit 1
    pixi-unpack --shell bash --output-directory "{prefix}" "$work" || exit 1
    [ -x "{prefix}/env/bin/python" ] || exit 1
    [ -f "{prefix}/activate.sh" ] || exit 1
    : > "{prefix}/.ready" || exit 1
  else
    echo "reusing unpacked dependency prefix {prefix}"
  fi
) 9>"{prefix}.lock" >> "$JOBDIR/log" 2>&1 || pyrite_pack_failed "unpack failed for {prefix}; see log"'''


def _rocm_unpack(identity: PackIdentity, verify_gpu: bool) -> str:
    archive = config.shell_word(_remote_cache(identity.profiler.key, "dependencies.tar"))
    prefix = config.shell_word(_remote_cache(identity.profiler.dependency_prefix_key))
    sdk = config.shell_remote_path("src/pyrite/remote/rocm_wheel_env.sh")
    smoke = config.shell_remote_path("src/pyrite/remote/rocm_smoke.sh")
    block = f"""export PYRITE_PACK_PROFILER_PREFIX={prefix}
{_unpack_layer(archive, "PYRITE_PACK_PROFILER_PREFIX")}
. {sdk} && _pyrite_rocm_activate_wheels "$PYRITE_PACK_DEPENDENCY_PREFIX/env" \
  >> "$JOBDIR/log" 2>&1 || pyrite_pack_failed "ROCm wheel SDK activation failed"
export PATH="$PYRITE_PACK_DEPENDENCY_PREFIX/env/bin:$PYRITE_PACK_PROFILER_PREFIX/env/bin:$PATH"
"""
    if verify_gpu:
        block += f""". {smoke} && PYRITE_ROCM_EXPECTED_ARCH={identity.rocm_arch} \
  _pyrite_rocm_smoke "$PYRITE_PACK_DEPENDENCY_PREFIX/env/bin/python" -I \
  >> "$JOBDIR/log" 2>&1 || pyrite_pack_failed "CuPy HIP smoke failed"
"""
    return block
