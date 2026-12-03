"""Client-side orchestration for isolated revision-pinned remote checkouts."""

import json
import re
import tarfile
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from . import config, transport
from .reporting import report

_PREFLIGHT = Path(__file__).with_name("_deployment_files.py")
DEPLOYMENTS_DIRNAME = "deployments"
REVISION_LENGTH = 12
REVISION_RE = re.compile(rf"[0-9a-f]{{{REVISION_LENGTH}}}")
_DEPLOYMENT_ROOT_RE = re.compile(
    rf"(?P<base>.+)/{DEPLOYMENTS_DIRNAME}/[0-9a-f]{{{REVISION_LENGTH}}}/*"
)


def deployment_base() -> str:
    """Return the base checkout holding ``deployments/``, even when a deployment is active."""
    root = config.remote_dir()
    match = _DEPLOYMENT_ROOT_RE.fullmatch(root)
    return match["base"] if match else root


def deployment_root(revision: str, base: str | None = None) -> str:
    """Return the remote directory of the deployment pinned to ``revision[:12]``."""
    base = deployment_base() if base is None else base
    return f"{base.rstrip('/')}/{DEPLOYMENTS_DIRNAME}/{revision[:REVISION_LENGTH]}"


def deployment_root_glob() -> str:
    """Shell glob, relative to the base checkout, matching published deployments only.

    Staging directories (``.stage-*``) and the shared ``.objects`` store start with a
    dot and are not twelve hex digits, so the glob never selects them.
    """
    return f"{DEPLOYMENTS_DIRNAME}/" + "[0-9a-f]" * REVISION_LENGTH


def _science_inventory():
    tables = {
        f"{transport._XSGEN_TABLE_DIR}/{name}": path
        for name, path in transport._local_xsgen_tables().items()
    }
    return {**tables, **transport._local_datasets(), **transport._local_sdbase()}


def _stage_archive(directory, code, science, available, manifest):
    archive = directory / "payload.tgz"
    with tarfile.open(archive, "w:gz", dereference=True) as payload:
        for name, path in code.items():
            if name not in science:
                transport._add_to_tar(payload, path, name)
        for name, path in science.items():
            if name not in available:
                payload.add(path, arcname=name, recursive=False)
        info = payload.gettarinfo(str(_PREFLIGHT), arcname="preflight")
        info.mode = 0o755
        with _PREFLIGHT.open("rb") as source:
            payload.addfile(info, source)
        stamp = directory / config.SYNC_STAMP_NAME
        stamp_info = transport._sync_stamp(
            manifest["code_digest"],
            transport._xsgen_tables_digest(manifest["data"]),
        )
        if stamp_info.revision != manifest["revision"] or stamp_info.dirty:
            raise SystemExit("checkout changed during sync --pin; retry from a clean checkout")
        stamp.write_text(stamp_info.render(), encoding="utf-8", newline="\n")
        payload.add(stamp, arcname=config.SYNC_STAMP_NAME, recursive=False)
    return archive


def _remote_operation(action, base, stage, revision, *args):
    words = (
        "python3",
        "-c",
        _PREFLIGHT.read_text(encoding="utf-8"),
        action,
        base,
        stage,
        revision,
        *args,
    )
    command = " ".join(config.shell_arg(word) for word in words)
    return transport._ssh_capture(command, host=config.transfer_host())


def _deploy(directory, revision, code, science):
    base = config.remote_dir()
    destination = config.remote_path(DEPLOYMENTS_DIRNAME, revision[:REVISION_LENGTH])
    stage = config.remote_path(DEPLOYMENTS_DIRNAME, f".stage-{uuid.uuid4().hex}")
    archive = f"{stage}.tgz"
    code_digests = {name: transport._entry_digest(path) for name, path in code.items()}
    manifest = {
        "revision": revision,
        "code_digest": transport._xsgen_tables_digest(code_digests),
        "data": {name: transport.file_sha256(path) for name, path in science.items()},
        "code": code_digests,
        "preflight": transport.file_sha256(_PREFLIGHT),
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    host = config.transfer_host()
    with transport._remote_sync_lock():
        result = json.loads(
            _remote_operation(
                "existing", base, stage, revision, transport.file_sha256(manifest_path)
            )
        )
        if result["intact"]:
            return destination
        transport._ssh_capture(f"mkdir -p -- {config.shell_arg(stage)}", host=host)
        try:
            transport._run(
                config.scp_argv(
                    str(manifest_path), config.scp_remote_path(f"{stage}/.pyrite-deployment.json")
                )
            )
            probe = json.loads(_remote_operation("probe", base, stage, revision))
            payload = _stage_archive(directory, code, science, set(probe["available"]), manifest)
            transport._run(config.scp_argv(str(payload), config.scp_remote_path(archive)))
            _remote_operation("publish", base, stage, revision, archive)
        finally:
            paths = f"{config.shell_arg(stage)} {config.shell_arg(archive)}"
            transport._ssh_capture(f"rm -rf -- {paths}", host=host)
    return destination


def sync_pinned():
    revision, dirty = transport._local_revision()
    if dirty or re.fullmatch(r"[0-9a-f]{40,64}", revision) is None:
        raise SystemExit("sync --pin requires a clean Git checkout")
    code = dict(transport._sync_entries(tracked_only=True))
    science = _science_inventory()
    science.update(
        (name, path)
        for name, path in code.items()
        if name.startswith("src/pyrite/data/xsgen/") and path.suffix in {".npz", ".json"}
    )
    with tempfile.TemporaryDirectory() as temporary:
        destination = _deploy(Path(temporary), revision, code, science)
    with use_pinned(revision[:12]):
        report(destination)
        report(f"export CODE_SHA={revision} {config.remote_runtime_env()}")


@contextmanager
def use_pinned(revision):
    from .targets import resolve_target

    base = config.remote_dir()
    target = config._selected_target() or resolve_target()
    with config.use_target(replace(target, remote_dir=deployment_root(revision, base))):
        token = config.PINNED_REVISION.set(revision)
        try:
            yield
        finally:
            config.PINNED_REVISION.reset(token)


def preflight_command():
    revision = config.PINNED_REVISION.get()
    if revision is None:
        return ""
    script = config.shell_remote_path("preflight")
    return f"CODE_SHA={revision} python3 {script}"


def gc_data(*, yes):
    with transport._remote_sync_lock():
        candidates = json.loads(
            _remote_operation("gc", config.remote_dir(), "", "", "delete" if yes else "preview")
        )
    for entry in candidates:
        report(f"{entry['sha256']}  {entry['bytes']} bytes")
    if not candidates:
        report("No unreferenced scientific-data objects.")
    elif yes:
        report(f"Deleted {len(candidates)} unreferenced scientific-data object(s).")
    else:
        report("Preview only. Pass --yes to delete unreferenced objects.")
