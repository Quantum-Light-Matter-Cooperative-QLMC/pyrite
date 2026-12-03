"""Remote performance-artifact lifecycle."""

import re
import uuid
from pathlib import Path

from ..console import dashboard as presentation
from ..console import output as _cli_core
from ..console.outputs import OUTPUT_DIRNAME, output_dir
from . import _deployments, config, state, transport

BASE_SOURCE = "base"
_SUFFIXES = (
    ".gpu-capture.tar.gz",
    ".gpu-report.json",
    ".nsys-stats.txt",
    ".py-spy.json",
    ".cpu.prof",
    ".cpu.txt",
    ".nsys-rep",
    ".ndjson",
    ".sqlite",
)


def _performance_dir(source: str) -> str:
    """Remote performance directory of the base checkout or one pinned deployment."""
    root = (
        _deployments.deployment_base()
        if source == BASE_SOURCE
        else _deployments.deployment_root(source)
    )
    return f"{root.rstrip('/')}/{OUTPUT_DIRNAME}/performance"


def _listing_command(profile: str) -> str:
    """One shell script listing ``source<TAB>job<TAB>file`` across base and deployments.

    Deployment roots come from ``_deployments.deployment_root_glob``; that glob
    never matches ``.stage-*`` or ``.objects``. Read-only apart from the existing
    legacy-output migration of the base checkout.
    """
    names = " -o ".join(f"-name '*{suffix}'" for suffix in _SUFFIXES)
    return (
        f"cd {config.shell_word(_deployments.deployment_base())} || exit $?; "
        f"{config.remote_output_migration_command()}; "
        "_pyrite_list() { "
        f'JOBS="$1/{OUTPUT_DIRNAME}/performance"; '
        '[ -d "$JOBS" ] || return 0; '
        'for d in "$JOBS"/*/; do [ -d "$d" ] || continue; '
        f'p="$d/{profile}"; [ -d "$p" ] || continue; '
        f'find "$p" -maxdepth 1 -type f \\( {names} \\) '
        "-printf '%f\\n' | while IFS= read -r f; do "
        'printf "%s\\t%s\\t%s\\n" "$2" "$(basename "$d")" "$f"; done; done; }; '
        f"_pyrite_list . {BASE_SOURCE}; "
        f'for r in {_deployments.deployment_root_glob()}; do [ -d "$r" ] || continue; '
        '_pyrite_list "$r" "${r##*/}"; done'
    )


def _parse_listing(listing: str, revision: str | None) -> list[tuple[str, str, str]]:
    """Return validated ``(source, job, filename)`` rows; malformed rows are skipped."""
    artifacts = []
    for line in listing.splitlines():
        fields = line.split("\t")
        if len(fields) != 3:
            continue
        source, jobid, filename = fields
        suffix = next((item for item in _SUFFIXES if filename.endswith(item)), "")
        material = filename[: -len(suffix)] if suffix else ""
        if (
            not suffix
            or (source != BASE_SOURCE and _deployments.REVISION_RE.fullmatch(source) is None)
            or presentation.SHELL_TOKEN_RE.fullmatch(jobid) is None
            or presentation.SHELL_TOKEN_RE.fullmatch(material) is None
            or (revision is not None and source != revision)
        ):
            continue
        artifacts.append((source, jobid, filename))
    return artifacts


def normalize_revision(value: str) -> str:
    """Validate ``--revision``: ``base`` or a Git SHA of at least twelve hex digits."""
    text = value.strip().lower()
    if text == BASE_SOURCE:
        return text
    if re.fullmatch(r"[0-9a-f]{12,64}", text) is None:
        raise ValueError(f"expected 'base' or a Git SHA of at least 12 hex digits, got {value!r}")
    return text[: _deployments.REVISION_LENGTH]


def pull_performance_profile(profile: str, revision: str | None = None) -> list[Path]:
    """Pull performance NDJSON plus any Nsight, GPU-capture, CPU-profile, and py-spy artifacts.

    Searches the base checkout and every pinned deployment (#1630). Base files land
    in ``<profile>/<job>/``; deployment files in ``<profile>/<sha12>/<job>/`` so the
    same job or file name from two revisions never collides. ``revision`` (``base``
    or a SHA) restricts the pull to one source.
    """
    transport._check_shell_tokens([profile])
    if revision is not None:
        revision = normalize_revision(revision)
    listing = transport._ssh_capture(_listing_command(profile))
    artifacts = _parse_listing(listing, revision)
    if not artifacts:
        scope = f" at revision {revision!r}" if revision else ""
        raise SystemExit(f"no remote performance artifacts found for profile {profile!r}{scope}")

    local_root = output_dir("performance") / profile
    pulled = []
    for source, jobid, filename in artifacts:
        label = f"{jobid}/{filename}" if source == BASE_SOURCE else f"{source}/{jobid}/{filename}"
        destination = local_root / label
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.part")
        remote = f"{_performance_dir(source)}/{jobid}/{profile}/{filename}"
        try:
            transport._ssh_download(
                f"cat {config.shell_arg(remote)}",
                temporary,
                label=f"Pulling {label}...",
                host=config.transfer_host(),
            )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        pulled.append(destination)
        print(f"pulled {label} -> {destination}")
    return pulled


def remote_performance_inventory() -> list[tuple[str, str, int, int]]:
    """Return ``(job, profile, files, bytes)`` for remote performance directories."""
    jobs = config.remote_output_path("performance")
    output = transport._ssh_capture(
        f"cd {config.shell_remote_dir()} || exit $?; "
        f"{config.remote_output_migration_command()}; "
        f"JOBS={config.shell_word(jobs)}; "
        '[ -d "$JOBS" ] || exit 0; '
        'for p in "$JOBS"/*/*/; do [ -d "$p" ] || continue; '
        'job=$(basename "$(dirname "$(dirname "$p")")"); profile=$(basename "$p"); '
        'set -- $(find "$p" -maxdepth 1 -type f -printf "%s\\n" | '
        "awk '{n += 1; b += $1} END {print n+0, b+0}'); "
        'printf "%s\\t%s\\t%s\\t%s\\n" "$job" "$profile" "$1" "$2"; done'
    )
    inventory = []
    for line in output.splitlines():
        fields = line.split("\t")
        if (
            len(fields) != 4
            or presentation.SHELL_TOKEN_RE.fullmatch(fields[0]) is None
            or presentation.SHELL_TOKEN_RE.fullmatch(fields[1]) is None
        ):
            raise SystemExit("refusing performance operation: remote inventory was malformed")
        try:
            files, size = int(fields[2]), int(fields[3])
        except ValueError:
            raise SystemExit(
                "refusing performance operation: remote inventory was malformed"
            ) from None
        if files < 0 or size < 0:
            raise SystemExit("refusing performance operation: remote inventory was malformed")
        inventory.append((fields[0], fields[1], files, size))
    return sorted(inventory)


def list_remote_performance() -> list[tuple[str, str, int, int]]:
    """Print remote performance artifact inventory."""
    inventory = remote_performance_inventory()
    if not inventory:
        print("(no remote performance profiles)")
        return []
    for jobid, profile, files, size in inventory:
        print(f"{profile}/{jobid}: {files} artifact(s), {size} bytes")
    return inventory


def _performance_job_states(jobids: set[str]) -> dict[str, str]:
    """Read selected job states; only explicit terminal records are prune-safe."""
    return {jobid: state._job_state(jobid) for jobid in sorted(jobids)}


def prune_remote_performance(profiles=None, *, all_profiles=False, yes=False):
    """Preview/delete selected terminal-job performance directories."""
    profiles = list(profiles or [])
    transport._check_shell_tokens(profiles)
    before_live = {jobid for jobid, _quick, _materials in state._live_jobs()}
    inventory = remote_performance_inventory()
    selected_profiles = {profile for _job, profile, _files, _size in inventory}
    if not all_profiles:
        selected_profiles.intersection_update(profiles)
        missing = sorted(set(profiles) - selected_profiles)
        if missing:
            raise SystemExit(f"no remote performance profile: {', '.join(missing)}")
    selected = [row for row in inventory if row[1] in selected_profiles]
    selected_jobs = {jobid for jobid, _profile, _files, _size in selected}
    busy = sorted(selected_jobs & before_live)
    if busy:
        raise SystemExit(
            "refusing performance prune: selected artifacts belong to live job(s): "
            + ", ".join(busy)
        )
    before_states = _performance_job_states(selected_jobs)
    incomplete = sorted(
        jobid
        for jobid, job_state in before_states.items()
        if not job_state.startswith(("done", "FAILED", "cancelled"))
    )
    if incomplete:
        raise SystemExit(
            "refusing performance prune: selected artifacts belong to "
            "non-terminal job(s): " + ", ".join(incomplete)
        )
    if not selected:
        print("(nothing to prune)")
        return
    print("would delete remote performance profiles:")
    for jobid, profile, files, size in selected:
        print(f"  {profile}/{jobid} ({files} artifact(s), {size} bytes)")
    if not _cli_core.confirm_destructive(yes, "Delete these remote performance profiles?"):
        return

    after_live = {jobid for jobid, _quick, _materials in state._live_jobs()}
    after_states = _performance_job_states(selected_jobs)
    current = remote_performance_inventory()
    if after_live != before_live or after_states != before_states or current != inventory:
        raise SystemExit(
            "refusing performance prune: remote job state or artifact inventory changed"
        )
    targets = [
        config.remote_output_path("performance", jobid, profile)
        for jobid, profile, _files, _size in selected
    ]
    command = " ".join(config.shell_arg(target) for target in targets)
    transport._ssh_capture(f'for target in {command}; do rm -rf -- "$target"; done')
    print(f"deleted {len(selected)} remote performance profile path(s)")
