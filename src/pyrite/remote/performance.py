"""Remote performance-artifact lifecycle."""

import re
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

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
    legacy-output migration of the base checkout. The script runs under ``sh``
    because a zsh login shell aborts on a glob that matches nothing.
    """
    names = " -o ".join(f"-name '*{suffix}'" for suffix in _SUFFIXES)
    script = (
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
    return f"sh -c {config.shell_arg(script)}"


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


class PerformanceRow(NamedTuple):
    """One remote ``PROFILE/JOB`` performance directory and where it lives."""

    job: str
    profile: str
    files: int
    size: int
    source: str = BASE_SOURCE

    @property
    def label(self) -> str:
        """``PROFILE/JOB`` for the base checkout, ``PROFILE/SHA12/JOB`` for a deployment."""
        if self.source == BASE_SOURCE:
            return f"{self.profile}/{self.job}"
        return f"{self.profile}/{self.source}/{self.job}"

    @property
    def key(self) -> tuple[str, str]:
        """Job identity: job IDs repeat across the base checkout and deployments."""
        return self.source, self.job


def _inventory_command() -> str:
    """One shell script printing ``source<TAB>job<TAB>profile<TAB>files<TAB>bytes``.

    Covers the base checkout and every published deployment, like the pull listing.
    Runs under ``sh`` because a zsh login shell aborts on an unmatched glob.
    """
    script = (
        f"cd {config.shell_word(_deployments.deployment_base())} || exit $?; "
        f"{config.remote_output_migration_command()}; "
        "_pyrite_inventory() { "
        f'JOBS="$1/{OUTPUT_DIRNAME}/performance"; '
        '[ -d "$JOBS" ] || return 0; '
        'for p in "$JOBS"/*/*/; do [ -d "$p" ] || continue; '
        'job=$(basename "$(dirname "$p")"); profile=$(basename "$p"); '
        'stats=$(find "$p" -maxdepth 1 -type f -printf "%s\\n" | '
        "awk '{n += 1; b += $1} END {print n+0, b+0}'); "
        'printf "%s\\t%s\\t%s\\t%s\\t%s\\n" "$2" "$job" "$profile" '
        '"${stats% *}" "${stats#* }"; done; }; '
        f"_pyrite_inventory . {BASE_SOURCE}; "
        f'for r in {_deployments.deployment_root_glob()}; do [ -d "$r" ] || continue; '
        '_pyrite_inventory "$r" "${r##*/}"; done'
    )
    return f"sh -c {config.shell_arg(script)}"


def _malformed() -> SystemExit:
    return SystemExit("refusing performance operation: remote inventory was malformed")


def _inventory_row(line: str) -> PerformanceRow:
    fields = line.split("\t")
    if len(fields) != 5:
        raise _malformed()
    source, job, profile = fields[:3]
    if (
        (source != BASE_SOURCE and _deployments.REVISION_RE.fullmatch(source) is None)
        or presentation.SHELL_TOKEN_RE.fullmatch(job) is None
        or presentation.SHELL_TOKEN_RE.fullmatch(profile) is None
    ):
        raise _malformed()
    try:
        files, size = int(fields[3]), int(fields[4])
    except ValueError:
        raise _malformed() from None
    if files < 0 or size < 0:
        raise _malformed()
    return PerformanceRow(job, profile, files, size, source)


def remote_performance_inventory() -> list[PerformanceRow]:
    """Return performance directories of the base checkout and every pinned deployment."""
    output = transport._ssh_capture(_inventory_command())
    return sorted(_inventory_row(line) for line in output.splitlines())


def list_remote_performance() -> list[PerformanceRow]:
    """Print remote performance artifact inventory."""
    inventory = [PerformanceRow(*row) for row in remote_performance_inventory()]
    if not inventory:
        print("(no remote performance profiles)")
        return []
    for row in inventory:
        print(f"{row.label}: {row.files} artifact(s), {row.size} bytes")
    return inventory


@contextmanager
def _source_scope(source: str):
    """Run job-state queries against the checkout that owns ``source``'s jobs."""
    if source == BASE_SOURCE:
        yield
    else:
        with _deployments.use_pinned(source):
            yield


def _live_job_keys(sources: set[str]) -> set[tuple[str, str]]:
    keys = set()
    for source in sorted(sources):
        with _source_scope(source):
            keys.update((source, jobid) for jobid, _quick, _materials in state._live_jobs())
    return keys


def _performance_job_states(keys: set[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """Read selected job states; only explicit terminal records are prune-safe."""
    states = {}
    for source, jobid in sorted(keys):
        with _source_scope(source):
            states[(source, jobid)] = state._job_state(jobid)
    return states


def _job_label(key: tuple[str, str]) -> str:
    source, jobid = key
    return jobid if source == BASE_SOURCE else f"{source}/{jobid}"


def _select_rows(inventory, profiles, all_profiles) -> list[PerformanceRow]:
    """Rows of the named profiles (or every profile); unknown names are an error."""
    available = {row.profile for row in inventory}
    if not all_profiles:
        missing = sorted(set(profiles) - available)
        if missing:
            raise SystemExit(f"no remote performance profile: {', '.join(missing)}")
        available &= set(profiles)
    return [row for row in inventory if row.profile in available]


def _require_terminal_jobs(jobs, live) -> dict[tuple[str, str], str]:
    """Return job states, refusing when any selected job is live or not terminal."""
    busy = sorted(map(_job_label, jobs & live))
    if busy:
        raise SystemExit(
            "refusing performance prune: selected artifacts belong to live job(s): "
            + ", ".join(busy)
        )
    states = _performance_job_states(jobs)
    incomplete = sorted(
        _job_label(key)
        for key, job_state in states.items()
        if not job_state.startswith(("done", "FAILED", "cancelled"))
    )
    if incomplete:
        raise SystemExit(
            "refusing performance prune: selected artifacts belong to "
            "non-terminal job(s): " + ", ".join(incomplete)
        )
    return states


def prune_remote_performance(profiles=None, *, all_profiles=False, yes=False):
    """Preview/delete selected terminal-job performance directories."""
    profiles = list(profiles or [])
    transport._check_shell_tokens(profiles)
    inventory = [PerformanceRow(*row) for row in remote_performance_inventory()]
    before_live = _live_job_keys({row.source for row in inventory})
    selected = _select_rows(inventory, profiles, all_profiles)
    selected_jobs = {row.key for row in selected}
    before_states = _require_terminal_jobs(selected_jobs, before_live)
    if not selected:
        print("(nothing to prune)")
        return
    print("would delete remote performance profiles:")
    for row in selected:
        print(f"  {row.label} ({row.files} artifact(s), {row.size} bytes)")
    if not _cli_core.confirm_destructive(yes, "Delete these remote performance profiles?"):
        return

    after_live = _live_job_keys({row.source for row in inventory})
    after_states = _performance_job_states(selected_jobs)
    current = [PerformanceRow(*row) for row in remote_performance_inventory()]
    if after_live != before_live or after_states != before_states or current != inventory:
        raise SystemExit(
            "refusing performance prune: remote job state or artifact inventory changed"
        )
    targets = [f"{_performance_dir(row.source)}/{row.job}/{row.profile}" for row in selected]
    command = " ".join(config.shell_arg(target) for target in targets)
    transport._ssh_capture(f'for target in {command}; do rm -rf -- "$target"; done')
    print(f"deleted {len(selected)} remote performance profile path(s)")
