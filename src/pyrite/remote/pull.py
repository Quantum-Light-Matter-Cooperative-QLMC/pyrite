"""Remote checkpoint and validation-cache retrieval."""

import hashlib
import json
import sys
import time
import uuid
from pathlib import Path, PurePosixPath

from ..checkpoints import archive
from ..console.outputs import output_dir
from ..paths import cache_dir
from . import config, scripts, transport
from .reporting import report


def _resolve_survey_stems(stems):
    """Expand bare canonical-material stems to also include any matching
    identity-qualified survey checkpoint directories on the box
    (``<material>--survey-<hash>/``), so ``pyrite remote pull <material>`` finds
    a survey checkpoint without the caller needing to know its hash suffix.

    On-disk names stay hash-based -- this only discovers them, via one remote
    listing of ``checkpoints/``, matched against the existing
    ``profiles._VARIANT_STEM_RE``. Already-qualified stems (a stem that
    already fullmatches that regex) and ``_quick`` stems pass through
    unexpanded: a stem that already names an exact variant, or a quick smoke
    checkpoint, never has a survey sibling worth auto-discovering."""
    from ..campaign.profiles import _VARIANT_STEM_RE, RETIRED_SURVEY_TIER

    bare = {
        stem
        for stem in stems
        if not stem.endswith("_quick") and _VARIANT_STEM_RE.fullmatch(stem) is None
    }
    if not bare:
        return list(stems)
    names = transport._ssh_capture(scripts._list_checkpoint_dirs_command()).split()
    resolved = list(stems)
    for name in sorted(names):
        match = _VARIANT_STEM_RE.fullmatch(name)
        # A retired survey-tier checkpoint reads as ``--survey-`` (legacy ``tier``
        # group) or ``@survey-`` (@-stem ``label`` group).
        survey_token = None if match is None else (match["tier"] or match["label"])
        if match is None or survey_token != RETIRED_SURVEY_TIER or match["material"] not in bare:
            continue
        if name in resolved:
            continue
        resolved.append(name)
        report(
            f"also pulling identity-qualified survey checkpoint -> pyrite-output/checkpoints/{name}/"
        )
    return resolved


def _split_profile_selector(stem):
    """Split a ``MATERIAL@PROFILE`` pull selector into ``(material, profile)``,
    or ``None`` for a plain stem (no ``@``, or a full ``@``-stem).

    A resolved on-disk @-stem (``<material>@<label>-<digest>``, matching
    :data:`~pyrite.campaign.profiles._VARIANT_STEM_RE`) is already an exact checkpoint,
    not a profile query, so it passes through literally -- only a bare
    ``MATERIAL@PROFILE`` with no digest tail is treated as a selector to
    resolve via meta.json."""
    from ..campaign.profiles import _VARIANT_STEM_RE

    if "@" not in stem or _VARIANT_STEM_RE.fullmatch(stem) is not None:
        return None
    material, _, profile = stem.partition("@")
    if not material or not profile:
        raise SystemExit(
            f"invalid MATERIAL@PROFILE selector {stem!r}: expected both a material "
            "and a profile name either side of '@'"
        )
    return material, profile


def _remote_meta_json(stem):
    """Fetch and parse one remote checkpoint's ``meta.json`` plus its mtime, or
    ``None`` when the file is absent or unreadable. One ssh round trip: a
    leading ``stat`` line disambiguates "missing" from "empty" without a
    second connection."""
    path = config.remote_output_path("checkpoints", stem, "meta.json")
    path_q = config.shell_arg(path)
    raw = transport._ssh_capture(f"[ -f {path_q} ] || exit 0; stat -c %Y {path_q}; cat {path_q}")
    mtime_cxr, _, body = raw.partition("\n")
    if not mtime_cxr.strip():
        return None
    try:
        mtime = float(mtime_cxr)
        meta = json.loads(body)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
    return mtime, meta


def _profile_pull_candidates(material):
    """Every on-disk stem for MATERIAL: the bare canonical directory (if
    present) plus every identity-qualified ``<material>@<label>-<hash>`` or
    legacy ``<material>--<tier>-<hash>``
    variant -- the stem name alone never carries the catalog profile, so this
    only narrows by material; :func:`resolve_profile_stem` reads each
    candidate's meta.json to filter by profile."""
    from ..campaign.profiles import _VARIANT_STEM_RE

    names = set(transport._ssh_capture(scripts._list_checkpoint_dirs_command()).split())
    candidates = [material] if material in names else []
    for name in sorted(names):
        match = _VARIANT_STEM_RE.fullmatch(name)
        if match is not None and match["material"] == material and name not in candidates:
            candidates.append(name)
        elif name.startswith(f"{material}_quick_") and name not in candidates:
            candidates.append(name)
    return candidates


def _no_match_detail(found, unpublished):
    """What the box holds when no candidate matches a profile selector."""
    available = sorted(
        {f"{profile}/{tier}:{digest[:12]}" for _, profile, tier, digest, *_ in found}
    )
    detail = f"; found on the box: {', '.join(available)}" if available else "; none found"
    if unpublished:
        detail += (
            f" (no meta.json yet in {', '.join(unpublished)}: the run published no "
            "finished config; resume it to publish cases from the shared store)"
        )
    return detail


def resolve_profile_stem(material, catalog_profile, *, hash_prefix=None, detector_id=None):
    """Resolve a ``MATERIAL@PROFILE`` pull selector to one exact on-disk
    checkpoint stem.

    Decision 3/Phase 3 design: on-disk stems stay hash-based and never encode
    the catalog profile, so this reads each candidate directory's
    ``meta.json`` -> ``dataset_identity.catalog_profile`` remotely (one ssh
    round trip per candidate; materials rarely carry more than a handful of
    variants). The newest match wins unless ``hash_prefix`` (``--hash``) pins
    one; ties print every alternative hash so a caller can pin explicitly.
    Retired survey-tier checkpoints never match a profile selector; pull them
    by exact stem.
    """
    from ..campaign.profiles import LEGACY_IDENTITY_TIER, legacy_tier

    candidates = _profile_pull_candidates(material)
    found = []
    unpublished = []
    for stem in candidates:
        fetched = _remote_meta_json(stem)
        if fetched is None:
            # The bare material directory doubles as the shared case store.
            if stem != material:
                unpublished.append(stem)
            continue
        mtime, meta = fetched
        identity = meta.get("dataset_identity") or {}
        profile = identity.get("catalog_profile") or "standard"
        digest = str(identity.get("parameter_sha256", ""))
        found.append(
            (
                stem,
                profile,
                legacy_tier(identity),
                digest,
                mtime,
                identity.get("detector_id"),
            )
        )
    matches = [
        item
        for item in found
        if item[1] == catalog_profile
        and item[2] == LEGACY_IDENTITY_TIER
        and (detector_id is None or item[5] == detector_id)
    ]
    if hash_prefix is not None:
        matches = [item for item in matches if item[3].startswith(hash_prefix)]
    if not matches:
        selector = f"{material}@{catalog_profile}"
        if detector_id is not None:
            selector += f" detector {detector_id}"
        if hash_prefix is not None:
            selector += f" --hash {hash_prefix}"
        raise SystemExit(
            f"no remote checkpoint matches {selector}{_no_match_detail(found, unpublished)}"
        )
    matches.sort(key=lambda item: item[4], reverse=True)
    if len(matches) > 1 and hash_prefix is None:
        alternates = ", ".join(item[3][:12] for item in matches[1:])
        report(
            f"{material}@{catalog_profile}: {len(matches)} hashes found on the box; "
            f"pulling newest ({matches[0][3][:12]}); pin another with "
            f"--hash (alternates: {alternates})"
        )
    return matches[0][0]


def resolve_profile_stems(material, catalog_profile):
    """Resolve every detector stem MATERIAL holds under CATALOG_PROFILE: one
    :func:`resolve_profile_stem` per detector of the profile's detector set
    (a single stem when the catalog cannot enumerate the profile's detectors)."""
    from ..campaign.profiles import detector_variant
    from ..materials import CATALOG, load_material_catalog

    try:
        catalog = (
            CATALOG
            if catalog_profile == "standard"
            else load_material_catalog(profile=catalog_profile)
        )
        detector_ids = tuple(catalog.profile_detector_set(catalog_profile))
    except (KeyError, ValueError):
        return [resolve_profile_stem(material, catalog_profile)]
    return [
        resolve_profile_stem(
            material,
            catalog_profile,
            detector_id=(
                detector_id if detector_variant(catalog_profile, detector_id) is not None else None
            ),
        )
        for detector_id in detector_ids
    ]


def resolve_reported_stems(stems):
    """Check the exact stems reported by the running scan, without catalog guessing."""
    if not stems:
        return [], []
    written, unwritten = set(), set()
    allowed = set(stems)
    for line in transport._ssh_capture(
        scripts._written_stems_command(sorted(allowed))
    ).splitlines():
        kind, _, stem = line.strip().partition(" ")
        if stem in allowed and kind in {"written", "unwritten"}:
            (written if kind == "written" else unwritten).add(stem)
    return sorted(written), sorted(unwritten)


def resolve_job_stems(jobid, materials):
    """Resolve the written checkpoint stems a live job reserved for ``materials``.

    Reads the job's remote checkpoint reservations -- the identities chosen at
    submit time -- rather than predicting stems from the local catalog, so a
    local catalog that differs from the run's cannot name a nonexistent
    checkpoint. Returns ``(written, unwritten)`` stem lists, restricted to
    stems belonging to ``materials`` (``<material>``, ``<material>@...``,
    ``<material>--...`` or ``<material>_quick...``).
    """
    import re

    owner = re.compile(rf"(?:{'|'.join(re.escape(m) for m in materials)})(?:@|--|_quick|$)")
    written, unwritten = [], []
    for line in transport._ssh_capture(scripts._job_reserved_stems_command(jobid)).splitlines():
        kind, _, stem = line.strip().partition(" ")
        if kind not in ("written", "unwritten") or owner.match(stem) is None:
            continue
        (written if kind == "written" else unwritten).append(stem)
    return sorted(written), sorted(unwritten)


def _resolve_selectors(stems, hash_prefix, skip_unmatched):
    """Resolve ``MATERIAL@PROFILE`` selectors to exact stems; plain stems pass.

    Selectors split and resolve here, before the shell-token check -- '@' is
    not a safe interpolation token, and only the resolved stem ever reaches a
    remote command. With ``skip_unmatched`` a selector with no checkpoint on
    the box is warned about and dropped; none resolving still fails.
    """
    selectors = [_split_profile_selector(stem) for stem in stems]
    if hash_prefix is not None and sum(s is not None for s in selectors) != 1:
        raise SystemExit("--hash requires exactly one MATERIAL@PROFILE selector to pull")
    if all(selector is None for selector in selectors):
        return stems
    resolved, skipped = [], []
    for stem, selector in zip(stems, selectors, strict=True):
        if selector is None:
            resolved.append(stem)
            continue
        material, profile = selector
        transport._check_shell_tokens([material])
        if hash_prefix is not None:
            resolved.append(resolve_profile_stem(material, profile, hash_prefix=hash_prefix))
            continue
        try:
            resolved.extend(resolve_profile_stems(material, profile))
        except SystemExit as exc:
            if not skip_unmatched:
                raise
            skipped.append(stem)
            report(f"skipping {stem}: {exc}", file=sys.stderr)
    if not resolved:
        raise SystemExit(f"no remote checkpoint matches any of: {', '.join(skipped)}")
    return resolved


def _pull_selection(stems, dataset, expand_surveys):
    """Component merges and job handles use exact stems; ordinary pulls expand surveys."""
    if dataset is None and expand_surveys:
        stems = _resolve_survey_stems(stems)
        transport._check_shell_tokens(stems)
    return stems


def _pull_identity(stem, dest):
    """Resolve local identity first, querying remote metadata only for variants."""
    from ..campaign import profiles
    from ..campaign.profiles import identity_from_stem

    # identity_from_stem(stem, dest) covers the bare-canonical/_quick
    # stems and any re-pull with an already-registered local sidecar
    # with no extra ssh call. It cannot, on a stem's FIRST pull,
    # reconstruct a variant whose digest depends on state the catalog
    # alone doesn't carry (a coherent/both emission run, a
    # since-edited named profile -- see identity_from_stem's
    # docstring) -- so for that one case only, fall back to the box's
    # authoritative meta.json (one extra ssh round trip, gated on the
    # variant-stem pattern so canonical/_quick/merge pulls never pay
    # it -- see test_pull_quick_stem_does_not_resolve_survey_siblings
    # and test_pull_dataset_merge_skips_survey_discovery).
    resolved_identity = identity_from_stem(stem, dest)
    if resolved_identity is None and (
        profiles._VARIANT_STEM_RE.fullmatch(stem) or "_quick_" in stem
    ):
        remote_meta = _remote_meta_json(stem)
        if remote_meta is not None:
            resolved_identity = remote_meta[1].get("dataset_identity")

    return resolved_identity


def _download_pull(stem, dest, *, grid, drop_wide_brem, downcast, level9, dataset):
    """Transfer and decode one projected checkpoint without changing the local store."""
    from ..checkpoints import _checkpoint_io

    flags = ""
    if grid:
        flags += " --grid"
    if drop_wide_brem:
        flags += " --drop-wide-brem"
    if downcast:
        flags += " --downcast"
    if level9:
        flags += f" --compresslevel {_checkpoint_io.MAX_LEVEL}"
    if dataset is not None:
        flags += f" --{dataset}-only"
    ckpt = config.remote_output_path("checkpoints", stem)
    incoming_local = dest / f".{stem}.incoming.pkl"
    # `-o -` streams the encoded artifact straight down this ssh
    # session's stdout (slim's own report goes to stderr). HDF5 needs
    # random-access output, so the box still stages the container in its
    # own tempdir and only the zstd frame overlaps the transfer -- there
    # is no encode/transfer overlap to claim. The older
    # write-temp-then-cat form staged that temp beside the checkpoint
    # instead; a nonzero slim exit still fails the pull, because ssh
    # propagates the remote command's status.
    remote_transfer = (
        f"cd {config.shell_remote_dir()} && "
        f"{config.host_run_command()} pyrite checkpoint slim "
        f"{config.shell_arg(ckpt)}{flags} -o -"
    )
    # Timed so a slow pull is attributable: this covers box slim CPU +
    # wire, the local decode+split below is what remains. If the rate
    # here sits near the link speed the wire is the wall; if it sits far
    # below it, the box's compress pass is.
    started = time.monotonic()
    _download_checkpoint(remote_transfer, ckpt, flags, incoming_local, stem)
    elapsed = max(time.monotonic() - started, 1e-9)
    transferred = incoming_local.stat().st_size / 1e6
    report(f"transferred {transferred:.1f} MB in {elapsed:.1f}s ({transferred / elapsed:.1f} MB/s)")

    incoming = _checkpoint_io.load(str(incoming_local))
    incoming_local.unlink(missing_ok=True)
    return incoming


def _install_pull(stem, dest, incoming, resolved_identity, *, dataset, force, grid, level9):
    """Install a complete checkpoint or archive and merge only the requested components."""
    from ..checkpoints import _checkpoint_store
    from ..results import merge_dataset
    from ..runs.run import _manifest_save

    local = dest / stem
    if dataset is not None:
        if not _checkpoint_store.checkpoint_exists(stem, dest):
            raise FileNotFoundError(f"no local pyrite-output/checkpoints/{stem}/ to merge into")
        archive.archive_checkpoint(stem, force=True)
        base = _checkpoint_store.load(stem, dest)
        n_merged, n_skipped = merge_dataset(base, incoming, dataset, force=force)
        components = (
            ("characteristic", "channeling", "transition", "line")
            if dataset == "line"
            else (dataset,)
        )
        _checkpoint_store.save(stem, dest, base, components=components)
        _manifest_save(str(local), base, resolved_identity)
        report(
            f"merged {dataset} ({n_merged} rec, skipped {n_skipped}) -> pyrite-output/checkpoints/{stem}/"
        )
    else:
        _checkpoint_store.save(stem, dest, incoming)
        _manifest_save(str(local), incoming, resolved_identity)
        label = "+".join(filter(None, ["grid" if grid else "", "level9" if level9 else ""]))
        detail = f" ({label})" if label else ""
        report(f"pulled{detail} -> pyrite-output/checkpoints/{stem}/")


def pull(
    stems,
    grid=False,
    drop_wide_brem=False,
    downcast=False,
    level9=False,
    no_sync=False,
    dataset=None,
    force=False,
    summary=None,
    hash_prefix=None,
    skip_unmatched=False,
    _expand_surveys=True,
):
    """Fetch checkpoints/<stem>.pkl back from the box for each stem (stem =
    material, or material_quick for a --quick run).

    A bare material stem also picks up any identity-qualified survey
    checkpoint the box holds for it (``<material>--survey-<hash>/``, see
    :func:`_resolve_survey_stems`) -- skipped for a ``dataset`` merge pull
    (``--brem-only``/``--cxr-only``), since those require an existing local
    checkpoint to merge into and a freshly discovered stem would not have one.

    ``skip_unmatched`` (set when a profile's default membership expands into
    ``MATERIAL@PROFILE`` selectors) warns about and skips members with no
    matching checkpoint on the box instead of aborting the whole pull; the pull
    still fails when no selector matches.

    Every pull runs the transfer through ``pyrite checkpoint slim`` on the box, which encodes
    straight to that ssh session's stdout (``-o -``) -- the box's compress pass
    overlaps the wire instead of staging a whole temp artifact on box disk
    first. ``grid`` filters to just the material's current grid (plus the
    optional byte trimmers); ``level9`` recompresses at the codec's maximum
    level (:data:`_checkpoint_io.MAX_LEVEL`) instead of the default a live sweep
    writes at -- lossless, just smaller for the wire, and only worth it on a
    slow link, since the level costs far more box CPU than it saves bytes.
    ``sync_code()`` runs first (unless ``no_sync``) so the box rebuilds the grid
    from the same ``config.py`` the laptop has, and has the ``-o -`` and
    ``--compresslevel`` flags at all -- closing sync drift."""
    if dataset not in (None, "brem", "line"):
        raise ValueError("dataset must be None, 'brem', or 'line'")
    stems = list(stems)
    if not stems:
        raise ValueError("stems must contain at least one checkpoint stem")
    stems = _resolve_selectors(stems, hash_prefix, skip_unmatched)
    transport._check_shell_tokens(stems)
    stems = _pull_selection(stems, dataset, _expand_surveys)
    dest = output_dir("checkpoints")
    dest.mkdir(parents=True, exist_ok=True)
    use_slim = True  # component directories are projected to one transfer pickle
    if use_slim and not no_sync:
        transport.sync_code()  # box must rebuild the grid from the same config.py
    config.prepare_host_environment()
    failed = []
    completed = []
    failure_errors = {}
    for stem in stems:
        try:
            resolved_identity = _pull_identity(stem, dest)
            incoming = _download_pull(
                stem,
                dest,
                grid=grid,
                drop_wide_brem=drop_wide_brem,
                downcast=downcast,
                level9=level9,
                dataset=dataset,
            )
            _install_pull(
                stem,
                dest,
                incoming,
                resolved_identity,
                dataset=dataset,
                force=force,
                grid=grid,
                level9=level9,
            )
            completed.append(stem)
        except (Exception, SystemExit) as exc:
            failed.append(stem)
            detail = str(exc) or type(exc).__name__
            failure_errors[stem] = detail
            report(
                f"warning: could not pull checkpoint {stem!r}: {detail}; continuing",
                file=sys.stderr,
            )
    if summary is not None:
        summary.update(completed=completed, failed=failed, errors=failure_errors)
    if failed:
        raise SystemExit(
            f"remote pull failed for {len(failed)} of {len(stems)} requested "
            f"checkpoint(s): {', '.join(failed)}"
        )


#: Checkout-relative directory for slimmed pickles awaiting a transfer-node download.
PULL_STAGING = ".pull-staging"
# Content fingerprint of a checkpoint directory (names, sizes, mtimes).
_FINGERPRINT = "find {ckpt} -type f -printf '%P %s %T@\\n' | LC_ALL=C sort | sha256sum | cut -c1-64"


def _download_checkpoint(remote_transfer, ckpt, flags, incoming, stem) -> None:
    """Stream the slimmed checkpoint over ssh, or stage it via the transfer node."""
    if config.uses_transfer_host():
        _staged_transfer(ckpt, flags, incoming, stem)
    else:
        transport._ssh_download(remote_transfer, incoming, label=f"Pulling checkpoint '{stem}'...")


def _staged_transfer(ckpt: str, flags: str, incoming: Path, stem: str) -> None:
    """Pull one checkpoint through the target's transfer node (#1377).

    The login host slims into ``<remote_dir>/.pull-staging/`` (through
    ``host_exec`` when set); the transfer node renames it into place, records
    the checkpoint's fingerprint and digest, and serves an ``rsync --partial``
    download. A re-run after an interrupted download reuses an intact staged
    file whose fingerprint still matches, and rsync resumes the local partial.
    The staged file is removed once the local copy verifies; a failed slim
    removes its partial output, and ``remote gc`` sweeps anything left.
    """
    data_host = config.transfer_host()
    key = hashlib.sha256(f"{ckpt}\0{flags}".encode()).hexdigest()[:16]
    staged = config.remote_path(PULL_STAGING, f"{PurePosixPath(ckpt).name}.{key}.pkl")
    staged_q, fp_q = config.shell_word(staged), config.shell_word(f"{staged}.fp")
    fingerprint = _FINGERPRINT.format(ckpt=config.shell_word(ckpt))
    describe = f"stat -c %s {staged_q} && sha256sum {staged_q} | cut -c1-64"
    state = transport._ssh_capture(
        f'fp=$({fingerprint}) || exit $?; if [ -f {staged_q} ] && [ "$(cat {fp_q} 2>/dev/null)" = "$fp" ]; '
        f'then echo REUSE; {describe}; else echo "SLIM $fp"; fi',
        host=data_host,
    ).split()
    if state[:1] == ["SLIM"]:
        partial = config.shell_word(f"{staged}.partial.{uuid.uuid4().hex}")
        report(f"Slimming checkpoint '{stem}' on the host...", file=sys.stderr)
        transport._run(
            config.ssh_argv(
                "-n",
                config.remote_host(),
                f"cd {config.shell_remote_dir()} && mkdir -p {PULL_STAGING} "
                f"&& rm -f {staged_q} {fp_q} && "
                f"{{ {config.host_run_command()} pyrite checkpoint slim "
                f"{config.shell_arg(ckpt)}{flags} -o {partial} || {{ rc=$?; rm -f {partial}; exit $rc; }}; }}",
            )
        )
        # Record the fingerprint only if the checkpoint did not change while slimming.
        state = transport._ssh_capture(
            f"mv -f {partial} {staged_q} || exit $?; "
            f'[ "$({fingerprint})" = {config.shell_word(state[1])} ] '
            f"&& printf %s {config.shell_word(state[1])} > {fp_q}; {describe}",
            host=data_host,
        ).split()
    else:
        state = state[1:]
        report(f"Reusing staged checkpoint '{stem}' on {data_host}", file=sys.stderr)
    if len(state) != 2 or not state[0].isdigit():
        raise SystemExit(f"invalid staged-pull description for {staged!r}")
    size, digest = int(state[0]), state[1]
    transport._run(
        config.rsync_argv("--partial", config.rsync_remote_path(staged), str(incoming)),
        label=f"Pulling checkpoint '{stem}' from {data_host}...",
    )
    if incoming.stat().st_size != size or transport._local_sha256(incoming) != digest:
        incoming.unlink(missing_ok=True)
        transport._ssh_capture(f"rm -f {staged_q} {fp_q}", host=data_host)
        raise SystemExit(f"staged checkpoint {stem!r} failed its size/digest check; re-run")
    transport._ssh_capture(f"rm -f {staged_q} {fp_q}", host=data_host)


def pull_staging_command(*, yes: bool, min_age_minutes: float = 60.0) -> str:
    """List (or with ``yes`` delete) leftover staged pulls on the transfer node.

    Partial slims younger than ``min_age_minutes`` may belong to a running
    pull and are kept; every finished staged pickle and fingerprint goes.
    """
    root = config.shell_word(config.remote_path(PULL_STAGING))
    action = "-print -delete" if yes else "-print"
    return (
        f"[ -d {root} ] || exit 0; find {root} -maxdepth 1 -type f "
        f"\\( ! -name '*.partial.*' -o -mmin +{int(min_age_minutes)} \\) {action}"
    )


def reclaim_pull_staging(*, yes: bool = False) -> list[str]:
    """Preview or remove leftover staged pulls; a no-op without a transfer host."""
    if not config.uses_transfer_host():
        return []
    output = transport._ssh_capture(pull_staging_command(yes=yes), host=config.transfer_host())
    paths = output.split()
    verb = "removed" if yes else "would remove"
    for path in paths:
        report(f"{verb} staged pull: {path}")
    return paths


def pull_zhai_cache():
    """Fetch every cache file under the box's ``cache/zhai_reproduction/``.

    Lists remote filenames first (like clear_remote's listing step) rather
    than `scp -r`, which double-nests the directory when the local destination
    already exists -- listing + per-file scp is unambiguous either way."""
    remote_dir = config.remote_output_path("cache", "zhai_reproduction")
    remote_dir_word = config.shell_arg(remote_dir)
    listing = (
        f"cd {config.shell_remote_dir()} || exit $?; "
        f"{config.remote_output_migration_command()}; "
        f"[ -d {remote_dir_word} ] || exit 0; "
        f"find {remote_dir_word} -maxdepth 1 -type f -name '*.pkl' -printf '%f\\n'"
    )
    names = [Path(p).name for p in transport._ssh_capture(listing).split()]
    if not names:
        print(
            "(no zhai cache files on the box -- run `pyrite app validation reproduce --remote` first)"
        )
        return
    dest = cache_dir() / "zhai_reproduction"
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        transport._run(
            config.scp_argv(config.scp_remote_path(f"{remote_dir}/{name}"), str(dest / name)),
            label=f"Pulling {name}...",
        )
    print(f"pulled -> {dest} ({len(names)} cache files)")
