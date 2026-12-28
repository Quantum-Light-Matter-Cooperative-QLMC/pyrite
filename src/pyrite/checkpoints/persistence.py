"""Checkpoint paths, serialization, manifests, and cached analysis."""

import functools
import hashlib
import json
import os
import pickle
import time
from collections import defaultdict
from pathlib import Path

from .._progress import sweep_message
from ..console.outputs import output_dir
from ..montecarlo.realization import common_realization, require_matching_realization
from ..paths import cache_dir
from ..results import records, sweep_values
from . import _checkpoint_io, _checkpoint_store


def default_checkpoint_dir() -> str:
    """Return the default checkpoint root, ``<workspace>/pyrite-output/checkpoints``."""
    return str(output_dir("checkpoints"))


def __getattr__(name):
    # ``DEFAULT_CHECKPOINT_DIR`` resolves on access so ``PYRITE_HOME`` and the
    # working directory are read when a caller asks, not when this imports.
    if name == "DEFAULT_CHECKPOINT_DIR":
        return default_checkpoint_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def checkpoint_path_for(material, checkpoint_dir=None):
    """Path to the per-material component checkpoint directory."""
    if checkpoint_dir is None:
        checkpoint_dir = default_checkpoint_dir()
    return os.path.join(checkpoint_dir, material)


def _manifest_path_for(checkpoint_path):
    """Manifest path for a component directory or legacy checkpoint pickle."""
    if not str(checkpoint_path).endswith(".pkl"):
        legacy = Path(checkpoint_path).with_suffix(".pkl")
        path = Path(checkpoint_path)
        migrated = _checkpoint_store.component_path(path.name, "line", path.parent).is_file()
        if legacy.is_file() and not migrated:
            return str(legacy.with_suffix(".meta.json"))
        return os.path.join(checkpoint_path, "meta.json")
    base, _ = os.path.splitext(checkpoint_path)
    return f"{base}.meta.json"


def _case_manifest_path(checkpoint_path):
    """Path to a stem's per-profile case manifest (``cases.json``)."""
    path = Path(checkpoint_path)
    if path.suffix == ".pkl":
        return path.with_suffix(".cases.json")
    return path / "cases.json"


def _write_case_manifest(checkpoint_path, cases, content_key_fn, dataset_identity):
    """Atomically write the thin per-profile pointer table mapping each case's
    ``(name, E0_keV)`` to its shared-store ``content_key`` (see
    :func:`pyrite.campaign.profiles.case_content_key`), plus label provenance
    (``catalog_profile``/``variant``/``parameter_sha256``/``presets``). This is the reference
    list a future GC / ``pyrite clear`` walks to decide which shared blobs a profile
    still needs. Atomic temp-file + ``os.replace`` mirrors :func:`_manifest_save`."""
    entries = []
    for case in cases:
        key = content_key_fn(case)
        if key is None:
            continue
        entries.append({"name": case["name"], "E0_keV": float(case["E0_keV"]), "content_key": key})
    manifest = {
        "schema": "cxr.case-manifest.v1",
        "material": cases[0]["crystal"] if cases else None,
        "cases": entries,
    }
    realization = common_realization(cases)
    if realization is not None:
        manifest["transport_realization"] = dict(realization)
    if dataset_identity is not None:
        from ..campaign.profiles import normalize_dataset_identity

        dataset_identity = normalize_dataset_identity(dataset_identity)
        manifest["identity_version"] = dataset_identity["identity_version"]
        for field in ("catalog_profile", "variant", "parameter_sha256", "presets"):
            value = dataset_identity.get(field)
            if value is not None:
                manifest[field] = value
    manifest_path = _case_manifest_path(checkpoint_path)
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    tmp = f"{manifest_path}.{os.getpid()}.tmp"
    with open(tmp, "w") as handle:
        json.dump(manifest, handle)
    os.replace(tmp, manifest_path)
    return manifest


_CAS_PAYLOAD_KEYS = frozenset({"E_grid", "spec", "brem", "eta"})
_CAS_OPTIONAL_PAYLOAD_KEYS = frozenset(
    {
        "E_grid_brem",
        "brem_wide",
        "hit_frac",
        "spec_coherent",
        "spec_stokes",
        "spec_coherent_stokes",
        "spec_characteristic",
        "spec_channeling",
        "channeling_diagnostics",
        "spec_transition",
        "photon_aperture",
        "optical",
        "temporal_t_fs",
        "temporal_intensity",
        "temporal_intensity_coherent",
        "line_grid_resolved",
        "line_data_coverage",
        "physics_fallbacks",
        "line_roulette",
        "cone_split",
        "absorption_pruning",
        "entry_sampling",
        "reflection_selection",
        "brem_lattice_share",
    }
)


def _cas_payload_from_record(record):
    """Recover the raw ``run_case`` payload retained by :func:`store_result`.

    Used only to seed the CAS from a compatible pre-CAS profile checkpoint.
    Derived/reporting fields (``scale``, current, FWHM, peak energy, case) stay
    requester-owned and are rebuilt by :func:`store_result` on reuse.
    """
    if not _CAS_PAYLOAD_KEYS <= record.keys():
        return None
    if record.get("case", {}).get("cherenkov") is not None or record.get("optical") is not None:
        from ..results._optical import validate_optical

        validate_optical(record.get("case", {}), record.get("optical"), components=record)
    keys = _CAS_PAYLOAD_KEYS | _CAS_OPTIONAL_PAYLOAD_KEYS
    return {key: record[key] for key in keys if key in record}


def _valid_cas_payload(payload):
    return isinstance(payload, dict) and _CAS_PAYLOAD_KEYS <= payload.keys()


def _checkpoint_save(checkpoint_path, results):
    """Atomically gzip-pickle ``results`` to ``checkpoint_path`` (see
    :mod:`pyrite.checkpoints._checkpoint_io`, TODO P2 #8): write a sibling ``.<pid>.tmp``
    then ``os.replace`` it into place. The replace is atomic on a single
    filesystem, so a crash/OOM mid-write never leaves a half-written ``.pkl``
    -- the old checkpoint survives intact and the run stays resumable.

    The pid in the temp name keeps two processes writing the *same* checkpoint
    from sharing one ``.tmp``: with a fixed name they clobber each other's temp
    and race on the rename -- the first ``os.replace`` consumes it, the second
    dies with ``FileNotFoundError``. (The remote runner also guards against
    concurrent same-material jobs, but this makes the save safe on its own.)
    Shared by :func:`run_sweep` (per-config crash-safe saves) and
    :func:`repair_checkpoint`."""
    tmp = f"{checkpoint_path}.{os.getpid()}.tmp"
    _checkpoint_io.dump(results, tmp)
    os.replace(tmp, checkpoint_path)


def _checkpoint_exists(checkpoint_path):
    path = Path(checkpoint_path)
    if path.suffix == ".pkl":
        return path.is_file()
    return _checkpoint_store.checkpoint_exists(path.name, path.parent)


def _checkpoint_load(checkpoint_path):
    path = Path(checkpoint_path)
    if path.suffix == ".pkl":
        results = _checkpoint_io.load(str(path))
        _checkpoint_store._validate_companions(results)
        return results
    return _checkpoint_store.load(path.name, path.parent)


def _checkpoint_components_save(
    checkpoint_path,
    results,
    *,
    components=_checkpoint_store.COMPONENTS,
):
    """Save component directory, retaining explicit legacy-file compatibility."""
    path = Path(checkpoint_path)
    if path.suffix == ".pkl":
        _checkpoint_store._validate_companions(results)
        _checkpoint_save(str(path), results)
        return
    _checkpoint_store.save(path.name, path.parent, results, components=components)


def _checkpoint_signature(checkpoint_path):
    path = Path(checkpoint_path)
    if path.suffix == ".pkl":
        stat = path.stat()
        return ((str(path.resolve()), stat.st_mtime_ns, stat.st_size),)
    return _checkpoint_store.signature(path.name, path.parent)


@functools.lru_cache(maxsize=4)
def _load_checkpoint_cached(path, signature):
    """The actual gunzip+unpickle behind :func:`load_checkpoint`, memoized
    module-globally on ``(path, mtime)`` (``functools.lru_cache(maxsize=4)``).

    Checkpoints are 140-225 MB gzip-pickles and the marimo analysis app calls
    ``load_checkpoint`` repeatedly -- once per material switch, plus once per
    catalog material just to enumerate beam energies -- so a naive per-call
    load dominates wall time. Keying on mtime means a re-run scan (which
    rewrites the ``.pkl`` and bumps its mtime) invalidates the cache
    automatically; no manual invalidation, no staleness. The "loaded N
    records" print lives here rather than in ``load_checkpoint`` so cache hits
    stay silent.
    """
    results = _checkpoint_load(path)
    n = sum(len(v) for v in results.values())
    material = Path(path).stem if str(path).endswith(".pkl") else Path(path).name
    print(f"loaded {n} {material} records from {path}")
    return results


def load_checkpoint(material, checkpoint_dir=None):
    """Load saved results by dataset stem without rerunning the simulation.

    Pass the dataset directory name as ``material``. This can be a plain
    material key or the full identity-qualified stem printed by ``pyrite run``.
    ``checkpoint_dir`` is the directory containing that dataset and defaults
    to ``<workspace>/pyrite-output/checkpoints``.

    This merges component files such as ``<stem>/line.h5`` and
    ``<stem>/brem.h5``. Legacy ``<stem>.pkl`` checkpoints and older ``.pkl``
    component files also load by the same stem.

    Returns a ``{configuration_name: {E0_keV: record}}`` mapping, or an empty
    dict if the checkpoint is missing. Use :func:`pyrite.results.records` to
    iterate over the records, each of which carries its own ``case``. Loads
    are cached against the checkpoint files. Use :func:`checkpoint_manifest`
    to inspect summary metadata without loading the records when the manifest
    is current.
    """
    if checkpoint_dir is None:
        checkpoint_dir = default_checkpoint_dir()
    path = checkpoint_path_for(material, checkpoint_dir)
    if not _checkpoint_exists(path):
        print(f"no checkpoint at {path} -- run `pyrite run standard -m {material}` first")
        return {}
    return _load_checkpoint_cached(path, _checkpoint_signature(path))


_material_analysis_cache = {}
_MATERIAL_ANALYSIS_CACHE_VERSION = 1


def _material_analysis_cache_path(path, key):
    """Stable disk-cache path for one checkpoint analysis."""
    payload = pickle.dumps(
        (_MATERIAL_ANALYSIS_CACHE_VERSION, str(Path(path).resolve()), key), protocol=5
    )
    digest = hashlib.sha256(payload).hexdigest()[:20]
    return cache_dir() / "analysis" / f"{Path(path).stem}-{digest}.pkl"


def cached_material_analysis(material, analyze, key, checkpoint_dir=None):
    """Persist ``analyze(load_checkpoint(material))`` per material, keyed on the
    checkpoint's ``(resolved path, mtime_ns, size)`` plus caller-supplied ``key``
    (e.g. selection parameters distinguishing what ``analyze`` computed).

    Distinct from :func:`_load_checkpoint_cached`, which memoizes the raw
    unpickle itself with ``maxsize=4`` -- fine for a user paging through 1-2
    materials at a time, but a cross-material comparison that touches every
    catalog material thrashes it, forcing a full 140-225 MB gzip re-unpickle
    of every material on each re-render. This cache instead stores
    ``analyze``'s small return value both in memory and under
    ``<user cache>/analysis/``. Thus app restarts and eviction from the
    small unpickle cache do not touch the large checkpoint again. Rewriting or
    replacing the checkpoint invalidates the persistent entry automatically.

    Returns ``None`` if no checkpoint exists for ``material``, without
    calling ``analyze``."""
    if checkpoint_dir is None:
        checkpoint_dir = default_checkpoint_dir()
    path = checkpoint_path_for(material, checkpoint_dir)
    if not _checkpoint_exists(path):
        return None
    checkpoint_key = _checkpoint_signature(path)
    cache_key = (*checkpoint_key, key)
    if cache_key in _material_analysis_cache:
        return _material_analysis_cache[cache_key]

    disk_path = _material_analysis_cache_path(path, key)
    try:
        cached = _checkpoint_io.load(disk_path)
        if cached["checkpoint"] == checkpoint_key:
            value = cached["value"]
            _material_analysis_cache[cache_key] = value
            return value
    except (FileNotFoundError, EOFError, OSError, KeyError, TypeError, pickle.UnpicklingError):
        pass

    value = analyze(load_checkpoint(material, checkpoint_dir))
    _material_analysis_cache[cache_key] = value
    disk_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = disk_path.with_name(f".{disk_path.name}.{os.getpid()}.tmp")
    _checkpoint_io.dump({"checkpoint": checkpoint_key, "value": value}, tmp)
    os.replace(tmp, disk_path)
    return value


def _validity_manifest_entry(name, energy, case):
    # Incomplete legacy records have no reconstructible audit. Do not imply
    # that they passed; leave their entry absent until a resolved case exists.
    required = {"crystal", "hkl_list", "B_ang2", "E0_keV", "thickness_ang", "theta_obs_rad"}
    if not required <= case.keys():
        return None
    from ..campaign.kinematic_validity import case_kinematic_validity

    return {"name": str(name), "E0_keV": float(energy), "audit": case_kinematic_validity(case)}


def _manifest_for(results, dataset_identity=None, *, transport_realization=None):
    """Build the sidecar manifest dict for a ``results`` store: distinct beam
    energies, total record count, and the swept case fields (see
    :func:`pyrite.results.sweep_values`). Numpy scalars are coerced to plain
    Python via ``.item()`` so the result is JSON-serializable. Shared by
    :func:`_manifest_save` (write path) and :func:`checkpoint_manifest`'s
    backfill (read path)."""
    sweep = sweep_values(results)
    sweep_json = {
        field: [v.item() if hasattr(v, "item") else v for v in values]
        for field, values in sweep.items()
    }
    energies = sorted(float(e) for e in sweep_json.get("E0_keV", []))
    manifest = {
        # v2 readers ignore additive fields; keep the public schema label while
        # completed_case_set carries its own independently versioned schema.
        "schema": "cxr.checkpoint-manifest.v2",
        "energies_keV": energies,
        "n_records": len(records(results)),
        "sweep": sweep_json,
        "completed_case_set": _case_set_proof_from_results(results),
        "kinematic_validity": [
            entry
            for name, by_energy in results.items()
            for energy, record in by_energy.items()
            if (entry := _validity_manifest_entry(name, energy, record["case"])) is not None
        ],
    }
    # A name/energy proof cannot verify optical payloads, even when the
    # subsequent request has disabled optical scoring under the same name.
    if any(
        record["case"].get("cherenkov") is not None
        for by_energy in results.values()
        for record in by_energy.values()
    ):
        manifest["optical_required"] = True
    if dataset_identity is not None:
        from ..campaign.profiles import normalize_dataset_identity

        identity = normalize_dataset_identity(dataset_identity)
        manifest["identity_version"] = identity["identity_version"]
        manifest["dataset_identity"] = identity
    realization = _records_realization(results, transport_realization)
    if realization is not None:
        manifest["transport_realization"] = dict(realization)
    return manifest


def _records_realization(results, requested=None):
    cases = [record["case"] for by_energy in results.values() for record in by_energy.values()]
    actual = common_realization(cases)
    if requested is not None:
        if cases:
            require_matching_realization(requested, actual)
        return requested
    return actual


class _IncrementalManifest:
    """Accumulate a live shard manifest without rescanning prior records.

    The exact completed-case proof is intentionally published only by the final
    consolidated manifest. While shards exist, consumers need current counts and
    sweep values; the completion fast path already refuses metadata-only proofs
    when ``parts/`` is present.
    """

    _FIELDS = ("crystal", "E0_keV", "tilt_deg", "tilt_azim_deg", "thickness_ang", "B_ang2")

    def __init__(self, dataset_identity=None, transport_realization=None):
        self._keys = set()
        self._values = defaultdict(set)
        self._identity = dataset_identity
        self._validity = []
        self._realization = transport_realization

    def add(self, results):
        realization = _records_realization(results, self._realization)
        if self._keys:
            require_matching_realization(self._realization, realization)
        self._realization = realization
        for name, by_energy in results.items():
            for energy, record in by_energy.items():
                key = (str(name), float(energy))
                if key in self._keys:
                    continue
                self._keys.add(key)
                case = record["case"]
                entry = _validity_manifest_entry(name, energy, case)
                if entry is not None:
                    self._validity.append(entry)
                for field in self._FIELDS:
                    if field in case:
                        self._values[field].add(case[field])

    def manifest(self):
        sweep = {
            field: [value.item() if hasattr(value, "item") else value for value in sorted(values)]
            for field, values in self._values.items()
        }
        manifest = {
            "schema": "cxr.checkpoint-manifest.v2",
            "energies_keV": sorted(float(value) for value in sweep.get("E0_keV", [])),
            "n_records": len(self._keys),
            "kinematic_validity": list(self._validity),
            "sweep": sweep,
        }
        if self._identity is not None:
            from ..campaign.profiles import normalize_dataset_identity

            identity = normalize_dataset_identity(self._identity)
            manifest["identity_version"] = identity["identity_version"]
            manifest["dataset_identity"] = identity
        if self._realization is not None:
            manifest["transport_realization"] = dict(self._realization)
        return manifest


def _case_set_proof(keys):
    """Compact exact proof for a set of checkpoint record identities."""
    canonical = sorted((str(name), float(energy).hex()) for name, energy in keys)
    payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode()
    return {
        "schema": "cxr.completed-case-set.v1",
        "count": len(canonical),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _case_set_proof_from_results(results):
    return _case_set_proof(
        (name, energy) for name, by_energy in results.items() for energy in by_energy
    )


def _case_set_proof_from_cases(cases):
    return _case_set_proof((case["name"], case["E0_keV"]) for case in cases)


def _manifest_write(checkpoint_path, manifest):
    """Atomically publish one already-built sidecar manifest."""
    manifest_path = _manifest_path_for(checkpoint_path)
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    tmp = f"{manifest_path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f)
    os.replace(tmp, manifest_path)
    return manifest


def _manifest_save(checkpoint_path, results, dataset_identity=None, *, transport_realization=None):
    """Build and atomically refresh the sidecar checkpoint manifest.

    Full construction is used for authoritative component saves and backfills.
    Per-config shards use :class:`_IncrementalManifest` so a sweep does not
    repeatedly traverse every accumulated result.
    """
    manifest_path = _manifest_path_for(checkpoint_path)
    if dataset_identity is None and os.path.isfile(manifest_path):
        try:
            with open(manifest_path) as existing:
                dataset_identity = json.load(existing).get("dataset_identity")
        except (OSError, ValueError, TypeError):
            pass
    manifest = _manifest_for(results, dataset_identity, transport_realization=transport_realization)
    return _manifest_write(checkpoint_path, manifest)


def _save_recomputed_checkpoint(checkpoint_path, results, *, components, content_key_fn=None):
    """Atomically refresh a recomputed component and its CAS reachability data.

    CAS blobs land first, component and summary manifests next, and ``cases.json``
    last. A crash therefore never publishes a content-key reference before its
    blob or component exists.
    """
    if content_key_fn is None:
        from ..campaign.profiles import case_content_key

        content_key_fn = case_content_key

    path = Path(checkpoint_path)
    root = path.parent
    cases = []
    keys_by_case_id = {}
    for by_energy in results.values():
        for record in by_energy.values():
            case = record.get("case")
            payload = _cas_payload_from_record(record)
            if not isinstance(case, dict) or not _valid_cas_payload(payload):
                continue
            key = content_key_fn(case)
            _checkpoint_store.cas_save(str(case["crystal"]), key, root, payload)
            cases.append(case)
            keys_by_case_id[id(case)] = key

    manifest_path = _manifest_path_for(checkpoint_path)
    dataset_identity = None
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path) as handle:
                dataset_identity = json.load(handle).get("dataset_identity")
        except (OSError, ValueError, TypeError):
            dataset_identity = None

    _checkpoint_components_save(checkpoint_path, results, components=components)
    _manifest_save(checkpoint_path, results, dataset_identity)
    _write_case_manifest(
        checkpoint_path,
        cases,
        lambda case: keys_by_case_id.get(id(case)),
        dataset_identity,
    )


def checkpoint_manifest(material, checkpoint_dir=None):
    """Return the beam energies, record count, and swept fields for a dataset.

    Use the same dataset stem and checkpoint root as for :func:`load_checkpoint`.
    This reads ``<stem>/meta.json`` for a component checkpoint, or
    ``<stem>.meta.json`` for a legacy single-file checkpoint. A current manifest
    can be read without loading the checkpoint records.

    Returns ``None`` if no checkpoint exists. If the manifest is missing or
    older than the checkpoint files, this loads the records, rebuilds the
    manifest, and atomically saves it. The returned mapping includes
    ``energies_keV``, ``n_records``, and ``sweep``.
    """
    if checkpoint_dir is None:
        checkpoint_dir = default_checkpoint_dir()
    path = checkpoint_path_for(material, checkpoint_dir)
    if not _checkpoint_exists(path):
        return None
    manifest_path = _manifest_path_for(path)
    newest_component = max(item[1] for item in _checkpoint_signature(path))
    if os.path.exists(manifest_path) and os.stat(manifest_path).st_mtime_ns >= newest_component:
        with open(manifest_path) as f:
            manifest = json.load(f)
        identity = manifest.get("dataset_identity")
        if identity is not None:
            from ..campaign.profiles import normalize_dataset_identity

            if not isinstance(identity, dict):
                raise ValueError(f"invalid checkpoint metadata {manifest_path}: dataset_identity")
            identity = normalize_dataset_identity(identity)
            recorded_version = manifest.get("identity_version", identity["identity_version"])
            if recorded_version != identity["identity_version"]:
                raise ValueError(f"invalid checkpoint metadata {manifest_path}: identity versions")
            manifest["identity_version"] = identity["identity_version"]
            manifest["dataset_identity"] = identity
        return manifest
    results = load_checkpoint(material, checkpoint_dir)
    return _manifest_save(path, results)


def cases_from_results(results):
    """The flat case list backing a loaded ``results`` store (each record carries
    its own ``case``) -- pass to filter_results / plot_heatmaps / the trajectory
    grid so the visualization app never has to rebuild the Sweep."""
    return [rec["case"] for recs in results.values() for rec in recs.values()]


class _CheckpointIdentityError(ValueError):
    """A checkpoint cannot safely supply records to the requested dataset."""


class _SweepCheckpoint:
    """One material's publication lifecycle; incomplete sweeps retain shards."""

    metadata_completion_supported = True

    def __init__(
        self,
        checkpoint_path,
        results,
        material,
        dataset_identity,
        on_timing=None,
        on_activity=None,
        *,
        transport_realization=None,
    ):
        self.checkpoint_path = checkpoint_path
        self.results = results
        self.material = material
        self.dataset_identity = dataset_identity
        self.transport_realization = transport_realization
        self.on_timing = on_timing
        self.on_activity = on_activity
        self.incremental_manifest = None
        self.sharded = Path(checkpoint_path).suffix != ".pkl"
        # Configs holding finished records that no save or shard publishes yet.
        self.unpublished = set()

    def load(self):
        return _checkpoint_load(self.checkpoint_path)

    def restart(self):
        """Replace the previous run before publishing any fresh-run shards.

        Otherwise a budget stop leaves old base records or shards underneath
        the new shards, and the next resume silently accepts stale cases.
        """
        self.save()
        if self.sharded:
            path = Path(self.checkpoint_path)
            _checkpoint_store.clear_parts(path.name, path.parent)

    def record_for(self, case):
        return self.results.get(case["name"], {}).get(case["E0_keV"])

    def cache_replayed(self):
        self.save()

    def record_finished(self, case):
        """Default mode retains the record until config-level publication."""
        self.unpublished.add(case["name"])

    def config_finished(self, name):
        if self.sharded:
            self.save_part(name)
            self.unpublished.discard(name)
        else:
            self.timed_save()

    def interrupted(self):
        """Publish finished records a cancel or Ctrl-C would strand in memory.

        Config-level publication otherwise drops every finished case of a
        partly run config; shard (or save) them so pull and resume see them.
        """
        if not self.unpublished:
            return
        if self.sharded:
            for name in sorted(self.unpublished):
                self.save_part(name)
        else:
            self.timed_save()
        self.unpublished.clear()

    def finish(self, complete):
        if self.sharded:
            if complete:
                self.consolidate()
        elif not complete:
            self.timed_save()

    def material_subset(self):
        return {
            n: self.results[n]
            for n in self.results
            if next(iter(self.results[n].values()))["case"]["crystal"] == self.material
        }

    def save(self):
        """Serialize just this material's configs -- ``results`` may also hold other
        materials run earlier in the same kernel, which belong in their own pkl.
        Refreshes the sidecar manifest alongside (see :func:`_manifest_save`) so
        :func:`checkpoint_manifest` never serves a stale energy/record-count
        summary after a fresh save."""
        subset = self.material_subset()
        _checkpoint_components_save(self.checkpoint_path, subset)
        _manifest_save(
            self.checkpoint_path,
            subset,
            self.dataset_identity,
            transport_realization=self.transport_realization,
        )
        self.unpublished.clear()

    def report_saving(self):
        if self.on_activity is not None:
            self.on_activity({"phase": "saving", "case": None, "in_flight_case_count": 0})

    def timed_save(self):
        self.report_saving()
        started = time.perf_counter()
        self.save()
        if self.on_timing is not None:
            elapsed = time.perf_counter() - started
            self.on_timing({"checkpoint_seconds": elapsed, "consolidation_seconds": elapsed})

    def save_part(self, name):
        """Persist one just-finished config as an immutable shard -- O(1) per
        config, versus ``save``'s whole-store re-serialization (O(N^2) over a
        sweep). The manifest accumulator scans existing/resumed results once,
        then visits only each newly completed config so live viewers retain fresh
        counts without an O(N^2) sweep rescan."""
        self.report_saving()
        started = time.perf_counter()
        path = Path(self.checkpoint_path)
        _checkpoint_store.save_part(path.name, path.parent, name, self.results[name])
        if self.incremental_manifest is None:
            self.incremental_manifest = _IncrementalManifest(
                self.dataset_identity, self.transport_realization
            )
            self.incremental_manifest.add(self.material_subset())
        else:
            self.incremental_manifest.add({name: self.results[name]})
        _manifest_write(self.checkpoint_path, self.incremental_manifest.manifest())
        if self.on_timing is not None:
            elapsed = time.perf_counter() - started
            self.on_timing({"checkpoint_seconds": elapsed, "shard_write_seconds": elapsed})

    def consolidate(self):
        """Fold shards into authoritative ``{line,brem,characteristic}.h5`` files the
        rest of the toolchain expects, then drop the shard directory."""
        path = Path(self.checkpoint_path)
        if not _checkpoint_store.has_parts(path.name, path.parent):
            return
        sweep_message("checkpoint: saving completed material")
        self.timed_save()
        _checkpoint_store.clear_parts(path.name, path.parent)


def sweep_checkpoint(*args, retain_results=True, transport_realization=None):
    """Choose the publication lifecycle without changing the default backend."""
    checkpoint_type = _SweepCheckpoint
    if not retain_results:
        from ._disk_sweep import DiskSweepCheckpoint

        checkpoint_type = DiskSweepCheckpoint
    return checkpoint_type(*args, transport_realization=transport_realization)
