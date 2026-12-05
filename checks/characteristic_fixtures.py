"""Shared characteristic-scoring fixtures for #1691 (CPU) and #1692 (GPU band).

Import from a sibling check (``sys.path`` holds ``checks/`` when a check runs
as a script)::

    import characteristic_fixtures as fx
    case, info = fx.build_case("au", histories=128, seed=11)
    rows = fx.freeze("au", Path("rows/au"), histories=128, seed=11)
    frozen = fx.load_rows(Path("rows/au"))
    calls = fx.production_calls(frozen, ionization_model="eedl", mode="spectrum")

Workloads (``WORKLOADS``): heavy elements Au and W, mid-Z Cu, the light
compound alpha-quartz (SiO2), the layered compound MoS2, and a 1 um W film on a
Si substrate (``w-on-si``, two-layer escape attenuation). The catalog keys are
crystalline entries used as composition and density proxies: every case
lowers through ``Physics(cxr_source="none")``, so no reflections are selected
and transport and the characteristic scorer see only composition, density and
layer geometry. Thick targets slow the primaries fully, so the row count is
the production one for the energy.

``freeze`` runs one transport and writes the scoring inputs (segment arrays,
``n_hat``, both grids, layers, history counts) to ``DIR/rows.npz`` plus
``DIR/meta.json`` with the source revision and a SHA-256 of the arrays. CPU
and GPU consumers score the same frozen rows: ``load_rows`` returns NumPy
arrays; move them to the device with ``pyrite._backend.xp.asarray``.

Variants applied at scoring time, never in transport:

- ``ionization_model``: ``"eedl"`` (default) or ``"bote-salvat"`` (#92);
- ``shell_weights``: ``None`` (native rows, production default) or
  ``"synthetic"``: fixed-seed uniform [0.2, 3.0) per (row, shell) weights in
  place of the planar-channeling flux columns (#1148). A cost proxy for the
  weighted route only; the values are not physical;
- ``mode``: ``"spectrum"`` (final lines on the case line grid),
  ``"spectrum-brem-grid"`` (lines on the continuum grid) or ``"band"`` (the
  adaptive per-primary band over the whole continuum grid).

Engineering fixtures; no physics-validation claim.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

#: name: (catalog key, keV, angstrom, inelastic model, substrate or None).
WORKLOADS = {
    "au": ("au", 1000.0, 1.0e7, "continuous", None),
    "w": ("tungsten", 1000.0, 1.0e7, "shell-soft-hard", None),
    "cu": ("cu", 1000.0, 1.0e7, "continuous", None),
    "alpha-quartz": ("alpha_quartz", 1000.0, 1.0e7, "continuous", None),
    "mos2": ("mos2", 1000.0, 1.0e7, "continuous", None),
    "w-on-si": ("tungsten", 1000.0, 1.0e4, "continuous", ("silicon", 1.0e7)),
}
DEFAULT_HISTORIES = 128
DEFAULT_SEED = 11
TRANSPORT_CORE = "per-electron"
IONIZATION_MODELS = ("eedl", "bote-salvat")
MODES = ("spectrum", "spectrum-brem-grid", "band")
_SCALARS = ("Ne", "n_layers", "thickness_ang")


def build_case(name, histories=None, seed=DEFAULT_SEED, *, ionization_model="eedl"):
    """One ``cxr_source="none"`` case lowered from a scene, as ``simulate`` does."""
    from pyrite.campaign.geometry import Footprint, Slab, Stack
    from pyrite.campaign.lowering import build_case as lower
    from pyrite.campaign.model import Numerics, Physics, Scene
    from pyrite.campaign.sweep import BeamSpec
    from pyrite.config import FixedSampling
    from pyrite.detectors import Detector

    material, energy, thickness, inelastic, substrate = WORKLOADS[name]
    histories = int(histories or DEFAULT_HISTORIES)
    geometry = dict(tilt_deg=10.0, tilt_azim_deg=100.0, footprint=Footprint(5.0, 5.0))
    if substrate is None:
        target = Slab(material, thickness, **geometry)
    else:
        target = Stack.on_substrate(material, thickness, substrate[0], substrate[1], **geometry)
    scene = Scene(beam=BeamSpec(energy_keV=energy), target=target, detector=Detector())
    models = (
        {} if inelastic == "shell-soft-hard" else dict(inelastic_model=inelastic, straggling=True)
    )
    case = lower(
        scene,
        Numerics(sampling=FixedSampling(cxr_histories=histories, brem_histories=histories)),
        physics=Physics(cxr_source="none", **models),
    )
    case = dict(case)
    case["seed"] = int(seed)
    if ionization_model != "eedl":
        case["shell_ionization_model"] = ionization_model
    info = dict(fixture=name, material=material, energy_keV=energy, thickness_ang=thickness,
                substrate=substrate, inelastic_model=inelastic, histories=histories,
                seed=int(seed), ionization_model=ionization_model)  # fmt: skip
    return case, info


def _digest(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        value = np.ascontiguousarray(arrays[key])
        h.update(key.encode())
        h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def freeze(name, directory, histories=None, seed=DEFAULT_SEED):
    """Transport one fixture and write its scoring inputs; return ``meta``."""
    from time import perf_counter

    from pyrite._backend import BACKEND, _to_cpu
    from pyrite.montecarlo import runner
    from pyrite.validation.check_records import current_revision

    case, info = build_case(name, histories, seed)
    start = perf_counter()
    transport = runner._transport_case(case, transport_core=TRANSPORT_CORE)
    transport_s = perf_counter() - start
    segs = transport["segs"]
    arrays = {
        f"seg.{key}": np.asarray(_to_cpu(value))
        for key, value in segs.items()
        if key not in _SCALARS and value is not None and np.ndim(_to_cpu(value)) > 0
    }
    arrays.update(
        n_hat=np.asarray(_to_cpu(transport["n_hat"]), dtype=float),
        E_grid=np.asarray(_to_cpu(transport["E_grid"]), dtype=float),
        E_brem=np.asarray(_to_cpu(transport["E_brem"]), dtype=float),
    )
    if transport.get("groove") is not None:
        raise RuntimeError("fixtures are flat slabs/stacks; groove escape is not frozen")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "rows.npz", **arrays)
    scalars = {key: segs[key] for key in _SCALARS if segs.get(key) is not None}
    meta = dict(
        info,
        revision=os.environ.get("CODE_SHA") or current_revision(),
        backend=BACKEND.name,
        transport_core=TRANSPORT_CORE,
        transport_s=transport_s,
        scalars={k: (int(v) if float(v).is_integer() else float(v)) for k, v in scalars.items()},
        Ne_brem=int(transport["Ne_brem"]),
        Ne_lines=int(transport["Ne_lines"]),
        abs_layers=case.get("abs_layers"),
        rows=int(arrays["seg.L_ang"].size),
        rows_sha256=_digest(arrays),
    )
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return meta


def load_rows(directory):
    """``dict(segments, n_hat, E_grid, E_brem, meta)`` of a frozen fixture (NumPy)."""
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text())
    with np.load(directory / "rows.npz") as data:
        arrays = {key: data[key] for key in data.files}
    if _digest(arrays) != meta["rows_sha256"]:
        raise RuntimeError(f"{directory}: frozen rows do not match meta.json digest")
    segments = {k.removeprefix("seg."): v for k, v in arrays.items() if k.startswith("seg.")}
    segments.update(meta["scalars"])
    return dict(segments=segments, n_hat=arrays["n_hat"], E_grid=arrays["E_grid"],
                E_brem=arrays["E_brem"], meta=meta)  # fmt: skip


@contextlib.contextmanager
def synthetic_shell_weights(seed=1691):
    """Score every row with fixed-seed uniform [0.2, 3.0) shell weights (cost proxy)."""
    from pyrite._backend import REAL, xp
    from pyrite.montecarlo.spectrum import characteristic as char

    real = char._shell_flux_weight

    def weights(_segments, table, rows):
        n_shell = len(table.ionization_shell_labels)
        rng = np.random.default_rng((seed, int(table.atomic_number)))
        return xp.asarray(rng.uniform(0.2, 3.0, (int(rows.size), n_shell)), dtype=REAL)

    char._shell_flux_weight = weights
    try:
        yield
    finally:
        char._shell_flux_weight = real


def production_calls(frozen, *, ionization_model="eedl", mode="spectrum", case=None):
    """A zero-argument production characteristic call on the frozen rows.

    Goes through the runner's emission adapter (``select_emission``), the
    same seam ``run_case`` scores through, with a fresh case-local
    preparation cache per call as one production case pays it. Returns
    ``(call, case)``. Wrap the call in :func:`synthetic_shell_weights` for
    the weighted variant.
    """
    from pyrite._backend import xp
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_emission

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    meta = frozen["meta"]
    if case is None:
        case, _info = build_case(
            meta["fixture"], meta["histories"], meta["seed"], ionization_model=ionization_model
        )
    segments = {
        k: (xp.asarray(v) if isinstance(v, np.ndarray) else v)
        for k, v in frozen["segments"].items()
    }
    emission = select_emission(case)
    grid = frozen["E_grid"] if mode == "spectrum" else frozen["E_brem"]
    base = EmissionBatch(
        segments,
        grid,
        case,
        frozen["n_hat"],
        case.get("abs_layers"),
        None,
        electron_limit=int(meta["Ne_brem"]),
    )
    band = (float(frozen["E_brem"][0]), float(frozen["E_brem"][-1])) if mode == "band" else None

    def call():
        batch = replace(base, table_cache={}, characteristic_band_eV=band)
        return emission.characteristic.evaluate(batch, "spec_characteristic").values

    return call, case
