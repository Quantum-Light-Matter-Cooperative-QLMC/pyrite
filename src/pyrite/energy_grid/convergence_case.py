"""Catalog-case adapter and resumable driver for photon-grid refinement ladders.

:mod:`pyrite.energy_grid.convergence` is grid- and producer-agnostic. This
module binds it to one production case: transport runs exactly once through the
runner's own transport phase, and every rung re-evaluates only the production
spectrum reductions on those segments. ``CaseLadder.evaluate_components`` at
the case's own grid is pinned bit-for-bit against the runner's spectrum phase
by a regression test. Ladder evaluation keeps that production line reduction
but evaluates bremsstrahlung directly on every candidate grid, rather than
measuring interpolation of the production continuum grid.

Gated observables cover CXR line and bremsstrahlung-continuum yield, centroid,
and detector counts, plus dominant-line shape and line/background ratio.
Characteristic lines are deposited as exact Lorentzian bin masses, a
different, grid-exact discretization whose sampled FWHM is the bin width by
construction; it is recorded per rung as an ungated informational yield.

Heavy ladders are remote work, submitted and pulled through the light
:mod:`pyrite.energy_grid.convergence_job`. ``run`` below is the slice body that
job executes. It checkpoints after every
rung; a resumed configuration re-runs its fixed-seed transport and refuses to
continue unless the segment fingerprint is identical to the stored one.

Validation: coherent-line-grid-fringe-spacing
Validation: line-grid-sinc-convergence
"""

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .._backend import BACKEND, _to_cpu
from .._continuum_grid import DETECTOR_PATH_ELEMENTS, _baseline_marks, _native_marks
from .._cxr_grid_policy import DEFAULT_RTOL
from .._cxr_windows import build_window_plan
from .._grid_semantics import resolution_num
from .._util.io import atomic_write_json
from .._util.kernel_backend import kernel_backend, native_rounding_verified
from ..campaign.config import material_sweep
from ..campaign.sweep import build_cases
from ..materials import CATALOG
from ..montecarlo import runner
from ..montecarlo.runner.oom import _ensure_pool_limit
from ..montecarlo.spectrum.cxr_seeds import (
    DEFAULT_SEED_PROVIDERS,
    DEFAULT_TAIL_WIDTHS,
    SeedContext,
    collect_feature_seeds,
)
from ..montecarlo.spectrum.diagnostics import sinc_feature_spacing
from .convergence import (
    Rung,
    SpectrumSample,
    _native_ladder_scalar,
    evaluate_ladder,
    nested_uniform_ladder,
    require_identical_segments,
    richardson_acceptance,
    segment_fingerprint,
)
from .convergence_job import (
    DEFAULT_NE,
    DEFAULT_THICKNESS_ANG,
    add_ladder_arguments,
    add_window_arguments,
)
from .floor import geometric_continuum_grid, photon_continuum_floor_eV
from .refine import case_endpoint_eV, refined_continuum_grid

# Schema 2 adds direct per-rung continuum evaluation and continuum observables.
CHECKPOINT_SCHEMA = 2
#: Checkpoint version of the window-refinement ladder (#101). Separate from the
#: uniform ladder's: its rungs are window plans, not uniform grids.
WINDOW_CHECKPOINT_SCHEMA = 1
#: Samples per feature, coarsest first. Each rung halves the window spacing.
DEFAULT_WINDOW_SAMPLES = (2, 4, 8, 16, 32)
#: Fixed backbone between windows, the policy's own maximum spacing.
DEFAULT_WINDOW_BACKBONE_EV = 3.0
#: Point budget of the dense uniform reference the windowed axis is judged against.
DEFAULT_REFERENCE_POINTS = 400_000


def build_ladder_case(
    material: str,
    energy_keV: float,
    tilt_deg: float,
    tilt_azim_deg: float,
    *,
    thickness_ang: float = DEFAULT_THICKNESS_ANG,
    n_electrons: int = DEFAULT_NE,
    seed: int | None = None,
) -> dict[str, Any]:
    """One production case on the catalog line grid for a fixed geometry."""
    sweep = material_sweep(
        material,
        thickness_ang=thickness_ang,
        energy_keV=energy_keV,
        tilt_deg=tilt_deg,
        tilt_azim_deg=tilt_azim_deg,
    )
    case = dict(build_cases(sweep, n_electrons=n_electrons, n_electrons_brem=n_electrons)[0])
    if seed is not None:
        case["seed"] = int(seed)
    return case


class CaseLadder:
    """One transport of ``case``; any number of spectrum-only evaluations."""

    def __init__(
        self,
        case: Mapping[str, Any],
        *,
        transport_core: str = "auto",
        transport: Mapping[str, Any] | None = None,
        coherent: bool = False,
    ):
        """Transport ``case`` once, or adopt an already-computed ``transport``.

        An injected transport (for example one pickled by another process with a
        different backend precision) is used as-is; no Monte Carlo runs here.
        """
        self.case = case
        # Route selector for the line spectrum only; the continuum and
        # characteristic evaluators are route-independent. One transport
        # serves both routes, so a coherent and an incoherent ladder built
        # from the same injected transport compare on identical trajectories.
        self.coherent = bool(coherent)
        # Production caps the CuPy pool in the case driver. This ladder calls the
        # transport and scoring entry points directly, so without the cap the pool
        # grows past VRAM and WSL pages the overflow to host memory (#278: a
        # continuum pass took 28 s instead of 1 s after a larger case).
        _ensure_pool_limit()
        started = time.perf_counter()
        if transport is None:
            self.transport = runner._transport_case(case, transport_core=transport_core)
            self.transport_wall_s = time.perf_counter() - started
        else:
            self.transport = dict(transport)
            self.transport_wall_s = 0.0
        self.segments = self.transport["segs"]
        self.fingerprint = segment_fingerprint(self.segments)
        self._segments_device = runner._segments_on_device(self.segments)
        self._brem_wide = None
        if case.get("reflection_selection") is not None and not self.coherent:
            # Freeze the measured selection once on the production grid, so every
            # rung scores the production set in lines and continuum alike.
            from ..montecarlo.runner.lattice_share import selected_case

            record = runner._spectrum_case(case, self.transport).get("reflection_selection")
            self.case = selected_case(case, record)

    @property
    def bandwidth_eV(self) -> tuple[float, float]:
        """``(start, stop)`` of the case's resolved line grid."""
        grid = np.asarray(self.transport["E_grid"], dtype=float)
        return float(grid[0]), float(grid[-1])

    def continuum_grids(
        self,
        counts: Sequence[int],
        stop_eV: float,
        *,
        refine: bool = True,
    ) -> list[np.ndarray]:
        """Continuum ladder rungs for *this* case's own medium and endpoint.

        The floor comes from the case's medium and the kinematic endpoint from
        the case's incident energy, so neither can drift from the run being
        measured. This is the production selector for the derived floor:
        :func:`continuum_ladder_grids` with the case supplying both arguments.
        """
        return continuum_ladder_grids(
            str(self.case["crystal"]),
            stop_eV,
            counts,
            endpoint_eV=case_endpoint_eV(self.case),
            refine=refine,
        )

    def _brem_wide_density(self):
        if self._brem_wide is None:
            self._brem_wide = self.continuum(self.transport["E_brem"])
        return self._brem_wide

    def continuum(self, E_grid_eV: object) -> np.ndarray:
        """Production bremsstrahlung density evaluated directly on ``E_grid_eV``."""
        tp = self.transport
        brem = runner._brem_wide_from_segments(
            self._segments_device,
            np.asarray(E_grid_eV, dtype=float),
            self.case,
            tp["n_hat"],
            self.case.get("abs_layers"),
            groove=tp.get("groove"),
            Ne=tp["Ne_brem"],
        )
        return np.asarray(_to_cpu(brem), dtype=float)

    def lines(self, E_grid_eV: object) -> np.ndarray:
        """Production CXR line density alone, on host.

        Follows this ladder's route: ``coherent=False`` sums ``|A|^2`` per
        segment, ``coherent=True`` sums the complex field across segments
        before squaring.
        """
        tp = self.transport
        lines = runner._cxr_for_segments(
            self._segments_device,
            np.asarray(E_grid_eV, dtype=float),
            self.case,
            tp["n_hat"],
            self.case.get("abs_layers"),
            tp.get("groove"),
            coherent=self.coherent,
            Ne=tp["Ne_lines"],
            table_cache={},
        )
        return np.asarray(_to_cpu(lines), dtype=float)

    def _characteristic(self, E_grid_eV: object) -> np.ndarray:
        """Production characteristic density alone, on host."""
        tp = self.transport
        characteristic = runner._characteristic_from_segments(
            self._segments_device,
            np.asarray(E_grid_eV, dtype=float),
            self.case,
            tp["n_hat"],
            self.case.get("abs_layers"),
            groove=tp.get("groove"),
            Ne=tp["Ne_brem"],
        )
        return np.asarray(_to_cpu(characteristic), dtype=float)

    def evaluate_components(self, E_grid_eV: object) -> dict[str, np.ndarray]:
        """Production line, characteristic, and under-line brem densities."""
        tp = self.transport
        E = np.asarray(E_grid_eV, dtype=float)
        lines = self.lines(E)
        brem = np.interp(E, tp["E_brem"], self._brem_wide_density())
        return {
            "lines": lines,
            "characteristic": self._characteristic(E),
            "brem": brem,
        }

    def evaluate(self, E_grid_eV: object) -> SpectrumSample:
        """Harness evaluator with line and continuum densities on the candidate grid."""
        E = np.asarray(E_grid_eV, dtype=float)
        characteristic = self._characteristic(E)
        return SpectrumSample(
            cxr=self.lines(E),
            background=self.continuum(E),
            informational={
                "characteristic_yield": float(np.trapezoid(characteristic, E)),
            },
        )

    def sinc_estimate(self, aliased_weight_limit: float) -> dict[str, float]:
        """The #109 estimator on these exact segments, for comparison with the ladder."""
        step, aliased, count = sinc_feature_spacing(
            self.segments,
            self.transport["n_hat"],
            electron_limit=self.transport["Ne_lines"],
            aliased_weight_limit=aliased_weight_limit,
        )
        return {
            "aliased_weight_limit": float(aliased_weight_limit),
            "target_spacing_eV": float(step),
            "aliased_weight_fraction": float(aliased),
            "n_spacing_segments": int(count),
        }


def continuum_ladder_grids(
    material: str,
    stop_eV: float,
    counts: Sequence[int],
    *,
    endpoint_eV: float | None = None,
    refine: bool = True,
) -> list[np.ndarray]:
    """Continuum ladder rungs from the medium's own derived floor.

    Every rung starts at
    :func:`~pyrite.energy_grid.floor.photon_continuum_floor_eV` for ``material``
    rather than at a chosen round number, so the ladder measures convergence of
    the band the model is actually valid over. With ``refine`` (the default)
    each rung additionally carries the absorption-edge and kinematic-endpoint
    nodes :mod:`pyrite.energy_grid.refine` derives for that band;
    ``refine=False`` gives the plain geometric baseline, which is what the
    refined ladder is measured against.

    ``counts`` are endpoint-inclusive node counts, coarsest first.
    """
    if kernel_backend() == "rust" and "raise" not in np.geterr().values():
        return [
            _native_continuum_rung(material, stop_eV, int(count), endpoint_eV, refine)
            for count in counts
        ]
    grids = []
    for count in counts:
        if refine:
            grids.append(
                refined_continuum_grid(material, stop_eV, int(count), endpoint_eV=endpoint_eV)
            )
        else:
            grids.append(geometric_continuum_grid(material, stop_eV, int(count)))
    return grids


def _native_continuum_rung(material, stop_eV, count, endpoint_eV, refine):
    floor = photon_continuum_floor_eV(material)
    stop = float(stop_eV)
    if not np.isfinite(stop) or stop <= floor:
        raise ValueError(f"stop_eV must be finite and above the floor {floor:.6g} eV")
    if count < 2:
        raise ValueError("num must be an integer of at least 2")
    # NumPy owns exotic endpoints and large geomspace allocations.
    if not 0.0 < floor < stop or count > 2**53:
        if refine:
            return refined_continuum_grid(material, stop, count, endpoint_eV=endpoint_eV)
        return geometric_continuum_grid(material, stop, count)
    from pyrite import _native

    packed = None
    if refine:
        log_step = _native.grids_baseline_log_step(np.array([floor, stop])) / (count - 1)
        marks, _ = _baseline_marks(
            material, floor, stop, log_step, endpoint_eV, DETECTOR_PATH_ELEMENTS, ()
        )
        row = _native_marks(marks)
        # Custom marks and oversized mark lattices keep the continuum reference.
        if row is None:
            return refined_continuum_grid(material, stop, count, endpoint_eV=endpoint_eV)
        packed = [row]
    return _native.grids_energy_continuum_ladder_grids(floor, stop, [count], marks=packed)[0]


def ladder_grids(start_eV: float, stop_eV: float, spacings_eV: Sequence[float]) -> list[np.ndarray]:
    """Nested exact-halving grids when the spacings halve; independent otherwise."""
    spacings = [float(value) for value in spacings_eV]
    if any(b >= a for a, b in zip(spacings, spacings[1:], strict=False)):
        raise ValueError("ladder spacings must be strictly decreasing")
    # Empty sequences keep the reference's list index error. NumPy's linspace
    # supports scalar types whose arithmetic does not round like float64.
    if (
        kernel_backend() == "rust"
        and 0 < len(spacings) < 61
        and _native_ladder_scalar(start_eV)
        and _native_ladder_scalar(stop_eV)
        and 0.0 < spacings[-1]
        and (float(stop_eV) - float(start_eV)) / spacings[-1] <= 2**52
    ):
        from pyrite import _native

        return _native.grids_energy_ladder_grids(start_eV, stop_eV, spacings)
    if all(
        math.isclose(a, 2.0 * b, rel_tol=1e-12)
        for a, b in zip(spacings, spacings[1:], strict=False)
    ):
        return nested_uniform_ladder(start_eV, stop_eV, spacings[0], len(spacings))
    return [
        np.linspace(start_eV, stop_eV, resolution_num(start_eV, stop_eV, value))
        for value in spacings
    ]


def window_ladder(
    ladder: CaseLadder,
    samples: Sequence[int],
    *,
    backbone_eV: float,
    providers: Sequence[str] = DEFAULT_SEED_PROVIDERS,
    tail_widths: float = DEFAULT_TAIL_WIDTHS,
    aliased_weight_limit: float = DEFAULT_RTOL["intrinsic_source"],
) -> tuple[float, list[dict[str, Any]]]:
    """Window plans over one case's own segments at rising samples per feature.

    Seeds are rebuilt for every rung because the spacing each one asks for
    scales with ``samples_per_feature``; their positions and extents do not
    move, coming from the same segments and tables each time. The rung label is
    the kinematic window spacing, ``feature width / samples``, the quantity
    being refined: the backbone is fixed on purpose, so the grid's own largest
    spacing would not move at all and could not order the ladder.

    Returns ``(feature_width_eV, rungs)``, coarsest first.
    """
    counts = [int(value) for value in samples]
    if any(value < 1 for value in counts) or any(
        b <= a for a, b in zip(counts, counts[1:], strict=False)
    ):
        raise ValueError("window ladder samples must be positive and strictly increasing")
    start, stop = ladder.bandwidth_eV
    width = float(ladder.sinc_estimate(aliased_weight_limit)["target_spacing_eV"])
    rungs: list[dict[str, Any]] = []
    for count in counts:
        context = SeedContext(
            case=ladder.case,
            segments=ladder.segments,
            n_hat=np.asarray(ladder.transport["n_hat"], dtype=float),
            electron_limit=ladder.transport["Ne_lines"],
            start_eV=start,
            stop_eV=stop,
            feature_width_eV=width,
            samples_per_feature=count,
            aliased_weight_limit=float(aliased_weight_limit),
            tail_widths=float(tail_widths),
        )
        seeds, summaries = collect_feature_seeds(context, providers)
        plan = build_window_plan(start, stop, float(backbone_eV), seeds)
        rungs.append(
            {
                "samples_per_feature": count,
                "spacing_eV": width / count,
                "plan": plan,
                "seeds": summaries,
            }
        )
    return width, rungs


def reference_grid(
    start_eV: float, stop_eV: float, spacing_eV: float, *, max_points: int
) -> tuple[np.ndarray, float]:
    """Dense uniform reference grid: the finest window spacing, capped by a budget.

    The windowed axis is judged against a uniform grid at least as fine as its
    finest window. When that exceeds ``max_points`` the reference is coarsened
    to the budget and its actual spacing is reported, so a comparison is never
    silently made against a grid finer than the one evaluated.
    """
    span = float(stop_eV) - float(start_eV)
    spacing = max(float(spacing_eV), span / float(max_points))
    num = resolution_num(start_eV, stop_eV, spacing)
    # Preserve NumPy's promotion and oversized-allocation errors.
    if (
        kernel_backend() == "rust"
        and native_rounding_verified("numpy_signed_zero")
        and num <= 2**53
        and _native_ladder_scalar(start_eV)
        and _native_ladder_scalar(stop_eV)
    ):
        from pyrite import _native

        return _native.grids_energy_reference_grid(
            start_eV, stop_eV, float(spacing_eV), max_points=float(max_points)
        )
    grid = np.linspace(start_eV, stop_eV, num)
    return grid, float(np.diff(grid).max())


def _observable_mapping(value: object) -> dict[str, float]:
    """Observables read back from a checkpoint, coerced to plain floats."""
    if not isinstance(value, Mapping):
        raise TypeError("checkpoint observables must be a mapping")
    return {str(name): float(entry) for name, entry in value.items()}


def _relative_differences(
    candidate: Mapping[str, float], reference: Mapping[str, float]
) -> dict[str, float]:
    """Relative difference per observable, NaN where the reference is zero."""
    # The binding takes string keys and float values. The reference also
    # accepts mappings with missing/None values and preserves scalar types.
    if kernel_backend() == "rust" and all(
        type(mapping) is dict
        and all(type(key) is str and type(value) is float for key, value in mapping.items())
        for mapping in (candidate, reference)
    ):
        from pyrite import _native

        return _native.grids_energy_relative_differences(candidate, reference)
    out = {}
    for name, value in reference.items():
        other = candidate.get(name)
        if other is None or not math.isfinite(value) or not math.isfinite(other):
            out[name] = float("nan")
        elif value == 0.0:
            out[name] = float("nan") if other != 0.0 else 0.0
        else:
            out[name] = abs(other - value) / abs(value)
    return out


def _device_peak_mib() -> float | None:
    peak = BACKEND.allocator_stats().get("peak_mib")
    return None if peak is None else float(peak)


def config_key(config: Mapping[str, Any]) -> str:
    return (
        f"{config['material']}|{config['energy_keV']:g}keV|tilt{config['tilt_deg']:g}"
        f"|azim{config['tilt_azim_deg']:g}|t{config['thickness_ang']:g}"
        f"|ne{config['n_electrons']}|seed{config['seed']}"
    )


def run_config(
    config: Mapping[str, Any],
    spacings_eV: Sequence[float],
    *,
    state: dict[str, Any] | None = None,
    save=None,
    out_of_time=None,
    transport_core: str = "auto",
) -> tuple[dict[str, Any], bool]:
    """Run or resume one ladder configuration; return ``(state, complete)``.

    ``state`` is the configuration's checkpoint entry. Rungs already present are
    kept; transport re-runs at the stored seed and must reproduce the stored
    segment fingerprint before any further rung is evaluated.
    """
    state = dict(state or {})
    spacings = [float(value) for value in spacings_eV]
    if state.get("spacings_eV") not in (None, spacings):
        raise ValueError(
            f"checkpoint for {config_key(config)} used spacings {state['spacings_eV']}, "
            f"not {spacings}; use a new --json-out"
        )
    if state.get("report") is not None:
        return state, True
    case = build_ladder_case(
        config["material"],
        config["energy_keV"],
        config["tilt_deg"],
        config["tilt_azim_deg"],
        thickness_ang=config["thickness_ang"],
        n_electrons=config["n_electrons"],
        seed=config["seed"],
    )
    ladder = CaseLadder(case, transport_core=transport_core)
    if state.get("fingerprint") is not None:
        require_identical_segments(state["fingerprint"], ladder.fingerprint)
    start, stop = ladder.bandwidth_eV
    state.update(
        config=dict(config),
        spacings_eV=spacings,
        fingerprint=ladder.fingerprint,
        bandwidth_eV=[start, stop],
    )
    state.setdefault("transport_wall_s", []).append(ladder.transport_wall_s)
    state.setdefault(
        "sinc_estimate",
        {name: ladder.sinc_estimate(limit) for name, limit in DEFAULT_RTOL.items()},
    )
    rungs = [Rung(**value) for value in state.get("rungs", [])]
    grids = ladder_grids(start, stop, spacings)
    if save is not None:
        save(state)
    for grid in grids[len(rungs) :]:
        if out_of_time is not None and out_of_time():
            return state, False
        rungs.extend(
            evaluate_ladder(
                [grid],
                ladder.evaluate,
                segments=ladder.segments,
                device_peak_mib=_device_peak_mib,
            )
        )
        state["rungs"] = [asdict(rung) for rung in rungs]
        if save is not None:
            save(state)
    state["report"] = richardson_acceptance(rungs).to_dict()
    state["report"].pop("rungs", None)
    if save is not None:
        save(state)
    return state, True


def _affordable_rungs(
    window_rungs: Sequence[Mapping[str, Any]],
    coordinates: Sequence[np.ndarray],
    max_points: int,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[dict[str, Any]]]:
    """Keep the rungs that fit ``max_points``; return them with what was dropped.

    Point count rises with samples per feature, so the affordable set is a
    prefix; the scan stops at the first rung over budget rather than trusting
    that. The coarsest rung is kept unconditionally -- if it alone is over
    budget the ladder has nothing to measure and says so.
    """
    if coordinates and coordinates[0].size > max_points:
        raise ValueError(
            f"coarsest window rung needs {coordinates[0].size} points, over the "
            f"{max_points}-point budget; raise --max-points or coarsen --backbone"
        )
    cut = len(coordinates)
    for index, grid in enumerate(coordinates):
        if grid.size > max_points:
            cut = index
            break
    skipped: list[dict[str, Any]] = [
        {
            "samples_per_feature": int(window_rungs[index]["samples_per_feature"]),
            "n_points": int(coordinates[index].size),
            "reason": "point budget",
        }
        for index in range(cut, len(coordinates))
    ]
    return [dict(rung) for rung in window_rungs[:cut]], list(coordinates[:cut]), skipped


def run_window_config(
    config: Mapping[str, Any],
    samples: Sequence[int],
    *,
    backbone_eV: float = DEFAULT_WINDOW_BACKBONE_EV,
    providers: Sequence[str] = DEFAULT_SEED_PROVIDERS,
    tail_widths: float = DEFAULT_TAIL_WIDTHS,
    reference_points: int = DEFAULT_REFERENCE_POINTS,
    max_points: int = DEFAULT_REFERENCE_POINTS,
    state: dict[str, Any] | None = None,
    save=None,
    out_of_time=None,
    transport_core: str = "auto",
) -> tuple[dict[str, Any], bool]:
    """Run or resume one window-refinement ladder; return ``(state, complete)``.

    Windows refine on a fixed backbone over one transport, and the finest
    windowed rung is then compared with a dense uniform reference evaluated on
    the same segments -- the measurement the windowed axis has to pass, since
    refinement alone cannot see an error the backbone or the seed coverage
    shares across every rung. Rungs already present are kept; transport re-runs
    at the stored seed and must reproduce the stored fingerprint first.

    ``max_points`` truncates the ladder at the finest rung that fits, recording
    the dropped rungs in ``state["skipped_samples"]``. It defaults to
    ``reference_points`` because a windowed rung denser than the uniform
    reference it is judged against has already lost the argument for windows,
    and because refining past a device's admissible bin count aborts the whole
    campaign instead of the one rung (measured: hopg 300 keV at 32 samples per
    feature asks for 1.26 M bins, which an 11 GiB budget cannot chunk). The
    coarsest rung is never dropped: a ladder that cannot afford even that
    raises rather than reporting a truncation that means nothing.
    """
    state = dict(state or {})
    counts = [int(value) for value in samples]
    settings = {
        "samples_per_feature": counts,
        "backbone_eV": float(backbone_eV),
        "providers": list(providers),
        "tail_widths": float(tail_widths),
        "reference_points": int(reference_points),
        "max_points": int(max_points),
    }
    if state.get("settings") not in (None, settings):
        raise ValueError(
            f"checkpoint for {config_key(config)} used window settings "
            f"{state['settings']}, not {settings}; use a new --json-out"
        )
    if state.get("report") is not None and state.get("comparison") is not None:
        return state, True
    case = build_ladder_case(
        config["material"],
        config["energy_keV"],
        config["tilt_deg"],
        config["tilt_azim_deg"],
        thickness_ang=config["thickness_ang"],
        n_electrons=config["n_electrons"],
        seed=config["seed"],
    )
    ladder = CaseLadder(case, transport_core=transport_core)
    if state.get("fingerprint") is not None:
        require_identical_segments(state["fingerprint"], ladder.fingerprint)
    start, stop = ladder.bandwidth_eV
    width, window_rungs = window_ladder(
        ladder,
        counts,
        backbone_eV=float(backbone_eV),
        providers=providers,
        tail_widths=float(tail_widths),
    )
    coordinates = [rung["plan"].coordinates() for rung in window_rungs]
    window_rungs, coordinates, skipped = _affordable_rungs(
        window_rungs, coordinates, int(max_points)
    )
    state.update(
        config=dict(config),
        settings=settings,
        fingerprint=ladder.fingerprint,
        bandwidth_eV=[start, stop],
        feature_width_eV=width,
        windows=[
            {
                "samples_per_feature": rung["samples_per_feature"],
                "spacing_eV": rung["spacing_eV"],
                "n_points": int(grid.size),
                "min_spacing_eV": float(np.diff(grid).min()),
                "max_spacing_eV": float(np.diff(grid).max()),
                "n_pieces": len(rung["plan"].pieces),
                "seeds": rung["seeds"],
                "dropped_seeds": list(rung["plan"].payload()["dropped"]),
            }
            for rung, grid in zip(window_rungs, coordinates, strict=True)
        ],
        skipped_samples=skipped,
    )
    state.setdefault("transport_wall_s", []).append(ladder.transport_wall_s)
    state.setdefault(
        "sinc_estimate",
        {name: ladder.sinc_estimate(limit) for name, limit in DEFAULT_RTOL.items()},
    )
    rungs = [Rung(**value) for value in state.get("rungs", [])]
    if save is not None:
        save(state)
    for rung, grid in list(zip(window_rungs, coordinates, strict=True))[len(rungs) :]:
        if out_of_time is not None and out_of_time():
            return state, False
        rungs.extend(
            evaluate_ladder(
                [grid],
                ladder.evaluate,
                spacings=[rung["spacing_eV"]],
                segments=ladder.segments,
                device_peak_mib=_device_peak_mib,
            )
        )
        state["rungs"] = [asdict(item) for item in rungs]
        if save is not None:
            save(state)
    if state.get("reference") is None:
        if out_of_time is not None and out_of_time():
            return state, False
        finest = min(float(np.diff(grid).min()) for grid in coordinates)
        grid, spacing = reference_grid(start, stop, finest, max_points=int(reference_points))
        reference = evaluate_ladder(
            [grid],
            ladder.evaluate,
            spacings=[spacing],
            segments=ladder.segments,
            device_peak_mib=_device_peak_mib,
        )[0]
        state["reference"] = {**asdict(reference), "requested_spacing_eV": finest}
        if save is not None:
            save(state)
    state["report"] = richardson_acceptance(rungs).to_dict()
    state["report"].pop("rungs", None)
    finest_rung = rungs[-1]
    reference_state = state["reference"]
    reference_observables = _observable_mapping(reference_state["observables"])
    state["comparison"] = {
        "reference_spacing_eV": reference_state["spacing_eV"],
        "reference_points": reference_state["n_points"],
        "windowed_points": finest_rung.n_points,
        "point_ratio": finest_rung.n_points / float(reference_state["n_points"]),
        "wall_ratio": (
            finest_rung.wall_s / float(reference_state["wall_s"])
            if reference_state["wall_s"]
            else float("nan")
        ),
        "relative_difference": _relative_differences(
            finest_rung.observables, reference_observables
        ),
    }
    if save is not None:
        save(state)
    return state, True


def _floats(text: str) -> list[float]:
    return [float(value) for value in text.split(",") if value.strip()]


def _configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    configs = []
    for material in [value for value in args.materials.split(",") if value]:
        azimuth = (
            float(args.azimuth)
            if args.azimuth is not None
            else float(CATALOG.material(material).scan.tilt_azim_deg[0])
        )
        for energy in _floats(args.energies):
            for tilt in _floats(args.tilts):
                configs.append(
                    {
                        "material": material,
                        "energy_keV": energy,
                        "tilt_deg": tilt,
                        "tilt_azim_deg": azimuth,
                        "thickness_ang": float(args.thickness),
                        "n_electrons": int(args.ne),
                        "seed": int(args.seed),
                    }
                )
    return configs


def _summary_line(state: Mapping[str, Any]) -> str:
    config = state["config"]
    report = state.get("report") or {}
    accepted = report.get("accepted_spacing_eV")
    estimate = state["sinc_estimate"]["intrinsic_source"]["target_spacing_eV"]
    rungs = state.get("rungs", [])
    return (
        f"{config['material']:>6} {config['energy_keV']:>5g} keV tilt {config['tilt_deg']:>4g}: "
        f"accepted h={'-' if accepted is None else f'{accepted:.4g}'} eV, "
        f"sinc estimate {estimate:.4g} eV, rungs {len(rungs)}, "
        f"n_segments {state['fingerprint']['n_segments']}"
    )


def cmd_run(args: argparse.Namespace) -> int:
    spacings = _floats(args.spacings)
    path = Path(args.json_out)
    payload: dict[str, Any] = {"schema": CHECKPOINT_SCHEMA, "configs": {}}
    if path.exists():
        payload = json.loads(path.read_text())
        if payload.get("schema") != CHECKPOINT_SCHEMA:
            raise SystemExit(f"{path} is not a schema-{CHECKPOINT_SCHEMA} ladder checkpoint")
    started = time.monotonic()
    budget = None if args.max_minutes is None else float(args.max_minutes) * 60.0

    def out_of_time() -> bool:
        return budget is not None and time.monotonic() - started >= budget

    complete = True
    for config in _configs(args):
        key = config_key(config)

        def save(state, key=key):
            payload["configs"][key] = state
            atomic_write_json(path, payload)

        if out_of_time():
            complete = False
            break
        state, done = run_config(
            config,
            spacings,
            state=payload["configs"].get(key),
            save=save,
            out_of_time=out_of_time,
        )
        print(_summary_line(state), flush=True)
        if not done:
            complete = False
            break
    if not complete:
        print("[line-grid-convergence] slice budget exhausted; work remains", flush=True)
        return 75
    return 0


def _summary_line_windows(state: Mapping[str, Any]) -> str:
    config = state["config"]
    report = state.get("report") or {}
    accepted = report.get("accepted_spacing_eV")
    comparison = state.get("comparison") or {}
    difference = comparison.get("relative_difference", {})
    finest = state["windows"][-1]
    skipped = state.get("skipped_samples") or []
    truncation = (
        ""
        if not skipped
        else f", ladder cut at {finest['samples_per_feature']} samples "
        f"({len(skipped)} rung(s) over the point budget)"
    )
    return (
        f"{config['material']:>6} {config['energy_keV']:>5g} keV tilt {config['tilt_deg']:>4g}: "
        f"accepted window h={'-' if accepted is None else f'{accepted:.4g}'} eV, "
        f"finest {finest['n_points']} points vs reference "
        f"{comparison.get('reference_points', '-')} at "
        f"{comparison.get('reference_spacing_eV', float('nan')):.4g} eV, "
        f"yield {difference.get('yield', float('nan')):.3g}, "
        f"centroid {difference.get('centroid_eV', float('nan')):.3g}, "
        f"fwhm {difference.get('fwhm_eV', float('nan')):.3g}"
        f"{truncation}"
    )


def cmd_run_windows(args: argparse.Namespace) -> int:
    samples = [int(value) for value in args.samples.split(",") if value.strip()]
    providers = tuple(value for value in args.providers.split(",") if value)
    path = Path(args.json_out)
    payload: dict[str, Any] = {"schema": WINDOW_CHECKPOINT_SCHEMA, "mode": "windows", "configs": {}}
    if path.exists():
        payload = json.loads(path.read_text())
        if payload.get("schema") != WINDOW_CHECKPOINT_SCHEMA or payload.get("mode") != "windows":
            raise SystemExit(
                f"{path} is not a schema-{WINDOW_CHECKPOINT_SCHEMA} window ladder checkpoint"
            )
    started = time.monotonic()
    budget = None if args.max_minutes is None else float(args.max_minutes) * 60.0

    def out_of_time() -> bool:
        return budget is not None and time.monotonic() - started >= budget

    complete = True
    for config in _configs(args):
        key = config_key(config)

        def save(state, key=key):
            payload["configs"][key] = state
            atomic_write_json(path, payload)

        if out_of_time():
            complete = False
            break
        state, done = run_window_config(
            config,
            samples,
            backbone_eV=float(args.backbone),
            providers=providers,
            tail_widths=float(args.tail_widths),
            reference_points=int(args.reference_points),
            max_points=int(args.max_points),
            state=payload["configs"].get(key),
            save=save,
            out_of_time=out_of_time,
        )
        if done:
            print(_summary_line_windows(state), flush=True)
        if not done:
            complete = False
            break
    if not complete:
        print("[line-window-convergence] slice budget exhausted; work remains", flush=True)
        return 75
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run or resume ladders in this process")
    add_ladder_arguments(run)
    run.add_argument("--max-minutes", type=float, default=None)
    windows = commands.add_parser(
        "run-windows", help="run or resume window-refinement ladders in this process"
    )
    add_window_arguments(windows)
    windows.add_argument("--max-minutes", type=float, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run-windows":
        return cmd_run_windows(args)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
