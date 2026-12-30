"""Measured reciprocal-cutoff selection for incoherent CXR lines (#1173).

A fixed family count does not bound the omitted line yield: on the #642 scenes
``n_families=4`` misses 61--78 % of the 0.5--10 keV incoherent line yield. This
module chooses instead the reciprocal cutoff ``G`` from the case's own
transport. The non-forbidden reflections are grouped into shells
``|g| in (G - width, G]``. Each shell's in-band line yield is measured with the
production line kernels, and the shell sequence stops once the estimated
in-band yield beyond ``G`` is at most ``tolerance`` of the yield kept.

Where the radiator's continuum is corrected for its lattice-coherent share
(#1250, ``brem-lattice-coherent-fraction``), the stop quantity is each shell's
net yield, its lines less the continuum share they replace, as a fraction of
the consistent total (net lines plus that layer's continuum). Above
``|g| ~ 16`` the line increment is mostly CBS, which the corrected continuum
gives back, so the line yield alone overstates what a cutoff omits.

The scorer is a callable, so this module holds no runner state. The caller
(the #642 gate, and later the case driver) evaluates the incoherent line
spectrum of one shell on a ``bin-mean`` axis spanning the band, where the
integrated yield is exact at any bin width.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from ..._numerics import CXR_REFLECTION_SELECTION_MODEL
from ...materials.crystal import (
    CRYSTALS,
    _axis_orders,
    _reflection_families,
    dominant_reflections,
    reciprocal_g_vector,
)
from ..transport._photon_geometry import layer_composition
from ._selection_profile import measured_selection, selection_call
from .part_map import StagedParts, map_parts

__all__ = [
    "DEFAULT_SHELL_WIDTH_INVANG",
    "F0_RANGE_INVANG",
    "REFLECTION_SELECTION_MODEL",
    "ReflectionCutoff",
    "band_bin_grid",
    "geometric_tail_fraction",
    "axis_band_eV",
    "axis_yield_weights",
    "iter_reflection_shells",
    "reflection_selection_record",
    "prune_case_reflections",
    "reflection_shells",
    "select_batch_reflections",
    "select_case_reflections",
    "select_reflection_cutoff",
    "SELECTION_HISTORIES",
    "SELECTION_ROWS",
    "selected_line_spectrum",
    "selection_call_sizes",
    "validate_reflection_selection",
]

#: Shell width in 1/Angstrom. Near |g| ~ 30 the measured Si shell shares
#: halve per 2 /A (0.47--0.70 Debye--Waller e-folds per shell at |g| = 20--30).
DEFAULT_SHELL_WIDTH_INVANG = 2.0
_REFLECTION_FLOOR_CAP_INVANG = 8.0
_SHELL_EDGE_RTOL = 1e-9

#: Waasmaier--Kirfel f0 validity, s = |g| / 4 pi <= 6 /A.
F0_RANGE_INVANG = 4.0 * np.pi * 6.0

#: Identity of the measured shell-cutoff selection; bump on any change that
#: moves a selected set or its spectrum.
REFLECTION_SELECTION_MODEL = CXR_REFLECTION_SELECTION_MODEL

#: Electrons the selection pass scores (#1281): the prefix ``elec_id <
#: SELECTION_HISTORIES`` of the line (and continuum) population. Shell yields
#: enter the stop only as ratios, so the decision needs far fewer histories
#: than the spectrum; the selected set is then scored on every history.
SELECTION_HISTORIES = 4096

#: Segment rows the selection prefix reads (#1368): the prefix ends at the
#: smallest electron count whose rows ``elec_id < k`` reach this budget, capped
#: at :data:`SELECTION_HISTORIES`. Thick targets leave ~2e4 rows per electron
#: (1 mm mos2/mose2), so a fixed electron count made selection cost scale with
#: thickness (~26 us per row on an RTX 5080). Measured (#1368, 4096 electrons):
#: 500 nm cases leave <= 5.8e5 rows and 10/100 um <= 1.42e7, so the cap binds
#: there; 1 mm cases select on ~800-1200 electrons with the 4096-prefix set.
SELECTION_ROWS = 1 << 24

#: Shells after the first decaying pair before the tail estimate may stop.
_MIN_DECAYING_SHELLS = 2

#: Automatic net-yield selection also limits the tail of unsubtracted lines (#1260).
_AUTOMATIC_LINE_TAIL_TOLERANCE = 1e-2


def band_bin_grid(start_eV: float, stop_eV: float, bin_eV: float = 500.0) -> np.ndarray:
    """Node coordinates whose ``bin-mean`` bins tile ``[start_eV, stop_eV]`` exactly.

    The bin-mean routes take midpoints between nodes as inner edges and reflect
    the outer half-widths, so uniform nodes at ``start + h (i + 1/2)`` give
    bins ``[start + h i, start + h (i + 1)]``. The line yield in the band is
    then ``density.sum() * h``.
    """
    start, stop = float(start_eV), float(stop_eV)
    if not 0.0 < start < stop:
        raise ValueError("band must satisfy 0 < start < stop")
    count = max(4, int(np.ceil((stop - start) / float(bin_eV))))
    width = (stop - start) / count
    return start + width * (np.arange(count) + 0.5)


def reflection_shells(
    crystal: str,
    B_ang2: float,
    g_max_invang: float,
    width_invang: float = DEFAULT_SHELL_WIDTH_INVANG,
) -> list[tuple[float, list[tuple[int, int, int]]]]:
    """Non-forbidden reflections up to ``g_max_invang``, in ``(upper |g|, hkls)`` shells.

    The members are exactly those :func:`~pyrite.materials.crystal.dominant_reflections`
    keeps at ``g_max_invang`` with no family limit, so the union of the shells
    up to ``G`` is that function's set at cutoff ``G``. Empty shells are dropped.
    """
    if not 0.0 < g_max_invang <= F0_RANGE_INVANG:
        raise ValueError(f"g_max_invang must lie in (0, {F0_RANGE_INVANG:.1f}] 1/Angstrom")
    hkls = dominant_reflections(crystal, n_families=10**9, B_ang2=B_ang2, g_max_invang=g_max_invang)
    lattice = CRYSTALS[crystal]["lattice"]
    g = np.array([np.linalg.norm(reciprocal_g_vector(hkl, lattice)[0]) for hkl in hkls])
    edges = np.arange(width_invang, g_max_invang + width_invang, width_invang)
    edges[-1] = max(edges[-1], g_max_invang)
    shell = np.searchsorted(edges, g - 1e-9 * g_max_invang)
    out = []
    for index, upper in enumerate(edges):
        members = [hkl for hkl, s in zip(hkls, shell, strict=True) if s == index]
        if members:
            out.append((float(min(upper, g_max_invang)), members))
    return out


def iter_reflection_shells(
    crystal: str,
    B_ang2: float,
    g_max_invang: float = F0_RANGE_INVANG,
    width_invang: float = DEFAULT_SHELL_WIDTH_INVANG,
) -> Iterator[tuple[float, list[tuple[int, int, int]]]]:
    """The shells of :func:`reflection_shells`, enumerated one cutoff at a time.

    Shell ``k`` is the set at cutoff ``G_k`` less the set at ``G_{k-1}``, in
    :func:`~pyrite.materials.crystal.dominant_reflections` order, so a search
    that stops at ``G`` never enumerates past it. The shells and their union
    equal :func:`reflection_shells` at the same cap. Fiber-textured crystals
    enumerate only their fiber-axis domain; zero-metric (extinct) families
    are dropped, and an empty domain below the cap yields no shells.

    Validation: reflection-yield-tolerance-selector
    """
    if not 0.0 < g_max_invang <= F0_RANGE_INVANG:
        raise ValueError(f"g_max_invang must lie in (0, {F0_RANGE_INVANG:.1f}] 1/Angstrom")
    # dominant_reflections drops families below 1e-9 of the strongest one it
    # enumerated. The strongest family is low order, so fix it once from the
    # production enumeration; a tiny first cutoff holding only forbidden
    # families would otherwise keep them.
    floor_families = selection_call(
        "enumeration",
        _reflection_families,
        crystal,
        1000.0,
        B_ang2,
        False,
        min(g_max_invang, _REFLECTION_FLOOR_CAP_INVANG),
    )
    floor = 1e-9 * max((m for _, m in floor_families), default=0.0)
    seen: set = set()
    upper = 0.0
    while upper < g_max_invang:
        upper = min(upper + width_invang, g_max_invang)
        if g_max_invang - upper < _SHELL_EDGE_RTOL * g_max_invang:
            upper = g_max_invang
        families = selection_call(
            "enumeration", _reflection_families, crystal, 1000.0, B_ang2, False, upper
        )
        members = [
            hkl
            for (_, m), hkls in sorted(families.items(), key=lambda kv: -kv[0][1])
            if m > 0.0 and m >= floor
            for hkl in sorted(hkls)
            if hkl not in seen
        ]
        seen.update(members)
        if members:
            yield float(upper), members


def geometric_tail_fraction(
    shell_yields: Sequence[float], background: float | None = None
) -> float:
    """Estimated yield beyond the last shell, as a fraction of the shells so far.

    A geometric continuation from the last shell ``s_k`` with ratio ``r`` leaves
    ``s_k r / (1 - r)``. The ratio is ``r = max(s_k / s_{k-1}, s_{k-1} / s_{k-2})``,
    the larger of the last two. One ratio alone under-predicts after a
    shell-to-shell dip. Real shells carry ``f0(s)**2`` and lattice-count
    fluctuations (10--40 % in a single ratio) on top of the smooth
    Debye--Waller times multiplicity decay. This is an extrapolation, not a
    bound.

    Returns ``inf`` until three shells exist and both ratios lie in ``(0, 1)``.
    A zero shell never counts as converged.

    ``background`` selects the net form (#1250): shells are net yields
    ``s_k = line_k - S_k`` that may take either sign, the continuation runs on
    ``|s_k|`` (bounding the magnitude of the omitted net yield), and the
    denominator is the consistent total ``sum_j s_j + background``. A
    non-positive denominator gives ``inf``.

    Limiting case: an exactly geometric sequence ``s_k = r^k`` returns its exact
    remaining sum over its partial sum (plus ``background``).

    Validation: reflection-yield-tolerance-selector
    """
    yields = np.asarray(shell_yields, dtype=float)
    if yields.size < 3 or not np.all(np.isfinite(yields)):
        return float("inf")
    if background is None:
        if np.any(yields <= 0.0):
            return float("inf")
        size, total = yields, float(yields.sum())
    else:
        size, total = np.abs(yields), float(yields.sum()) + float(background)
        if np.any(size == 0.0) or not total > 0.0:
            return float("inf")
    ratio = max(float(size[-1] / size[-2]), float(size[-2] / size[-3]))
    if not ratio < 1.0:
        return float("inf")
    return float(size[-1]) * ratio / (1.0 - ratio) / total


@dataclass(frozen=True)
class ReflectionCutoff:
    """Outcome of :func:`select_reflection_cutoff`.

    ``cutoff_invang`` is the upper edge of the last kept shell. ``converged``
    is false when ``g_max_invang`` was reached before the tail met the
    tolerance; ``tail_fraction`` then reports the estimate at the cap
    (``inf`` when the sequence never decayed).
    """

    cutoff_invang: float
    hkl_list: list
    tolerance: float
    tail_fraction: float
    converged: bool
    shells: tuple
    #: Net metric only (#1250): each kept shell's lattice-share yield ``S_k``
    #: and the radiator layer's in-band continuum; empty/``None`` for lines.
    shares: tuple = ()
    background: float | None = None
    line_tail_fraction: float | None = None


def select_reflection_cutoff(
    in_band_yield: Callable[[list], float],
    shells: Iterable[tuple[float, list]],
    tolerance: float,
    *,
    share_yield: Callable[[list], float] | None = None,
    background: float = 0.0,
    require_line_tail: bool = False,
) -> ReflectionCutoff:
    """Smallest shell cutoff whose estimated in-band tail is at most ``tolerance``.

    ``in_band_yield(hkls)`` returns one shell's incoherent line yield in the
    band. Incoherent line yields add over reflections, so shell yields add.
    Scoring stops at the first shell where :func:`geometric_tail_fraction` is
    at most ``tolerance`` and at least two shells have decayed in a row. Both
    conditions guard against stopping on a dip between strong low-order shells. If ``shells``
    runs out first, the result keeps every shell and reports
    ``converged=False``.

    With ``share_yield`` (#1250 net metric), the stop quantity is each shell's
    net yield ``line_k - share_yield(hkls)``: the lines less the lattice-coherent
    continuum share the corrected continuum removes for those reflections.
    Decay is judged on its magnitude, and the tail is a fraction of the
    consistent total, the kept net yield plus ``background`` (the radiator
    layer's uncorrected in-band continuum). ``require_line_tail`` also applies
    the same extrapolation to the unsubtracted line yields against their kept
    sum. This guards the automatic stop against cancellation in a net shell.

    Validation: reflection-yield-tolerance-selector
    """
    tol = float(tolerance)
    if not 0.0 < tol < 1.0:
        raise ValueError("tolerance must lie in (0, 1)")
    net = share_yield is not None
    base: float | None = None
    if net:
        base = float(background)
        if not (np.isfinite(base) and base >= 0.0):
            raise ValueError("background must be finite and non-negative")
    yields: list[float] = []
    shares: list[float] = []
    table = []
    kept: list = []
    decaying = 0
    tail = float("inf")
    line_tail = None
    converged = False
    for upper, members in shells:
        value = float(in_band_yield(list(members)))
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"shell |g| <= {upper:g} gave a nonfinite or negative yield")
        if net:
            share = float(selection_call("continuum_share", share_yield, list(members)))
            if not np.isfinite(share) or share < 0.0:
                raise ValueError(f"shell |g| <= {upper:g} gave a nonfinite or negative share")
            shares.append(share)
            metric = value - share
        else:
            metric = value
        decaying = decaying + 1 if yields and abs(metric) < abs(yields[-1]) else 0
        yields.append(metric)
        kept.extend(members)
        tail = geometric_tail_fraction(yields, base)
        table.append((float(upper), len(members), value, tail))
        if require_line_tail:
            line_tail = geometric_tail_fraction([row[2] for row in table])
        line_tail_passed = line_tail is None or line_tail <= _AUTOMATIC_LINE_TAIL_TOLERANCE
        converged = decaying >= _MIN_DECAYING_SHELLS and tail <= tol and line_tail_passed
        if converged:
            break
    if not table:
        raise ValueError("no reflection shells to select from")
    return ReflectionCutoff(
        table[-1][0], kept, tol, tail, converged, tuple(table), tuple(shares), base, line_tail
    )


def _pilot_case(case: dict, layer: int | None, hkls: list, quadrature: str | None) -> dict:
    """``case`` radiating only ``hkls`` from radiator ``layer``.

    ``quadrature`` overrides ``line_quadrature`` when given.
    """
    extra = {} if quadrature is None else {"line_quadrature": quadrature}
    if layer is None:
        return dict(case, hkl_list=hkls, **extra)
    layers: list = [None] * len(case["layer_radiators"])
    layers[layer] = dict(case["layer_radiators"][layer], hkl_list=hkls)
    return dict(case, layer_radiators=layers, hkl_list=hkls, **extra)


def axis_yield_weights(grid: np.ndarray, quadrature: str) -> np.ndarray:
    """Weights ``w`` with ``density @ w`` the integrated yield on ``grid``.

    ``node``: trapezoid weights over the nodes. ``bin-mean``: the bin widths
    of the production bins (midpoint inner edges, reflected outer
    half-widths), on which the integral is exact.
    """
    grid = np.asarray(grid, dtype=float)
    if quadrature == "bin-mean":
        from ..spectrum.characteristic import _energy_bin_edges_and_widths

        return np.asarray(_energy_bin_edges_and_widths(grid)[1], dtype=float)
    if quadrature != "node":
        raise ValueError(f"unknown line quadrature {quadrature!r}")
    if grid.size < 2:
        raise ValueError("a node axis needs at least two nodes")
    step = np.diff(grid)
    weights = np.zeros(grid.size)
    weights[:-1] += 0.5 * step
    weights[1:] += 0.5 * step
    return weights


def _density_yield(density, weights, shell_mass):
    # In exact-band-mass mode the dot product is discarded. Keep the spectral
    # accumulation (public return value) and the original mass-difference
    # decision; avoid even evaluating the unused reduction.
    return 0.0 if shell_mass is not None else float(density @ weights)


@measured_selection("shell_selection")
def select_case_reflections(
    case: dict,
    line_density: Callable[[dict, np.ndarray], np.ndarray],
    tolerance: float,
    grid: np.ndarray,
    weights: np.ndarray,
    *,
    quadrature: str | None = None,
    g_max_invang: float = F0_RANGE_INVANG,
    width_invang: float = DEFAULT_SHELL_WIDTH_INVANG,
    max_reflections: int | Callable[[int | None, dict], int] = 512,
    continuum=None,
    shell_mass: Callable[[], float] | None = None,
) -> tuple[dict, list[ReflectionCutoff], np.ndarray]:
    """Cut each radiator at its measured cutoff and keep the scored spectrum.

    Every crystalline radiator (the slab, or each non-``None`` entry of
    ``layer_radiators``) runs :func:`select_reflection_cutoff` on its own
    candidate shells up to ``g_max_invang``. A shell's yield is
    ``line_density(pilot, grid) @ weights``, where ``pilot`` radiates that
    shell alone from that radiator (``line_quadrature`` set to
    ``quadrature`` when given), in calls of at most ``max_reflections``
    reflections, or of ``max_reflections(layer, radiator)`` when it is
    callable. Incoherent line densities add over reflections and
    radiators, so the sum of the scored shells is the line spectrum of the
    selected set on ``grid``, and a per-radiator tolerance bounds the
    estimated omission of the whole case by the same fraction.

    ``line_density`` is the caller's production line scorer on the case's
    transported segments. A layered case's ``hkl_list`` mirrors its first
    radiator. Returns the pruned case, the per-radiator outcomes in radiator
    order, and the spectrum.

    ``continuum`` (a :class:`~pyrite.montecarlo.runner.lattice_share.SelectionContinuum`,
    #1250) switches every radiator whose continuum is corrected to the net
    metric of :func:`select_reflection_cutoff`: shell yield less its
    lattice-share continuum yield, against that layer's net lines plus its
    uncorrected continuum. Radiators it does not correct keep the line metric.

    ``shell_mass`` (#1326) replaces ``density @ weights`` as the shell yield:
    a running total the caller's ``line_density`` advances, read before and
    after each shell. The decision yield then comes from the same line arrays
    as ``line_density``'s spectrum (a closed-form band mass), so the returned
    spectrum is the only scoring pass.

    Validation: reflection-yield-tolerance-selector
    """
    weights = np.asarray(weights, dtype=float)
    layered = case.get("layer_radiators") is not None
    radiators = list(enumerate(case["layer_radiators"])) if layered else [(None, case)]
    out = dict(case)
    if layered:
        out["layer_radiators"] = list(case["layer_radiators"])
    outcomes = []
    total: np.ndarray | None = None
    for layer, radiator in radiators:
        if radiator is None:
            continue
        if isinstance(max_reflections, int):
            chunk = max(1, max_reflections)
        else:
            chunk = max(1, int(max_reflections(layer, radiator)))

        def shell_yield(hkls: list, layer: int | None = layer, chunk: int = chunk) -> float:
            nonlocal total
            shell = 0.0
            before = 0.0 if shell_mass is None else float(shell_mass())
            for i in range(0, len(hkls), chunk):
                pilot = selection_call(
                    "pilot_setup", _pilot_case, case, layer, hkls[i : i + chunk], quadrature
                )
                density = np.asarray(
                    selection_call("pilot_score", line_density, pilot, grid), dtype=float
                )
                total = density if total is None else total + density
                shell += selection_call(
                    "density_yield", _density_yield, density, weights, shell_mass
                )
            return shell if shell_mass is None else float(shell_mass()) - before

        shells = iter_reflection_shells(
            radiator["crystal"], float(radiator["B_ang2"]), g_max_invang, width_invang
        )
        if continuum is not None and continuum.applies(layer):
            from ._selection_share_lookahead import shell_share_callbacks

            shells, share_yield = shell_share_callbacks(continuum, layer, shells)
            result = select_reflection_cutoff(
                shell_yield,
                shells,
                tolerance,
                share_yield=share_yield,
                background=continuum.background(layer),
                require_line_tail=bool((case.get("reflection_selection") or {}).get("automatic")),
            )
        else:
            result = select_reflection_cutoff(shell_yield, shells, tolerance)
        outcomes.append(result)
        if layer is None:
            out["hkl_list"] = result.hkl_list
        else:
            out["layer_radiators"][layer] = dict(radiator, hkl_list=result.hkl_list)
    if layered:
        out["hkl_list"] = next(r for r in out["layer_radiators"] if r is not None)["hkl_list"]
    if total is None:
        total = np.zeros(np.shape(grid))
    return out, outcomes, total


def prune_case_reflections(
    case: dict,
    line_density: Callable[[dict, np.ndarray], np.ndarray],
    tolerance: float,
    band_eV: tuple[float, float],
    *,
    bin_eV: float = 500.0,
    g_max_invang: float = F0_RANGE_INVANG,
    width_invang: float = DEFAULT_SHELL_WIDTH_INVANG,
    max_reflections: int = 512,
) -> tuple[dict, list[ReflectionCutoff]]:
    """:func:`select_case_reflections` on coarse ``bin-mean`` bins tiling ``band_eV``.

    The bin-mean integral is exact at any bin width, so the pilot measures
    each shell's in-band yield on :func:`band_bin_grid` at ``bin_eV``.
    Returns the pruned case and the per-radiator outcomes.

    Validation: reflection-yield-tolerance-selector
    """
    grid = band_bin_grid(*band_eV, bin_eV)
    pruned, outcomes, _ = select_case_reflections(
        case,
        line_density,
        tolerance,
        grid,
        np.full(grid.size, float(grid[1] - grid[0])),
        quadrature="bin-mean",
        g_max_invang=g_max_invang,
        width_invang=width_invang,
        max_reflections=max_reflections,
    )
    return pruned, outcomes


def selection_call_sizes(case: dict, grid: np.ndarray) -> dict:
    """Reflections per line call for each radiator, admitted before any scoring.

    Each radiator's line tabulation length follows the axis span: about 1.4e4 points on
    a 0.5--10 keV band, 3.6e5 on a 50 eV--300 keV automatic axis. The count
    per call is :func:`~pyrite.montecarlo.spectrum.cxr._line_tables.selection_reflections_per_call`
    of that length, which depends on the case and axis alone. A device whose
    budget cannot hold one call's tables is refused here, before the first
    shell is scored. Keys are the radiator layers (``None`` for a slab).

    Validation: reflection-yield-tolerance-selector
    """
    from ..spectrum.cxr._line_tables import selection_reflections_per_call
    from ..spectrum.cxr._setup import _admit_line_tables, line_table_points

    layered = case.get("layer_radiators") is not None
    if layered:
        abs_layers = case["abs_layers"]
        radiators = [
            (layer, radiator, layer_composition(abs_layers, layer))
            for layer, radiator in enumerate(case["layer_radiators"])
            if radiator is not None
        ]
    else:
        radiators = [(None, case, case["composition"])]
    sizes = {}
    for layer, radiator, composition in radiators:
        n_tab = line_table_points(radiator["crystal"], composition, grid)
        sizes[layer] = selection_reflections_per_call(n_tab)
        # A restricted domain contains at most both signs of each nonzero
        # order, even before extinction. Charge only reachable rows. Keep
        # chunk sizes, selected-set records and per-call checks unchanged.
        rows = sizes[layer]
        if case.get("cxr_fiber") is None:
            restricted = _axis_orders(CRYSTALS[radiator["crystal"]], F0_RANGE_INVANG)
            if restricted is not None:
                rows = min(rows, 2 * restricted[1])
        _admit_line_tables(rows, n_tab)
    return sizes


def axis_band_eV(grid: np.ndarray, quadrature: str) -> tuple[float, float]:
    """Energy interval ``grid``'s yield weights integrate over [eV].

    ``bin-mean``: outer edges of the production bins. ``node``: first and last node.

    Validation: reflection-yield-tolerance-selector
    """
    grid = np.asarray(grid, dtype=float)
    if quadrature == "bin-mean":
        from ..spectrum.characteristic import _energy_bin_edges_and_widths

        edges = np.asarray(_energy_bin_edges_and_widths(grid)[0], dtype=float)
        return float(edges[0]), float(edges[-1])
    return float(grid[0]), float(grid[-1])


def _selection_reference_grid(case: dict) -> np.ndarray | None:
    """One ceiling band for automatic bandwidths; fixed bands keep their own axis.

    Grouped flights and truncated sinc profiles cannot use exact bin masses.
    Validation: reflection-yield-tolerance-selector
    """
    payload = case.get("line_grid_policy")
    if (
        payload is None
        or case.get("max_dE_frac", 0.0)
        or case.get("sinc_cutoff") is not None
        or case.get("node_support_cutoff", "auto") not in (None, "auto")
    ):
        return None
    band = payload["bandwidth"]
    if band["policy"] not in {"kinematic-ceiling", "resonance-population"}:
        return None
    return band_bin_grid(float(band["start_eV"]), float(band["stop_eV"]))


def _selected_parts(case, grid):
    """Yield the selected domain in the same admitted chunks on every scoring route."""
    per_call = selection_call_sizes(case, grid)
    radiators = (
        enumerate(case["layer_radiators"])
        if case.get("layer_radiators") is not None
        else [(None, case)]
    )
    for layer, radiator in radiators:
        if radiator is None:
            continue
        hkls = radiator["hkl_list"]
        for i in range(0, len(hkls), per_call[layer]):
            yield _pilot_case(case, layer, hkls[i : i + per_call[layer]], None)


def _selected_spectrum(case, evaluate, grid):
    """Score a selected set in admitted chunks, auditing only this production pass."""
    from ..._backend import _to_cpu

    total = np.zeros(np.shape(grid), dtype=float)
    for pilot in _selected_parts(case, grid):
        total += np.asarray(_to_cpu(evaluate(pilot)), dtype=float)
    return total


def roulette_selected_spectrum(case, batch, record):
    """One production roulette decision across the entire selected reflection set.

    Selection is analog and has already finished. The roulette pilot must fit
    in its prefix; refuse rather than silently changing the reflection domain.
    Validation: line-scoring-roulette
    Validation: reflection-yield-tolerance-selector
    """
    from ..._backend import _to_cpu

    screen = batch.line_screen
    if screen is None:
        raise ValueError("selected roulette requires a line screen")
    prefix = record.get("selection_histories", {}).get("lines", screen.n)
    if prefix < min(screen.n, screen.policy.pilot_histories):
        raise ValueError("line roulette pilot must fit inside the reflection selection prefix")
    parts = tuple(_selected_parts(case, batch.energy_eV))
    if not parts:
        return np.zeros(np.shape(batch.energy_eV), dtype=float)
    return np.asarray(_to_cpu(screen.score_parts(batch, parts)), dtype=float)


def selected_line_spectrum(
    case: dict,
    evaluate: Callable[[dict], object],
    grid: np.ndarray,
    continuum=None,
    *,
    reference_evaluate: Callable[[dict, np.ndarray], object] | None = None,
    histories: dict | None = None,
    band_mass: Callable[[dict, np.ndarray, tuple[float, float]], tuple[object, float]]
    | None = None,
) -> tuple[np.ndarray, dict]:
    """Incoherent line spectrum of ``case`` under its ``reflection_selection``.

    ``evaluate(pilot)`` is the spectrum phase's line evaluation of ``pilot``
    (the case radiating one shell chunk) on ``grid``. Shells are scored on the
    production axis in the case's own ``line_quadrature`` and summed, so the
    selection costs about one shell beyond its stop rather than a second pass.
    For automatic ceiling/measured bandwidths, ``reference_evaluate(pilot, axis)``
    selects on exact bin masses across the shared clamped ceiling band, then
    ``evaluate`` scores the selected set on the production axis. The reference
    evaluator must not accumulate the production truncation audit. Line,
    continuum-share and background yields all use the reference band, so a
    changed production stop cannot change the selected set.

    ``histories`` (``{"lines": n, "continuum": m}``, #1281) records that
    ``reference_evaluate`` and ``continuum`` score an electron prefix. The
    selection then always runs through ``reference_evaluate``, on the reference
    band or else the production axis, and ``evaluate`` rescores the selected
    set on the full population.

    ``band_mass(pilot, axis, band_eV)`` (#1326, the band-mass counterpart of
    ``reference_evaluate``) generates the pilot's lines on the reference
    ``axis`` and returns ``(unused values, exact band mass per electron)``
    without reducing them onto bins; shells are decided on that mass and
    ``evaluate`` rescores the selected set as above.

    Returns the host spectrum and the selection record: model, tolerance,
    and per radiator its cutoff, reflection count, tail estimate, convergence
    and shell table. ``continuum(band_eV)`` builds the net metric's
    :class:`~pyrite.montecarlo.runner.lattice_share.SelectionContinuum` on the
    axis band; a radiator scored with it records ``metric="net"``, its
    ``background_yield`` and each shell's ``share``.

    Under an absorption line-pruning session (#1600) only the separate
    rescoring is final and may prune; a single production-axis pass is the
    selection metric itself, so it stays analog and records why.

    Validation: reflection-yield-tolerance-selector
    """
    spectrum, record, _ = _score_selected_lines(
        case=case,
        evaluate=evaluate,
        grid=grid,
        continuum=continuum,
        reference_evaluate=reference_evaluate,
        histories=histories,
        band_mass=band_mass,
    )
    return spectrum, record


def _score_selected_lines(
    *, case, evaluate, grid, continuum, reference_evaluate, histories, band_mass
):
    from .absorption_pruning import final_lines, record_line_bypass

    pruned, record, spectrum, separate = _line_selection(
        case, evaluate, grid, continuum, reference_evaluate, histories, band_mass
    )
    if separate:
        with final_lines():
            spectrum = _selected_spectrum(pruned, evaluate, grid)
    else:
        record_line_bypass("cxr:single_pass_selection")
    return spectrum, record, pruned


def _selected_set_record(radiator, outcome):
    """Canonical selected-set identity, including the candidate texture domain.

    Validation: reflection-yield-tolerance-selector
    """
    import hashlib
    import json

    info = CRYSTALS[radiator["crystal"]]
    texture = dict(
        texture=info.get("texture", "single-crystal"),
        texture_axis_hkl=info.get("texture_axis_hkl"),
    )
    # A single crystal's surface-axis B scope (#1498) joins the identity; full-
    # lattice and fiber records keep their historical payloads and digests.
    if texture["texture"] != "fiber" and info.get("reflection_axis_hkl") is not None:
        texture["reflection_axis_hkl"] = list(info["reflection_axis_hkl"])
    payload = dict(hkl_list=sorted(outcome.hkl_list), **texture)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    return dict(**texture, selected_set_sha256=digest.hexdigest())


def _selection_record(case, outcomes, per_call, quadrature, histories):
    """Selection record of ``case``'s radiators from their per-radiator ``outcomes``."""
    layered = case.get("layer_radiators") is not None
    radiators = [
        (layer, radiator)
        for layer, radiator in (enumerate(case["layer_radiators"]) if layered else [(None, case)])
        if radiator is not None
    ]
    record = dict(
        model=REFLECTION_SELECTION_MODEL,
        tolerance=float(case["reflection_selection"]["tolerance"]),
        quadrature=quadrature,
        radiators=[
            dict(
                layer=layer,
                crystal=radiator["crystal"],
                cutoff_invang=outcome.cutoff_invang,
                reflections=len(outcome.hkl_list),
                reflections_per_call=per_call[layer],
                tail_fraction=outcome.tail_fraction if np.isfinite(outcome.tail_fraction) else None,
                converged=outcome.converged,
                **_selected_set_record(radiator, outcome),
                **_metric_record(outcome),
            )
            for (layer, radiator), outcome in zip(radiators, outcomes, strict=True)
        ],
    )
    if histories is not None:
        record["selection_histories"] = dict(histories)
    return record


def _pilot_scorer(mode, mass, band, evaluate, reference_evaluate, band_mass):
    """``line_density(pilot, axis)`` of :func:`select_case_reflections` for a selection mode.

    ``mass``: ``band_mass`` on the reference axis, lines never reduced, each
    pilot's mass added to ``mass[0]``. ``reference``: the bin-mean reduction on
    the reference axis. ``production``: ``evaluate``.

    Validation: reflection-yield-tolerance-selector
    """
    from ..._backend import _to_cpu

    def line_density(pilot, axis):
        if mode == "mass":
            values, pilot_mass = band_mass(pilot, axis, band)
        else:
            values = reference_evaluate(pilot, axis) if mode == "reference" else evaluate(pilot)
            pilot_mass = 0.0
        mass[0] += pilot_mass
        return np.asarray(selection_call("spectrum_to_host", _to_cpu, values), dtype=float)

    return line_density


def _selection_mode(case, histories, reference_evaluate, band_mass):
    """``(mode, reference axis, band)`` of one selection (see :func:`_pilot_scorer`).

    A reference axis exists for automatic bandwidths; it is scored on band mass
    when ``band_mass`` is given. #1326 measured a production-axis single pass
    against this and dropped it: scoring the rejected trailing shells on the
    production axis never paid for the skipped rescoring.

    Validation: reflection-yield-tolerance-selector
    """
    reference = None if reference_evaluate is None else _selection_reference_grid(case)
    if reference is None:
        prefix = histories is not None and reference_evaluate is not None
        return ("reference" if prefix else "production"), None, None
    band = axis_band_eV(reference, "bin-mean")
    return ("reference" if band_mass is None else "mass"), reference, band


@measured_selection("line_selection")
def _line_selection(
    case,
    evaluate,
    grid,
    continuum,
    reference_evaluate,
    histories,
    band_mass=None,
):
    """Pruned case, record, shell-summed spectrum and whether production rescoring is due.

    With ``band_mass`` (#1326) and an automatic bandwidth, ``band_mass(pilot,
    axis, band)`` generates the pilot's lines on the reference axis and returns
    only their exact band mass (no bin reduction), and ``evaluate`` rescores the
    selected set.
    """
    selection = case["reflection_selection"]
    quadrature = case.get("line_quadrature", "node")
    mode, reference, band = _selection_mode(case, histories, reference_evaluate, band_mass)
    separate = mode in ("reference", "mass")
    on_reference = reference is not None and separate
    selection_grid = reference if on_reference else grid
    selection_quadrature = "bin-mean" if on_reference else quadrature
    per_call = selection_call_sizes(case, selection_grid)
    mass = [0.0]
    line_density = _pilot_scorer(mode, mass, band, evaluate, reference_evaluate, band_mass)

    pruned, outcomes, spectrum = select_case_reflections(
        case,
        line_density,
        float(selection["tolerance"]),
        selection_grid,
        axis_yield_weights(selection_grid, selection_quadrature),
        quadrature=selection_quadrature,
        g_max_invang=float(selection["g_max_invang"]),
        width_invang=float(selection["shell_width_invang"]),
        max_reflections=lambda layer, _radiator: per_call[layer],
        continuum=None
        if continuum is None
        else continuum(axis_band_eV(selection_grid, selection_quadrature)),
        shell_mass=(lambda: mass[0]) if mode == "mass" else None,
    )
    record = _selection_record(case, outcomes, per_call, quadrature, histories)
    if reference is not None:
        record["reference_band_eV"] = list(band)
        record["reference_quadrature"] = "band-mass" if mode == "mass" else "bin-mean"
    return pruned, record, spectrum, separate


def selected_batch_spectrum(
    emission, batch, Ne_brem, histories: int | None = None, rows: int | None = None
):
    """Select on a reference batch, then audit and score the production batch.

    The selection scores the first ``k`` line and continuum electrons (#1281),
    where ``k`` is the smallest electron count whose segment rows reach
    ``rows`` (default :data:`SELECTION_ROWS`, #1368), at most ``histories``
    (default :data:`SELECTION_HISTORIES`); a population no larger selects on
    every history, as before. Return the spectrum, selection record and
    pruned case, which holds each radiator's ordered selected reflections.

    Validation: reflection-yield-tolerance-selector
    """
    if batch.line_screen is not None:
        from dataclasses import replace

        # The reference and full-population shell modes are both analog. Their
        # audits must not contaminate the selected production pass.
        reference = replace(batch, line_screen=None, truncation_audit=None)
        pruned, record = select_batch_reflections(
            emission, reference, Ne_brem, histories=histories, rows=rows
        )
        return roulette_selected_spectrum(pruned, batch, record), record, pruned
    return _score_selected_lines(**_batch_selection(emission, batch, Ne_brem, histories, rows))


def select_batch_reflections(
    emission,
    batch,
    Ne_brem,
    histories: int | None = None,
    parts: Callable[[], Iterable[dict]] | None = None,
    rows: int | None = None,
):
    """The pruned case and record :func:`selected_batch_spectrum` would select.

    For streamed scoring (#1281): ``batch`` needs only the rows of the selection
    prefix, and no production pass runs. With ``parts``, a callable returning
    the population's electron-ordered segment blocks, ``batch.segments`` holds
    only the scalar header (``Ne``, ``n_layers``) and every selection call
    stages and scores one block at a time and sums the blocks, so device memory
    holds one block, not the prefix. The sums are the merged population's up to
    floating-point summation order.

    Validation: reflection-yield-tolerance-selector
    """
    args = _batch_selection(emission, batch, Ne_brem, histories, rows, parts)
    pruned, record, _, _ = _line_selection(
        args["case"],
        args["evaluate"],
        args["grid"],
        args["continuum"],
        args["reference_evaluate"],
        args["histories"],
        band_mass=args["band_mass"],
    )
    return pruned, record


@measured_selection("batch_setup")
def _batch_selection(emission, batch, Ne_brem, histories, rows=None, parts=None):
    """:func:`selected_line_spectrum` arguments for an emission batch (#1281, #1368 prefix)."""
    from dataclasses import replace

    from .electron_blocks import electron_prefix, row_budget_prefix
    from .lattice_share import selection_continuum

    if batch.line_screen is not None:
        raise ValueError("reflection selection reference must not carry a line screen")
    lines = int(batch.segments["Ne"] if batch.electron_limit is None else batch.electron_limit)
    brem = lines if Ne_brem is None else int(Ne_brem)
    budget = int(SELECTION_HISTORIES if histories is None else histories)
    row_budget = int(SELECTION_ROWS if rows is None else rows)
    if budget < 1 or row_budget < 1:
        raise ValueError("selection histories and rows must be positive")
    blocks = [batch.segments] if parts is None else parts()
    budget, prefix_rows = row_budget_prefix(blocks, min(budget, max(lines, brem)), row_budget)
    n_lines, n_brem = min(lines, budget), min(brem, budget)
    sample, record, prefix = batch, None, None
    if (n_lines, n_brem) != (lines, brem):
        prefix = max(n_lines, n_brem)
        segments = batch.segments if parts is not None else electron_prefix(batch.segments, prefix)
        sample = replace(batch, segments=segments, electron_limit=n_lines)
        record = dict(lines=n_lines, continuum=n_brem, rows=prefix_rows, row_budget=row_budget)
    population = None if parts is None else StagedParts(parts, batch.segments, None)
    selected = None if parts is None else StagedParts(parts, batch.segments, prefix)
    return dict(
        case=batch.case,
        evaluate=lambda pilot: _summed_parts(
            lambda part: emission.cxr.evaluate(replace(part, case=pilot, table_cache={}), "spec"),
            batch,
            population,
        ),
        grid=batch.energy_eV,
        continuum=selection_continuum(
            batch.case, sample, n_brem if record else Ne_brem, parts=selected
        ),
        reference_evaluate=lambda pilot, axis: _summed_parts(
            lambda part: emission.cxr.evaluate(
                replace(part, case=pilot, energy_eV=axis, truncation_audit=None, table_cache={}),
                "spec",
            ),
            sample,
            selected,
        ),
        histories=record,
        band_mass=_band_evaluator(emission, sample, n_lines, parts=selected),
    )


def _summed_parts(score, batch, parts):
    """``score(batch).values``, or its sum over the staged ``parts()`` blocks."""
    from dataclasses import replace

    if parts is None:
        return score(batch).values
    total = None
    # In process, or on the workers holding the parts (#1395); summed in part order.
    for values in map_parts(
        parts, lambda segments: score(replace(batch, segments=segments)).values
    ):
        total = values if total is None else total + values
    return total


def _band_evaluator(emission, source, norm, *, parts=None):
    """``band_mass(pilot, axis, band) -> (spectrum, mass)`` of :func:`selected_line_spectrum` (#1326).

    The pilot's lines are generated on the selection sample and ``axis`` in a
    ``mass_only`` truncation audit, which adds their exact in-band mass as they
    are generated and never reduces them onto bins; the mass is read per
    electron (``norm`` is the population the spectrum is normalized by).

    With ``parts`` (streamed prefix selection, #1281), each staged block is
    scored in turn and the spectra and masses are summed; the mass is a sum
    over lines, so the per-block sum is exact.

    Validation: reflection-yield-tolerance-selector
    """
    from dataclasses import replace

    from ..._backend import _to_cpu

    def score(pilot, axis, band):
        if parts is None:
            return score_one(source, pilot, axis, band)
        values, mass = None, 0.0
        for v, m in map_parts(
            parts, lambda segments: score_one(replace(source, segments=segments), pilot, axis, band)
        ):
            values = v if values is None else values + v
            mass += m
        return values, mass

    def score_one(source, pilot, axis, band):
        audit = {"band_eV": tuple(map(float, band)), "mass_only": True}
        batch = replace(source, case=pilot, energy_eV=axis, truncation_audit=audit, table_cache={})
        values = selection_call("mass_score", emission.cxr.evaluate, batch, "spec").values
        mass = selection_call("mass_to_host", _to_cpu, audit.get("band_mass", 0.0))
        return values, float(mass) / norm

    return score


def _metric_record(outcome: ReflectionCutoff) -> dict:
    """The metric, continuum and shell table of one radiator's selection record."""
    net = outcome.background is not None
    shells = []
    for index, (u, n, y, t) in enumerate(outcome.shells):
        shell = dict(upper_invang=u, reflections=n, yield_=y, tail=t if np.isfinite(t) else None)
        if net:
            shell["share"] = outcome.shares[index]
        shells.append(shell)
    out: dict[str, object] = dict(metric="net" if net else "lines", shells=shells)
    if net:
        out["background_yield"] = outcome.background
    if (line_tail := outcome.line_tail_fraction) is not None:
        out["line_tail_tolerance"] = _AUTOMATIC_LINE_TAIL_TOLERANCE
        out["line_tail_fraction"] = line_tail if np.isfinite(line_tail) else None
    return out


_SELECTION_KEYS = frozenset({"model", "tolerance", "g_max_invang", "shell_width_invang"})


def reflection_selection_record(
    tolerance: float,
    g_max_invang: float = F0_RANGE_INVANG,
    shell_width_invang: float = DEFAULT_SHELL_WIDTH_INVANG,
) -> dict:
    """The case record of a measured selection at ``tolerance`` (validated)."""
    record = dict(
        model=REFLECTION_SELECTION_MODEL,
        tolerance=float(tolerance),
        g_max_invang=float(g_max_invang),
        shell_width_invang=float(shell_width_invang),
    )
    validate_reflection_selection(record)
    return record


def validate_reflection_selection(record, case=None) -> None:
    """Refuse a malformed record, or one ``case`` cannot score.

    The selection scores incoherent lines shell by shell, so it refuses
    coherent emission, temporal profiles, channeling and the two-beam route.
    Line roulette is experimental, fixed-count production scoring only.

    Validation: reflection-yield-tolerance-selector
    """
    if not isinstance(record, dict) or set(record) not in (
        _SELECTION_KEYS,
        _SELECTION_KEYS | {"automatic"},
    ):
        raise ValueError(f"reflection_selection must have keys {sorted(_SELECTION_KEYS)}")
    if "automatic" in record and record["automatic"] is not True:
        raise ValueError("reflection_selection automatic must be True when present")
    if record["model"] != REFLECTION_SELECTION_MODEL:
        raise ValueError(f"unknown reflection selection model {record['model']!r}")
    if not 0.0 < float(record["tolerance"]) < 1.0:
        raise ValueError("reflection_selection tolerance must lie in (0, 1)")
    if not 0.0 < float(record["g_max_invang"]) <= F0_RANGE_INVANG:
        raise ValueError(
            f"reflection_selection g_max_invang must lie in (0, {F0_RANGE_INVANG:.1f}]"
        )
    if not 0.0 < float(record["shell_width_invang"]) < float(record["g_max_invang"]):
        raise ValueError("reflection_selection shell width must lie in (0, g_max_invang)")
    if case is None:
        return
    get = case.get
    if get("line_roulette") is not None:
        if get("adaptive_precision") is not None:
            raise ValueError("reflection selection with line roulette requires fixed counts")
        if get("mosaic_mc_sampling") is not None:
            raise ValueError("reflection selection with line roulette refuses sampled mosaic")
    refused = [
        name
        for name, active in (
            ("coherent emission", get("coherent_emission")),
            ("temporal profiles", get("temporal_profile")),
            ("channeling", get("channeling") is not None),
            (
                "two-beam transition radiation",
                (get("transition_radiation") or {}).get("model") == "two-beam",
            ),
        )
        if active
    ]
    if refused:
        raise ValueError(
            "reflection_selection scores incoherent lines only; refused with " + ", ".join(refused)
        )
