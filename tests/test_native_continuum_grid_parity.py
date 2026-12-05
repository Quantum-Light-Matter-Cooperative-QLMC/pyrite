"""Same-machine bit parity for the continuum energy-grid kernels of ``pyrite._native``.

Compares every ported Rust kernel of ``pyrite._native`` (``grids_*``, the
`pyrite-core` crate) with its Python twin in `pyrite._continuum_grid` bit for
bit: `_exp_series` and the constants derived from it,
`_deterministic_geometric_nodes`, `geometric_continuum_grid` (minus the
`photon_continuum_floor_eV` lookup, which stays Python), `_join_overlapping_pairs`,
`_split_mark_nodes`, `_strictly_inside_pairs`, `refine_continuum_nodes` and the
numeric core of `refined_continuum_grid`/`automatic_continuum_grid` given the
plain mark inputs the Python lookups produce. The production grids the callers
build (`automatic_continuum_grid`/`refined_continuum_grid` for catalog media)
are compared end to end, with the marks computed in the test by
`continuum_refinement_marks` exactly as the Python callers do; those cases skip
where the pinned EPDL dataset is not installed.
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite._continuum_grid import (
    CONTINUUM_LOG_STEP,
    CONTINUUM_RATIO,
    DETECTOR_PATH_ELEMENTS,
    EDGE_KIND,
    ENDPOINT_KIND,
    MERGE_FRACTION,
    RefinementMark,
    _deterministic_geometric_nodes,
    _exp_series,
    _join_overlapping_pairs,
    _split_mark_nodes,
    _strictly_inside_pairs,
    automatic_continuum_grid,
    continuum_refinement_marks,
    geometric_continuum_grid,
    refine_continuum_nodes,
    refined_continuum_grid,
)
from pyrite._photon_continuum_floor import photon_continuum_floor_eV
from pyrite.datasets import DatasetNotFoundError
from tests.helpers.native_parity import assert_same_bits

HOPG_FLOOR = photon_continuum_floor_eV("hopg")


def _marks(marks):
    """`RefinementMark` objects as the plain tuples the native functions take."""
    return [
        (
            mark.kind,
            mark.label,
            np.asarray(mark.anchors_eV, dtype=np.float64),
            float(mark.first_eV),
            float(mark.last_eV),
            float(mark.spacing_eV),
            bool(mark.centred),
        )
        for mark in marks
    ]


def _edge_mark(label, centre, half_width, spacing, centred=True, first=None, last=None):
    return RefinementMark(
        kind=EDGE_KIND,
        label=label,
        anchors_eV=(centre - half_width, centre + half_width),
        first_eV=centre - half_width if first is None else first,
        last_eV=centre + half_width if last is None else last,
        spacing_eV=spacing,
        centred=centred,
    )


def _endpoint_mark(endpoint, spacing):
    half = 0.5 * spacing
    return RefinementMark(
        kind=ENDPOINT_KIND,
        label="bremsstrahlung tip",
        anchors_eV=(endpoint - half, endpoint + half),
        first_eV=endpoint - half,
        last_eV=endpoint - half,
        spacing_eV=spacing,
        centred=True,
    )


def _raises(fn, *args, **kwargs):
    """The `(type name, message)` a call raises."""
    with pytest.raises(Exception) as excinfo:  # noqa: BLE001 - both sides raise
        fn(*args, **kwargs)
    return type(excinfo.value).__name__, str(excinfo.value)


# --- _exp_series and the constants ------------------------------------------


def test_exp_series_parity():
    rng = np.random.default_rng(610)
    step = CONTINUUM_LOG_STEP
    xs = np.concatenate(
        (
            [0.0, -0.0, np.nextafter(0.0, np.inf), np.nextafter(0.0, -np.inf)],
            np.nextafter([step, -step], np.inf),
            np.nextafter([step, -step], -np.inf),
            [step, -step, 1.0, -1.0, np.nan, np.inf, -np.inf],
            rng.uniform(-8.0, 8.0, 400),
            10.0 ** rng.uniform(-10.0, 3.0, 300),
        )
    )
    for x in xs:
        for terms in (0, 1, 2, 3, 7, 13, 14, 15, 30, 64, -2):
            assert_same_bits(
                _native.grids_exp_series(float(x), terms), _exp_series(float(x), terms)
            )


def test_constants_parity():
    assert_same_bits(_native.grids_CONTINUUM_LOG_STEP, CONTINUUM_LOG_STEP)
    assert_same_bits(_native.grids_CONTINUUM_RATIO, CONTINUUM_RATIO)
    assert_same_bits(_native.grids_MERGE_FRACTION, MERGE_FRACTION)


# --- _deterministic_geometric_nodes ------------------------------------------


def test_deterministic_geometric_nodes_parity():
    rng = np.random.default_rng(611)
    ratios = [CONTINUUM_RATIO, _exp_series(0.01), _exp_series(0.0001), 1.5, 2.0]
    cases = []
    for floor in (1.0, HOPG_FLOOR, 1.0e-3, 1.0e5):
        for ratio in ratios:
            # A stop exactly on a lattice node, and one ulp either side.
            node = floor
            for _ in range(37):
                node *= ratio
            for stop in (
                node,
                np.nextafter(node, np.inf),
                np.nextafter(node, -np.inf),
                floor * ratio,
                floor * ratio * ratio * ratio,
                29_000.0,
                1.0e7,
            ):
                if stop > floor:
                    cases.append((floor, stop, ratio))
    for _ in range(80):
        floor = 10.0 ** rng.uniform(-2.0, 5.0)
        ratio = _exp_series(10.0 ** rng.uniform(-4.0, -0.3))
        stop = floor * 10.0 ** rng.uniform(0.01, 4.0)
        cases.append((floor, stop, ratio))
    for floor, stop, ratio in cases:
        assert_same_bits(
            _native.grids_deterministic_geometric_nodes(floor, stop, ratio),
            _deterministic_geometric_nodes(floor, stop, ratio),
        )


# --- geometric_continuum_grid (np.geomspace core) -----------------------------


def test_geometric_continuum_grid_parity():
    for floor in (HOPG_FLOOR, 100.0, 1234.5, 29_000.0):
        stops = [floor * 1.5, floor * 10.0, 29_000.0, 1.0e6, np.nextafter(floor * 7.0, np.inf)]
        stops = [stop for stop in stops if stop > floor]
        if floor >= 29_000.0:
            stops = [floor * 2.0, 1.0e6]
        for stop in stops:
            for num in (2, 3, 5, 17, 513, 2049):
                py_grid = geometric_continuum_grid("hopg", stop, num, floor_eV=floor)
                native_grid = _native.grids_geometric_continuum_grid(floor, stop, num)
                assert_same_bits(native_grid, py_grid)


def test_geometric_continuum_grid_errors_match_python():
    floor = 100.0
    for stop, num in ((50.0, 4), (np.inf, 4), (100.0, 4), (np.nan, 4)):
        assert _raises(geometric_continuum_grid, "hopg", stop, num, floor_eV=floor) == _raises(
            _native.grids_geometric_continuum_grid, floor, stop, num
        )
    for num in (1, 1.5, 2.5, 0, -3):
        assert _raises(geometric_continuum_grid, "hopg", 200.0, num, floor_eV=floor) == _raises(
            _native.grids_geometric_continuum_grid, floor, 200.0, num
        )
    for num in (np.nan, np.inf, -np.inf):
        assert _raises(geometric_continuum_grid, "hopg", 200.0, num, floor_eV=floor) == _raises(
            _native.grids_geometric_continuum_grid, floor, 200.0, num
        )
    assert _raises(geometric_continuum_grid, "hopg", 200.0, 4, floor_eV=np.nan) == _raises(
        _native.grids_geometric_continuum_grid, np.nan, 200.0, 4
    )


def test_baseline_log_step_parity():
    for stop, num in ((29_000.0, 2049), (250.0, 64), (1.0e6, 33)):
        baseline = geometric_continuum_grid("hopg", stop, num)
        log_step = float(np.log(float(baseline[-1]) / float(baseline[0])) / (baseline.size - 1))
        assert_same_bits(_native.grids_baseline_log_step(baseline), log_step)


# --- mark-level kernels: join / split / strictly-inside -----------------------


def _mark_scenarios(lo, hi):
    """Mark sets reaching every branch of the join/split/refine kernels."""
    mid = 0.5 * (lo + hi)
    return [
        # One centred pair, interior.
        [_edge_mark("A", 1000.0, 5.0, 2.0)],
        # Two overlapping centred pairs (Pt M4 four eV below Au M5 shaped).
        [_edge_mark("B1", 1000.0, 5.0, 10.0), _edge_mark("B2", 1004.0, 5.0, 10.0)],
        # Touching pairs: the second pair's low anchor equals the first's high.
        [_edge_mark("C1", 1000.0, 10.0, 10.0), _edge_mark("C2", 1020.0, 10.0, 10.0)],
        # Two features within the merge tolerance of each other (shared pair).
        [_edge_mark("D1", 1000.0, 5.0, 10.0), _edge_mark("D2", 1000.1, 5.0, 10.0)],
        # A chain of three overlapping centred pairs.
        [
            _edge_mark("E1", 1000.0, 5.0, 10.0),
            _edge_mark("E2", 1008.0, 5.0, 10.0),
            _edge_mark("E3", 1016.0, 5.0, 10.0),
        ],
        # A non-centred (Chantler) pair beside a centred one.
        [
            _edge_mark("F1", 1000.0, 5.0, 2.0),
            RefinementMark(
                kind=EDGE_KIND,
                label="F2 chantler",
                anchors_eV=(2000.0, 2002.0),
                first_eV=1999.0,
                last_eV=2003.0,
                spacing_eV=0.25,
                centred=False,
            ),
        ],
        # Marks at and straddling the band ends.
        [
            _edge_mark("G1", lo + 2.0, 2.0, 1.0),
            _edge_mark("G2", hi - 2.0, 2.0, 1.0),
            _edge_mark("G3", lo + 5.0, 5.0, 1.0, first=lo - 5.0, last=lo + 15.0),
        ],
        # Anchors outside the band, samples inside.
        [
            RefinementMark(
                kind=EDGE_KIND,
                label="H1",
                anchors_eV=(lo - 10.0, lo - 5.0),
                first_eV=lo + 1.0,
                last_eV=lo + 50.0,
                spacing_eV=1.0,
                centred=False,
            )
        ],
        # Anchors only (last <= first), and an endpoint mark.
        [
            RefinementMark(
                kind=ENDPOINT_KIND,
                label="I1",
                anchors_eV=(5000.0, 5000.5),
                first_eV=5000.5,
                last_eV=5000.0,
                spacing_eV=1.0,
                centred=True,
            ),
            _endpoint_mark(20_000.0, 20_000.0 * CONTINUUM_LOG_STEP),
        ],
        # Several marks of every kind at once.
        [
            _edge_mark("J1", 500.0, 2.0, 0.5),
            _edge_mark("J2", 504.0, 2.0, 8.0),
            RefinementMark(
                kind=EDGE_KIND,
                label="J3 chantler",
                anchors_eV=(mid - 1.0, mid + 1.0),
                first_eV=mid - 20.0,
                last_eV=mid + 20.0,
                spacing_eV=0.1,
                centred=False,
            ),
            _endpoint_mark(25_000.0, 25_000.0 * CONTINUUM_LOG_STEP),
        ],
    ]


def _check_join(marks, lo, hi):
    py_result, py_joined = _join_overlapping_pairs(marks, lo, hi)
    native_anchors, native_joined = _native.grids_join_overlapping_pairs(_marks(marks), lo, hi)
    assert native_joined == py_joined
    assert len(native_anchors) == len(py_result)
    for py_mark, native_anchors_eV in zip(py_result, native_anchors, strict=True):
        assert_same_bits(native_anchors_eV, np.asarray(py_mark.anchors_eV, dtype=np.float64))


def _check_split(marks, lo, hi):
    py_parts = _split_mark_nodes(marks, lo, hi)
    native_parts = _native.grids_split_mark_nodes(_marks(marks), lo, hi)
    assert len(native_parts) == 5
    for py_part, native_part in zip(py_parts, native_parts, strict=True):
        assert_same_bits(native_part, py_part)


def _check_refine(baseline, marks):
    py_nodes, py_summary = refine_continuum_nodes(baseline, marks)
    native_nodes, native_summary = _native.grids_refine_continuum_nodes(
        np.asarray(baseline, dtype=np.float64), _marks(marks)
    )
    assert_same_bits(native_nodes, py_nodes)
    assert native_summary == py_summary


def test_join_split_refine_parity():
    lo, hi = HOPG_FLOOR, 29_000.0
    baselines = [
        np.geomspace(lo, hi, 257),
        np.array([lo, lo + 1.0, 1000.0, 1000.5, 5000.0, hi]),
    ]
    for marks in _mark_scenarios(lo, hi):
        _check_join(marks, lo, hi)
        _check_split(marks, lo, hi)
        for baseline in baselines:
            _check_refine(baseline, marks)


def test_join_split_refine_randomized_parity():
    """Random marks over one baseline: every branch, compared bit for bit."""
    rng = np.random.default_rng(777)
    lo, hi = HOPG_FLOOR, 60_000.0
    baseline = np.geomspace(lo, hi, 1001)
    for trial in range(120):
        marks = []
        for j in range(int(rng.integers(0, 6))):
            centre = float(rng.uniform(lo + 1.0, hi - 1.0))
            half = float(10.0 ** rng.uniform(-1.0, 1.5))
            spacing = float(10.0 ** rng.uniform(-2.0, 1.5))
            span = spacing * float(rng.integers(1, 40))
            kind = EDGE_KIND if rng.random() < 0.7 else ENDPOINT_KIND
            marks.append(
                RefinementMark(
                    kind=kind,
                    label=f"m{trial}-{j}",
                    anchors_eV=(centre - half, centre + half),
                    first_eV=centre - half - span,
                    last_eV=centre + half + span,
                    spacing_eV=spacing,
                    centred=bool(rng.random() < 0.7),
                )
            )
        _check_join(marks, lo, hi)
        _check_split(marks, lo, hi)
        _check_refine(baseline, marks)


def test_refine_without_marks_returns_baseline_and_two_key_summary():
    baseline = np.geomspace(HOPG_FLOOR, 29_000.0, 129)
    py_nodes, py_summary = refine_continuum_nodes(baseline, [])
    native_nodes, native_summary = _native.grids_refine_continuum_nodes(baseline, [])
    assert_same_bits(native_nodes, py_nodes)
    assert py_summary == {"baseline_nodes": int(baseline.size), "added_nodes": 0}
    assert native_summary == py_summary


def test_refine_baseline_reports_mark_count():
    lo, hi = HOPG_FLOOR, 29_000.0
    baseline = np.geomspace(lo, hi, 257)
    marks = _mark_scenarios(lo, hi)[1]
    py_nodes, py_cost = refine_continuum_nodes(baseline, marks)
    native_nodes, native_summary = _native.grids_refine_baseline(baseline, _marks(marks))
    assert_same_bits(native_nodes, py_nodes)
    assert native_summary == {**py_cost, "marks": len(marks)}


def test_refine_rejects_bad_baselines_like_python():
    for baseline in ([1.0], [1.0, 1.0], [1.0, np.nan], [3.0, 2.0], [1.0, np.inf]):
        array = np.asarray(baseline, dtype=np.float64)
        assert _raises(refine_continuum_nodes, array, []) == _raises(
            _native.grids_refine_continuum_nodes, array, []
        )


def test_strictly_inside_pairs_parity():
    rng = np.random.default_rng(612)
    pairs = np.array([[1000.0, 1010.0], [1004.0, 1020.0], [5000.0, 5000.5]])
    values = np.concatenate(
        ([999.0, 1000.0, 1005.0, 1010.0, 1010.5, 5000.25, 6000.0], rng.uniform(900.0, 6100.0, 200))
    )
    assert np.array_equal(
        _native.grids_strictly_inside_pairs(values, pairs), _strictly_inside_pairs(values, pairs)
    )
    empty_pairs = np.empty((0, 2), dtype=np.float64)
    assert np.array_equal(
        _native.grids_strictly_inside_pairs(values, empty_pairs),
        _strictly_inside_pairs(values, empty_pairs),
    )
    assert np.array_equal(
        _native.grids_strictly_inside_pairs(np.empty(0), pairs),
        _strictly_inside_pairs(np.empty(0), pairs),
    )


# --- full grids: refined_continuum_grid / automatic_continuum_grid cores ------


def _synthetic_marks(lo, hi, endpoint=None, local_spacing=None):
    marks = [
        _edge_mark("synthetic edge", 0.25 * (lo + hi), 3.0, 1.0),
        _edge_mark("synthetic edge 2", 0.25 * (lo + hi) + 4.0, 3.0, 8.0),
        RefinementMark(
            kind=EDGE_KIND,
            label="synthetic chantler",
            anchors_eV=(0.6 * (lo + hi), 0.6 * (lo + hi) + 2.0),
            first_eV=0.6 * (lo + hi) - 10.0,
            last_eV=0.6 * (lo + hi) + 12.0,
            spacing_eV=0.5,
            centred=False,
        ),
    ]
    if endpoint is not None and local_spacing is not None and lo < endpoint < hi:
        marks.append(_endpoint_mark(endpoint, local_spacing))
    return marks


def test_refined_continuum_grid_parity():
    for stop, num, endpoint in (
        (29_000.0, 2049, None),
        (40_000.0, 513, 30_000.0),
        (250.0, 64, 200.0),
    ):
        baseline = geometric_continuum_grid("hopg", stop, num)
        floor = float(baseline[0])
        log_step = float(np.log(float(baseline[-1]) / float(baseline[0])) / (baseline.size - 1))
        marks = _synthetic_marks(floor, float(baseline[-1]), endpoint, None)
        if endpoint is not None:
            marks = _synthetic_marks(
                floor, float(baseline[-1]), endpoint, float(endpoint) * log_step
            )
        py_nodes, py_cost = refine_continuum_nodes(baseline, marks)
        native_nodes, native_summary = _native.grids_refined_continuum_grid(
            floor, stop, num, _marks(marks), return_summary=True
        )
        assert_same_bits(native_nodes, py_nodes)
        assert native_summary == {**py_cost, "marks": len(marks)}
        assert_same_bits(
            _native.grids_refined_continuum_grid(floor, stop, num, _marks(marks)), py_nodes
        )


def test_automatic_continuum_grid_parity():
    for endpoint, step in (
        (30_000.0, CONTINUUM_LOG_STEP),
        (190_000.0, CONTINUUM_LOG_STEP),
        (50_000.0, 0.01),
        (10_000.0, 0.001),
    ):
        ratio = CONTINUUM_RATIO if step == CONTINUUM_LOG_STEP else _exp_series(step)
        stop = endpoint * ratio
        if stop <= HOPG_FLOOR:
            continue
        baseline = _deterministic_geometric_nodes(HOPG_FLOOR, stop, ratio)
        marks = _synthetic_marks(HOPG_FLOOR, stop, endpoint, float(endpoint) * step)
        py_nodes, _ = refine_continuum_nodes(baseline, marks)
        native_nodes = _native.grids_automatic_continuum_grid(
            HOPG_FLOOR, endpoint, step, _marks(marks)
        )
        assert_same_bits(native_nodes, py_nodes)


def test_automatic_continuum_grid_errors_match_python():
    for endpoint, step in (
        (-1.0, CONTINUUM_LOG_STEP),
        (0.0, CONTINUUM_LOG_STEP),
        (np.nan, 0.0025),
        (30_000.0, 0.0),
        (30_000.0, -1.0),
        (30_000.0, np.inf),
        (1.0, CONTINUUM_LOG_STEP),
    ):
        assert _raises(
            automatic_continuum_grid, "hopg", endpoint, floor_eV=HOPG_FLOOR, log_step=step
        ) == _raises(_native.grids_automatic_continuum_grid, HOPG_FLOOR, endpoint, step, [])


# --- the production grids the callers build -----------------------------------


def _production_marks(material, floor, stop, endpoint, local_spacing, stack_media):
    marks, _summary = continuum_refinement_marks(
        material,
        floor,
        stop,
        endpoint_eV=endpoint,
        path_elements=DETECTOR_PATH_ELEMENTS,
        local_spacing_eV=local_spacing,
        stack_media=stack_media,
    )
    return marks


def test_automatic_continuum_grid_production_cases():
    cases = [
        ("hopg", 30.0e3, ()),
        ("hopg", 190.0e3, ()),
        ("mos2", 30.0e3, ("silicon",)),
        ("wse2", 29.0e3, ()),
    ]
    for material, endpoint, stack_media in cases:
        try:
            floor = max(photon_continuum_floor_eV(m) for m in (material, *stack_media))
            stop = endpoint * CONTINUUM_RATIO
            marks = _production_marks(
                material, floor, stop, endpoint, endpoint * CONTINUUM_LOG_STEP, stack_media
            )
        except DatasetNotFoundError:
            pytest.skip("pinned EPDL dataset is not installed")
        py_grid = automatic_continuum_grid(material, endpoint, stack_media=stack_media)
        native_grid = _native.grids_automatic_continuum_grid(
            floor, endpoint, CONTINUUM_LOG_STEP, _marks(marks)
        )
        assert_same_bits(native_grid, py_grid)


def test_refined_continuum_grid_production_cases():
    cases = [
        ("hopg", 29_000.0, 2049, None),
        ("hopg", 40_000.0, 2049, 30_000.0),
        ("wse2", 29_000.0, 513, 20_000.0),
    ]
    for material, stop, num, endpoint in cases:
        try:
            baseline = geometric_continuum_grid(material, stop, num)
            log_step = float(np.log(float(baseline[-1]) / float(baseline[0])) / (baseline.size - 1))
            marks = _production_marks(
                material,
                float(baseline[0]),
                float(baseline[-1]),
                endpoint,
                None if endpoint is None else float(endpoint) * log_step,
                (),
            )
        except DatasetNotFoundError:
            pytest.skip("pinned EPDL dataset is not installed")
        py_grid, py_summary = refined_continuum_grid(
            material, stop, num, endpoint_eV=endpoint, return_summary=True
        )
        native_grid, native_summary = _native.grids_refined_continuum_grid(
            float(baseline[0]), stop, num, _marks(marks), return_summary=True
        )
        assert_same_bits(native_grid, py_grid)
        for key in (
            "baseline_nodes",
            "added_nodes",
            "displaced_baseline_nodes",
            "mark_nodes",
            "joined_anchor_pairs",
            "split_anchor_pairs",
            "marks",
        ):
            assert native_summary[key] == py_summary[key], key


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)
