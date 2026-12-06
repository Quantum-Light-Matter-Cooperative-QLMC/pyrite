"""BremsLib ``k/T1`` sub-nodes between the library's 0 and 0.1 nodes.

The pinned values are BremsLib v2.0.8 rows for lithium and the output of the
library's own interpolation program (``Interpolate_DCS`` v1.0.7, Linux build,
default parameters, ``Z=3``) at the sub-nodes, so the scheme is anchored to
the program rather than re-derived from it.

Validation: bremslib-electron-electron
"""

import os
import warnings
from functools import cache, partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite import _bremslib_reduced_energy as refinement
from pyrite._bremslib_reduced_energy import (
    SMALL_REDUCED_ENERGY_NODES,
    _repair_born,
    refine_reduced_energy,
)
from pyrite._bremslib_table import prepare_bremslib_table, top_reduced_energy
from pyrite._native_cpu import load_native_cpu
from pyrite._physics_fallback import PhysicsFallbackWarning
from pyrite.xsgen._errors import TableNotFoundError
from pyrite.xsgen.bremslib import tables
from tests.helpers.bremslib import extend_synthetic_arrays, synthetic_bremslib_arrays

NOMINAL = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 1.0])

#: ``SDCS_3.txt`` scaled SDCS (mb) at ``T1`` = 0.5 and 1 MeV.
LI_SDCS = {
    0.5: [
        *(20.0460176585, 13.3901847611, 10.1536816257, 7.9998443808, 6.3954585831),
        *(5.1189283485, 4.056176832, 3.1374419696, 2.3091876511, 1.5048898021),
        *(1.0591781784, 0.7863080413, 0.3639802507),
    ],
    1.0: [
        *(17.541176247, 11.757324574, 8.917003765, 6.9944427832, 5.5568293776),
        *(4.4182102379, 3.47586383, 2.6651531228, 1.9357689904, 1.2290240927),
        *(0.8409780229, 0.6058857477, 0.2101696687),
    ],
}

#: ``SDCS_Born_3.txt`` at ``T1`` = 1 MeV, on its 20 ``k/T1`` values.
BORN_K = np.array(
    [0.0, 1e-4, 2.8e-4, 6.3e-4, 1.25e-3, 2.4e-3, 4.6e-3, 8.5e-3, 1.58e-2, 2.9e-2, 5.4e-2]
    + [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
)
LI_BORN_1MEV = [
    *(17.4598816835, 17.4577890988, 17.4499833765, 17.4257724122, 17.3721263126),
    *(17.2618221907, 17.040987712, 16.6590366502, 16.0221319145, 15.0720633496),
    *(13.650680515, 11.6895516665, 8.8493278832, 6.9341250166, 5.5041350059),
    *(4.3724723001, 3.4370312833, 2.6338106468, 1.9130730265, 1.2163342761),
]

#: Interpolate_DCS scaled SDCS (mb) at the sub-nodes 0.004, 0.01, 0.02, 0.035, 0.06.
INTERPOLATE_DCS = {
    0.5: [19.610788, 18.994055, 18.056917, 16.842858, 15.239932],
    1.0: [17.180968, 16.596642, 15.770046, 14.765766, 13.423354],
}


def _refine(t1_MeV, sdcs, born=None, **kwargs):
    t1 = np.asarray(t1_MeV, dtype=float)
    sdcs = np.atleast_2d(np.asarray(sdcs, dtype=float))
    reduced = np.broadcast_to(NOMINAL, sdcs.shape).copy()
    reduced[:, -1] = top_reduced_energy(t1)
    shape = np.ones((*sdcs.shape, 3))
    return refine_reduced_energy(t1, reduced, sdcs, shape, born, **kwargs)


def _born(values=LI_BORN_1MEV, t1_MeV=1.0):
    return {
        "born_t1_MeV": np.array([t1_MeV]),
        "born_k_over_t1": BORN_K,
        "born_sdcs_mb": np.atleast_2d(values),
    }


def test_below_one_mev_sub_nodes_follow_the_library_sdcs_spline():
    sdcs, _ = _refine([0.5], LI_SDCS[0.5])
    np.testing.assert_allclose(sdcs[0, 1:6], INTERPOLATE_DCS[0.5], rtol=3e-4)
    # Linear interpolation, the previous scheme, sits 5.6 % high at 0.06.
    linear = np.interp(SMALL_REDUCED_ENERGY_NODES, NOMINAL[:2], LI_SDCS[0.5][:2])
    assert linear[-1] / INTERPOLATE_DCS[0.5][-1] - 1.0 > 0.05


def test_above_one_mev_sub_nodes_follow_the_born_ratio_spline():
    sdcs, _ = _refine([1.0], LI_SDCS[1.0], _born())
    np.testing.assert_allclose(sdcs[0, 1:6], INTERPOLATE_DCS[1.0], rtol=3e-4)


def test_library_nodes_are_kept_and_the_sub_nodes_inserted_after_the_first():
    sdcs, shape = _refine([1.0], LI_SDCS[1.0], _born())
    assert sdcs.shape == (1, 18) and shape.shape == (1, 18, 3)
    np.testing.assert_array_equal(sdcs[0, [0, *range(6, 18)]], LI_SDCS[1.0])


def test_below_thirty_kev_the_library_scheme_is_linear():
    curved = np.array(LI_SDCS[0.5])
    sdcs, _ = _refine([0.02], curved)
    w = np.asarray(SMALL_REDUCED_ENERGY_NODES) / 0.1
    np.testing.assert_allclose(sdcs[0, 1:6], (1 - w) * curved[0] + w * curved[1], rtol=1e-15)


def test_a_linear_cross_section_is_reproduced_exactly():
    """Both fits contain straight lines, and the node anchoring keeps them."""
    line = 10.0 * (1.0 - 0.5 * NOMINAL)
    plain, _ = _refine([0.5], line)
    born, _ = _refine([1.0], line, _born())
    expected = 10.0 * (1.0 - 0.5 * np.asarray(SMALL_REDUCED_ENERGY_NODES))
    np.testing.assert_allclose(plain[0, 1:6], expected, rtol=1e-12)
    # The Born ratio is not linear, so only the anchored nodes are exact here.
    np.testing.assert_allclose(born[0, [0, 6]], line[:2], rtol=1e-15)


def test_sub_node_shapes_mix_their_neighbours_linearly():
    t1 = np.array([0.5])
    sdcs = np.atleast_2d(LI_SDCS[0.5])
    reduced = np.broadcast_to(NOMINAL, sdcs.shape).copy()
    shape = np.zeros((1, 13, 2))
    shape[0, :, 0] = 1.0
    shape[0, 1:, 0] = 0.0
    shape[0, 1:, 1] = 1.0
    _, refined = refine_reduced_energy(t1, reduced, sdcs, shape)
    w = np.asarray(SMALL_REDUCED_ENERGY_NODES) / 0.1
    np.testing.assert_allclose(refined[0, 1:6], np.c_[1 - w, w], rtol=1e-15)


def test_a_non_positive_born_value_is_interpolated_in_ln_t1():
    """BremsLib v2.0.8 has a zero Born SDCS at Z = 5, T1 = 3 MeV, k/T1 = 0.0046.

    Interpolate_DCS drops it from that column's not-a-knot ``ln B``-``ln T1``
    spline. A power law in ``T1`` is a straight line there, so the repair
    reproduces the removed value and the sub-nodes match the intact table.
    """
    t1 = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
    power = (t1 / 1.0)[:, None] ** np.linspace(-0.3, 0.2, BORN_K.size)
    intact = np.asarray(LI_BORN_1MEV) * power
    broken = intact.copy()
    broken[3, 6] = 0.0
    table = {"born_t1_MeV": t1, "born_k_over_t1": BORN_K}
    rows = np.tile(LI_SDCS[1.0], (t1.size, 1))
    expected, _ = _refine(t1, rows, {**table, "born_sdcs_mb": intact})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        repaired, _ = _refine(t1, rows, {**table, "born_sdcs_mb": broken})
    np.testing.assert_allclose(repaired, expected, rtol=1e-13)


def _born_column_table(column):
    t1 = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 5.0])[: column.size]
    values = np.tile(LI_BORN_1MEV, (t1.size, 1))
    values[:, 6] = column
    return {"born_t1_MeV": t1, "born_k_over_t1": BORN_K, "born_sdcs_mb": values}


def test_the_born_repair_reproduces_a_cubic_in_ln_t1():
    """A not-a-knot spline through four or more points reproduces a cubic.

    The curve is not a straight line in ``ln T1``, so linear interpolation
    or another end condition would miss the removed value.
    """
    u = np.log([1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
    expected = 17.0 * np.exp(0.1 * u - 0.3 * u**2 + 0.2 * u**3)
    broken = expected.copy()
    broken[2] = 0.0
    repaired = _repair_born(_born_column_table(broken))["born_sdcs_mb"][:, 6]
    np.testing.assert_allclose(repaired, expected, rtol=1e-13)


def test_the_born_repair_is_linear_in_ln_t1_between_two_valid_rows():
    broken = np.array([16.0, 0.0, 15.0])
    repaired = _repair_born(_born_column_table(broken))["born_sdcs_mb"][1, 6]
    w = np.log(1.5) / np.log(2.0)
    assert repaired == pytest.approx(np.exp((1 - w) * np.log(16.0) + w * np.log(15.0)), rel=1e-13)


@pytest.mark.parametrize("index", [0, 5])
def test_a_born_value_at_a_column_end_is_not_extrapolated(index):
    column = np.linspace(16.0, 15.0, 6)
    column[index] = 0.0
    table = _born_column_table(column)
    assert _repair_born(table)["born_sdcs_mb"][index, 6] == 0.0
    t1 = table["born_t1_MeV"][index]
    with pytest.warns(PhysicsFallbackWarning, match=f"T1 = {t1:g} MeV"):
        _refine([t1], LI_SDCS[1.0], table)


def test_an_unrepairable_born_value_falls_back_to_the_sdcs_spline_with_a_warning():
    """With no other ``T1`` row in its column the zero cannot be interpolated."""
    broken = np.array(LI_BORN_1MEV)
    broken[6] = 0.0
    with pytest.warns(PhysicsFallbackWarning, match="T1 = 1 MeV"):
        guarded, _ = _refine([1.0], LI_SDCS[1.0], _born(broken))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain, _ = _refine([1.0], LI_SDCS[1.0])
    np.testing.assert_array_equal(guarded, plain)
    # The plain spline stays within 1.5 % of the Born-ratio scheme here.
    np.testing.assert_allclose(plain[0, 1:6], INTERPOLATE_DCS[1.0], rtol=1.5e-2)


@pytest.fixture
def native():
    if os.environ.get("PYRITE_REQUIRE_FERRITE_BREMSLIB_SPLINE") != "1":
        pytest.importorskip("_pyrite_ferrite")
    return load_native_cpu(force=True)


def test_default_refinement_does_not_load_ferrite(monkeypatch):
    def unexpected_load(**kwargs):
        pytest.fail("default refinement must skip the native loader")

    monkeypatch.setattr(refinement, "load_native_cpu", unexpected_load)
    _refine([0.5], LI_SDCS[0.5])


def test_forced_refinement_rejects_a_wheel_without_the_kernel(monkeypatch):
    monkeypatch.setattr(refinement, "load_native_cpu", lambda **kwargs: SimpleNamespace())
    with pytest.raises(RuntimeError, match="wheel with spline kernels"):
        _refine([0.5], LI_SDCS[0.5], _force_native=True)


def test_ferrite_refinement_branches_and_original_nodes(native, monkeypatch):
    kernel = native.bremslib_sub_nodes
    calls = []

    def track(x, y, inserted, born):
        calls.append(born is not None)
        return kernel(x, y, inserted, born)

    monkeypatch.setattr(native, "bremslib_sub_nodes", track)
    t1 = [0.02, 0.03, 0.5, 0.999, 1.0, 1.5, 2.0, 3.0]
    rows = np.array([LI_SDCS[0.5]] * 4 + [LI_SDCS[1.0]] * 4)
    born = _born_column_table(np.array([17.0, 0.0, 16.0, 0.0]))
    with pytest.warns(PhysicsFallbackWarning, match="T1 = 3 MeV"):
        expected, shape_expected = _refine(t1, rows, born)
    with pytest.warns(PhysicsFallbackWarning, match="T1 = 3 MeV"):
        actual, shape_actual = _refine(t1, rows, born, _force_native=True)

    assert calls == [False, False, False, True, True, True, False]
    assert actual[0].tobytes() == expected[0].tobytes()
    assert actual[:, [0, *range(6, 18)]].tobytes() == rows.tobytes()
    assert shape_actual.tobytes() == shape_expected.tobytes()
    # Different QR arithmetic may round differently. Allow 450 eps relative
    # for the short spline fits and their endpoint residual correction.
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)


def test_ferrite_fresh_table_staging(native, monkeypatch):
    t1 = np.array([0.02, 0.03, 0.5, 1.0, 1.5, 2.0, 3.0, 30.0])
    arrays = synthetic_bremslib_arrays(t1, theta_step_deg=0.5)
    arrays["sdcs_mb"][:7] = [LI_SDCS[0.5]] * 3 + [LI_SDCS[1.0]] * 4
    born = _born_column_table(np.array([17.0, 16.5, 16.0, 0.0, 15.0, 14.0]))
    arrays = extend_synthetic_arrays({**arrays, **born}, [45.0, 100.0])
    expected = prepare_bremslib_table(arrays, atomic_number=5, key="test", digest="test")
    monkeypatch.setattr(
        refinement, "refine_reduced_energy", partial(refine_reduced_energy, _force_native=True)
    )
    actual = prepare_bremslib_table(arrays, atomic_number=5, key="test", digest="test")
    assert (actual.atomic_number, actual.key, actual.digest) == (5, "test", "test")
    for name in (
        "incident_energy_keV",
        "nominal_reduced_energy",
        "top_reduced_energy",
        "theta_rad",
    ):
        assert getattr(actual, name).tobytes() == getattr(expected, name).tobytes()
    for name in ("scaled_sdcs_mb", "scaled_ddcs_mb_sr"):
        np.testing.assert_allclose(
            getattr(actual, name), getattr(expected, name), rtol=1e-13, atol=0
        )


@pytest.mark.skipif(os.name != "posix", reason="POSIX prepared BremsLib cache")
@pytest.mark.slow
def test_ferrite_released_si_table_and_prepared_cache(native, monkeypatch, tmp_path):
    try:
        raw = tables.resolve_element_table(14)
    except TableNotFoundError:
        if os.environ.get("PYRITE_REQUIRE_FERRITE_BREMSLIB_SPLINE") == "1":
            raise
        pytest.skip("pinned Si BremsLib table is absent")

    # Isolate both cache layers so the native build cannot reuse a SciPy table.
    prepared = cache(tables._prepared.__wrapped__)
    monkeypatch.setattr(tables, "_prepared", prepared)
    monkeypatch.setenv("PYRITE_PREPARED_BREMSLIB_CACHE", str(tmp_path / "scipy"))
    expected = tables.load_bremsstrahlung_tables(["Si"])["Si"]

    kernel = native.bremslib_sub_nodes
    calls = []

    def track(x, y, inserted, born):
        calls.append(born is not None)
        return kernel(x, y, inserted, born)

    monkeypatch.setattr(native, "bremslib_sub_nodes", track)
    monkeypatch.setattr(
        refinement, "refine_reduced_energy", partial(refine_reduced_energy, _force_native=True)
    )
    monkeypatch.setenv("PYRITE_PREPARED_BREMSLIB_CACHE", str(tmp_path / "ferrite"))
    actual = tables.load_bremsstrahlung_tables(["Si"])["Si"]
    assert any(calls) and not all(calls)  # Both the Born-ratio and SDCS-only fits ran.
    assert actual.atomic_number == expected.atomic_number == 14
    identity = {raw.key: raw.digest}
    assert (
        tables.table_identity({"Si": actual}) == tables.table_identity({"Si": expected}) == identity
    )

    def unexpected_refinement(*args, **kwargs):
        pytest.fail("warm prepared table load must bypass the spline")

    monkeypatch.setattr(refinement, "refine_reduced_energy", unexpected_refinement)
    assert tables.load_bremsstrahlung_tables(["Si"])["Si"] is actual
    prepared.cache_clear()
    reloaded = tables.load_bremsstrahlung_tables(["Si"])["Si"]
    assert isinstance(reloaded.scaled_ddcs_mb_sr, np.memmap)
    assert not reloaded.scaled_ddcs_mb_sr.flags.writeable

    for field in (
        "incident_energy_keV",
        "nominal_reduced_energy",
        "top_reduced_energy",
        "theta_rad",
    ):
        assert getattr(actual, field).tobytes() == getattr(expected, field).tobytes()
    original = [0, *range(6, 18)]
    for field in ("scaled_sdcs_mb", "scaled_ddcs_mb_sr"):
        got, reference = getattr(actual, field), getattr(expected, field)
        np.testing.assert_array_equal(getattr(reloaded, field).view(np.uint64), got.view(np.uint64))
        assert got[:, original].tobytes() == reference[:, original].tobytes()
        # Only the inserted nodes can differ. Carry the short-QR relative budget
        # through the common positive incident-energy interpolation and scaling.
        np.testing.assert_allclose(got[:, 1:6], reference[:, 1:6], rtol=1e-13, atol=0.0)


def test_ferrite_archived_boron_rows(native):
    # Ferrite 56dc57a captured these staged rows from Andrius Poškus's BremsLib v2.0.8
    # (doi:10.17632/6zfsc9xsz8.9, CC BY 4.0; see THIRD-PARTY-NOTICES.md).
    # Five staging rows include the 3 MeV Born zero and a 50 MeV extension.
    fixture = Path(__file__).parents[2] / "data/xsgen/bremslib-z5-refinement.npz"
    with np.load(fixture) as arrays:
        born = {name: arrays[name] for name in arrays.files if name.startswith("born_")}
        args = (arrays["t1_MeV"], arrays["reduced"], arrays["sdcs"], arrays["shape"], born)
    assert born["born_sdcs_mb"][2, 6] == 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected, expected_shape = refine_reduced_energy(*args)
        actual, actual_shape = refine_reduced_energy(*args, _force_native=True)
    assert actual_shape.tobytes() == expected_shape.tobytes()
    assert actual[:, [0, *range(6, 18)]].tobytes() == expected[:, [0, *range(6, 18)]].tobytes()
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)
