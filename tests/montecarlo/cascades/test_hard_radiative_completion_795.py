"""Issue #795: bitwise equivalence to the retained scalar completion sampler.

The scalar sampler in hard_radiative.py is the executable pre-batch reference.
These tables have Si/W atomic numbers but synthetic, intentionally distinct
angular shapes; the optional released-table test covers physical tables.
Validation: bremslib-radiative-partition.
"""

import mmap
from dataclasses import replace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum import brem_bremslib
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.transport import hard_radiative as rad
from tests.helpers.bremslib import synthetic_bremslib_arrays


def _tables():
    base = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=14)
    tungsten = replace(
        base,
        atomic_number=74,
        scaled_ddcs_mb_sr=base.scaled_ddcs_mb_sr * (1.0 + base.theta_rad[None, None, :]),
    )
    return {"Si": base, "W": tungsten}


def _case(elements, seed=795):
    n = len(elements)
    indices = np.arange(n)
    incident = np.array([10.0, 20.0, 60.0, 200.0])[indices % 4]
    energy = 1e3 * incident * np.array([1e-7, 0.05, 0.5, 1.0])[indices % 4]
    energy[indices % 7 == 0] = np.nextafter(1e3 * incident[indices % 7 == 0], 0.0)
    directions = np.tile([0.6, 0.0, 0.8], (n, 1))
    directions[indices % 3 == 0] = [0.0, 0.0, 1.0]
    directions[indices % 3 == 1] = [1.0, 0.0, 0.0]
    # Gaps in the row ordering must not consume either RNG draw.
    return {
        "hard_radiative_k_eV": np.r_[0.0, energy, 0.0],
        "hard_radiative_Z": np.r_[0, elements, 0],
        "E_end_keV": np.r_[10.0, incident, 10.0],
        "v_hat": np.vstack(([0.0, 0.0, 1.0], directions, [0.0, 0.0, 1.0])),
    }


def _scalar_reference(segments, tables, seed):
    by_z = {t.atomic_number: rad.stage_bremslib_table(t, array_module=np) for t in tables.values()}
    directions = np.zeros((len(segments["hard_radiative_k_eV"]), 3))
    momenta = np.zeros_like(directions)
    rng = np.random.default_rng(seed ^ 0xD6023FEA38B57C29)
    for i in np.flatnonzero(segments["hard_radiative_k_eV"] > 0.0):
        staged = by_z[int(segments["hard_radiative_Z"][i])]
        photon = rad.hard_radiative_photon_at_energy(
            staged.table,
            float(segments["E_end_keV"][i]) * 1e3,
            float(segments["hard_radiative_k_eV"][i]),
            segments["v_hat"][i],
            float(rng.random()),
            float(rng.random()),
            _staged_table=staged,
        )
        directions[i] = photon.direction
        momenta[i] = photon.target_momentum_eV_c
    return directions, momenta


@pytest.mark.parametrize("elements", [[], [14], [74], [14] * 275, [74] * 275, [14, 74] * 150])
def test_batch_completion_is_bitwise_scalar_reference(elements, monkeypatch):
    tables = _tables()
    segments = _case(elements)
    expected = _scalar_reference(segments, tables, 795)
    original_stage = rad.stage_bremslib_table
    staged = []

    def track(table, **kwargs):
        staged.append(table.atomic_number)
        result = original_stage(table, **kwargs)
        assert np.shares_memory(result.scaled_ddcs_mb_sr, table.scaled_ddcs_mb_sr)
        return result

    monkeypatch.setattr(rad, "stage_bremslib_table", track)
    for _ in range(2):
        staged.clear()
        rad.complete_hard_radiative_events(segments, tables, 795, angles="host")
        assert staged == list(dict.fromkeys(elements))
        np.testing.assert_array_equal(segments["hard_radiative_direction"], expected[0])
        np.testing.assert_array_equal(segments["hard_radiative_target_momentum_eV_c"], expected[1])


@pytest.mark.parametrize("layout", ["none", "sparse", "all"])
def test_lazily_mapped_photon_vectors_match_dense_zeros(layout, monkeypatch):
    """#825: mapped photon vectors equal the ``np.zeros`` result bit for bit."""
    tables = _tables()
    segments = _case([14, 74] * 20)
    if layout == "none":
        segments["hard_radiative_k_eV"][:] = 0.0
        segments["hard_radiative_Z"][:] = 0
    elif layout == "all":
        segments = {k: v[1:-1] for k, v in segments.items()}
    # Narrow inputs are gathered before the float cast, never cast whole.
    segments["v_hat"] = segments["v_hat"].astype(np.float32)
    expected = _scalar_reference(segments | {"v_hat": segments["v_hat"].astype(float)}, tables, 795)
    monkeypatch.setattr(rad, "_LAZY_ZERO_BYTES", 0)
    rad.complete_hard_radiative_events(segments, tables, 795, angles="host")
    assert rad._lazy_zeros(0).shape == (0, 3)
    for key, want in zip(
        ("hard_radiative_direction", "hard_radiative_target_momentum_eV_c"), expected, strict=True
    ):
        got = segments[key]
        assert got.dtype == np.float64 and got.shape == want.shape and got.flags.writeable
        assert got.flags.c_contiguous
        assert not got.flags.owndata or not hasattr(mmap, "MAP_PRIVATE")
        np.testing.assert_array_equal(got, want)
        assert not np.signbit(got[segments["hard_radiative_k_eV"] == 0.0]).any()


@pytest.mark.parametrize(
    "use_device",
    [False, pytest.param(True, marks=(pytest.mark.hardware, pytest.mark.slow), id="cupy")],
)
@pytest.mark.parametrize("lineage", [False, True])
def test_completion_is_bitwise_on_fixed_rows_across_backends(monkeypatch, use_device, lineage):
    xp = np
    if use_device:
        xp = pytest.importorskip("cupy")
        if not xp.cuda.is_available():
            pytest.skip("CuPy device unavailable")

    host = _case([14, 74] * 137)
    if lineage:
        size = host["hard_radiative_k_eV"].size
        host.update(
            electron_id=np.arange(size) // 5,
            flight_id=np.arange(size) % 5,
            substep_id=np.zeros(size, dtype=int),
        )
        keys = np.arange(size // 5 + 1, dtype=np.uint64)
    else:
        keys = None
    rows = {name: xp.asarray(values) for name, values in host.items()}
    tables = _tables()

    monkeypatch.setattr(brem_bremslib, "xp", np)
    monkeypatch.setattr(brem_bremslib, "REAL", np.float64)
    rad.complete_hard_radiative_events(host, tables, 795, track_keys=keys, angles="host")

    # Emulate the CuPy process's default BremsLib precision even on CPU CI.
    monkeypatch.setattr(brem_bremslib, "xp", xp)
    monkeypatch.setattr(brem_bremslib, "REAL", xp.float32)
    rad.complete_hard_radiative_events(rows, tables, 795, track_keys=keys, angles="host")

    for name in ("hard_radiative_direction", "hard_radiative_target_momentum_eV_c"):
        assert isinstance(rows[name], np.ndarray)
        assert rows[name].dtype == host[name].dtype == np.float64
        assert rows[name].shape == host[name].shape
        assert rows[name].tobytes() == host[name].tobytes(), name


def test_batch_completion_caps_interpolation_rows(monkeypatch):
    segments = _case([14, 74] * 137)
    tables = _tables()
    real = rad._complete_hard_radiative_chunk
    lengths = []

    def probe(staged, incident, energy, incoming, uniforms, **options):
        lengths.append((len(energy), len(energy) * staged.table.theta_rad.size))
        return real(staged, incident, energy, incoming, uniforms, **options)

    monkeypatch.setattr(rad, "_complete_hard_radiative_chunk", probe)
    rad.complete_hard_radiative_events(segments, tables, 795, angles="host")
    assert len(lengths) > 2
    assert all(n <= rad._COMPLETION_MAX_PHOTONS for n, _ in lengths)
    assert all(rows <= rad._COMPLETION_MAX_ANGLE_ROWS for _, rows in lengths)


@pytest.mark.parametrize(
    "bad, error", [("energy", "photon energy"), ("direction", "electron_direction")]
)
def test_batch_completion_keeps_scalar_validation_messages(bad, error):
    segments = _case([14, 14])
    if bad == "energy":
        segments["hard_radiative_k_eV"][1] = segments["E_end_keV"][1] * 1e3 + 1.0
    else:
        segments["v_hat"][1] = [0.0, 0.0, 0.5]
    with pytest.raises(ValueError, match=error):
        rad.complete_hard_radiative_events(segments, _tables(), 795, angles="host")


@pytest.mark.parametrize("element", ["Si", "W"])
def test_released_si_w_tables_match_scalar_completion(element):
    """Optional physical-table check on the lab environment with BremsLib installed."""
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

    try:
        table = load_bremsstrahlung_tables([element])[element]
    except TableNotFoundError as exc:
        pytest.skip(f"released BremsLib tables are unavailable: {exc}")
    n = 67
    k = np.geomspace(1_000.0, 299_999.0, n)
    k[0] = 300_000.0
    k[1] = np.nextafter(300_000.0, 0.0)
    segments = {
        "hard_radiative_k_eV": np.r_[0.0, k],
        "hard_radiative_Z": np.r_[0, np.full(n, table.atomic_number)],
        "E_end_keV": np.full(n + 1, 300.0),
        "v_hat": np.tile([0.6, 0.0, 0.8], (n + 1, 1)),
    }
    reference = _scalar_reference(segments, {element: table}, 79599)
    rad.complete_hard_radiative_events(segments, {element: table}, 79599, angles="host")
    np.testing.assert_array_equal(segments["hard_radiative_direction"], reference[0])
    np.testing.assert_array_equal(segments["hard_radiative_target_momentum_eV_c"], reference[1])


@pytest.mark.parametrize(
    "use_device",
    [False, pytest.param(True, marks=(pytest.mark.hardware, pytest.mark.slow), id="cupy")],
)
def test_mixed_source_completion_uses_pre_emission_energy_and_original_uniforms(use_device):
    xp = pytest.importorskip("cupy") if use_device else np
    table = prepare_bremslib_table(
        synthetic_bremslib_arrays(np.array([1.0, 10.0, 100.0])), atomic_number=14
    )
    incident = np.array([3e8, 1e8, 1e9, 9.9e7])
    energy = incident * np.array([0.9, 0.5, 0.95, 0.1])
    incoming = np.tile([0.0, 0.0, 1.0], (4, 1))
    segments = dict(
        hard_radiative_k_eV=energy,
        hard_radiative_Z=np.full(4, 14),
        E_end_keV=incident / 1e3,
        v_hat=incoming,
    )
    uniforms = np.random.default_rng(440 ^ 0xD6023FEA38B57C29).random((4, 2))
    segments = {name: xp.asarray(value) for name, value in segments.items()}
    rad.complete_hard_radiative_events(
        segments, {"Si": table}, 440, schiff_angles=True, angles="host"
    )
    staged = rad.stage_bremslib_table(table, array_module=np)
    for i, kinetic in enumerate(incident):
        atom = rad._SeltzerBergerAtom(table) if kinetic > 1e8 else table
        expected = rad.hard_radiative_photon_at_energy(
            atom,
            kinetic,
            energy[i],
            incoming[i],
            *uniforms[i],
            schiff_angles=True,
            _staged_table=staged,
        )
        np.testing.assert_array_equal(segments["hard_radiative_direction"][i], expected.direction)
        np.testing.assert_array_equal(
            segments["hard_radiative_target_momentum_eV_c"][i], expected.target_momentum_eV_c
        )


def test_explicit_photon_keys_preserve_directions_after_row_selection():
    tables = _tables()
    segments = _case([14, 74, 14, 74])
    rows = np.flatnonzero(segments["hard_radiative_k_eV"] > 0.0)
    keys = np.array([133, 391, 905, 397], dtype=np.uint64)
    selected = np.array([2, 0])
    subset = {name: column[rows[selected]] for name, column in segments.items()}
    rad.complete_hard_radiative_events(segments, tables, 0, photon_keys=keys, angles="host")
    rad.complete_hard_radiative_events(subset, tables, 1, photon_keys=keys[selected], angles="host")
    np.testing.assert_array_equal(
        segments["hard_radiative_direction"][rows[selected]], subset["hard_radiative_direction"]
    )


def test_default_completion_angles_follow_the_process_backend(monkeypatch):
    """#2082: CuPy processes sample BremsLib polar angles on the device."""
    from types import SimpleNamespace

    for name, expected in (
        ("cpu", "host"),
        ("sycl", "host"),
        ("cuda", "device"),
        ("rocm", "device"),
    ):
        monkeypatch.setattr(rad, "BACKEND", SimpleNamespace(name=name))
        assert rad.default_completion_angles() == expected
    with pytest.raises(ValueError, match="angles"):
        rad.complete_hard_radiative_events(_case([14]), _tables(), 795, angles="gpu")


def _device_or_skip():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CuPy device unavailable")
    return cp


def _released_or_synthetic(element):
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

    try:
        return load_bremsstrahlung_tables([element])
    except TableNotFoundError:
        return {element: _tables()[element]}


@pytest.mark.hardware
@pytest.mark.parametrize("element", ["Si", "W"])
def test_device_polar_angles_match_host_to_rounding(element):
    """#2082: device CDF and bisection agree with the host binary64 sampler."""
    _device_or_skip()
    tables = _released_or_synthetic(element)
    table = tables[element]
    rng = np.random.default_rng(2082)
    n = 4000
    low, high = table.minimum_incident_energy_keV, table.maximum_incident_energy_keV
    incident = np.exp(rng.uniform(np.log(low), np.log(min(high, 3e4)), n))
    incident = incident.astype(np.float32).astype(float)
    fraction = rng.random(n)
    fraction[:40] = 1.0
    fraction[40:80] = 1e-6
    energy = np.minimum(np.maximum(1e3 * incident * fraction, 1.0), 1e3 * incident)
    v = rng.normal(size=(n, 3))
    segments = {
        "hard_radiative_k_eV": energy,
        "hard_radiative_Z": np.full(n, table.atomic_number),
        "E_end_keV": incident.astype(np.float32),
        "v_hat": v / np.linalg.norm(v, axis=1)[:, None],
    }
    keys = rng.integers(0, 2**63, n, dtype=np.uint64)
    results = {}
    for angles in ("host", "device"):
        rows = dict(segments)
        rad.complete_hard_radiative_events(rows, tables, 0, photon_keys=keys, angles=angles)
        results[angles] = rows
    host, device = (results[a]["hard_radiative_direction"] for a in ("host", "device"))
    np.testing.assert_allclose(np.linalg.norm(device, axis=1), 1.0, rtol=0, atol=1e-14)
    angle = np.arccos(np.clip(np.sum(host * device, axis=1), -1.0, 1.0))
    # Separation of two unit vectors resolves only to ~1e-8 rad via arccos;
    # bound the chord instead.
    assert np.max(np.linalg.norm(host - device, axis=1)) < 1e-12, angle.max()
    np.testing.assert_allclose(
        results["device"]["hard_radiative_target_momentum_eV_c"],
        results["host"]["hard_radiative_target_momentum_eV_c"],
        rtol=1e-11,
        atol=1e-9 * float(np.max(energy)),
    )


@pytest.mark.hardware
def test_device_polar_angles_are_independent_of_selection():
    """Each photon's device angle depends only on its own inputs and key."""
    _device_or_skip()
    tables = _tables()
    segments = _case([14, 74] * 40)
    rows = np.flatnonzero(segments["hard_radiative_k_eV"] > 0.0)
    keys = np.arange(rows.size, dtype=np.uint64) * 7919 + 11
    selected = np.arange(rows.size)[::3]
    subset = {name: column[rows[selected]] for name, column in segments.items()}
    rad.complete_hard_radiative_events(segments, tables, 0, photon_keys=keys, angles="device")
    rad.complete_hard_radiative_events(
        subset, tables, 1, photon_keys=keys[selected], angles="device"
    )
    for name in ("hard_radiative_direction", "hard_radiative_target_momentum_eV_c"):
        np.testing.assert_array_equal(segments[name][rows[selected]], subset[name])
