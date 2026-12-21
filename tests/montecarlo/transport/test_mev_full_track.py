"""MeV full-track transport against Geant4 11.4.2 TestEm5 (issue #439).

Validation: mev-full-track-transport

The lab-box benchmark in ``checks/mev_full_track`` transports 100,000
primaries per case; this module pins its committed reductions and reruns two
cases at small statistics against the same Geant4 references and gates.
"""

import json
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[3] / "checks" / "mev_full_track"
CASES = [f"{t}_{e}mev" for t in ("w", "si") for e in (3, 10, 30, 50, 100)]
GATED = (
    "not_transmitted",
    "deposit_eV",
    "transmitted_loss_eV",
    "theta_mean_rad",
    "theta_rms_rad",
    "photon_energy_ge_10keV_eV",
    "photon_energy_ge_100keV_eV",
    "photon_count_ge_100keV",
)
#: Gate failures traced to the reference: Geant4's GS Mott correction assumes
#: a point nucleus, PyRITE's ELSEPA tables a Fermi charge distribution, which
#: suppresses the large-angle exit tail above ~0.3 rad in W at 50-100 MeV.
#: The point-nucleus control (``<case>_point.json``) passes them.
REFERENCE_MODEL_FAILURES = {("w_50mev", "theta_rms_rad"), ("w_100mev", "theta_rms_rad")}


def _gate(pyrite, geant4):
    (a, sa), (b, sb) = pyrite, geant4
    return abs(a - b) <= max(0.05 * abs(b), 3.0 * np.hypot(sa, sb))


def _load(case, variant=""):
    reference = json.loads((BENCH / "reference" / f"{case}.json").read_text())
    result = json.loads((BENCH / "results" / f"{case}{variant}.json").read_text())
    return reference, result


@pytest.mark.parametrize("case", CASES)
def test_committed_reduction_meets_gates(case):
    """Every gated observable of the 100k-primary run passes, except the
    reference-model failures recorded above, which must still fail (a change
    that closes them needs the ledger row updated)."""
    reference, result = _load(case)
    assert result["primaries"] == reference["primaries"] == 100_000
    for name in GATED:
        passed = _gate(result[name], reference[name])
        assert passed != ((case, name) in REFERENCE_MODEL_FAILURES), (case, name)


@pytest.mark.parametrize("case", sorted({case for case, _ in REFERENCE_MODEL_FAILURES}))
def test_point_nucleus_control_meets_gates(case):
    """With a point-nucleus ELSEPA W table, as Geant4's GS Mott correction
    assumes, the reference-model failures close and every gate passes."""
    reference, result = _load(case, "_point")
    assert result["meta"]["elastic_override"] == "point-nucleus"
    for name in GATED:
        assert _gate(result[name], reference[name]), (case, name)


def _observables(E0_eV, fate, E_exit_eV, cos_exit, photon_primary, photon_k_eV):
    """Means and standard errors as in ``checks/mev_full_track/compare.py``."""

    def mean_se(values):
        values = np.asarray(values, float)
        return values.mean(), values.std(ddof=1) / np.sqrt(values.size)

    n = fate.size
    t = fate == 0
    theta = np.arccos(np.clip(cos_exit[t], -1.0, 1.0))
    mean_sq, se_sq = mean_se(theta**2)
    out = {
        "not_transmitted": mean_se(fate != 0),
        "deposit_eV": mean_se(
            E0_eV - E_exit_eV - np.bincount(photon_primary, photon_k_eV, minlength=n)
        ),
        "transmitted_loss_eV": mean_se(E0_eV - E_exit_eV[t]),
        "theta_mean_rad": mean_se(theta),
        "theta_rms_rad": (np.sqrt(mean_sq), se_sq / (2.0 * np.sqrt(mean_sq))),
    }
    for label, threshold in (("10keV", 1e4), ("100keV", 1e5)):
        keep = photon_k_eV >= threshold
        energy = np.bincount(photon_primary[keep], photon_k_eV[keep], minlength=n)
        out[f"photon_energy_ge_{label}_eV"] = mean_se(energy)
        out[f"photon_count_ge_{label}"] = mean_se(np.bincount(photon_primary[keep], minlength=n))
    return out


def _run(case, n, batch=50):
    """The ``pyrite_bench.py`` production stack for ``n`` primaries."""
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.transport import TransportLUTConfig
    from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
    from pyrite.montecarlo.transport.events import (
        EVENT_CUTOFF,
        EVENT_EXIT_BOTTOM,
        EVENT_EXIT_SIDE,
        EVENT_EXIT_TOP,
        EVENT_HARD_RADIATIVE,
    )
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
    from pyrite.xsgen.elsepa.catalog import resolve_layer_tables
    from pyrite.xsgen.sbethe.catalog import resolve_composition_table

    target, E0_MeV = case.split("_")[0], float(case.split("_")[1][:-3])
    if target == "si":
        key, element, thickness = "silicon", "Si", 1.0e7
        density = CATALOG.crystal("silicon").composition[0][1]
    else:
        key, element, thickness = "W", "W", 1.0e6
        density = 19.3 * 6.02214076e23 / 183.84 / 1e24
    composition = [(element, density)]
    kwargs = dict(
        elastic_model="elsepa",
        elastic_tables=[[dict(e.arrays) for e in resolve_layer_tables(composition)]],
        stopping_tables=[resolve_composition_table(key, composition).arrays()],
        atomic_electron_deflection="kawrakow",
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=1000.0,
        bremslib_tables=load_bremsstrahlung_tables([element]),
        energy_model="midpoint",
        straggling=False,
        E_cut_keV=10.0,
        crystal_width_mm=10.0,
        crystal_height_mm=10.0,
        transport_core="per-electron",
        max_steps=300_000,
        transport_lut_config=TransportLUTConfig(enabled=False),
    )
    codes = {EVENT_EXIT_BOTTOM: 0, EVENT_EXIT_TOP: 1, EVENT_CUTOFF: 2, EVENT_EXIT_SIDE: 3}
    fate, E_exit, cos_exit, ph_primary, ph_k = [], [], [], [], []
    for b, start in enumerate(range(0, n, batch)):
        r = simulate_trajectories(
            E0_keV=E0_MeV * 1e3,
            Ne=batch,
            composition=composition,
            thickness_ang=thickness,
            seed=97_439 + b,
            **kwargs,
        )
        eid, kind = np.asarray(r["electron_id"]), np.asarray(r["event_kind"])
        last = np.r_[np.flatnonzero(np.diff(eid)), eid.size - 1]
        assert last.size == batch
        code = np.array([codes[k] for k in kind[last]])
        fate.append(code)
        E_exit.append(np.where(code == 2, 0.0, np.asarray(r["E_end_keV"])[last] * 1e3))
        cos_exit.append(np.asarray(r["v_hat"])[last] @ np.asarray(r["initial_v_hat"])[0])
        hard = np.flatnonzero(kind == EVENT_HARD_RADIATIVE)
        ph_primary.append(start + eid[hard] - eid[0])
        ph_k.append(np.asarray(r["hard_radiative_k_eV"])[hard])
    return _observables(
        E0_MeV * 1e6, *(np.concatenate(x) for x in (fate, E_exit, cos_exit, ph_primary, ph_k))
    )


@pytest.mark.slow
@pytest.mark.parametrize("case", ["si_30mev", "w_10mev"])
def test_production_transport_meets_geant4_gates(case):
    """Regression anchor: 300 primaries of the production stack pass every
    gate against the 100k-primary Geant4 reference (~4,800 steps/primary).
    PyRITE's standard error is floored at the reference spread scaled to 300
    primaries, so a rare outcome that happens not to occur still has width."""
    from pyrite.xsgen._errors import TableNotFoundError

    n = 300
    reference, _ = _load(case)
    try:
        result = _run(case, n)
    except TableNotFoundError as exc:
        pytest.skip(f"pinned transport tables are not installed: {exc}")
    scale = np.sqrt(reference["primaries"] / n)
    for name in GATED:
        mean, se = result[name]
        floored = (mean, max(se, scale * reference[name][1]))
        assert _gate(floored, reference[name]), (name, floored, reference[name])


@pytest.mark.parametrize("variant", ["highenergy", "highenergy-flight"])
def test_high_energy_shards_require_consistent_physics(tmp_path, monkeypatch, variant):
    import runpy

    check = runpy.run_path(str(BENCH / "compare.py"))
    reduce = check["reduce_pyrite"]
    monkeypatch.setitem(reduce.__globals__, "RESULTS", tmp_path)
    case = "w_300mev"
    cases = {case: check["HIGH_CASES"][case]}
    with pytest.raises(ValueError, match="ten high-energy shards"):
        reduce(tmp_path, variant, cases)
    for i in range(10):
        meta = dict(
            case=case,
            Ne=10000,
            first_batch=200 * i,
            transport_core=variant,
            runtime_s=i + 1.0,
            sbethe="sb",
            elsepa="el",
            bremslib="b",
            density_per_ang3=0.06,
            thickness_ang=1e6,
            radiative=dict(cutoff_eV=1000 if i < 9 else 2000),
        )
        np.savez(
            tmp_path / f"{case}_{variant}_{i}.npz",
            meta=json.dumps(meta),
            fate=np.zeros(10000, dtype=np.int8),
            E_exit_eV=np.full(10000, 2.9e8),
            cos_exit=np.ones(10000),
            photon_primary=np.array([], dtype=int),
            photon_k_eV=np.array([]),
            track_length_um=np.zeros(1000),
            track_edges_keV=np.linspace(0, 3e5, 1001),
        )
    with pytest.raises(ValueError, match="physics metadata"):
        reduce(tmp_path, variant, cases)
    assert not (tmp_path / f"{case}_{variant}.json").exists()


@pytest.mark.parametrize("case", ["w_300mev", "w_1000mev", "si_300mev", "si_1000mev"])
@pytest.mark.parametrize("variant", ["highenergy", "highenergy-flight"])
def test_high_energy_comparison_record(case, variant):
    """Pin observed disagreements without relaxing any #439 threshold.

    Validation: high-energy-full-track
    """
    ref, result = _load(case, f"_{variant}")
    assert ref["primaries"] == result["primaries"] == 100_000
    assert result["meta"]["transport_core"] == variant
    assert ref["E0_eV"] == result["E0_eV"] == (1e9 if "1000" in case else 3e8)
    expected = {"w_1000mev": {"deposit_eV", "photon_count_ge_100keV"}}
    if variant == "highenergy":
        expected.update(si_300mev={"theta_mean_rad"}, si_1000mev={"theta_mean_rad"})
    failed = {name for name in GATED if not _gate(result[name], ref[name])}
    assert failed == expected.get(case, set())


def test_suppression_controls_use_each_fixed_track_population(monkeypatch):
    import runpy

    report = runpy.run_path(str(BENCH / "compare.py"))["suppression_report"]
    reference, result = _load("w_1000mev", "_highenergy")
    plasma = result["meta"]["radiative"]["plasma_energy_eV_by_layer"][0]
    calls = []

    def moments(case, track, plasma_eV, thresholds, *, lpm):
        calls.append((case, track.copy(), plasma_eV, lpm))
        assert thresholds == (1e3, 1e4, 1e5, 1e6)
        return np.zeros(4), np.ones(4)

    monkeypatch.setitem(report.__globals__, "_model_moments", moments)
    scores = report("w_1000mev", reference, result)
    assert set(scores["tracks"]["geant4"]) == {"vacuum", "dielectric", "lpm", "joint"}
    assert scores["tracks"]["pyrite"]["joint"]["count_per_primary"] == [1] * 4
    for i, record in enumerate((result, reference)):
        track = np.asarray(record["track_length_um"]) / record["primaries"]
        for call, (expected_plasma, expected_lpm) in zip(
            calls[4 * i : 4 * (i + 1)],
            ((0, False), (plasma, False), (0, True), (plasma, True)),
            strict=True,
        ):
            case, folded_track, plasma_eV, lpm = call
            assert case == "w_1000mev"
            np.testing.assert_array_equal(folded_track, track)
            assert (plasma_eV, lpm) == (expected_plasma, expected_lpm)

    with pytest.raises(ValueError, match="invalid geant4 track spectrum"):
        report("w_1000mev", dict(reference, track_length_um=[1.0]), result)


@pytest.mark.parametrize("brems", ["BH", "NIST"])
def test_egsnrc_matched_primary_inputs(brems):
    import runpy

    inputs = runpy.run_path(str(BENCH / "make_macros.py"))["egs_inputs"]
    decks = dict(inputs(10000, brems=brems))
    assert set(decks) == {"w_300mev", "w_1000mev", "si_300mev", "si_1000mev"}
    for case, deck in decks.items():
        controls = dict(line.strip().split(" = ", 1) for line in deck.splitlines() if " = " in line)
        assert controls["elements"] == ("W" if case.startswith("w") else "Si")
        assert controls["ncase"] == "10000"
        energy = 1000.0 if "1000" in case else 300.0
        assert float(controls["energy"]) == energy
        assert float(controls["ue"]) - float(controls["ae"]) == pytest.approx(energy)
        assert float(controls["Global ECUT"]) == pytest.approx(0.521, abs=2e-6)
        assert controls["ap"] == "0.001"
        assert controls["Brems cross sections"] == brems
        assert float(controls["Global PCUT"]) > energy


@pytest.mark.parametrize(("brems", "brems_id"), [("BH", 0), ("NIST", 1)])
def test_egs_readback_keeps_repeat_photons_and_rejects_duplicate_exits(tmp_path, brems, brems_id):
    import gzip
    import runpy

    parse = runpy.run_path(str(BENCH / "compare.py"))["_egs_arrays"]
    path = tmp_path / "test.log.gz"
    header = f"""PYRITE audit 0.51099896430969238 0.5209989643096924 0.001 19.3 300 1 {brems_id} 1 0
PYRITE transport 0.5209989643096924 300.01 0.05 1000000 1 0
initial seeds = 440 101
iunrst: 3
iaprim: 0
UE = 3.00521E+02 MeV
UP = 3.00010E+02 MeV
Brems cross sections {brems}
Brems angular sampling KM
Atomic relaxations Off
Number of electron CH steps: 0
PYRITE photon 1 0.25
PYRITE photon 1 0.25
"""
    rows = [f"PYRITE terminal {i} transmitted 299 0.99\n" for i in range(1, 10001)]
    with gzip.open(path, "wt") as f:
        f.write(header + "".join(rows))
    fate, e, c, p, k = parse(path, "w_300mev", 101, brems=brems)
    assert len(fate) == 10000 and e[0] == 299e6 and c[0] == 0.99
    np.testing.assert_array_equal(p, [0, 0])
    np.testing.assert_array_equal(k, [250000.0, 250000.0])
    with pytest.raises(ValueError, match="inconsistent audit"):
        parse(path, "w_300mev", 101, brems={"BH": "NIST", "NIST": "BH"}[brems])
    with gzip.open(path, "wt") as f:
        f.write(header.replace("3.00010E+02", "5.00000E+01") + "".join(rows))
    with pytest.raises(ValueError, match="UP bound"):
        parse(path, "w_300mev", 101, brems=brems)
    rows[-1] = rows[0]
    with gzip.open(path, "wt") as f:
        f.write(header + "".join(rows))
    with pytest.raises(ValueError, match="primary sequence"):
        parse(path, "w_300mev", 101, brems=brems)


@pytest.mark.parametrize(
    ("case", "photons", "angle_mrad"),
    [
        ("w_300mev", 28640, 9.99212),
        ("w_1000mev", 33305, 3.08461),
        ("si_300mev", 10646, 5.27584),
        ("si_1000mev", 12229, 1.59825),
    ],
)
def test_egsnrc_reference(case, photons, angle_mrad):
    """Pin the auxiliary measurements. Validation: high-energy-full-track"""
    data = json.loads((BENCH / "reference" / f"{case}_egsnrc.json").read_text())
    assert data["case"] == case
    assert data["media_input_limit_MeV"] == (1001 if "1000" in case else 999)
    assert data["primaries"] == 100_000
    assert data["photon_count_ge_100keV"][0] == pytest.approx(photons / 100_000)
    assert data["theta_mean_rad"][0] * 1000 == pytest.approx(angle_mrad, abs=5e-6)
    _, result = _load(case, "_highenergy")
    failed = {name for name in GATED if not _gate(result[name], data[name])}
    assert failed == ({"photon_count_ge_100keV"} if case == "w_1000mev" else set())


def test_egsnrc_nist_comparison_record():
    """Pin the native NIST cohort and the reference spread in the discrepant case."""
    import runpy

    compare_nist = runpy.run_path(str(BENCH / "compare.py"))["compare_nist"]
    rows = {row["case"]: row["pairs"] for row in compare_nist()}
    expected = {"w_300mev": 28063, "w_1000mev": 32816, "si_300mev": 10785, "si_1000mev": 12359}
    assert rows.keys() == expected.keys()
    for case, count in expected.items():
        pairs = {(pair["lhs"], pair["rhs"]): pair for pair in rows[case]}
        pyrite = pairs["pyrite", "egsnrc_nist"]["metrics"]["photon_count_ge_100keV"]
        geant4 = pairs["geant4", "egsnrc_nist"]["metrics"]["photon_count_ge_100keV"]
        assert pyrite["rhs"] == geant4["rhs"] == count / 100000
        if case == "w_1000mev":
            assert pyrite["lhs"] == 0.30357
            assert pyrite["z"] == pytest.approx(-9.7960, abs=1e-4)
            assert geant4["lhs"] == 0.32887
            assert geant4["z"] == pytest.approx(0.2775, abs=1e-4)
            assert pairs["geant4", "egsnrc_nist"]["photon_cdf_distance"] == pytest.approx(
                0.0038, abs=5e-5
            )


def test_geant4_bulk_model_readback(tmp_path):
    import gzip
    import runpy

    readback = runpy.run_path(str(BENCH / "compare.py"))["_bulk_model_readback"]
    log = tmp_path / "test.log.gz"
    with gzip.open(log, "wt") as stream:
        stream.write(
            "eBrem:  for e-  XStype:4  SubType=3\n"
            "      LPM flag: 0 for E > 0.1 GeV\n"
            "             PenBrem : Emin=    0 eV  Emax=  100 MeV\n"
            "            eBremLPM : Emin=  100 MeV Emax=  100 TeV  ModifiedTsai\n\n"
        )
    # The positron keeps the native switch even when the electron does not.
    with gzip.open(log, "at") as stream:
        stream.write(
            "eBrem:  for e+  XStype:4  SubType=3\n"
            "      LPM flag: 1 for E > 1 GeV\n"
            "             PenBrem : Emin=    0 eV  Emax=    1 GeV\n"
            "            eBremLPM : Emin=    1 GeV Emax=  100 TeV  ModifiedTsai\n\n"
        )
    with pytest.raises(ValueError, match="native electron"):
        readback(log, "native", True)
    readback(log, "rel", False)
    with pytest.raises(ValueError, match="LPM flag"):
        readback(log, "rel", True)
    with pytest.raises(ValueError, match="eBremSB"):
        readback(log, "sb", False)
    with pytest.raises(ValueError, match="LPM flag"):
        readback(log, "sb-only", False)
    with gzip.open(log, "wt") as stream:
        stream.write(
            "eBrem:  for e-  XStype:4  SubType=3\n"
            "      LPM flag: 0 for E > 1 GeV\n"
            "             eBremSB : Emin=    0 eV  Emax=    1 GeV\n\n"
        )
    readback(log, "sb-only", False)
    with pytest.raises(ValueError, match="LPM flag"):
        readback(log, "sb", False)


def test_geant4_sb_only_control():
    """Keep the no-switch sensitivity comparison separate from the original gates."""
    rows = json.loads((BENCH / "reference" / "geant4_sb_only.json").read_text())
    expected = {
        "w_300mev": 0.27766,
        "w_1000mev": 0.30356,
        "si_300mev": 0.10704,
        "si_1000mev": 0.12250,
    }
    assert len(rows) == len(expected)
    assert {r["case"]: r["photon_count_ge_100keV"][0] for r in rows} == expected
    for row in rows:
        _, flight = _load(row["case"], "_highenergy-flight")
        assert row["arm"] == "sb-only" and row["lpm_flag"] is False
        if row["case"] == "w_1000mev":
            assert row["no_emission_primaries"] == 73_224
            assert row["no_emission_median_loss_eV"] == pytest.approx(304228.417, abs=0.001)
        assert row["primaries"] == flight["primaries"] == 100_000
        assert row["E0_eV"] == flight["E0_eV"]
        for name in GATED:
            assert _gate(flight[name], row[name]), (row["case"], name)


def test_geant4_bulk_control_records():
    data = json.loads((BENCH / "reference" / "geant4_bulk.json").read_text())
    count = {(row["case"], row["arm"]): row["photon_count_ge_100keV"][0] for row in data}
    assert len(data) == len(count) == 12
    assert all(row["primaries"] == 100_000 for row in data)
    assert all(row["lpm_flag"] == (row["arm"] == "rel-on") for row in data)
    assert count["w_1000mev", "sb"] == 0.31368
    assert count["w_1000mev", "rel-off"] == 0.31807
    assert count["w_1000mev", "rel-on"] == 0.31830
    for case in ("w_300mev", "si_300mev", "si_1000mev"):
        assert count[case, "rel-off"] == count[case, "rel-on"]


@pytest.fixture(scope="module")
def finite_foil_score():
    from checks.mev_full_track.finite_foil import _score_ray

    return getattr(_score_ray, "py_func", _score_ray)


def test_finite_foil_current_limits(finite_foil_score):
    score = finite_foil_score
    path = np.array([[0.0, 0.0, 0.0]])
    angle = np.array([1.0, 0.0])
    # The interface current is 1/3 - 1/2 = -1/6 and the phase is 3 times depth.
    depths = np.array([0.0, np.pi / 3, 2 * np.pi / 3])
    slab = score(path, depths, angle, 1.0, 1.0)
    np.testing.assert_allclose(slab[:, 0], 0.0)
    np.testing.assert_allclose(slab[:, 1], [0.0, 1.0 / 9, 0.0], atol=1e-15)
    np.testing.assert_allclose(slab[:, 3], slab[:, 1])
    np.testing.assert_allclose(score(path, depths, angle, 1.0, 0.0), 0.0)

    # A kick at z=1 changes the vacuum transverse current from 1/2 to zero.
    # In the unresolved-thickness limit, the dielectric jumps telescope too.
    kick = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    np.testing.assert_allclose(score(kick, np.array([2.0]), angle, 0.0, 1.0)[0, 3], 0.25)
    np.testing.assert_allclose(score(kick, np.array([2.0]), angle, 1.0, 0.0)[0, 3], 0.25)


def test_finite_foil_current_matches_piecewise_velocity_integral(finite_foil_score):
    score = finite_foil_score
    path = np.array([[0.0, 0.0, 0.0], [1.1, 0.8, 0.2], [1.9, -0.5, 0.6], [2.2, 0.3, -0.1]])
    angle = np.array([0.4, -0.2])
    for dielectric in (0.0, 0.7, 4.0):
        for depth in (0.9, 1.6, 2.1, 3.0):
            inside = path[path[:, 0] < depth]
            dz = np.diff(np.r_[inside[:, 0], depth])
            transverse = angle - inside[:, 1:]
            vacuum = 1 + np.sum(transverse**2, axis=1)
            medium = vacuum + dielectric
            phase = np.r_[0.0, np.cumsum(0.8 * dz * medium)]
            wave = np.exp(1j * phase)
            # Integrate the constant-velocity current on each interior interval.
            integral = np.sum(transverse * (np.diff(wave) / medium)[:, None], axis=0)
            exterior = transverse[-1] * wave[-1] / vacuum[-1] - transverse[0] / vacuum[0]
            expected = np.sum(np.abs(exterior - integral) ** 2)
            terms = score(path, np.array([depth]), angle, 0.8, dielectric)[0]
            np.testing.assert_allclose(terms[3], expected, atol=1e-15)
            np.testing.assert_allclose(terms[3], np.sum(terms[:3]), atol=1e-15)


def test_high_energy_model_audit():
    """Keep the switch, zero-emission and experimental comparisons diagnostic."""
    data = json.loads((BENCH / "reference" / "model_audit.json").read_text())
    for target in ("W", "Si"):
        switch = data["switch"][target]
        assert switch["joint"]["hard_rate_ratio"] < 1
        assert switch["joint"]["total_stopping_ratio"] != switch["joint"]["hard_rate_ratio"]
        for energy in (300, 1000):
            case = f"{target.lower()}_{energy}mev"
            stop = data["stopping"][case]
            for code in ("pyrite", "egsnrc", "geant4"):
                assert 0 < stop[code]["count"] <= 100_000
            assert stop["corrected_keV"] < stop["no_shell_keV"]
    shapes = data["gold"]
    assert shapes["fig13b"][0] == pytest.approx(1565 / 2546)
    assert shapes["fig12b"][0] == pytest.approx(2661 / 1761)
    assert shapes["fig11e"][2] == pytest.approx(3294 / 5290)
    assert shapes["fig11f"][2] == pytest.approx(2799 / 4726)
    assert shapes["joint"][2] < shapes["dielectric"][2] < shapes["vacuum"][2]
    assert shapes["foil_3.8um"][0] > 1 > shapes["fig13b"][0]


def test_model_audit_rejects_unpinned_figures(tmp_path):
    from checks.mev_full_track.model_audit import e146_shapes

    (tmp_path / "fig11.ps").write_text("wrong version")
    with pytest.raises(ValueError, match="unexpected E146 source"):
        e146_shapes(tmp_path)


def test_switch_report_preserves_a_constant_spectral_step():
    from dataclasses import replace

    from checks.mev_full_track.model_audit import switch
    from pyrite._seltzer_berger_table import SeltzerBergerTable
    from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
    from pyrite.validation.brem_sources import beta_squared
    from tests.helpers.bremslib import synthetic_bremslib_arrays

    raw = synthetic_bremslib_arrays(np.array([1.0, 10.0, 100.0]))
    table = prepare_bremslib_table(raw, atomic_number=14)
    table = replace(table, scaled_sdcs_mb=np.full_like(table.scaled_sdcs_mb, 10.0))
    # Only Seltzer–Berger includes beta squared in the stored scale.
    sb = SeltzerBergerTable(
        np.array([100.0, 1000.0]),
        np.array([0.0, 0.5, 1.0]),
        np.full((14, 3, 2), 20.0 * beta_squared(100.0)),
    )
    ratios = switch(table, sb, 31.0, 9.37e8)["vacuum"]
    for field in ("hard_rate_ratio", "soft_stopping_ratio", "total_stopping_ratio"):
        assert ratios[field] == pytest.approx(2.0)
    assert ratios["tip_change_over_low_total"] == pytest.approx(0.05)
    np.testing.assert_allclose(ratios["scaled_sdcs_ratios"], 2.0)


@pytest.mark.parametrize("symbol", ["W", "Si"])
def test_handoff_scan(symbol):
    """Pin both adjacent eV inputs, first moments and conditional polar medians."""
    from checks.mev_full_track.model_audit import handoff, overlap
    from pyrite.validation.brem_sources import SeltzerBergerUnavailableError, load_seltzer_berger
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

    expected = json.loads((BENCH / "reference" / "handoff.json").read_text())[symbol]
    try:
        sb = load_seltzer_berger()
        table = load_bremsstrahlung_tables([symbol])[symbol]
    except (TableNotFoundError, SeltzerBergerUnavailableError) as exc:
        pytest.skip(str(exc))
    rho, mass, length = {"W": (19.3, 183.84, 3.504e7), "Si": (2.329, 28.085, 9.37e8)}[symbol]
    actual = handoff(table, sb, 28.816 * np.sqrt(rho * table.atomic_number / mass), length)
    assert [r["energy_eV"] for r in actual] == [
        np.nextafter(1e8, 0),
        1e8,
        np.nextafter(1e8, np.inf),
        1.01e8,
    ]
    # Allow floating point accumulation and arccos amplification at small angles.
    for row, ref in zip(actual, expected["handoff"], strict=True):
        assert row["energy_eV"] == ref["energy_eV"]
        np.testing.assert_allclose(row["moments"], ref["moments"], rtol=1e-9, atol=0)
        np.testing.assert_allclose(row["median_rad"], ref["median_rad"], atol=1e-11, rtol=0)
    np.testing.assert_allclose(actual[0]["median_rad"], actual[2]["median_rad"], atol=1e-11, rtol=0)
    for energy, values in overlap(table, sb).items():
        for key, row in values.items():
            np.testing.assert_allclose(
                row, expected["overlap"][str(energy)][key], rtol=1e-9, atol=0
            )


def test_matched_stopping_terms():
    """Independent BETHE log contributions (keV), using raw eshcor and printed delta."""
    scan = json.loads((BENCH / "reference" / "handoff.json").read_text())
    matched = json.loads((BENCH / "reference" / "matched.json").read_text())
    for symbol, energy, shell, delta in (
        ("W", 300, 2.360323, -0.503835),
        ("W", 1000, 2.843294, -0.111645),
        ("Si", 300, 0.508940, 0.012478),
        ("Si", 1000, 0.587652, 0.083065),
    ):
        row = scan[symbol]["stopping_keV"][str(energy)]
        # Rounded native losses and log columns contribute <0.00068 keV.
        assert row["remove_shell_shift"] == pytest.approx(shell, abs=0.00068)
        assert row["estar_delta_shift"] == pytest.approx(delta, abs=0.00068)
        ref = matched[f"{symbol.lower()}_{energy}mev"]
        assert ref["discrete_off_median_keV"] > ref["penioni_keV"]
        assert ref["egs_10keV"]["median_keV"] > ref["egs_1keV"]["median_keV"]
        assert row["joint_subcut"][1] < row["vacuum_subcut"][1] < shell


def test_e146_energy_sum():
    from checks.mev_full_track.model_audit import _response, summed_energy

    mono = np.zeros(32)
    np.testing.assert_allclose(summed_energy(mono), np.eye(1, 32)[0], atol=1e-15)
    mono[3] = 0.2
    p = summed_energy(mono)
    np.testing.assert_allclose(p[[0, 3, 6]], np.exp(-0.2) * np.array([1, 0.2, 0.02]), rtol=1e-13)
    assert abs(p[4]) < 1e-15
    # Gaussian interval probabilities from erf, including the two edge migrations.
    assert _response(np.array([250.0]))[0, 0] == pytest.approx(0.4986187844617432, abs=1e-14)
    # Vanishing light variance puts each line inside its intended window.
    lines = np.array([270.0, 1600.0, 630.0, 3200.0, 16000.0])
    np.testing.assert_allclose(_response(lines, light_keV=1e-10), np.eye(5)[[0, 1, 2, 1, 3, 4]])
    with pytest.raises(ValueError, match="nonnegative"):
        summed_energy(-mono)


def test_qualification_rejects_energy_creation():
    from checks.mev_full_track.compare import _summary

    arrays = (np.array([0]), np.array([999.0]), np.ones(1), np.array([0]), np.array([2.0]))
    with pytest.raises(ValueError, match="outgoing energy"):
        _summary(1000.0, arrays)


def test_e146_paired_jackknife():
    """A fixed denominator gives the ordinary SE of the numerator mean."""
    from checks.mev_full_track.model_audit import _ratio_se

    counts = np.ones((4, 9, 3, 2))
    counts[:, 4, :, 0] = np.array([1, 2, 3, 4])[:, None]
    # The 200 µm and 23 µm spectra share the same fluctuating signal.
    counts[:, 7] = counts[:, 4] + 1
    se = _ratio_se(counts)
    np.testing.assert_allclose(se[4], np.sqrt(5 / 12), rtol=1e-14)
    np.testing.assert_allclose(se[-1], 0, atol=1e-14)


def test_e146_response_record():
    from checks.mev_full_track.model_audit import _ratios

    data = json.loads((BENCH / "reference" / "e146_response.json").read_text())
    blank = np.array([2516, 773, 1486, 773, 1031, 936]) * 0.3 * np.log(10) / (885 * 25 * 1000)
    np.testing.assert_allclose(np.ravel(data["blank"]), blank, rtol=1e-13)
    for aperture in ("22", "3.13", "80"):
        row = data[aperture]
        counts = np.asarray(row["counts"])
        np.testing.assert_allclose(_ratios(counts), row["ratios"], rtol=1e-13)
        np.testing.assert_allclose(_ratios(counts - data["blank"])[-1], row["ratios"][-1])
        assert np.all(np.array(row["se"]) > 0)
        assert row["ratios"][1][0] > 1
    central = data["22"]
    np.testing.assert_allclose(
        np.array(central["ratios"])[[1, 4, 7, 9], 0], [1.613, 1.895, 0.320, -0.233], atol=0.0005
    )
    # Low-window jackknife errors at the precision of the validation report.
    np.testing.assert_allclose(
        np.array(central["se"])[[1, 4, 7, 9], 0], [0.034, 0.057, 0.002, 0.006], atol=0.0005
    )
    controls = central["controls"]
    assert controls["scattering"][0][0] < 0.615 < controls["no_blank"][0][0]
    assert controls["entry"][2][0] < central["ratios"][7][0] < controls["exit"][2][0]
    assert controls["single"][3][0] > 0 > controls["no_veto"][3][0]


def test_held_out_qualification():
    """All gate decisions, with control arms kept separate from native TestEm5."""
    data = json.loads((BENCH / "results" / "qualification.json").read_text())
    assert set(data) == {f"{t}_{e}mev" for t in ("w", "si") for e in (99, 100, 101, 3000, 10000)}
    for target, counts in (("w", [6323, 6323, 6194]), ("si", [2771, 2771, 2674])):
        for mev, count in zip((99, 100, 101), counts, strict=True):
            result = data[f"{target}_{mev}mev"]["flight"]
            assert result["photon_count_ge_1keV"][0] == count / 20000
    for case, count in (
        ("w_3000mev", 30326),
        ("w_10000mev", 28462),
        ("si_3000mev", 12795),
        ("si_10000mev", 12942),
    ):
        assert data[case]["flight"]["photon_count_ge_100keV"][0] == count / 100000
    for case, row in data.items():
        beam = row["beam_eV"]
        holdout = beam > 1e9
        flight = row["flight"]
        for arm in (
            ("flight", "refined", "testem5", "no_pairs", "early_switch") if holdout else ("flight",)
        ):
            sample = row[arm]
            assert sample["primaries"] == (100000 if holdout else 20000)
            assert sample["min_residual_eV"] >= 0
            total = sum(sample[key][0] for key in ("exit_eV", "photons_eV", "deposit_eV"))
            assert total == pytest.approx(beam, rel=1e-13)
        if not holdout:
            continue
        common = {"photon_count_ge_100keV"}
        if case != "si_10000mev":
            common.update(
                ("transmitted_loss_eV", "photon_energy_ge_10keV_eV", "photon_energy_ge_100keV_eV")
            )
        native = common if case == "si_3000mev" else common | {"deposit_eV"}
        for arm, expected in (("testem5", native), ("no_pairs", common), ("early_switch", set())):
            failed = {k for k in GATED if not _gate(flight[k], row[arm][k])}
            assert failed == set(row[f"{arm}_failures"]) == expected
        flags = [
            k
            for k in GATED
            if abs(row["refined"][k][0] - flight[k][0])
            > max(0.01 * abs(flight[k][0]), 3 * row["paired_se"][k])
        ]
        assert flags == row["refinement_flags"] == []


def test_flight_mean_exit_angles():
    """Pin the native means in mrad separately from the unresolved aggregate.

    Validation: high-energy-full-track-mean-angle
    """
    data = json.loads((BENCH / "results" / "qualification.json").read_text())
    for case, flight_mrad, reference_mrad in (
        ("w_300mev", 9.944567, 10.203546),
        ("w_1000mev", 3.035722, 3.109295),
        ("w_3000mev", 1.037693, 1.115524),
        ("w_10000mev", 0.316831, 0.328497),
        ("si_300mev", 5.380132, 5.516616),
        ("si_1000mev", 1.623605, 1.672181),
        ("si_3000mev", 0.543664, 0.564121),
        ("si_10000mev", 0.163793, 0.168026),
    ):
        if case in data:
            ref, flight = data[case]["testem5"], data[case]["flight"]
        else:
            ref, flight = _load(case, "_highenergy-flight")
        ours, native = flight["theta_mean_rad"], ref["theta_mean_rad"]
        assert 1000 * ours[0] == pytest.approx(flight_mrad, abs=5e-7)
        assert 1000 * native[0] == pytest.approx(reference_mrad, abs=5e-7)
        assert _gate(ours, native)
