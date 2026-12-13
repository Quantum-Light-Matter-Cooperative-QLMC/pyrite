"""Bremsstrahlung sources against the Seltzer--Berger tables.

Validation: brem-source-comparison
"""

import hashlib

import numpy as np
import pytest

from pyrite.validation import brem_sources
from pyrite.validation.brem_sources import (
    SeltzerBergerTable,
    SeltzerBergerUnavailableError,
    beta_squared,
    compare_sources,
    load_seltzer_berger,
    parse_seltzer_berger,
)

# Seltzer's BREME.DAT (NBS, 1984) as distributed in EGSnrc nist_brems.data:
# scaled chi = (beta^2/Z^2) k dsigma/dk in mb on the table's kappa = k/T nodes.
_KAPPA = (
    0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7,
    0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97, 0.99, 0.995, 0.999, 0.9995, 0.9999,
    0.99995, 0.99999, 1.0,
)  # fmt: skip
_SELTZER_BERGER_CHI_MB = {
    (6, 0.1): (
        12.3787, 11.2376, 10.1584, 9.22272, 8.40044, 7.67313, 7.02623, 6.44614, 5.9239,
        5.4616, 5.04543, 4.65945, 4.29275, 3.94472, 3.61129, 3.28784, 2.97132, 2.65007,
        2.31365, 2.14014, 1.96669, 1.83028, 1.70072, 1.66943, 1.64446, 1.64147, 1.63894,
        1.63863, 1.63836, 1.63826,
    ),
    (6, 1.0): (
        16.3892, 13.119, 11.0942, 9.4922, 8.24269, 7.25889, 6.45955, 5.78158, 5.17872,
        4.63288, 4.13455, 3.67551, 3.248, 2.84623, 2.46706, 2.10784, 1.76867, 1.45481,
        1.15327, 0.99309, 0.81444, 0.64953, 0.45335, 0.39948, 0.35592, 0.35043, 0.34593,
        0.34539, 0.34489, 0.34484,
    ),
    (6, 10.0): (
        20.5294, 16.0727, 14.5622, 13.3301, 12.2735, 11.3185, 10.4575, 9.67374, 8.95922,
        8.30502, 7.70321, 7.14507, 6.62055, 6.1194, 5.6312, 5.13963, 4.61512, 3.9981,
        3.20187, 2.69652, 2.08267, 1.49693, 0.80704, 0.58939, 0.37513, 0.33403, 0.28851,
        0.28268, 0.28464, 0.28033,
    ),
    (6, 100.0): (
        20.9188, 16.4776, 15.5509, 14.7338, 14.0012, 13.3376, 12.7398, 12.2033, 11.7249,
        11.3007, 10.9261, 10.5943, 10.2946, 10.0162, 9.75133, 9.48413, 9.17758, 8.73932,
        7.99837, 7.41166, 6.53564, 5.37627, 3.0566, 2.02112, 0.84403, 0.62042, 0.3678,
        0.32001, 0.27596, 0.27175,
    ),
    (74, 0.1): (
        8.92442, 8.8157, 8.59365, 8.3051, 7.9943, 7.70177, 7.43315, 7.1873, 6.96312,
        6.75963, 6.57379, 6.40247, 6.24333, 6.09543, 5.95839, 5.83166, 5.71472, 5.60641,
        5.50342, 5.45247, 5.40287, 5.36844, 5.34787, 5.33888, 5.31196, 5.30662, 5.30624,
        5.30717, 5.3058, 5.3068,
    ),
    (74, 1.0): (
        11.9731, 10.8209, 9.84616, 8.98516, 8.22606, 7.55502, 6.95797, 6.4221, 5.9362,
        5.49402, 5.09054, 4.72033, 4.37692, 4.05532, 3.7533, 3.46767, 3.19541, 2.93381,
        2.68008, 2.55611, 2.43377, 2.33719, 2.23862, 2.21397, 2.19514, 2.19299, 2.19104,
        2.19079, 2.19056, 2.18941,
    ),
    (74, 10.0): (
        11.5735, 10.5727, 9.85857, 9.21301, 8.62476, 8.0851, 7.59062, 7.13732, 6.72174,
        6.34018, 5.98847, 5.66128, 5.35133, 5.05168, 4.75689, 4.45722, 4.13277, 3.7393,
        3.2138, 2.87466, 2.45823, 2.05312, 1.56906, 1.43027, 1.35023, 1.35045, 1.35265,
        1.34892, 1.3365, 1.35163,
    ),
    (74, 100.0): (
        11.3685, 10.5113, 9.97962, 9.49579, 9.05602, 8.65768, 8.2994, 7.97962, 7.69711,
        7.45052, 7.23811, 7.05699, 6.90195, 6.76849, 6.65477, 6.55447, 6.44733, 6.27302,
        5.92332, 5.62272, 5.14944, 4.46454, 2.93327, 2.23367, 1.45372, 1.33587, 1.25354,
        1.2442, 1.23617, 1.23749,
    ),
}  # fmt: skip
# ESTAR radiative stopping, MeV cm^2/g (NIST SRD 124), at 0.1, 1 and 10 MeV.
_ESTAR = {(6, 0.1): 0.003414, (6, 1.0): 0.01053, (6, 10.0): 0.1513,
          (74, 0.1): 0.04084, (74, 1.0): 0.1159, (74, 10.0): 1.132}  # fmt: skip
_MOLAR_MASS = {6: 12.011, 74: 183.84}
_SYMBOL = {6: "C", 74: "W"}


def _excerpt_table() -> SeltzerBergerTable:
    energies = np.array([0.1, 1.0, 10.0, 100.0])
    chi = np.ones((100, len(_KAPPA), energies.size))
    for (Z, energy), row in _SELTZER_BERGER_CHI_MB.items():
        chi[Z - 1, :, list(energies).index(energy)] = row
    return SeltzerBergerTable(energies, np.array(_KAPPA), chi)


@pytest.mark.parametrize(("Z", "energy"), sorted(_ESTAR))
def test_seltzer_berger_first_moment_reproduces_estar(Z, energy):
    # Limiting case: ESTAR radiative stopping is the Seltzer-Berger first
    # moment, S/rho = (N_A/A) (Z^2/beta^2) T integral(chi dkappa).
    table = _excerpt_table()
    moment_mb = np.trapezoid(table.chi(Z, energy), table.kappa)
    stopping = 6.02214076e23 / _MOLAR_MASS[Z] * Z**2 / beta_squared(energy) * energy
    np.testing.assert_allclose(stopping * moment_mb * 1e-27, _ESTAR[(Z, energy)], rtol=0.01)


def _synthetic_text(n_energy=3, n_kappa=4):
    energy = np.geomspace(0.01, 1.0, n_energy)
    kappa = np.linspace(0.0, 1.0, n_kappa)
    chi = np.arange(1, 100 * n_energy * n_kappa + 1, dtype=float)
    body = " ".join(f"{v:g}" for v in (*energy, *kappa))
    data = "\n".join(" ".join(f"{v:g}" for v in chi[i : i + 6]) for i in range(0, chi.size, 6))
    return f"BREME.DAT: synthetic\n{n_energy} {n_kappa}\n{body}\nBREMX.DAT\n{data}\n", chi


def test_parser_reads_kappa_major_blocks_per_element():
    text, chi = _synthetic_text()
    table = parse_seltzer_berger(text)
    assert table.chi_mb.shape == (100, 4, 3)
    # Each element holds n_kappa consecutive blocks of n_energy values.
    np.testing.assert_array_equal(table.chi_mb[0, 1], chi[3:6])
    np.testing.assert_array_equal(table.chi_mb[99, 3], chi[-3:])


def test_parser_rejects_truncated_table():
    text, _ = _synthetic_text()
    with pytest.raises(ValueError, match="chi values"):
        parse_seltzer_berger(text.rsplit("\n", 2)[0])


def test_missing_table_is_actionable_and_digest_is_pinned(tmp_path, monkeypatch):
    with pytest.raises(SeltzerBergerUnavailableError, match="--download"):
        load_seltzer_berger(tmp_path / "absent.data")
    text, _ = _synthetic_text()
    path = tmp_path / "nist_brems.data"
    path.write_text(text)
    with pytest.raises(ValueError, match="SHA-256"):
        load_seltzer_berger(path)
    monkeypatch.setattr(
        brem_sources, "SELTZER_BERGER_SHA256", hashlib.sha256(text.encode()).hexdigest()
    )
    assert load_seltzer_berger(path).chi_mb.shape == (100, 4, 3)


def test_installed_table_matches_the_committed_excerpt():
    try:
        table = load_seltzer_berger()
    except SeltzerBergerUnavailableError as exc:
        pytest.skip(str(exc))
    np.testing.assert_array_equal(table.kappa, _KAPPA)
    for (Z, energy), row in _SELTZER_BERGER_CHI_MB.items():
        # The excerpt keeps six significant figures.
        np.testing.assert_allclose(table.chi(Z, energy), row, rtol=5e-6)


@pytest.mark.parametrize("Z", [6, 74])
def test_released_bremslib_tracks_seltzer_berger(Z):
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.bremslib import tables as bremslib_tables

    element = _SYMBOL[Z]
    try:
        tables = bremslib_tables.load_bremsstrahlung_tables([element])
    except TableNotFoundError as exc:
        pytest.skip(f"released BremsLib tables are not installed: {exc}")
    results = compare_sources(
        _excerpt_table(),
        [(element, Z)],
        (0.1, 1.0, 10.0),
        models=("bremslib",),
        bremslib_tables=tables,
    )
    gated = (np.array(_KAPPA) >= 0.05) & (np.array(_KAPPA) <= 0.95)
    # Both sides include electron-electron bremsstrahlung (BremsLib through
    # the Seltzer-Berger 1985 eta). C and W stay inside 6 % in moment here,
    # tighter than the catalogue gate's 10 % (Seltzer-Berger 1986, p. 346);
    # the sweep reaches 1.12 pointwise for B and C at k/T = 0.05, 0.4-1 MeV
    # (checks/brem_source_comparison.py).
    for result in results:
        ratio = result.chi_ratio[gated]
        assert np.all(np.abs(ratio - 1.0) <= 0.13), (result.incident_energy_MeV, ratio)
        assert abs(result.first_moment_ratio - 1.0) <= 0.06


@pytest.mark.parametrize("Z", [6, 74])
def test_extended_bremslib_first_moment_tracks_seltzer_berger_at_100_mev(Z):
    """#439 extension rows: the first moment keeps the 30 MeV bound (1 +/- 0.06).

    Pointwise ratios on the library columns are BremsLib data (pinned to the
    library elsewhere) and the filled tip ``kappa > 0.95`` shifts the moment by
    at most 0.24 %, so both are reported by ``checks/brem_source_comparison.py``,
    not gated here.
    """
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.bremslib import tables as bremslib_tables

    element = _SYMBOL[Z]
    try:
        tables = bremslib_tables.load_bremsstrahlung_tables([element])
    except TableNotFoundError as exc:
        pytest.skip(f"released BremsLib tables are not installed: {exc}")
    (result,) = compare_sources(
        _excerpt_table(), [(element, Z)], (100.0,), models=("bremslib",), bremslib_tables=tables
    )
    assert abs(result.first_moment_ratio - 1.0) <= 0.06


def _comparison(element, Z, energy, *, chi=1.0, moment=1.0, model="bremslib"):
    from pyrite.validation.brem_sources import SourceComparison

    kappa = np.array(_KAPPA)
    return SourceComparison(
        model=model,
        element=element,
        atomic_number=Z,
        incident_energy_MeV=energy,
        kappa=kappa,
        chi_ratio=np.where((kappa >= 0.05) & (kappa <= 0.95), chi, 1.0),
        hard_cross_section_ratio=1.0,
        first_moment_ratio=moment,
    )


def test_gate_domain_ungates_h_and_the_cited_li_extension_moment():
    from checks import brem_source_comparison as check

    assert set(check.UNGATED_ELEMENTS) == {1}
    hydrogen = check.UNGATED_ELEMENTS[1]
    assert "p. 348" in hydrogen and "p. 35" in hydrogen
    assert set(check.UNGATED_KINDS) == {3}
    lithium = check.UNGATED_KINDS[3]
    # #1359: Li pointwise chi is gated again (30 MeV, k/T = 0.05: 1.1301 -> 1.105).
    assert set(lithium) == {"extension_moment"}
    assert "p. 347" in lithium["extension_moment"] and "#1073" in lithium["extension_moment"]
    assert "policy" not in " ".join(lithium.values())


def test_gate_violations_gate_li_chi_and_band_moment_but_not_its_extension():
    from checks import brem_source_comparison as check

    kappa = np.array(_KAPPA)
    reported = [
        _comparison("Li", 3, 1.0, chi=1.12, moment=1.07),
        _comparison("Li", 3, 50.0, chi=1.3, moment=1.072),
    ]
    assert check.gate_violations(reported, kappa) == []
    failing = [_comparison("Li", 3, 1.0, chi=1.14, moment=1.11)]
    kinds = [(f[0], f[1], f[2]) for f in check.gate_violations(failing, kappa)]
    assert kinds == [("Li", 1.0, "chi"), ("Li", 1.0, "moment")]


def test_gate_moment_bands_follow_seltzer_berger_and_the_extension_decision():
    from checks import brem_source_comparison as check

    assert [band[:3] for band in check.MOMENT_TOLERANCE_BANDS] == [
        (0.01, 30.0, 0.10),
        (30.0, 100.0, 0.06),
    ]
    assert "p. 346" in check.MOMENT_TOLERANCE_BANDS[0][3]
    assert "#439" in check.MOMENT_TOLERANCE_BANDS[1][3]
    assert check.moment_tolerance(0.008) is None
    assert check.moment_tolerance(0.01) == check.moment_tolerance(30.0) == 0.10
    assert check.moment_tolerance(50.0) == 0.06
    assert check.POINTWISE_TOLERANCE == 0.13


def test_gate_violations_skip_ungated_and_apply_the_bands():
    from checks import brem_source_comparison as check

    kappa = np.array(_KAPPA)
    passing = [
        _comparison("H", 1, 1.0, chi=1.27, moment=1.13),
        _comparison("Li", 3, 1.0, chi=1.12, moment=1.07),
        _comparison("C", 6, 1.0, chi=1.12, moment=1.09),
        _comparison("C", 6, 50.0, chi=1.3, moment=1.05),
        _comparison("C", 6, 0.005, chi=1.3, moment=1.3),
        _comparison("C", 6, 1.0, chi=2.0, moment=2.0, model="eedl"),
    ]
    assert check.gate_violations(passing, kappa) == []
    failing = [
        _comparison("C", 6, 1.0, moment=1.11),
        _comparison("C", 6, 1.0, chi=1.14),
        _comparison("C", 6, 50.0, moment=1.07),
    ]
    kinds = [(f[0], f[1], f[2]) for f in check.gate_violations(failing, kappa)]
    assert kinds == [("C", 1.0, "moment"), ("C", 1.0, "chi"), ("C", 50.0, "moment")]


@pytest.mark.parametrize("energy", [0.099, 100.001, np.inf, np.nan])
def test_reference_refuses_energies_outside_loaded_grid(energy):
    with pytest.raises(ValueError, match=r"Seltzer-Berger.*MeV"):
        _excerpt_table().chi(14, energy)


def test_high_energy_seltzer_berger_moments_match_estar():
    """Unsuppressed reference only. Use the same 1% integration budget as below 100 MeV."""
    try:
        table = load_seltzer_berger()
    except SeltzerBergerUnavailableError as exc:
        pytest.skip(str(exc))
    # ESTAR RLOSS in MeV cm²/g. Through 1 GeV see checks/reference/estar.
    # 3 and 10 GeV: https://physics.nist.gov/PhysRefData/Star/Text/ESTAR-t.html
    # materials 014 and 074, additional energies 3000 and 10000 MeV, 2026-12-13.
    for z, mass, reference in (
        (14, 28.0855, (12.98, 44.59, 135.5, 454.4)),
        (74, 183.84, (42.54, 145.2, 439.8, 1472.0)),
    ):
        for energy, expected in zip((300, 1000, 3000, 10000), reference, strict=True):
            moment_mb = np.trapezoid(table.chi(z, energy), table.kappa)
            stopping = 6.02214076e23 / mass * z**2 / beta_squared(energy) * energy
            np.testing.assert_allclose(stopping * moment_mb * 1e-27, expected, rtol=0.01)
