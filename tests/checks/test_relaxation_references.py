"""Offline checks for the reference-only relaxation comparison (#196).

Validation: characteristic-radiation
"""

import numpy as np
import pytest

from checks import relaxation_references as study
from pyrite.montecarlo.spectrum.characteristic import load_characteristic_cross_sections


def test_reference_counts_both_holes_and_keeps_subthreshold_feed():
    # Half of K decays make two L3 holes. The other half make one, even
    # though the photon at the scoring boundary is not counted.
    events = [
        ("K", ("L3", "L3"), 0.5, 1.0),
        ("K", ("L3",), 0.5, 50.0),
        ("L3", ("M1",), 0.25, 800.0),
        ("L3", ("M1", "M1"), 0.75, 500.0),
    ]
    result = study.reference_spectrum(("K", "L3"), events)
    np.testing.assert_allclose(result[:, :3], [[0, 0.375, 0], [0, 0.25, 0]])
    with pytest.raises(ValueError, match="branch"):
        study.reference_spectrum(("K", "L3"), events[:-1])
    with pytest.raises(ValueError, match="branch"):
        study.reference_spectrum(("K",), [("K", ("L1",), -0.1, 450.0), ("K", ("L2",), 1.1, 350.0)])


def test_pdrelax_terminal_pair_and_m_gamma(tmp_path):
    path = tmp_path / "pdrelax.p11"
    path.write_text("16 25\n79 7 30 30 0.6 20.0 *\n79 7 14 0 0.4 2400.0\n")
    events = study._pdrelax(path)[79]
    assert events[0][1] == ("outer", "outer")
    spectrum = study.reference_spectrum(("M3",), events)
    np.testing.assert_allclose(spectrum[0], [0, 0, 0.4, 0, 0, 0, 0.4])


def test_mcdf_intensities_are_counts_and_auger_pairs_are_split(tmp_path):
    for kind, holes, weight in (("diagram", "3d", "0.75"), ("auger", "3s_4s", "0.25")):
        fields = ["-"] * 17
        fields[1], fields[7] = " 2p ", holes
        fields[13:16] = ["900", weight, "678"]
        (tmp_path / f"Cu_spectrum_{kind}.txt").write_text("header\n" + "\t".join(fields))
    assert list(study._copper_mcdf(tmp_path)) == [
        ("2p", ("3d",), 0.75, 900.0),
        ("2p", ("3s", "4s"), 0.25, 900.0),
    ]


def test_grouped_copper_repopulates_the_same_orbital():
    # A 2p vacancy may make a new 2p vacancy. With a single exit channel
    # the eventual photon count must be one, not the first-step 3/4.
    events = [("2p", ("2p", "4s"), 0.25, 4.0), ("2p", ("3d",), 0.75, 930.0)]
    result = study.reference_spectrum(("2p",), events)
    assert result[0, 1] == pytest.approx(1.0)


def test_kll_counts_events_once_and_conditions_on_distinct_denominators():
    branches = [
        (("L1", "L1"), 0.1),
        (("L3", "L1"), 0.2),
        (("L2", "L3"), 0.1),
        (("M1", "L1"), 0.1),
    ]
    np.testing.assert_allclose(study.kll_fractions(branches), [0.8, 0.25, 0.5, 0.25])


def test_independent_gold_m_cascade():
    # Carreras et al. Table III, Au [43]. M3 feeds M5 directly and via M4.
    result = study.gold_m_reference()
    assert result[2, 2] == pytest.approx((0.777 + 0.119 * 0.047) * 0.0253)
    np.testing.assert_allclose(result[4], [0, 0, 0.0253])


def test_gold_m_photons_include_both_origins_of_mz():
    table = load_characteristic_cross_sections("Au")
    result = study.gold_m_production(table)
    # An M5 hole cannot feed any other M subshell. Every M5 photon,
    # including its share of the joint M4,5 line, is above threshold.
    i = table.ionization_shell_labels.index("M5")
    assert table.line_yield_per_vacancy[i, table.line_labels.index("Mz")] > 0
    m_lines = [label.startswith("M") for label in table.line_initial_shell]
    np.testing.assert_allclose(result[4], [0, 0, table.line_yield_per_vacancy[i, m_lines].sum()])


def test_copper_ck_excludes_the_radiative_feed_in_the_inclusive_ratio():
    table = load_characteristic_cross_sections("Cu")
    ck, main, inclusive = study._copper_ratios(table)
    # Cu MF=28 L2-L3N1 and L2-L3 FTR. The latter adds a vacancy but is
    # radiative, so the inclusive proxy alone includes it.
    assert ck == pytest.approx(0.00894776, rel=1e-11)
    assert 2 * (inclusive / main - 1) == pytest.approx(ck + 5.18584e-10, rel=1e-11)


def test_gold_production_in_barns_and_same_subshell_cancellation():
    # At 51.07 keV the K shell is closed. A second point above threshold
    # changes the population feeding L1 and L3 without changing their ratios.
    energy = np.array([51.07, 100.43])
    au = load_characteristic_cross_sections("Au")
    scaled = load_characteristic_cross_sections("Au", fluorescence_yields="elam")
    default = study.gold_l_observables(au, energy)
    elam = study.gold_l_observables(scaled, energy)
    # Independent fixed-column MF=23/28 calculation, rounded to 0.0001 b.
    np.testing.assert_allclose(default[:, 0], [93.8157, 95.2713], rtol=0, atol=5e-5)
    # Lℓ/α cancels L3, γ2/γ3 cancels L1. Raw L1–N2 and L1–N3 FTRs.
    for values in (default, elam):
        np.testing.assert_allclose(values[:, 1], 0.058582932283, rtol=1e-10)
        np.testing.assert_allclose(values[:, 4], 0.00694594 / 0.00863255, rtol=1e-12)


def test_reference_files_required_and_pinned(tmp_path):
    assert study.main([str(tmp_path)]) == 2
    (tmp_path / "pdrelax.p11").write_text("wrong database")
    assert study.main([str(tmp_path)]) == 1
