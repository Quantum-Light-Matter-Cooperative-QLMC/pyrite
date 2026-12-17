"""EEDL characteristic-radiation parser, units, and runner integration."""

import hashlib

import numpy as np
import pytest
import xraydb

from pyrite._backend import REAL, xp
from pyrite._spectral_components import cxr_spectrum
from pyrite.montecarlo.spectrum import characteristic
from tests.helpers import scaled_rtol


def _zero_mu(_composition, energy):
    """Transparent stand-in for ``_mu_total_inv_ang``.

    The real coefficient returns on the device of its input, so the stub has to
    as well: a NumPy-returning lambda blows up under ``PYRITE_TEST_BACKEND=cuda``
    the moment it is handed a CuPy energy array.
    """
    return xp.zeros_like(xp.asarray(energy, dtype=REAL))


def _carbon_segments(lengths: list[float]) -> dict[str, object]:
    lengths_array = np.asarray(lengths, dtype=float)
    z_mid = np.cumsum(lengths_array) - 0.5 * lengths_array
    return {
        "r_mid": np.column_stack((np.zeros_like(z_mid), np.zeros_like(z_mid), z_mid)),
        "v_hat": np.tile([0.0, 0.0, 1.0], (lengths_array.size, 1)),
        "L_ang": lengths_array,
        "E_keV": np.full(lengths_array.size, 30.0),
        "elec_id": np.zeros(lengths_array.size, dtype=int),
        "layer": np.zeros(lengths_array.size, dtype=int),
        "Ne": 1,
        "thickness_ang": float(lengths_array.sum()),
    }


def test_fetched_eedl_bytes_match_pinned_checksum():
    """Guard the pin against line-ending renormalization.

    Upstream EEDL ships 75-column CRLF records; any copy step that normalizes
    text to LF rewrites these bytes and breaks the pin, so assert the
    installed bytes directly rather than only through the loader.
    """
    from pyrite.datasets import require_dataset

    path = require_dataset("eedl")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    assert digest == characteristic.CHARACTERISTIC_EEDL_SHA256
    with path.open("rb") as stream:
        assert stream.readline().endswith(b"\r\n"), "CRLF lost to eol normalization"


def test_fetched_eadl_bytes_match_published_file():
    """Keep the cascade's source file byte-for-byte reproducible."""
    from pyrite.datasets import require_dataset

    path = require_dataset("eadl")

    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "78ccf8a4e07c1c120a2e3d94ff051aab2180d151f35e8bc3406d52df5af5e88c"
    )
    assert (
        characteristic.CHARACTERISTIC_EADL_SHA256 == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    with path.open("rb") as stream:
        assert stream.readline().endswith(b"\r\n"), "CRLF lost to eol normalization"


def test_packaged_carbon_eedl_values_and_relaxation_join():
    table = characteristic.load_characteristic_cross_sections("C")

    assert table.atomic_number == 6
    assert table.ionization_shell_labels == ("K",)
    assert table.shell_binding_energy_eV[0] == 288.0
    sigma_k_30kev = np.interp(
        30_000.0,
        table.projectile_energy_eV_by_shell[0],
        table.ionization_cross_sections_cm2_by_shell[0],
    )
    # 2025 EEDL MF=23/MT=534, linearly interpolated at 30 keV. Every check
    # here passes ``atol=0.0``: the default 1e-8 absolute tolerance dwarfs a
    # ~5.4e-20 cm^2 cross section, so even zero would satisfy it.
    assert np.isclose(sigma_k_30kev, 5.4137330932220697e-20, rtol=1.0e-13, atol=0.0)
    assert np.isclose(table.line_yield_per_vacancy[0].sum(), 0.001682088, rtol=1e-12, atol=0.0)
    assert set(table.line_energy_eV) == {277.0}
    ka1 = table.line_labels.index("Ka1")
    # A Lorentzian transition width is the sum of the initial- and final-hole
    # widths: C K (0.0868 eV) + C L3 (0.0045 eV).
    assert np.isclose(table.cxr_fwhm_eV[ka1], 0.0913, atol=0.0)
    assert not table.shell_binding_energy_eV.flags.writeable
    assert not table.cxr_fwhm_eV.flags.writeable


def test_host_shell_ionization_rates_do_not_require_relaxation(monkeypatch):
    def unexpected_relaxation(*_args, **_kwargs):
        raise AssertionError("host shell rates must not consult xraydb")

    monkeypatch.setattr(characteristic.xraydb, "xray_edge", unexpected_relaxation)
    shells = characteristic.load_eedl_shell_ionization("C")

    assert [shell.shell_designator for shell in shells[:4]] == [1, 2, 3, 4]
    assert shells[0].binding_energy_eV == 288.0
    sigma_k = np.interp(30_000.0, shells[0].projectile_energy_eV, shells[0].cross_section_cm2)
    assert np.isclose(sigma_k, 5.4137330932220697e-20, rtol=1e-13, atol=0.0)
    assert not shells[0].cross_section_cm2.flags.writeable


def test_characteristic_single_track_matches_n_l_sigma_omega_over_four_pi(monkeypatch):
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    energy = np.arange(250.0, 291.0, 1.0)
    density_ang3 = 0.1
    length_ang = 100.0

    spectrum = characteristic.mc_characteristic_spectrum(
        _carbon_segments([length_ang]),
        energy,
        composition=[("C", density_ang3)],
        electron_limit=1,
    )

    table = characteristic.load_characteristic_cross_sections("C")
    sigma_k = np.interp(
        30_000.0,
        table.projectile_energy_eV_by_shell[0],
        table.ionization_cross_sections_cm2_by_shell[0],
    )
    edges, _widths = characteristic._energy_bin_edges_and_widths(energy)
    captured_yield = sum(
        table.line_yield_per_vacancy[0, cxr_index]
        * characteristic._lorentzian_bin_weights(edges, line_energy, line_fwhm).sum()
        for cxr_index, (line_energy, line_fwhm) in enumerate(
            zip(table.line_energy_eV, table.cxr_fwhm_eV, strict=True)
        )
        if line_energy > table.recommended_cutoff_eV
    )
    # Each source branch is multiplied by the independently evaluated physical
    # Lorentzian mass captured by this finite window. Branch intensities and
    # omitted tails are deliberately not renormalized.
    expected = (
        density_ang3 * 1.0e24 * length_ang * 1.0e-8 * sigma_k * captured_yield / (4.0 * np.pi)
    )
    # Uniform 1 eV bins: the density sum is the bin-integrated photon yield.
    # The 41-bin reduction runs at the backend's REAL, so fp32 justifies the
    # bin count as the amplification; fp64 keeps the original bound.
    assert np.isclose(
        spectrum.sum(),
        expected,
        rtol=scaled_rtol(2.0e-13, eps_multiple=energy.size),
        atol=0.0,
    )


def test_constant_energy_segment_subdivision_preserves_characteristic_yield(monkeypatch):
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    energy = np.arange(250.0, 291.0, 1.0)
    common = dict(E_grid_eV=energy, composition=[("C", 0.1)], electron_limit=1)

    whole = characteristic.mc_characteristic_spectrum(_carbon_segments([100.0]), **common)
    split = characteristic.mc_characteristic_spectrum(_carbon_segments([50.0, 50.0]), **common)

    np.testing.assert_allclose(split, whole, rtol=2.0e-13, atol=0.0)


def test_lorentzian_bin_weights_preserve_physical_window_mass():
    narrow_edges = np.array([9.0, 10.0, 11.0])
    wide_edges = np.array([8.0, 9.0, 10.0, 11.0, 12.0])

    narrow = characteristic._lorentzian_bin_weights(narrow_edges, 10.0, 2.0)
    wide = characteristic._lorentzian_bin_weights(wide_edges, 10.0, 2.0)

    np.testing.assert_allclose(narrow, [0.25, 0.25], rtol=0.0, atol=1.0e-15)
    np.testing.assert_array_equal(narrow, wide[1:3])
    assert narrow.sum() == 0.5
    assert narrow.sum() < wide.sum() < 1.0


def test_characteristic_line_is_bin_integrated_physically_truncated_lorentzian(monkeypatch):
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    energy = np.arange(275.0, 279.0001, 0.02)
    density_ang3 = 0.1
    length_ang = 100.0

    spectrum = characteristic.mc_characteristic_spectrum(
        _carbon_segments([length_ang]),
        energy,
        composition=[("C", density_ang3)],
        electron_limit=1,
    )

    table = characteristic.load_characteristic_cross_sections("C")
    sigma_k = np.interp(
        30_000.0,
        table.projectile_energy_eV_by_shell[0],
        table.ionization_cross_sections_cm2_by_shell[0],
    )
    edges, widths = characteristic._energy_bin_edges_and_widths(energy)
    captured_yield = sum(
        table.line_yield_per_vacancy[0, cxr_index]
        * characteristic._lorentzian_bin_weights(edges, line_energy, line_fwhm).sum()
        for cxr_index, (line_energy, line_fwhm) in enumerate(
            zip(table.line_energy_eV, table.cxr_fwhm_eV, strict=True)
        )
        if line_energy > table.recommended_cutoff_eV
    )
    expected = (
        density_ang3 * 1.0e24 * length_ang * 1.0e-8 * sigma_k * captured_yield / (4.0 * np.pi)
    )

    assert np.count_nonzero(spectrum) == spectrum.size
    # Same reduction-length argument as the 1 eV-bin case above, over the 201
    # bins of this finer grid.
    assert np.isclose(
        np.sum(spectrum * widths),
        expected,
        rtol=scaled_rtol(2.0e-13, eps_multiple=energy.size),
        atol=0.0,
    )
    peak = int(np.argmax(spectrum))
    # Mirrored bins differ only by the rounding of equal bin weights, so a few
    # ulps of REAL is the whole budget here.
    np.testing.assert_allclose(
        spectrum[peak - 5 : peak],
        spectrum[peak + 1 : peak + 6][::-1],
        rtol=scaled_rtol(1.0e-9, eps_multiple=4.0),
        atol=0.0,
    )


def test_off_grid_line_contributes_only_its_physical_tail(monkeypatch):
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    energy = np.arange(280.0, 284.0001, 0.02)

    spectrum = characteristic.mc_characteristic_spectrum(
        _carbon_segments([100.0]),
        energy,
        composition=[("C", 0.1)],
        electron_limit=1,
    )

    table = characteristic.load_characteristic_cross_sections("C")
    assert np.all((table.line_energy_eV < energy[0]) | (table.line_energy_eV > energy[-1]))
    assert np.all(spectrum > 0.0)
    edges, widths = characteristic._energy_bin_edges_and_widths(energy)
    wide_edges = np.array([250.0, 300.0])
    narrow_mass = characteristic._lorentzian_bin_weights(
        edges, table.line_energy_eV[-1], table.cxr_fwhm_eV[-1]
    ).sum()
    wide_mass = characteristic._lorentzian_bin_weights(
        wide_edges, table.line_energy_eV[-1], table.cxr_fwhm_eV[-1]
    ).sum()
    assert 0.0 < narrow_mass < wide_mass < 1.0
    assert np.sum(spectrum * widths) > 0.0


def test_energy_bin_edges_clamp_negative_first_edge_to_physical_floor():
    # First spacing (99) exceeds the start (1.0), so the mirrored reflection
    # 1.0 - 0.5*99 = -48.5 would be an unphysical negative photon energy.
    grid = np.array([1.0, 100.0, 101.0])

    edges, widths = characteristic._energy_bin_edges_and_widths(grid)

    assert edges[0] == 0.0
    assert widths[0] == edges[1] - 0.0
    np.testing.assert_array_equal(edges[1:], [50.5, 100.5, 101.5])
    assert np.all(widths > 0.0)


def test_energy_bin_edges_leave_ordinary_first_edge_unclamped():
    grid = np.arange(250.0, 291.0, 1.0)

    edges, _widths = characteristic._energy_bin_edges_and_widths(grid)

    assert edges[0] == grid[0] - 0.5 * (grid[1] - grid[0])
    assert edges[0] > 0.0


def test_characteristic_line_window_mass_conserves_captured_plus_truncated():
    energy = np.arange(275.0, 279.0001, 0.02)

    report = characteristic.characteristic_line_window_mass(energy, "C")

    table = characteristic.load_characteristic_cross_sections("C")
    physically_relevant = {
        label
        for label, line_energy in zip(table.line_labels, table.line_energy_eV, strict=True)
        if line_energy > table.recommended_cutoff_eV
    }
    assert set(report) == physically_relevant
    for captured, truncated in report.values():
        assert 0.0 <= captured <= 1.0
        assert np.isclose(captured + truncated, 1.0, rtol=0.0, atol=1.0e-12)
    # The K-alpha lines sit inside this narrow window: most of their mass is
    # captured, not truncated.
    ka1_captured, ka1_truncated = report["Ka1"]
    assert ka1_captured > 0.9
    assert ka1_truncated < 0.1


def test_characteristic_line_window_mass_reports_full_truncation_off_grid():
    # Far below every carbon line: captured mass rounds to zero and the
    # truncated tail is (numerically) the whole line, i.e. nothing is
    # silently redistributed into a window that cannot see the line at all.
    report = characteristic.characteristic_line_window_mass(np.array([1.0, 2.0]), "C")

    for captured, truncated in report.values():
        assert captured == pytest.approx(0.0, abs=1.0e-4)
        assert truncated == pytest.approx(1.0, abs=1.0e-4)


def test_severely_truncated_window_warns_instead_of_silently_dropping_mass(monkeypatch):
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    # The K-alpha centroid (277.0 eV) sits inside this window, but the window
    # is only ~0.9 FWHM wide, so most of the physical Lorentzian mass is
    # truncated at its edges rather than captured.
    energy = np.array([276.98, 277.02])

    with pytest.warns(RuntimeWarning, match="truncates"):
        characteristic.mc_characteristic_spectrum(
            _carbon_segments([100.0]),
            energy,
            composition=[("C", 0.1)],
            electron_limit=1,
        )


def test_well_covered_window_does_not_warn_about_truncation(monkeypatch, recwarn):
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    energy = np.arange(275.0, 279.0001, 0.02)

    characteristic.mc_characteristic_spectrum(
        _carbon_segments([100.0]),
        energy,
        composition=[("C", 0.1)],
        electron_limit=1,
    )

    assert not any(issubclass(w.category, RuntimeWarning) for w in recwarn.list)


def test_characteristic_enforces_one_keV_transport_validity_floor(monkeypatch):
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)

    with np.testing.assert_raises_regex(ValueError, "requires E_cut_keV >= 1 keV"):
        characteristic.mc_characteristic_spectrum(
            _carbon_segments([100.0]),
            np.arange(250.0, 291.0),
            composition=[("C", 0.1)],
            E_cut_keV=0.5,
        )

    sub_floor = _carbon_segments([100.0])
    sub_floor["E_keV"] = np.array([0.75])
    spectrum = characteristic.mc_characteristic_spectrum(
        sub_floor,
        np.arange(250.0, 291.0),
        composition=[("C", 0.1)],
    )
    np.testing.assert_array_equal(spectrum, 0.0)


def test_absorber_elements_do_not_load_unused_ionization_tables(monkeypatch):
    loaded = []
    real_load = characteristic.load_characteristic_cross_sections

    def tracked_load(element, **kwargs):
        loaded.append(element)
        return real_load(element, **kwargs)

    monkeypatch.setattr(characteristic, "load_characteristic_cross_sections", tracked_load)
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    characteristic.mc_characteristic_spectrum(
        _carbon_segments([100.0]),
        np.arange(250.0, 291.0),
        composition=[("C", 0.1)],
        layers=[(0.0, 100.0, [("C", 0.1)]), (100.0, 200.0, [("W", 0.05)])],
        electron_limit=1,
    )

    assert loaded == ["C"]


def test_runner_keeps_characteristic_separate_from_both_line_modes(monkeypatch):
    from pyrite.montecarlo import runner

    energy = np.array([100.0, 200.0, 300.0])
    brem_energy = np.array([100.0, 150.0, 250.0, 300.0])
    characteristic_line = np.array([0.1, 0.3, 0.5])
    segments = {
        "L_ang": np.array([1.0]),
        "Ne": 1,
        "n_backscattered": 0,
        "n_missed": 0,
    }
    monkeypatch.setattr(runner.case_driver, "_segments_on_device", lambda value: value)
    monkeypatch.setattr(
        runner,
        "_cxr_for_segments",
        lambda *_args, coherent, **_kwargs: np.full(energy.shape, 2.0 if coherent else 1.0),
    )
    monkeypatch.setattr(
        runner,
        "_characteristic_from_segments",
        lambda _segments, grid, *_args, **_kwargs: (
            np.testing.assert_array_equal(grid, energy) or characteristic_line
        ),
    )
    monkeypatch.setattr(
        runner,
        "_brem_wide_from_segments",
        lambda *_args, **_kwargs: np.zeros(brem_energy.shape),
    )

    output = runner._spectrum_case_impl(
        {
            "name": "case",
            "crystal": "hopg",
            "E0_keV": 30.0,
            "composition": [("C", 0.1)],
            "coherent_emission": True,
        },
        {
            "E_grid": energy,
            "E_brem": brem_energy,
            "n_hat": np.array([0.0, 0.0, -1.0]),
            "segs": segments,
            "Ne_lines": 1,
            "Ne_brem": 1,
            "groove": None,
        },
    )

    np.testing.assert_array_equal(output["spec_characteristic"], characteristic_line)
    np.testing.assert_array_equal(output["spec"], np.full(energy.shape, 1.0))
    np.testing.assert_array_equal(output["spec_coherent"], np.full(energy.shape, 2.0))
    np.testing.assert_array_equal(cxr_spectrum(output), 1.0 + characteristic_line)
    np.testing.assert_array_equal(cxr_spectrum(output, coherent=True), 2.0 + characteristic_line)


def test_carbon_l_subshells_bound_below_the_cutoff_are_not_primaries():
    """C L1-L3 (< 20 eV) can never radiate above the 50 eV floor."""
    table = characteristic.load_characteristic_cross_sections("C")

    assert table.ionization_shell_labels == ("K",)
    assert table.relaxation_shell_labels == ("K", "L1", "L2", "L3")
    assert table.vacancy_transfer.shape == (1, 4)
    assert not table.vacancy_transfer.flags.writeable


def test_carbon_k_emission_is_the_eadl_radiative_branch():
    """Source values: EADL2025 Z=6 K radiative FTR (K-L2, K-L3)."""
    table = characteristic.load_characteristic_cross_sections("C")
    elam = characteristic.load_characteristic_cross_sections("C", fluorescence_yields="elam")

    np.testing.assert_allclose(
        table.line_yield_per_vacancy[0], [0.000561488, 0.0011206], rtol=1e-15, atol=0
    )
    assert table.shell_fluorescence_yield[0] == pytest.approx(0.001682088, rel=1e-12)
    # Elam/Krause C omega_K is 0.0014; the flag rescales the radiative branch only.
    assert elam.line_yield_per_vacancy[0].sum() == pytest.approx(0.0014, rel=1e-12)
    assert elam.line_yield_per_vacancy[0, 1] / elam.line_yield_per_vacancy[0, 0] == pytest.approx(
        0.0011206 / 0.000561488, rel=1e-12
    )


def test_copper_lines_join_xraydb_energies_and_keep_eadl_only_transitions():
    table = characteristic.load_characteristic_cross_sections("Cu")
    lines = dict(
        zip(
            table.line_labels,
            zip(table.line_source, table.line_energy_eV, strict=True),
            strict=True,
        )
    )

    assert lines["Ka1"] == ("xraydb", 8046.3)
    assert lines["Kb5"][0] == "xraydb"  # xraydb K-M4,5 claims both EADL K-M4 and K-M5
    assert "Ka3" not in lines  # dipole-forbidden K-L1: no EADL radiative branch
    assert lines["L3-N1"] == ("eadl", 930.38)
    kb5 = table.line_labels.index("Kb5")
    k_row = table.relaxation_shell_labels.index("K")
    k = table.relaxation.subshells[k_row]
    k_m45 = k.radiative_probability[np.isin(k.radiative_final, [8, 9])].sum()
    assert table.radiative_yield_per_decay[k_row, kb5] == pytest.approx(k_m45, rel=1e-15)


def test_cascade_visits_are_the_exact_inverse_of_i_minus_d():
    """Forward substitution against an independent dense solve."""
    for element in ("Si", "Cu", "Au"):
        relaxation = characteristic.load_characteristic_cross_sections(element).relaxation
        daughters, visits = characteristic.vacancy_cascade(relaxation, 50.0)

        assert not np.tril(daughters).any(), "cascade order must make D strictly upper-triangular"
        np.testing.assert_allclose(
            visits, np.linalg.inv(np.eye(len(daughters)) - daughters), rtol=1e-12, atol=1e-12
        )
        n = len(daughters)
        assert not np.linalg.matrix_power(daughters, n).any(), "D must be nilpotent"


def test_cascade_cutoff_above_every_binding_is_the_direct_vacancy_limit():
    relaxation = characteristic.load_characteristic_cross_sections("Cu").relaxation
    daughters, visits = characteristic.vacancy_cascade(relaxation, 1.0e6)

    assert not daughters.any()
    np.testing.assert_array_equal(visits, np.eye(len(visits)))


def test_copper_k_vacancy_feeds_l_emission_and_conserves_probability():
    """Each decay row sums to one plus the number of extra holes it creates."""
    table = characteristic.load_characteristic_cross_sections("Cu")
    relaxation = table.relaxation
    daughters, visits = characteristic.vacancy_cascade(relaxation, 50.0)
    for row, shell in enumerate(relaxation.subshells):
        if shell.binding_energy_eV <= 50.0:
            continue
        radiative = shell.radiative_probability.sum()
        auger = shell.auger_probability.sum()
        assert radiative + auger == pytest.approx(1.0, abs=1e-5)
        assert daughters[row].sum() == pytest.approx(radiative + 2.0 * auger, rel=1e-12)

    k = table.ionization_shell_labels.index("K")
    l_lines = [i for i, shell in enumerate(table.line_initial_shell) if shell.startswith("L")]
    assert table.line_yield_per_vacancy[k, l_lines].sum() > 0.0
    assert visits[0, table.relaxation_shell_labels.index("L3")] == pytest.approx(0.902, abs=5e-4)


def test_relaxation_cutoff_bounds_vacancy_propagation_by_binding_energy():
    """EADL binds Cu L1 at 1103 eV: a 1.2 keV cutoff stops every L decay, not K."""
    table = characteristic.load_characteristic_cross_sections("Cu")
    transfer, yields = characteristic._cascade_line_yields(table, 1200.0)
    k = table.ionization_shell_labels.index("K")
    initial = np.asarray(table.line_initial_shell)

    assert not yields[:, initial != "K"].any()
    k_lines = initial == "K"
    np.testing.assert_allclose(
        yields[k, k_lines], table.radiative_yield_per_decay[0, k_lines], rtol=0, atol=0
    )
    assert transfer[k, table.relaxation_shell_labels.index("L3")] > 0.0


def test_elam_flag_imposes_xraydb_omega_and_keeps_probability():
    table = characteristic.load_characteristic_cross_sections("Cu", fluorescence_yields="elam")
    for label in ("K", "L1", "L2", "L3"):
        index = table.ionization_shell_labels.index(label)
        assert table.shell_fluorescence_yield[index] == pytest.approx(
            xraydb.xray_edge("Cu", label).fyield, rel=1e-12
        )
    daughters, _visits = characteristic.vacancy_cascade(
        table.relaxation, 50.0, fluorescence_yields=table.relaxation_fluorescence_yields
    )
    k = table.relaxation.subshells[0]
    omega = xraydb.xray_edge("Cu", "K").fyield
    assert daughters[0].sum() == pytest.approx(omega + 2.0 * (1.0 - omega), rel=1e-12)
    assert k.fluorescence_yield != pytest.approx(omega, rel=1e-3)


def test_characteristic_rejects_an_unknown_yield_source():
    with pytest.raises(ValueError, match="fluorescence_yields"):
        characteristic.load_characteristic_cross_sections("Cu", fluorescence_yields="krause")


def test_characteristic_model_marker_records_the_eadl_cascade():
    marker = characteristic.CHARACTERISTIC_MODEL

    assert f"eadl-2025-{characteristic.CHARACTERISTIC_EADL_SHA256[:12]}" in marker
    assert marker.endswith(
        "eadl-cascade-eadl-yields-lorentzian-segment-escape-v7/fp64-line-sum-v1/gpu-primary-band-sum-v1"
    )
    assert characteristic.characteristic_model_marker("elam") != marker


def test_light_elements_without_subshells_above_the_cutoff_load_empty_tables():
    """No H or He subshell is bound above 50 eV: nothing can radiate, nothing raises."""
    for element in ("H", "He"):
        table = characteristic.load_characteristic_cross_sections(element)

        assert table.ionization_shell_labels == ()
        assert table.line_labels == ()
        assert table.line_yield_per_vacancy.shape == (0, 0)


_W_ON_SI = [(0.0, 100.0, [("W", 0.063)]), (100.0, 1000.0, [("Si", 0.05)])]


def _w_film_segments(seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n = 64
    z = rng.uniform(1.0, 99.0, n)
    v = rng.normal(size=(n, 3))
    return {
        "r_mid": np.column_stack((np.zeros(n), np.zeros(n), z)),
        "v_hat": v / np.linalg.norm(v, axis=1, keepdims=True),
        "L_ang": rng.uniform(0.5, 1.0, n),
        "E_keV": rng.uniform(12.0, 30.0, n),
        "elec_id": rng.integers(0, 4, n),
        "layer": np.zeros(n, dtype=int),
        "Ne": 4,
        "thickness_ang": 1000.0,
    }


def test_prepared_lines_batch_attenuation_matches_per_line_lookup():
    """One EPDL lookup over every kept line equals the per-line lookups (#1005)."""
    table = characteristic.load_characteristic_cross_sections("W")
    edges, widths = characteristic._energy_bin_edges_and_widths(np.linspace(1.0e3, 1.2e4, 200))
    prepared = characteristic._prepare_lines(
        table, [("W", 0.063)], _W_ON_SI, edges, widths, table.recommended_cutoff_eV
    )
    mu = np.asarray(characteristic._to_cpu(prepared.mu_by_line))
    kept = [
        index
        for index, energy in enumerate(table.line_energy_eV)
        if energy > table.recommended_cutoff_eV
        and np.any(table.line_yield_per_vacancy[:, index] > 0.0)
        and np.any(
            characteristic._lorentzian_bin_weights(edges, energy, table.cxr_fwhm_eV[index]) > 0.0
        )
    ]
    assert mu.shape == (len(_W_ON_SI), len(kept))
    for layer, (_z_top, _z_bot, composition) in enumerate(_W_ON_SI):
        for column, index in enumerate(kept):
            grid = xp.asarray([table.line_energy_eV[index]], dtype=REAL)
            single = characteristic._to_cpu(characteristic._mu_total_inv_ang(composition, grid))
            assert mu[layer, column] == single[0]


def test_prepared_line_cache_is_reused_across_blocks_and_directions(monkeypatch):
    """A case-local cache prepares each element once and changes no output (#1005)."""
    calls = []
    real_prepare = characteristic._prepare_lines

    def counted(*args):
        calls.append(args[0].element)
        return real_prepare(*args)

    monkeypatch.setattr(characteristic, "_prepare_lines", counted)
    energy = np.linspace(1.0e3, 1.2e4, 200)
    common = dict(composition=[("W", 0.063)], layers=_W_ON_SI)
    cache: dict = {}
    for seed in (1, 2):
        for theta in (np.deg2rad(119.0), np.deg2rad(150.0)):
            segments = _w_film_segments(seed)
            fresh = characteristic.mc_characteristic_spectrum(
                segments, energy, theta_obs_rad=theta, **common
            )
            reused = characteristic.mc_characteristic_spectrum(
                segments, energy, theta_obs_rad=theta, _table_cache=cache, **common
            )
            assert np.any(fresh > 0.0)
            np.testing.assert_array_equal(reused, fresh)

    assert calls.count("W") == 5  # four uncached calls plus one cached preparation
    assert len(cache) == 1


def _is_cupy() -> bool:
    return getattr(xp, "__name__", "") == "cupy"


def test_fused_shell_interpolation_is_bitwise_the_per_shell_chain():
    """One-launch shell interpolation replays the per-shell chain exactly (#1005).

    Queries cover table nodes, both ends, out-of-range energies and random
    interior points. Off CuPy the fused entry declines and the scorer keeps
    its per-shell chain; on CuPy it serves FP32 and FP64 builds (#1620).
    """
    from pyrite.montecarlo.spectrum import _characteristic_fused as fused

    table = characteristic.load_characteristic_cross_sections("W")
    shells = characteristic._device_shell_tables(table)
    packed = fused.pack_shell_tables(shells)
    if not _is_cupy():
        assert packed is None
        return
    nodes = np.concatenate([np.asarray(e) for e in table.projectile_energy_eV_by_shell])
    rng = np.random.default_rng(5)
    query_keV = np.concatenate(
        [nodes / 1.0e3, rng.uniform(0.01, 400.0, 20000), [0.0, 1.0e-3, 1.0e5]]
    )
    chain = characteristic._interpolate_shell_cross_sections(table, query_keV, shells)
    one = characteristic._interpolate_shell_cross_sections(table, query_keV, shells, packed)
    assert one.dtype == chain.dtype
    np.testing.assert_array_equal(characteristic._to_cpu(one), characteristic._to_cpu(chain))


def test_fused_weighted_transmission_is_bitwise_the_mean_transmission_chain():
    """Fused segment-mean transmission times path and sigma equals the chain (#1005)."""
    from pyrite.montecarlo.spectrum import _characteristic_fused as fused
    from pyrite.montecarlo.spectrum.segment_escape import mean_transmission

    rng = np.random.default_rng(7)
    rows, lines = 4096, 37
    tau0 = rng.exponential(0.5, (rows, lines))
    # Mix in the series branch (|t1 - t0| <= 1e-4) and exact ties.
    step = np.where(rng.random((rows, lines)) < 0.3, rng.uniform(-1e-4, 1e-4, (rows, lines)), 1.0)
    tau1 = np.abs(tau0 + step * rng.normal(0.0, 2.0, (rows, lines)))
    tau1[:, 0] = tau0[:, 0]
    t0, t1 = xp.asarray(tau0), xp.asarray(tau1)
    path = xp.asarray(rng.uniform(0.0, 3.0, rows), dtype=REAL)
    sigma = xp.asarray(rng.uniform(0.0, 1e-20, (rows, lines)))
    one = fused.weighted_transmission(t0, t1, path, sigma)
    if not _is_cupy():
        assert one is None
        return
    chain = path[:, None] * sigma * mean_transmission(t0, t1, xp=xp)
    np.testing.assert_array_equal(characteristic._to_cpu(one), characteristic._to_cpu(chain))


def test_segment_sum_matches_column_sum_to_float64_reordering():
    """The cuBLAS column sum only reorders the float64 segment sum (#1005)."""
    from pyrite.montecarlo.spectrum import _characteristic_fused as fused

    rng = np.random.default_rng(11)
    weighted = xp.asarray(rng.uniform(0.0, 1e-20, (50000, 41)))
    summed = fused.segment_sum(weighted)
    if not _is_cupy():
        assert summed is None
        return
    reference = characteristic._to_cpu(xp.sum(weighted, axis=0))
    np.testing.assert_allclose(characteristic._to_cpu(summed), reference, rtol=1e-12, atol=0.0)
    np.testing.assert_array_equal(
        characteristic._to_cpu(fused.segment_sum(weighted)), characteristic._to_cpu(summed)
    )


@pytest.mark.parametrize(
    ("element", "density", "layer", "z_range"),
    [("W", 0.063, 0, (1.0, 99.0)), ("Si", 0.05, 1, (101.0, 999.0))],
)
def test_layered_w_si_spectrum_matches_a_per_line_reference(element, density, layer, z_range):
    """Grouped, prepared and fused scoring equals the plain per-line sum (#1005)."""
    from pyrite.montecarlo.spectrum.segment_escape import mean_transmission

    rng = np.random.default_rng(13)
    segments = _w_film_segments(21)
    n = segments["L_ang"].size
    segments["r_mid"][:, 2] = rng.uniform(*z_range, n)
    segments["layer"] = np.full(n, layer)
    energy = np.linspace(1.0e3, 1.2e4, 200)
    composition = [(element, density)]
    spectrum = characteristic.mc_characteristic_spectrum(
        segments, energy, composition=composition, layers=_W_ON_SI, E_cut_keV=1.0, _table_cache={}
    )

    table = characteristic.load_characteristic_cross_sections(element)
    clipped = characteristic._clip_segments_to_cutoff(segments, 1.0, composition, _W_ON_SI)
    index = xp.flatnonzero(xp.asarray(clipped["elec_id"]) < 4)
    n_hat = characteristic._observation_direction(np.deg2rad(119.0), None)
    owner, fraction, start, end = characteristic.segment_escape_paths(
        clipped, index, n_hat, layers=_W_ON_SI, xp=xp
    )
    seg_L = xp.asarray(clipped["L_ang"], dtype=REAL)[index][owner] * fraction
    seg_E = xp.asarray(clipped["E_keV"], dtype=REAL)[index][owner]
    sigma = characteristic._interpolate_shell_cross_sections(table, seg_E)
    path_cm = density * 1.0e24 * (seg_L * 1.0e-8)
    edges, widths = characteristic._energy_bin_edges_and_widths(energy)
    _transfer, per_vacancy = characteristic._cascade_line_yields(table, table.recommended_cutoff_eV)
    expected = np.zeros(energy.size)
    for line, line_energy in enumerate(table.line_energy_eV):
        if line_energy <= table.recommended_cutoff_eV:
            continue
        grid = xp.asarray([line_energy], dtype=REAL)
        mu = xp.stack([characteristic._mu_total_inv_ang(c, grid)[0] for *_z, c in _W_ON_SI])
        transmission = mean_transmission(start @ mu, end @ mu, xp=xp)
        line_sigma = sigma @ xp.asarray(per_vacancy[:, line], dtype=REAL)
        line_yield = float(characteristic._to_cpu(xp.sum(path_cm * line_sigma * transmission)))
        weights = characteristic._lorentzian_bin_weights(
            edges, line_energy, table.cxr_fwhm_eV[line]
        )
        expected += line_yield * weights / widths
    expected /= 4.0 * np.pi * 4

    assert np.any(expected > 0.0)
    np.testing.assert_allclose(
        spectrum, expected, rtol=scaled_rtol(1.0e-13, eps_multiple=energy.size), atol=0.0
    )


def test_characteristic_spectrum_adds_over_electron_blocks(monkeypatch):
    """Streamed blocks sum to the joined population within FP64 order (#1313).

    On CUDA the line yields were FP32 across segment chunks and the spectrum
    FP32 across elements, so retained and streamed adaptive scoring differed
    at FP32 summation level; both accumulators are now FP64.
    """
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    rng = np.random.default_rng(1313)
    n_electrons, per_electron = 4_000, 8
    n = n_electrons * per_electron
    v = rng.normal(size=(n, 3))
    segments = {
        "r_mid": np.column_stack((np.zeros(n), np.zeros(n), rng.uniform(1.0, 99.0, n))),
        "v_hat": v / np.linalg.norm(v, axis=1, keepdims=True),
        "L_ang": rng.uniform(0.5, 50.0, n),
        "E_keV": rng.uniform(12.0, 190.0, n),
        "elec_id": np.repeat(np.arange(n_electrons), per_electron),
        "layer": np.zeros(n, dtype=int),
        "Ne": n_electrons,
        "thickness_ang": 1000.0,
    }
    energy = np.linspace(1.0e3, 1.2e4, 200)
    kwargs = dict(composition=[("W", 0.063)], layers=_W_ON_SI, chunk=3_001)
    whole = characteristic.mc_characteristic_spectrum(segments, energy, **kwargs)
    blocks = np.zeros_like(whole)
    for first, stop in ((0, 7), (7, 1_000), (1_000, 2_345), (2_345, n_electrons)):
        rows = slice(first * per_electron, stop * per_electron)
        block = {
            key: value[rows] if isinstance(value, np.ndarray) else value
            for key, value in segments.items()
        }
        blocks += characteristic.mc_characteristic_spectrum(block, energy, **kwargs)
    assert whole.dtype == np.float64
    assert whole.max() > 0.0
    np.testing.assert_allclose(blocks, whole, rtol=0.0, atol=1.0e-10 * whole.max())


def test_characteristic_history_band_matches_integrated_fluorescence(monkeypatch):
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    segments = _carbon_segments([10.0, 20.0, 40.0, 80.0])
    # Two rows from history 0, no rows from history 1, and history 3
    # outside the prefix. The bin edges of these two nodes are 276, 277, 278.
    segments.update(elec_id=np.array([0, 0, 2, 3]), Ne=4)
    energy = np.array([276.5, 277.5])
    options = dict(composition=[("C", 0.1)], electron_limit=3, chunk=1)
    spectrum = characteristic.mc_characteristic_spectrum(segments, energy, **options)
    histories = characteristic.mc_characteristic_spectrum(
        segments, energy, _electron_band_eV=(276.0, 278.0), **options
    )

    np.testing.assert_allclose(
        histories,
        spectrum.sum() * 3 * np.array([3, 0, 4]) / 7,
        rtol=scaled_rtol(1e-12, eps_multiple=8),
        atol=0,
    )


@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly scoring")
@pytest.mark.parametrize("offset", [None, 0, 100])
def test_characteristic_cylinder_shadow_and_history_mass(monkeypatch, offset):
    from dataclasses import replace

    from scipy.integrate import quad

    from pyrite.detectors import PlanarPose
    from pyrite.geometry import (
        Assembly,
        Box,
        Cylinder,
        Placement,
        SubstanceRef,
        prepare_photon_geometry,
    )
    from pyrite.materials import CATALOG

    # Flight at x=-600 Å crosses the whole projected diameter and two
    # unshadowed 100 Å intervals. The source contributes a constant 100 Å.
    source = Placement(
        "carbon",
        Box((2e-5, 1e-4, 2e-5)),
        PlanarPose((-6e-5, 0, 0)),
        SubstanceRef("crystal", "hopg"),
        "transport",
    )
    rod = Placement(
        "rod",
        Cylinder(3e-5, 6e-5),
        PlanarPose((0, 0, 0)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )

    rods = [rod]
    if offset is not None:
        rods.append(replace(rod, key="second", pose=PlanarPose((8e-5, offset * 1e-7, 0))))
    geom = prepare_photon_geometry(Assembly((source, *rods)), catalog=CATALOG)
    comp = geom._volumes[0].bounds.composition
    grid = np.arange(250.0, 291.0, 2.0)

    def tracks(lengths):
        rows = _carbon_segments(lengths)
        rows["r_mid"] = np.column_stack(
            (np.full(len(lengths), -600.0), rows["r_mid"][:, 2] - 400, np.zeros(len(lengths)))
        )
        rows["v_hat"][:] = [0.0, 1.0, 0.0]
        rows["Ne"] = 2
        return rows

    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    reference = characteristic.mc_characteristic_spectrum(
        _carbon_segments([800.0]), grid, composition=comp
    )
    assert reference.max() > 0

    def attenuation(material, energy):
        return np.full_like(energy, 0.001 if material[0][0] == "C" else 0.002)

    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", attenuation)
    centers = [0] if offset is None else [0, offset]

    def transmission(y):
        return np.exp(-0.004 * sum(np.sqrt(max(0, 300**2 - (y - c) ** 2)) for c in centers))

    integral = quad(
        transmission,
        -400,
        400,
        points=[c + edge for c in centers for edge in (-300, 300)],
        epsrel=1e-12,
        epsabs=1e-12,
    )[0]
    expected = reference * np.exp(-0.1) * integral / 800
    options = dict(composition=comp, layers=geom, n_hat=[1.0, 0.0, 0.0], _table_cache={})
    for lengths in ([800.0], [100.0, 300.0, 400.0]):
        result = characteristic.mc_characteristic_spectrum(
            tracks(lengths), grid, chunk=1, **options
        )
        np.testing.assert_allclose(result, expected / 2, rtol=2e-12)
        mass = characteristic.mc_characteristic_spectrum(
            tracks(lengths), grid, _electron_band_eV=(249.0, 291.0), **options
        )
        np.testing.assert_allclose(mass, [2 * expected.sum(), 0], rtol=2e-12)
    bad = tracks([800.0])
    bad["layer"][:] = 1
    with pytest.raises(ValueError, match="composition"):
        characteristic.mc_characteristic_spectrum(bad, grid, **options)


@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly scoring")
def test_characteristic_cylinder_emitter(monkeypatch):
    from scipy.integrate import quad

    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Cylinder, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG

    source = Placement(
        "carbon",
        Cylinder(5e-5, 2e-5),
        PlanarPose((0, 0, 0)),
        SubstanceRef("crystal", "hopg"),
        "transport",
    )
    geom = prepare_photon_geometry(Assembly((source,)), catalog=CATALOG)
    comp = geom._volumes[0].bounds.composition
    grid = np.arange(250.0, 291.0, 2.0)
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    reference = characteristic.mc_characteristic_spectrum(
        _carbon_segments([800.0]), grid, composition=comp
    )
    assert reference.max() > 0
    # At x=100 Å the +x ray only sees the remaining part of the chord.
    monkeypatch.setattr(
        characteristic, "_mu_total_inv_ang", lambda material, energy: np.full_like(energy, 0.001)
    )
    mean = (
        quad(
            lambda y: np.exp(-0.001 * (np.sqrt(500**2 - y * y) - 100)),
            -400,
            400,
            epsrel=1e-12,
            epsabs=1e-12,
        )[0]
        / 800
    )
    options = dict(composition=comp, layers=geom, n_hat=[1.0, 0.0, 0.0], _table_cache={})
    for lengths in ([800.0], [100.0, 300.0, 400.0]):
        rows = _carbon_segments(lengths)
        rows["r_mid"][:] = np.column_stack(
            (np.full(len(lengths), 100.0), rows["r_mid"][:, 2] - 400, np.zeros(len(lengths)))
        )
        rows["v_hat"][:] = [0.0, 1.0, 0.0]
        rows["Ne"] = 2
        result = characteristic.mc_characteristic_spectrum(rows, grid, chunk=1, **options)
        np.testing.assert_allclose(result, reference * mean / 2, rtol=2e-12)
        mass = characteristic.mc_characteristic_spectrum(
            rows, grid, _electron_band_eV=(249.0, 291.0), **options
        )
        np.testing.assert_allclose(mass, [2 * mean * reference.sum(), 0], rtol=2e-12)


@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly scoring")
def test_characteristic_affine_slab_parity(tmp_path, monkeypatch):
    """Four thin flights through a planar cap have the same Beer average."""
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from tests.campaign.test_mesh_navigation import _ring, _snapshot

    source = Placement(
        "carbon",
        Box((1, 1, 2)),
        PlanarPose((0, 0, 1)),
        SubstanceRef("crystal", "hopg"),
        "transport",
    )
    box = prepare_photon_geometry(Assembly((source,)), catalog=CATALOG)
    snapshot = _snapshot(tmp_path, _ring(33) + [1.5, 0.125, 1])
    snapshot["bindings"]["assignments"]["/1"]["substance"] = dict(kind="crystal", key="hopg")
    shell = prepare_photon_geometry(stl=snapshot, catalog=CATALOG)
    comp = box._volumes[0].bounds.composition
    # Optical depth changes by 0.0012 per flight. The integrated
    # transmission over all four flights is (1-exp(-0.0048))/0.0048.
    rows = _carbon_segments([100.0] * 4)
    grid = np.arange(250.0, 291.0, 2.0)

    def score(layers):
        return characteristic.mc_characteristic_spectrum(
            rows, grid, composition=comp, layers=layers, n_hat=[0.0, 0.0, -1.0]
        )

    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _zero_mu)
    expected = score(None) * (-np.expm1(-0.0048) / 0.0048)
    assert expected.max() > 0
    monkeypatch.setattr(
        characteristic, "_mu_total_inv_ang", lambda material, energy: np.full_like(energy, 1.2e-5)
    )
    slab = score(None)
    for spectrum in (slab, score(box), score(shell)):
        np.testing.assert_allclose(spectrum, expected, rtol=64 * np.finfo(float).eps, atol=0)
