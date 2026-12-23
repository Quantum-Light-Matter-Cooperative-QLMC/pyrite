"""Finite forward angular-amplitude controls."""

import numpy as np
import pytest

from checks.channeling_submev_amplitudes import angular_bins, angular_gain
from checks.channeling_submev_joint import joint_generator
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import tds_kernel


def test_angular_gain():
    x = np.array([-3.0, 0.0, 3.0])
    panel = np.array([0.0, 1.0]), np.array([1.0, 1.0 + 2j]), np.array([0.0, 4j])
    args = x, 0.0, 5.0
    np.testing.assert_array_equal(angular_gain(*args, 0, panel), 0)
    gain = angular_gain(*args, 0.1, panel)
    control = angular_gain(*args, 0.1, panel, scalar=True)
    # cos theta=4/5, full transfer squared=10, opposite spin axes.
    expected = (1.04 + 0.16) * (1 - np.exp(-1)) / 20
    np.testing.assert_allclose(gain.diagonal(), [expected, 0, expected], atol=1e-16)
    np.testing.assert_allclose(control.diagonal(), gain.diagonal(), atol=1e-16)
    np.testing.assert_allclose(gain[0, 2] / control[0, 2], (1.04 - 0.16) / 1.2)
    assert np.linalg.eigvalsh(gain).min() >= -1e-16
    with pytest.raises(ValueError, match="forward"):
        angular_gain(x, 4.0, 5.0, 0.1, panel)


def test_complex_gain_phase():
    args = np.array([-1.0, 2.0]), 1.0, 5.0, 0.1
    grid = np.array([0.0, 1.0])
    f = np.array([1.0, 1.0 + 3j])
    g = np.array([0.0, 2j])
    gain = angular_gain(*args, (grid, f, g))
    assert gain[0, 1].imag != 0
    np.testing.assert_allclose(gain, gain.conj().T)
    np.testing.assert_allclose(gain, angular_gain(*args, (grid, 1j * f, 1j * g)))


def test_screen_preserves_complex_gain_and_trace():
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    kernel = tds_kernel(profile, 500000, n_cells=1, max_order=1)
    # A single +g transfer has a traveling phase in the spatial gain.
    block = np.diag([0.0, 0.0, 1.0])[None]
    screen = joint_generator(kernel, [block], 4, 1, complex_gain=True)[0, 0]
    phase = np.arange(4) * np.pi / 2
    np.testing.assert_allclose(screen, np.exp(1j * (phase[:, None] - phase)) - 1, atol=1e-15)


def test_symmetric_window():
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    kernel = tds_kernel(profile, 500000, n_cells=3, max_order=2)
    panel = np.array([0.0, 1.0]), np.array([1.0, 1.0 + 2j]), np.array([0.0, 4j])
    bins = np.array(list(angular_bins(profile, kernel, panel, 4, 2, 8, scalar=False)))
    assert np.all(bins[:, 1:, -1, :] == 0)
    assert np.all(bins[:, 1:, :, -1] == 0)
    weights = np.diagonal(bins, axis1=-2, axis2=-1).real
    signed = weights.transpose(0, 2, 1).reshape(3, -1)[:, :-2]
    assert np.all(signed > 0)
    np.testing.assert_allclose(signed, signed[:, ::-1], rtol=1e-12)


def test_tilted_gain():
    # Incident (3,0,4), exits (0,0,5) and (4,0,3). Opposite spin axes.
    x = np.array([-3.0, 1.0])
    panel = np.array([0.0, 1.0]), np.ones(2), np.array([0.0, 10j])
    gain = angular_gain(x, 0.0, 5.0, 0.1, panel, incident_x=3.0)
    # mu = 0.1, 0.02. Transfer difference squared = 20.
    expected = (1 - 0.2) * (np.exp(-1) - np.exp(-0.6)) / (20 * np.sqrt(0.6))
    np.testing.assert_allclose(gain[0, 1], expected, rtol=1e-14)
    np.testing.assert_allclose(gain[0, 0], 2 * (1 - np.exp(-1)) / 20, rtol=1e-14)
    np.testing.assert_allclose(gain, angular_gain(-x, 0.0, 5.0, 0.1, panel, incident_x=-3.0))
    with pytest.raises(ValueError, match="forward"):
        angular_gain(x, 0.0, 5.0, 0.1, panel, incident_x=4.0)
    with pytest.raises(ValueError, match="forward"):
        angular_gain(x, 0.0, 5.0, 0.1, panel, incident_x=-5.0)


def test_tilted_pauli_overlap():
    # Explicit Pauli products in cr-submev-angular-amplitudes. Allow
    # roundoff from changing frames and subtracting the coherent part.
    panel = np.array([0.0, 0.5]), np.array([1 + 2j, 3 - 1j]), np.array([0.0, 4 + 1j])
    x = np.array([-3.0, 1.0, 5.0])
    gain = angular_gain(x, 2.0, 8.0, 0.03, panel, incident_x=2.0)
    np.testing.assert_allclose(
        gain[0, 2], -0.008881059181178113 - 0.005433127657410923j, rtol=2e-14
    )
    np.testing.assert_allclose(gain, angular_gain(x, -2.0, 8.0, 0.03, panel, incident_x=2.0))
    assert np.linalg.eigvalsh(gain).min() >= -1e-16


def test_tilted_bin_depths():
    # Independent double integration over the signed rectangles in
    # cr-submev-angular-amplitudes. Allow for quadrature and table rounding.
    from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV

    k = np.sqrt(500000 * (500000 + 2 * M_E_EV)) / HBARC_EV_ANG
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    kernel = tds_kernel(profile, 500000, n_cells=3, max_order=2)
    panel = np.array([0.0, 1.0]), np.ones(2), np.zeros(2)
    bins = list(angular_bins(profile, kernel, panel, 4, 2, 8, scalar=False, incident_x=0.6 * k))
    np.testing.assert_allclose(
        np.trace(bins, axis1=-2, axis2=-1).sum(axis=1),
        [3.15437343867387e-6, 1.0393384526156662e-5, 9.129588320459314e-6],
        rtol=1e-11,
    )
    with pytest.raises(ValueError, match="window"):
        list(angular_bins(profile, kernel, panel, k / 2, 2, 8, scalar=False))


def test_electron_window_controls():
    from checks.channeling_submev_amplitudes import _electron_windows

    controls = {}
    for h in (17, 19):
        controls[h] = set()
        for grid in _electron_windows(h):
            x, y = grid["x_electron_order"], grid["y_window_bins"]
            controls[h].add((x, y))
            assert 2 * (x + grid["x_padding"]) + 1 == 99
            assert 2 * (y + grid["y_padding_bins"]) + 1 == 99
            # Three residues per x order. Keep periodic images beyond
            # a loss harmonic or two gain shifts in either coordinate.
            assert 3 * (2 * x + 1) - 1 + 2 * 3 * h < 3 * 99
            assert 2 * y + 2 * h < 99
    assert controls[17] & controls[19] == {(26, 26)}
    assert {(20, 20), (20, 26), (26, 20), (26, 26), (29, 29)} <= controls[19]


def test_electron_window_retains_zero_y_mode():
    from checks.channeling_submev_amplitudes import _film_modes

    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    kernel = tds_kernel(profile, 500000, n_cells=1, max_order=1)
    # A single +x kick channel cannot populate any other y bin.
    # The finite x basis loses trace. Expanding y cannot restore it.
    bins = [np.diag([0.0, 0.0, 1e-4])[None]]

    def modes(y):
        grid = dict(x_electron_order=2, x_padding=4, y_window_bins=y, y_padding_bins=4 - y)
        return _film_modes(profile, kernel, bins, 8.0, 0.85 + 0.04j, grid)

    for narrow, wide in zip(modes(0), modes(3), strict=True):
        assert narrow["trace_loss"] > 1e-6
        for field in ("power", "trace_loss"):
            # Changing the number of independently propagated blocks
            # can change summation and matrix roundoff.
            np.testing.assert_allclose(narrow[field], wide[field], atol=3e-14, rtol=0)


def test_transfer_windows_separate_axes(monkeypatch):
    from checks import channeling_submev_amplitudes as amplitudes

    monkeypatch.setattr(amplitudes, "carbon_panel", lambda: (None, {}))

    def bins(profile, kernel, panel, spacing, count, order, **kwargs):
        return [np.zeros_like(kernel.momentum_kernel)] * (count + 1)

    def modes(profile, kernel, blocks, spacing, eps, grid):
        x, y = kernel.max_order, len(blocks) - 1
        m = grid["x_electron_order"]
        assert m == grid["y_window_bins"]
        assert m + grid["x_padding"] == m + grid["y_padding_bins"] == 60
        assert 3 * (2 * m + 1) - 1 + 6 * x < 3 * 121
        assert 2 * m + 2 * y < 121
        return x, y, m

    monkeypatch.setattr(amplitudes, "angular_bins", bins)
    monkeypatch.setattr(amplitudes, "_film_modes", modes)
    rows = amplitudes.record(transfer_windows=True)["rows"]
    assert len(rows) == 5
    assert {row["modes"] for row in rows} == {
        (19, 19, 33),
        (23, 19, 33),
        (19, 23, 33),
        (23, 23, 33),
        (23, 23, 36),
    }
    for row in rows:
        assert row["modes"] == (
            row["x_transfer_order"],
            row["y_transfer_bins"],
            row["x_electron_order"],
        )
