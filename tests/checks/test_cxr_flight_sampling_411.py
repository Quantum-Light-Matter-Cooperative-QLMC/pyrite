"""Weighted flight estimator contracts. No physical multiplicity assumption."""

import numpy as np
import pytest

from checks import cxr_batch_411 as batch
from checks import cxr_flight_sampling_411 as study
from checks.cxr_flight_sampling_411 import draw, select, sphere


def test_positive_full_sphere_rule():
    directions, omega = sphere(4)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)
    assert omega.sum() == pytest.approx(4 * np.pi)
    assert np.all(omega > 0)
    np.testing.assert_allclose(omega @ directions, 0, atol=1e-14)


def test_joint_histogram_and_roulette_skip_before_scoring():
    # Conditional on survival, direction probabilities 1/4, 3/4.
    # Every retained mark weighs 4 * 4 / 0.5 = 32.
    bins = np.array([[1.0, 3.0], [4.0, 0.0]])
    calls = []

    def evaluate(j):
        calls.append(j)
        return bins[j]

    def sample(i):
        return draw(i, [0, 1], [1, 3], evaluate, 411, survival=0.5)

    count = 8192
    records = [sample(i) for i in range(count)]
    hist = np.zeros_like(bins)
    for record in records:
        if record:
            j, k, w = record
            assert w == 32
            hist[j, k] += w
    assert len(calls) == hist.sum() / 32 < count
    target = bins * np.array([[1], [3]])
    # Six marginal binomial standard errors, with forbidden bins exact.
    assert np.all(abs(hist / count - target) <= 6 * np.sqrt(target * (32 - target) / count))
    assert records[:32][::-1] == [sample(i) for i in reversed(range(32))]


def test_empty_and_invalid_marks():
    assert draw(0, [0], [1], lambda _: [0], 411) is None
    for bad in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="intensity"):
            draw(0, [0], [1], lambda _, value=bad: [value], 411)
        with pytest.raises(ValueError, match="solid angles"):
            draw(0, [0], [bad], lambda _: [1], 411)
        with pytest.raises(ValueError, match="survival"):
            draw(0, [0], [1], lambda _: [1], 411, survival=bad)


def test_reject_substeps_and_incomplete_prefix():
    rows = dict(Ne=1, L_ang=np.ones(2), flight_id=np.array([0, 1]), substep_id=np.array([0, 0]))
    for patch in (dict(substep_id=np.array([0, 1])), dict(flight_id=np.array([0, 2])), dict(Ne=2)):
        with pytest.raises(ValueError, match="unsplit"):
            select(rows | patch, slice(1))
        with pytest.raises(ValueError, match="unsplit"):
            study.flight_masses(rows | patch, np.array([0.0, 0.0, 1.0]))


def test_device_audit_masses_reach_the_host(monkeypatch):
    class DeviceArray:
        """Like CuPy, refuse implicit conversion to NumPy."""

        def __array__(self, *args, **kwargs):
            raise TypeError("implicit conversion to NumPy")

        def __float__(self):
            return 2.5

    device, host = DeviceArray(), np.array([0.5, 2.0])

    def score(*args, truncation_audit, **kwargs):
        truncation_audit["electron_spectral_mass"] = [device]
        truncation_audit["band_mass"] = device

    monkeypatch.setattr(study, "mc_cxr_spectrum", score)
    monkeypatch.setattr(study, "_to_cpu", lambda value: host if value is device else value)
    rows = dict(Ne=1, L_ang=np.ones(2), flight_id=np.arange(2), substep_id=np.zeros(2))
    n = np.array([0.0, 0.0, 1.0])
    np.testing.assert_array_equal(study.flight_masses(rows, n), host)
    np.testing.assert_array_equal(
        study.direct_band(rows, [n, -n], np.array([1.0, 2.0])), [2.5, 5.0]
    )


@pytest.mark.parametrize(
    "center,width", [(250.0, 1.0), (650.35, 4.0), (1500.0, 0.03), (1600.0, 12.0)]
)
def test_inverse_line_matches_dense_bin_cdf(center, width):
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import _host_bin_mean

    edges = np.linspace(*study.BAND, study.ENERGY.size + 1)
    masses = _host_bin_mean([np.pi / width], [center], edges, np.ones(study.ENERGY.size))[0]
    cdf = np.cumsum(masses) / masses.sum()
    for u in (0.0001, 0.01, 0.27, 0.73, 0.99, 0.9999):
        assert study.energy_bin(center, width, u) == np.searchsorted(cdf, u, side="right")


def test_joint_proposal_retains_dark_pilot_support(monkeypatch):
    directions, omega = sphere(4)
    for pilot in (np.array([0.0, 1.0]), np.zeros(2)):
        monkeypatch.setattr(study, "flight_masses", lambda rows, n, m=pilot: m)
        q = study.proposal({}, directions, omega)
        assert q.shape == (2, len(omega))
        assert q.sum() == pytest.approx(1.0)
        assert np.all(q >= 0.1 * omega / (2 * omega.sum()))


def test_joint_weight_uses_selected_flight_and_all_lines(monkeypatch):
    rows = dict(Ne=1, L_ang=np.ones(2), flight_id=np.arange(2), substep_id=np.zeros(2))
    directions, omega = sphere(2)
    q = np.outer([0.25, 0.75], omega / omega.sum())
    centers = np.array([400.0, 900.0])
    widths = np.array([2.0, 5.0])
    weights = np.array([0.1, 0.7])

    def capture(flight, grid, *, truncation_audit, n_hat, **kwargs):
        assert grid.size == 2
        factor = (1 + flight["flight_id"][0]) * (2 + n_hat[2])
        truncation_audit["collect"].append((centers, widths, weights * factor))

    monkeypatch.setattr(study, "mc_cxr_spectrum", capture)
    rng = np.random.Generator(np.random.Philox(411))
    mass = study.line_band_masses(np.pi / widths, centers, weights, *study.BAND).sum()
    for _ in range(12):
        i, j, k, w = study.resonance_draw(rows, directions, omega, q, rng)
        assert 0 <= k < study.ENERGY.size
        assert w * q[i, j] == pytest.approx(omega[j] * mass * (1 + i) * (2 + directions[j, 2]))


def test_batch_proposals_are_primary_local_and_replay_under_permutation(monkeypatch):
    d, w = sphere(2)
    raw = np.arange(1.0, 41.0).reshape(5, 8)

    def run(parts, seeds):
        monkeypatch.setattr(study, "pilot_weights", lambda rows, n, omega: np.vstack(parts))
        edges = np.cumsum([0, *map(len, parts)])
        qs = batch.plans({}, edges, d, w)
        for q, part in zip(qs, parts, strict=True):
            np.testing.assert_allclose(q.sum(), 1)
            np.testing.assert_allclose(q, 0.9 * part / part.sum() + 0.1 / (len(part) * 8))
        i, *rest = batch.draw_pairs(qs, edges, seeds, 10, 2)
        return np.array([i - np.repeat(edges[:-1], 10), *rest]).reshape(5, 2, 10)

    first = run([raw[:2], raw[2:]], [42, 43])
    second = run([raw[2:], raw[:2]], [43, 42])
    np.testing.assert_array_equal(first, second[:, ::-1, :])


def test_batch_inverse_matches_scalar_across_band_and_tails():
    rng = np.random.default_rng(411)
    centers = rng.uniform(100, 1700, 32)
    widths = np.geomspace(0.01, 100, 32)
    u = rng.random(32)
    expected = [study.energy_bin(*args) for args in zip(centers, widths, u, strict=True)]
    np.testing.assert_array_equal(batch.quantiles(centers, widths, u), expected)


def test_batched_draw_ownership_for_repeats_empty_and_split_lines(monkeypatch):
    directions, omega = sphere(2)

    def capture(slots, indices, n):
        if np.array_equal(n, directions[1]):
            return []
        np.testing.assert_array_equal(indices, [3, 3, 1])
        # Draw 1 has no line. The other two are interleaved across chunks.
        return [
            dict(
                electron=np.array([2, 0]),
                E_res_eV=np.array([500.0, 900.0]),
                width_eV=np.ones(2),
                weight=np.array([2.0, 1.0]),
            ),
            dict(
                electron=np.array([0]),
                E_res_eV=np.array([500.0]),
                width_eV=np.ones(1),
                weight=np.array([3.0]),
            ),
        ]

    monkeypatch.setattr(batch, "lines", capture)
    ids = np.array([3, 2, 3, 1])
    j = np.array([0, 1, 0, 0])
    q = np.array([0.1, 0.2, 0.1, 0.3])
    bins, weights = batch.score(
        {}, directions, omega, (ids, j, q, np.full(4, 0.9), np.full(4, 0.75))
    )
    k = study.energy_bin(500.0, 1.0, 0.75)
    np.testing.assert_array_equal(bins, [k, -1, -1, k])
    m = study.line_band_masses(np.pi, np.array([500.0, 900.0]), 1.0, *study.BAND)
    np.testing.assert_allclose(weights * q, omega[0] * np.array([3 * m[0] + m[1], 0, 0, 2 * m[0]]))
