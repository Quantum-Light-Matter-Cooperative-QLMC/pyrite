"""Energy-dependent optical-depth culling, before additive spectral reduction."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum import _escape_pruning as pruning


def test_energy_dependence_and_surface_endpoint():
    start = np.array([[100.0], [100.0], [0.0]])
    end = np.array([[110.0], [0.0], [1.0]])
    soft = np.array([[1.0, 2.0]])
    hard = np.array([[0.001, 0.002]])
    np.testing.assert_array_equal(pruning.piece_keep(start, end, soft, 1e-8), [False, True, True])
    np.testing.assert_array_equal(pruning.piece_keep(start, end, hard, 1e-8), [True, True, True])
    # A block spanning the absorption edge must use its least opaque node.
    assert pruning.piece_keep(start, end, np.c_[soft, hard], 1e-8).all()


def test_multilayer_bound_at_every_node_and_position():
    rng = np.random.default_rng(13)
    start = rng.uniform(0, 100, (1000, 3))
    end = rng.uniform(0, 100, (1000, 3))
    mu = rng.uniform(0.1, 0.7, (3, 10))
    threshold = 1e-8
    keep = pruning.piece_keep(start, end, mu, threshold)
    assert (~keep).any() and keep.any()
    for t in np.linspace(0, 1, 21):
        transmission = np.exp(-((1 - t) * start[~keep] + t * end[~keep]) @ mu)
        assert np.all(transmission <= threshold)


def test_invalid_data_retained():
    start = np.array([[np.nan], [-1.0], [100.0]])
    end = np.full((3, 1), 100.0)
    np.testing.assert_array_equal(
        pruning.piece_keep(start, end, [[1.0]], 1e-8), [True, True, False]
    )
    assert pruning.piece_keep(start, end, [[np.nan]], 1e-8).all()


def test_brem_scope_and_band_monitor():
    owner = np.arange(3)
    fraction = np.ones(3)
    start = np.array([[100.0], [0.0], [50.0]])
    end = start.copy()
    mu = np.ones(2)
    args = (owner, fraction, start, end, mu, None)
    assert pruning.prune_brem_pieces(*args, None, xp=np)[0] is owner
    with pruning.escape_pruning_override(1e-8, photon_block=2) as policy:
        assert pruning.brem_block_size(np.arange(10), None, None) == 2
        assert pruning.brem_block_size(np.arange(10), 1, None) == 1
        assert pruning.brem_block_size(np.arange(2), None, None) is None
        assert pruning.brem_block_size(np.arange(10), None, np.ones(10)) is None
        kept = pruning.prune_brem_pieces(*args, None, xp=np)
        np.testing.assert_array_equal(kept[0], [1])
        assert policy.counts["brem"]["kept_pairs"] == 2
        assert pruning.prune_brem_pieces(*args, np.ones(2), xp=np)[0] is owner
        dielectric = pruning.prune_brem_pieces(*args, None, xp=np, plasma_eV=1)
        np.testing.assert_array_equal(dielectric[0], [1])
        assert policy.dielectric_brem_calls == 1
        assert policy.counts["brem"]["kept_pairs"] == 4
        assert policy.bypasses == {"brem:electron_band_weights": 1}
    assert pruning.brem_block_size(np.arange(10), None, None) is None


def test_characteristic_groups_preserve_line_order_and_shell_weights(monkeypatch):
    from pyrite import _backend

    monkeypatch.setattr(_backend, "xp", np)
    path = np.array([[100.0], [0.0]])
    mu = np.array([[1.0, 0.001]])
    energy = np.array([30.0, 40.0])
    weights = np.array([[2.0], [3.0]])
    response = np.array([[2.0, 3.0]])

    def score(_table, r, m, e, lengths, start, _end, *, shell_weight):
        assert len(e) == len(lengths) == len(shell_weight)
        return ((shell_weight @ r) * lengths[:, None] * np.exp(-start @ m)).sum(axis=0)

    args = (score, None, response, mu, energy, np.ones(2), path, path)
    reference = pruning.score_characteristic_groups(*args, shell_weight=weights)
    with pruning.escape_pruning_override(1e-8, characteristic_group=1) as policy:
        candidate = pruning.score_characteristic_groups(*args, shell_weight=weights)
    np.testing.assert_allclose(candidate, reference, rtol=1e-14)
    assert policy.counts["characteristic"]["kept_pairs"] == 3


def test_cxr_resonance_and_geometry_fraction():
    req = SimpleNamespace(coherent=False, temporal=None, components=False, truncation_audit={})
    st = SimpleNamespace(request=req, piece_fraction=np.array([1e-10, 1.0]))
    blk = SimpleNamespace(sb=slice(None))
    transmission = np.array([[1e-10, 1e-20], [1e-9, 0.9]])
    indices = np.arange(4)
    assert isinstance(pruning.cxr_batched_keep(st, blk, transmission, indices, 2, xp=np), slice)
    with pruning.escape_pruning_override(1e-8) as policy:
        keep = pruning.cxr_batched_keep(st, blk, transmission, indices, 2, xp=np)
        np.testing.assert_array_equal(keep, [True, False, False, True])
        assert policy.counts["cxr"]["kept"] == 2
        for audit in ({"mass_only": True}, {"collect": []}, {"attribute": {}}):
            req.truncation_audit = audit
            assert isinstance(
                pruning.cxr_batched_keep(st, blk, transmission, indices, 2, xp=np), slice
            )
        req.truncation_audit = {}
        req.coherent = True
        assert isinstance(pruning.cxr_batched_keep(st, blk, transmission, indices, 2, xp=np), slice)


def test_queue_preserves_reduction_unit_order():
    calls = []
    batch = SimpleNamespace(append=lambda *args: calls.append(args))
    lines = tuple(np.arange(2) + k for k in (0, 10, 20))
    pruning.queue_kept_lines(batch, lines, np.array([False, True, True, False]), slice(2, 4))
    for value, expected in zip(calls[0], (0, 10, 20), strict=True):
        np.testing.assert_array_equal(value, [expected])
    pruning.queue_kept_lines(batch, lines, np.zeros(4, dtype=bool), slice(2, 4))
    assert len(calls) == 1


@pytest.mark.parametrize("threshold", [0, 1, -1, np.nan])
def test_invalid_threshold(threshold):
    with (
        pytest.raises(ValueError, match="escape threshold"),
        pruning.escape_pruning_override(threshold),
    ):
        pass


def test_continuum_photon_blocks_integration(monkeypatch):
    pytest.importorskip("endf_parserpy")
    pytest.importorskip("xraydb")
    from pyrite._backend import REAL, xp
    from pyrite.montecarlo.spectrum import brem

    def mu(_composition, energy):
        return xp.where(energy < 3000, REAL(1.0), REAL(0.001))

    monkeypatch.setattr(brem, "_mu_total_inv_ang", mu)
    segments = {
        "r_mid": np.array([[0.0, 0.0, 100.0]]),
        "v_hat": np.array([[0.0, 0.0, 1.0]]),
        "L_ang": np.ones(1),
        "E_keV": np.array([30.0]),
        "elec_id": np.zeros(1, dtype=int),
        "layer": np.zeros(1, dtype=int),
        "Ne": 1,
        "thickness_ang": 200.0,
    }
    grid = np.array([1000.0, 2000.0, 4000.0, 5000.0])
    options = dict(
        composition=[("C", 0.1)],
        cross_section_model="bethe-heitler",
        n_hat=np.array([0.0, 0.0, -1.0]),
    )
    reference = brem.mc_brem_spectrum(segments, grid, **options)
    with pruning.escape_pruning_override(1e-8, photon_block=2) as policy:
        candidate = brem.mc_brem_spectrum(segments, grid, **options)
    assert np.all(candidate[:2] == 0.0)
    assert np.all(reference[2:] > 0)
    np.testing.assert_allclose(candidate[2:], reference[2:], rtol=1e-6, atol=0.0)
    assert policy.counts["brem"]["kept_pairs"] == 2
