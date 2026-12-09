"""Fixed-state and launched-copy checks for exact CUDA/HIP cone transport.

Validation: detector-cone-variance-reduction
"""

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

from pyrite.montecarlo.geometry import first_prism_exit
from pyrite.montecarlo.transport import _simulate_trajectories as simulate
from pyrite.montecarlo.transport.cone_split import (
    ConeSplit,
    _event_key,
    cone_split_event,
    copy_stream_keys,
    split_stream_keys,
    weight_ladder,
)
from pyrite.montecarlo.transport.scattering import elsepa_guide_table
from tests.montecarlo.test_cone_split import N_HAT, THETA_C, _kw
from tests.montecarlo.transport.test_transport_continuation_cuda import (
    _HAS_CUDA,
    REFERENCE,
    _assert_identical,
    _continued,
)

pytestmark = [
    pytest.mark.hardware,
    pytest.mark.slow,
    pytest.mark.skipif(not _HAS_CUDA, reason="no CuPy GPU"),
]


def test_device_event_roulette_direction_and_ladder_match_cpu():
    import cupy as cp

    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.transport._jit_cone_split import (
        _cone_copy_key,
        _cone_event_key,
        _cone_ladder,
        _cone_split_event,
    )

    @jit.rawkernel()
    def probe(keys, directions, weights, cdf, pdf, mu, guide, n_mu, cells, c, s, out, lineage):
        i = np.int32(jit.threadIdx.x)
        event = _cone_event_key(keys[i], i)
        made, x, y, z, weight = _cone_split_event(
            directions[i, 0], directions[i, 1], directions[i, 2],
            np.float64(1.0), np.float64(0.0), np.float64(0.0), c, s,
            np.float64(0.08), np.float64(0.8), event, np.float64(2e3),
            cdf, pdf, mu, n_mu, guide, cells, np.int32(0), np.float64(0.5),
        )  # fmt: skip
        out[i, 0] = np.float64(made)
        out[i, 1], out[i, 2], out[i, 3], out[i, 4] = x, y, z, weight
        out[i, 5] = _cone_ladder(weights[i], event)
        lineage[i, 0], lineage[i, 1] = event, _cone_copy_key(event)

    # Two normalized triangular angular densities on a shared grid.
    mu = np.linspace(0.0, 1.0, 65)
    cdf = np.stack((mu**2, 2 * mu - mu**2))
    pdf = np.stack((2 * mu, 2 - 2 * mu))
    guide = elsepa_guide_table(cdf)
    keys = np.arange(32, dtype=np.uint64) + np.uint64(57)
    flights = np.arange(keys.size, dtype=np.int64)
    angle = np.linspace(0, np.pi, keys.size)
    dirs = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(keys.size)))
    rungs = np.exp2(np.arange(-31, 1, dtype=float))
    weights = np.nextafter(rungs, np.where(flights % 2, 0.0, np.inf))
    weights[::3] = rungs[::3]
    cos_c, sin_c = np.float64(np.cos(0.6)), np.float64(np.sin(0.6))
    out, lineage = cp.empty((keys.size, 6)), cp.empty((keys.size, 2), dtype=cp.uint64)
    probe(
        (1,), (keys.size,),
        (cp.asarray(keys), cp.asarray(dirs), cp.asarray(weights), cp.asarray(cdf.ravel()),
         cp.asarray(pdf.ravel()), cp.asarray(mu), cp.asarray(guide.ravel()).astype(cp.int32),
         np.int32(mu.size), np.int32(guide.shape[1] - 1), cos_c, sin_c, out, lineage),
    )  # fmt: skip

    split_keys = split_stream_keys(keys)
    event_keys = np.array(
        [_event_key(key, f) for key, f in zip(split_keys, flights, strict=True)], dtype=np.uint64
    )
    expected = np.array([
        cone_split_event(
            *direction, *N_HAT, cos_c, sin_c, np.array([0.08, 0.0, 0.8]), key,
            2e3, math.log(2e6) + np.array([-1.0, 1.0]), cdf, pdf, mu, guide, 0, 2,
        )
        for direction, key in zip(dirs, event_keys, strict=True)
    ])  # fmt: skip
    out = out.get()
    assert 0 < expected[:, 0].sum() < keys.size
    np.testing.assert_array_equal(out[:, 0], expected[:, 0])
    # FP64 transcendental libraries and fused operations differ across vendors.
    np.testing.assert_allclose(out[:, 1:5], expected[:, 1:5], rtol=2e-12, atol=2e-14)
    np.testing.assert_array_equal(lineage.get()[:, 0], event_keys)
    np.testing.assert_array_equal(lineage.get()[:, 1], copy_stream_keys(split_keys, flights))
    kept, rounded = weight_ladder(weights, split_keys, flights)
    assert np.all((rounded >= weights) & (weights > rounded / 2))
    np.testing.assert_array_equal(rounded.astype(np.float32).astype(np.float64), rounded)
    np.testing.assert_array_equal(out[:, 5], np.where(kept, rounded, 0.0))


def test_cuda_copy_queue_preserves_order_across_replays_and_continuation():
    cone = ConeSplit(N_HAT, THETA_C, 0.05, weight_ladder=True)
    kw = _kw(3, 48, transport_core="cuda", transport_precision="fp64", radiative_model="uncoupled")
    full = simulate(**kw, _cone_split=cone, per_electron_config=REFERENCE)
    continued = simulate(**kw, _cone_split=cone, per_electron_config=_continued(7, 19))
    small = simulate(**kw, _cone_split=cone, per_electron_config=replace(REFERENCE, seg_capacity=1))
    analog = simulate(**kw, per_electron_config=REFERENCE)
    expected = full["cone_split"]
    for primary, killed in enumerate(expected["killed"]):
        analog_rows = analog["v_hat"][analog["electron_id"] == primary]
        split_rows = full["v_hat"][full["electron_id"] == primary]
        np.testing.assert_array_equal(split_rows, analog_rows[: len(split_rows)])
        if not killed:
            assert len(split_rows) == len(analog_rows)
    assert expected["parent"].size and expected["killed"].any()
    assert expected["copies"]["Ne"] == expected["parent"].size
    assert "cone_split" not in expected["copies"]
    assert np.all(expected["v_hat"] @ np.asarray(N_HAT) >= np.cos(THETA_C) - 2e-14)
    for result in (continued, small):
        _assert_identical(full, result)
    with pytest.raises(RuntimeError, match="max_copies_per_electron=1"):
        simulate(**kw, _cone_split=replace(cone, target_weight=1e-8, max_copies_per_electron=1))


def test_public_cuda_split_reaches_the_incoherent_scorers():
    from pyrite._cone_splitting import ConeSplitLowGainWarning
    from pyrite.montecarlo.runner import run_case
    from tests.montecarlo.runner.test_cone_split_option import _split

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        result = run_case({**_split(), "Ne": 24, "Ne_brem": 24}, transport_core="cuda")
    assert result["cone_split"]["copies"] > 0
    assert np.isfinite(result["brem_wide"]).all()


@pytest.mark.parametrize("normal, width", [(-1.0, None), (1.0, 0.05)])
def test_escape_gate_limits_copies_and_preserves_disabled_transport(normal, width):
    kw = _kw(
        3,
        48,
        transport_core="cuda",
        transport_precision="fp64",
        radiative_model="uncoupled",
        crystal_width_mm=width,
        crystal_height_mm=width,
        per_electron_config=REFERENCE,
    )
    thickness = kw["thickness_ang"]
    cone = ConeSplit((1.0, 0.0, normal), 0.65, 0.02, weight_ladder=True)
    unbounded = simulate(**kw, _cone_split=cone)
    _assert_identical(
        unbounded, simulate(**kw, _cone_split=replace(cone, max_escape_path_ang=2 * thickness))
    )
    analog = simulate(**kw)
    disabled = simulate(**kw, _cone_split=replace(cone, max_escape_path_ang=0.0))
    record = disabled.pop("cone_split")
    assert record["parent"].size == 0 and not record["killed"].any()
    for key in ("L_ang", "v_hat", "r_mid", "event_kind", "E_end_keV", "electron_id"):
        np.testing.assert_array_equal(analog[key], disabled[key])
    gated = simulate(**kw, _cone_split=replace(cone, max_escape_path_ang=0.5 * thickness))
    positions = gated["cone_split"]["r_ang"]
    if normal < 0:
        assert positions.size
    distance, _ = first_prism_exit(
        positions,
        np.array(cone.n_hat),
        z_min_ang=0.0,
        z_max_ang=thickness,
        width_ang=gated["crystal_width_ang"],
        height_ang=gated["crystal_height_ang"],
    )
    assert np.all(distance <= 0.5 * thickness)
