"""Compound BremsLib trial: one shared escape/dielectric factor per cell (#1891)."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._brem_compound_shared import refusal
from pyrite.montecarlo.spectrum._brem_fp64_fused import (
    _new_stats,
    fp64_fused_trial,
    try_fp64_spectrum,
)


def test_trial_rejects_unknown_mode_and_mixed_variants():
    with pytest.raises(ValueError, match="compound"), fp64_fused_trial(compound="pairs"):
        pass
    with (
        pytest.raises(ValueError, match="compound"),
        fp64_fused_trial(compound="shared", mixed_cells=True),
    ):
        pass
    with fp64_fused_trial(compound="shared") as stats:
        pass
    assert stats["compound"] == "shared"
    assert _new_stats(1, 0)["compound"] is None


def _host(z, nominal):
    return SimpleNamespace(table=SimpleNamespace(atomic_number=z, nominal_reduced_energy=nominal))


def test_refusal_keeps_single_elements_and_mismatched_grids():
    grid = np.linspace(0, 1, 18)
    staged = {"B": _host(5, grid), "N": _host(7, grid), "X": _host(8, grid**2)}
    stats = _new_stats(1, 0, compound="shared")
    assert refusal([("B", 1.0)], staged, stats) == "element_count"
    assert refusal([("B", 1.0), ("N", 1.0)], staged, stats) is None
    assert refusal([("B", 1.0), ("X", 1.0)], staged, stats) == "nominal_grid_mismatch"
    assert refusal([("B", 1.0)] * 5, staged, stats) == "element_count"
    assert refusal([("B", 1.0)], staged, _new_stats(1, 0, compound="split")) is None
    assert refusal(
        [("B", 1.0), ("N", 1.0)], staged, _new_stats(1, 0, compound="shared", reciprocal=False)
    ) == "unsupported_variant"  # fmt: skip


def _staged(cp, rng, z, top):
    from pyrite.montecarlo.spectrum.brem_bremslib import _StagedBremsLib

    nominal = cp.linspace(0, 1, 18)
    ddcs = rng.uniform(0.1, 5, (3, 9, 18)).swapaxes(1, 2).copy()
    host = SimpleNamespace(
        atomic_number=z, minimum_incident_energy_keV=1.0, maximum_incident_energy_keV=100.0,
        incident_energy_keV=np.array([1.0, 10.0, 100.0]), nominal_reduced_energy=cp.asnumpy(nominal),
        top_reduced_energy=np.array(top), theta_rad=np.linspace(0, np.pi, 9),
        key=f"synthetic-{z}", digest=f"synthetic-{z}", scaled_ddcs_mb_sr=ddcs,
    )  # fmt: skip
    return _StagedBremsLib(
        table=host,
        log_incident_energy=cp.log(cp.array([1.0, 10.0, 100.0])),
        inner_reduced_energy=nominal[1:-1],
        nominal_reduced_energy=nominal,
        top_reduced_energy=cp.array(top),
        scaled_sdcs_mb=cp.ones((3, 18)),
        theta_rad=cp.linspace(0, np.pi, 9),
        scaled_ddcs_mb_sr=cp.asarray(ddcs.swapaxes(1, 2).copy()),
        array_module=cp,
    )


_TOPS = ([0.99, 0.995, 0.999], [0.98, 0.99, 0.9995], [0.97, 0.999, 0.9999])


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("p0", [False, True])
def test_gpu_compound_matches_per_element_route(count, p0, cupy_dispatch):
    cp = cupy_dispatch
    rng = np.random.default_rng(1891 + count)
    names = ("B", "N", "O")[:count]
    staged = {
        name: _staged(cp, rng, z, top)
        for name, z, top in zip(names, (5, 7, 8), _TOPS, strict=False)
    }
    comp = [(name, float(d)) for name, d in zip(names, (0.04, 0.05, 0.02), strict=False)]
    t = cp.asarray(np.r_[10.0, rng.uniform(1, 100, 700)])
    rows = (
        t,
        cp.asarray(rng.uniform(0, 1000, t.size)),
        cp.asarray(rng.uniform(-1, 1, t.size)),
        cp.asarray(rng.uniform(0, 1000, (t.size, 2))),
        cp.asarray(rng.uniform(0, 1000, (t.size, 2))),
    )
    # Exact and adjacent tip nodes; shallow and deep attenuation nodes.
    host_grid = np.unique(
        np.r_[np.geomspace(10, 120000, 61), np.nextafter(1e4, 0), 1e4, np.nextafter(1e4, np.inf)]
    )
    grid = cp.asarray(host_grid)
    mu = cp.asarray(rng.uniform(0, 0.002, (2, grid.size)))
    mu[:, ::3] = 0.1
    photons = (grid, mu[0], list(mu))
    q = cp.where(cp.arange(grid.size) % 4 == 0, 0.0, grid)
    ids = cp.arange(t.size) % 3
    flags = {"p0_attenuation": True, "p0_inv_t": True, "p0_depth_limit": 32.0} if p0 else {}

    def run(**extra):
        def call(band=None, row_ids=None):
            return try_fp64_spectrum(
                comp, staged, dict.fromkeys(names, True), rows=rows, photons=photons,
                options=("bremslib", 30.0, band, None, 3, None), xp=cp, row_ids=row_ids,
            )  # fmt: skip

        with fp64_fused_trial(min_cells=0, row_tile=256, node_split=3, **flags, **extra) as stats:
            values = (cp.asnumpy(call()), cp.asnumpy(call(q, lambda: ids)))
        return values, stats

    reference, base = run()
    assert base["compound_launches"] == 0
    for mode in ("shared", "shared_each", "generic", "split"):
        got, stats = run(compound=mode)
        again, _ = run(compound=mode)
        tiles = 3 * (1 if mode != "split" else count)
        assert stats["compound_launches"] == 2 * tiles
        assert stats["compound_elements"] == 2 * 3 * count
        assert stats["spectrum_launches"] == stats["band_launches"] == tiles
        if p0:
            assert stats["p0_attenuation_nodes"] > 0
        for expected, actual, replay in zip(reference, got, again, strict=True):
            np.testing.assert_array_equal(actual, replay)
            np.testing.assert_array_equal(actual == 0, expected == 0)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
    # The no-factor probe drops escape and dielectric: values differ by design.
    probe, _ = run(compound="split_nofactor")
    assert np.all(probe[0] >= reference[0])


def test_gpu_compound_support_at_extreme_escape_depth(cupy_dispatch):
    """Deep escape: multiply-each keeps the per-element support exactly (#1891).

    The per-element route rounds ``ds * factor`` before the track weight, so a
    factor near the subnormal range underflows to zero there; sum-then-multiply
    rounds ``(sum of weight * ds) * factor`` and may keep a tiny positive cell.
    """
    cp = cupy_dispatch
    rng = np.random.default_rng(18911)
    staged = {
        name: _staged(cp, rng, z, top) for name, z, top in zip("BN", (5, 7), _TOPS[:2], strict=True)
    }
    comp = [("B", 0.04), ("N", 0.05)]
    t = cp.asarray(rng.uniform(50, 100, 64))
    depth = cp.asarray(np.linspace(600.0, 760.0, t.size))[:, None]
    rows = (t, cp.full(t.size, 1e3), cp.asarray(rng.uniform(-1, 1, t.size)), depth, depth + 1.0)
    grid = cp.asarray(np.geomspace(100, 40000, 17))
    photons = (grid, cp.ones(grid.size), [])

    def run(**extra):
        with fp64_fused_trial(min_cells=0, **extra):
            return cp.asnumpy(
                try_fp64_spectrum(
                    comp,
                    staged,
                    {"B": True, "N": True},
                    rows=rows,
                    photons=photons,
                    options=("bremslib", 0.0, None, None, 1, None),
                    xp=cp,
                )
            )

    reference, each, shared = run(), run(compound="shared_each"), run(compound="shared")
    np.testing.assert_array_equal(each == 0, reference == 0)
    assert np.all(shared[reference != 0] > 0)
    support = reference != 0
    np.testing.assert_allclose(each[support], reference[support], rtol=1e-12, atol=0)
