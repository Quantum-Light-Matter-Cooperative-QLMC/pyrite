"""Mask-folded band mass of the batched selection pass (#1588).

The reflection selector's ``mass_score`` audit records only ``band_mass``. On a
device the batched route folds the line mask into a per-unit sum instead of
compacting each block's survivors (a device-to-host wait per block), and groups
whole reduction units per launch. The sum must equal the compacted closed form
to FP64 rounding, must not depend on the launch grouping, and must select the
same reflections.

Validation: sinc-bin-integration
Validation: line-scoring-roulette
"""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._backend import REAL, xp
from pyrite.montecarlo.spectrum.cxr import _band_mass, _batched, _launch_units, _policy
from pyrite.montecarlo.spectrum.cxr._band_mass import (
    BAND_ONLY_KEYS,
    sincsq_band_mass,
    sincsq_band_mass_units,
)

BAND = (500.0, 10000.0)


def _grid(seed=5, rows=37, n_g=11):
    rng = np.random.default_rng(seed)
    e_res = rng.uniform(300.0, 11500.0, (rows, n_g))
    a_width = 10.0 ** rng.uniform(-1.0, 3.0, (rows, n_g))
    weight = rng.uniform(0.2, 3.0, (rows, n_g))
    weight[0, :3] = (np.nan, -1.0, 0.0)  # non-finite and non-positive lines add nothing
    good = rng.random((rows, n_g)) > 0.4
    return a_width, e_res, weight, good


@pytest.mark.parametrize("unit_rows", [1, 6, 37, 100])
def test_masked_units_equal_the_compacted_closed_form(unit_rows):
    a, e, w, good = _grid()
    compact = sincsq_band_mass(a[good], e[good], w[good], *BAND)
    masked = float(sincsq_band_mass_units(a, e, w, good, *BAND, unit_rows))
    assert masked == pytest.approx(compact, rel=1e-13)


def test_unit_sum_is_independent_of_the_launch_grouping():
    """Units summed alone and in a grouped launch add up bit for bit."""
    a, e, w, good = _grid(rows=30)
    unit = 6
    grouped = sincsq_band_mass_units(a, e, w, good, *BAND, unit)
    alone = 0.0
    for r0 in range(0, 30, unit):
        rows = slice(r0, r0 + unit)
        alone = alone + sincsq_band_mass_units(a[rows], e[rows], w[rows], good[rows], *BAND, unit)
    assert float(grouped) == float(alone)


def test_broadcast_width_and_empty_mask():
    a, e, w, good = _grid()
    row_width = a[:, :1]  # one width per row, as a (rows, 1) column
    full = sincsq_band_mass_units(np.broadcast_to(row_width, e.shape), e, w, good, *BAND, 4)
    assert float(sincsq_band_mass_units(row_width, e, w, good, *BAND, 4)) == float(full)
    assert float(sincsq_band_mass_units(a, e, w, np.zeros_like(good), *BAND, 4)) == 0.0
    with pytest.raises(ValueError, match="band"):
        sincsq_band_mass_units(a, e, w, good, 10.0, 10.0, 4)


@pytest.mark.skipif(getattr(xp, "__name__", "") != "cupy", reason="device backend required")
def test_device_kernel_matches_compaction_and_host_twin():
    a, e, w, good = _grid(rows=300, n_g=41)
    w[0, :3] = 1.0  # keep the device inputs finite; the host tests cover the guards
    dev = [xp.asarray(x.astype(REAL)) for x in (a, e, w)]
    masked = float(sincsq_band_mass_units(*dev, xp.asarray(good), *BAND, 64))
    sel = xp.asarray(good)
    compact = float(sincsq_band_mass(dev[0][sel], dev[1][sel], dev[2][sel], *BAND))
    host = float(sincsq_band_mass_units(*(x.astype(REAL) for x in (a, e, w)), good, *BAND, 64))
    assert masked == pytest.approx(compact, rel=1e-13)
    assert masked == pytest.approx(host, rel=1e-12)


def test_band_only_audit_is_the_selection_audit_alone(monkeypatch):
    monkeypatch.setattr(_band_mass, "xp", SimpleNamespace(__name__="cupy"))
    only = _band_mass.band_only_device_audit
    assert only({"band_eV": BAND, "mass_only": True})
    assert only({"band_eV": BAND, "mass_only": True, "band_mass": 1.0})
    assert not only(None)
    assert not only({"band_eV": BAND})  # not mass-only: the grid reduction still runs
    for extra in ("stop_eV", "n_electrons", "collect", "attribute", "tail_lattice_eV"):
        assert not only({"band_eV": BAND, "mass_only": True, extra: 1})


def test_band_only_audit_groups_whole_units_per_launch(monkeypatch):
    from pyrite.montecarlo.runner import electron_blocks

    audit = {"band_eV": BAND, "mass_only": True}
    bt = SimpleNamespace(seg_block=1000, N_g=5)
    monkeypatch.setattr(_launch_units, "band_only_device_audit", lambda a: a is audit)
    monkeypatch.setattr(electron_blocks, "device_headroom_bytes", lambda: 1 << 40)
    cap = _policy._JIT_CXR_LAUNCH_PAIR_TARGET // 5000
    assert _launch_units.launch_rows(bt, None, False, audit) == 1000 * cap
    assert _launch_units.launch_rows(bt, None, True, audit) == 1000
    assert _launch_units.launch_rows(bt, None, False, None) == 1000
    monkeypatch.setattr(electron_blocks, "device_headroom_bytes", lambda: 0)
    assert _launch_units.launch_rows(bt, None, False, audit) == 1000


def test_selection_on_the_masked_route_matches_compaction(monkeypatch):
    """The selection pass decides the same set on either band-mass route."""
    from pyrite._cxr_grid_policy import resolve_cxr_grid_policy
    from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
    from pyrite.detectors import EnergyBins
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import diffracted_brem

    monkeypatch.setattr(
        diffracted_brem, "case_diffracted_brem", lambda _c, _s, grid, *_: np.zeros(grid.shape)
    )
    sweep = Sweep(
        material="silicon",
        n_families=4,
        beam=BeamSpec(energy_keV=30.0),
        thickness_ang=2_000.0,
        tilt_deg=30.0,
        energy_bins=EnergyBins(cxr=np.arange(500.0, 8000.0, 25.0), brem=np.array([5e3, 1e4])),
    )
    case = build_cases(sweep, n_electrons=4, n_electrons_brem=2, straggling=False)[0]
    tp = runner._transport_case(case)
    # An automatic bandwidth whose band outruns the axis selects on band mass (#1326).
    policy = resolve_cxr_grid_policy(
        start_eV=500.0, stop_eV=30000.0, bandwidth_policy="kinematic-ceiling"
    ).payload()
    selected = dict(
        case,
        reflection_selection=dict(tolerance=0.3, g_max_invang=16.0, shell_width_invang=2.0),
        line_grid_policy=policy,
    )
    # Compaction everywhere, then the masked route on whichever backend runs
    # (the device kernel under ``PYRITE_TEST_BACKEND=cuda``, else the host twin).
    for module in (_batched, _launch_units):
        monkeypatch.setattr(module, "band_only_device_audit", lambda _audit: False)
    compacted = runner._spectrum_case(selected, tp)
    assert compacted["reflection_selection"]["reference_quadrature"] == "band-mass"

    hits = []

    def host_band_only(audit):
        ok = (
            audit is not None
            and audit.get("mass_only", False)
            and "band_eV" in audit
            and set(audit) <= BAND_ONLY_KEYS
        )
        hits.append(ok)
        return ok

    for module in (_batched, _launch_units):
        monkeypatch.setattr(module, "band_only_device_audit", host_band_only)
    masked = runner._spectrum_case(selected, tp)
    assert any(hits), "the selection pass never reached the batched band-only route"
    (a,), (b,) = (r["reflection_selection"]["radiators"] for r in (masked, compacted))
    assert a["selected_set_sha256"] == b["selected_set_sha256"]
    assert a["cutoff_invang"] == b["cutoff_invang"] and a["converged"] == b["converged"]
    for x, y in zip(a["shells"], b["shells"], strict=True):
        assert x["yield_"] == pytest.approx(y["yield_"], rel=2e-10)
    np.testing.assert_allclose(masked["spec"], compacted["spec"], rtol=2e-10, atol=0)
