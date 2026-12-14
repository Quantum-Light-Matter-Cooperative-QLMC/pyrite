"""Coupled BremsLib radiative transport wired through numerics, cases and the runner.

Issue #172: the opt-in ``radiative_model="bremslib-soft-hard"`` reaches
production transport, continuum scoring and the brem repair path, as
divergence-only identity keys.

Validation: bremslib-radiative-partition, bremslib-radiative-event-spectrum
"""

from dataclasses import replace

import numpy as np
import pytest

import pyrite as pr
from pyrite import api
from pyrite.campaign import profiles
from pyrite.campaign.config import default_settings, material_sweep
from pyrite.campaign.geometry import Footprint
from pyrite.campaign.profiles import dataset_identity
from pyrite.campaign.sweep import build_cases
from pyrite.config import FixedSampling, RadiationNumerics, TransportNumerics
from pyrite.detectors import EnergyBins
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import case_driver
from pyrite.montecarlo.runner.lattice_share import layer_emission_tables
from pyrite.montecarlo.spectrum.brem import mc_brem_spectrum
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.spectrum.brem_events import mc_coupled_brem_spectrum, mc_soft_brem_spectrum
from pyrite.montecarlo.transport.events import EVENT_CUTOFF, EVENT_HARD_RADIATIVE
from pyrite.xsgen.bremslib import tables as bremslib_tables
from tests.helpers.bremslib import synthetic_bremslib_arrays

COUPLED = {"radiative_model": "bremslib-soft-hard", "radiative_cutoff_eV": 1000.0}


def test_physics_validate_coupled_radiative_requirements():
    assert pr.Physics().radiative_model == "bremslib-soft-hard"
    assert pr.Numerics().transport.energy_model == "midpoint"
    physics = pr.Physics(**COUPLED)
    assert physics.radiative_model == "bremslib-soft-hard"
    with pytest.raises(ValueError, match="radiative_cutoff_eV requires"):
        pr.Physics(radiative_model="uncoupled", radiative_cutoff_eV=1000.0)
    assert pr.Physics(radiative_model="bremslib-soft-hard").radiative_cutoff_eV == 1000.0
    assert pr.Physics(radiative_model="auto").radiative_cutoff_eV is None
    with pytest.raises(ValueError, match="finite positive radiative_cutoff_eV"):
        pr.Physics(radiative_cutoff_eV=0.0)
    with pytest.raises(ValueError, match="energy_model='midpoint'"):
        physics.validate_transport("frozen")
    assert pr.Physics(straggling=True, **COUPLED).straggling
    with pytest.raises(ValueError, match="requires BremsLib"):
        pr.Physics(bremsstrahlung_model="eedl", **COUPLED)
    with pytest.raises(ValueError, match="radiative_model must be one of"):
        pr.Physics(radiative_model="coupled")


def test_case_keys_are_divergence_only_and_need_bremslib():
    sweep = material_sweep("silicon")
    plain = build_cases(sweep, 4, 4, bremsstrahlung_model="bremslib", radiative_model="uncoupled")[
        0
    ]
    coupled = build_cases(
        sweep, 4, 4, energy_model="midpoint", bremsstrahlung_model="bremslib", **COUPLED
    )[0]
    assert "radiative_model" not in plain and "radiative_cutoff_eV" not in plain
    assert coupled["radiative_model"] == "bremslib-soft-hard"
    assert coupled["radiative_cutoff_eV"] == 1000.0
    assert profiles.case_content_key(coupled) != profiles.case_content_key(plain)
    eedl = build_cases(
        sweep,
        4,
        4,
        energy_model="midpoint",
        bremsstrahlung_model="eedl",
        radiative_model="uncoupled",
    )[0]
    with pytest.raises(ValueError, match="requires bremsstrahlung_model='bremslib'"):
        replace(eedl, **COUPLED)
    with pytest.raises(ValueError, match="must not exceed the continuum electron cutoff"):
        replace(coupled, radiative_cutoff_eV=1500.0)
    with pytest.raises(ValueError, match="E_cut_brem_keV <= E_cut_lines_keV"):
        replace(coupled, E_cut_brem_keV=6.0)
    with pytest.raises(ValueError, match="set together"):
        replace(plain, radiative_model="bremslib-soft-hard")
    assert replace(coupled, straggling=True)["straggling"] is True


@pytest.mark.parametrize("resolved", ["bremslib", "eedl"])
def test_auto_bremsstrahlung_couples_only_cases_that_resolve_to_bremslib(monkeypatch, resolved):
    monkeypatch.setattr(
        bremslib_tables, "resolve_bremsstrahlung_model", lambda _model, _elements: resolved
    )
    case = build_cases(
        material_sweep("silicon"),
        4,
        4,
        energy_model="midpoint",
        bremsstrahlung_model="auto",
        **COUPLED,
    )[0]
    assert ("radiative_model" in case) is (resolved == "bremslib")
    assert (case.get("bremsstrahlung_model") == "bremslib") is (resolved == "bremslib")


@pytest.mark.parametrize("resolved", ["bremslib", "eedl"])
def test_identity_records_coupling_only_when_bremslib_runs(monkeypatch, resolved):
    monkeypatch.setattr(
        profiles, "resolve_bremsstrahlung_model", lambda _model, _elements: resolved
    )
    sweep = material_sweep("silicon")
    settings = replace(default_settings(), radiative_model="uncoupled", radiative_cutoff_eV=None)
    base = dataset_identity("silicon", settings, sweep)
    coupled = dataset_identity("silicon", replace(settings, **COUPLED), sweep)
    other = dataset_identity(
        "silicon", replace(settings, **{**COUPLED, "radiative_cutoff_eV": 500.0}), sweep
    )
    numerics = coupled["resolved_parameters"]["transport_numerics"]
    assert "radiative_model" not in base["resolved_parameters"]["transport_numerics"]
    if resolved == "bremslib":
        assert numerics["radiative_model"] == "bremslib-soft-hard"
        assert numerics["radiative_cutoff_eV"] == 1000.0
        digests = {base["parameter_sha256"], coupled["parameter_sha256"], other["parameter_sha256"]}
        assert len(digests) == 3
    else:
        assert "radiative_model" not in numerics
        assert coupled["parameter_sha256"] == base["parameter_sha256"]


@pytest.mark.parametrize("resolved", ["bremslib", "eedl"])
def test_legacy_auto_radiative_mode_resolves_with_the_continuum_source(monkeypatch, resolved):
    monkeypatch.setattr(
        bremslib_tables, "resolve_bremsstrahlung_model", lambda _model, _elements: resolved
    )
    monkeypatch.setattr(profiles, "resolve_bremsstrahlung_model", lambda *_args: resolved)
    sweep = material_sweep("silicon")
    legacy = {"bremsstrahlung_model": "auto", "radiative_model": "auto"}
    case = build_cases(sweep, 4, 4, **legacy)[0]
    settings = replace(default_settings(), **legacy, radiative_cutoff_eV=None)
    identity = dataset_identity("silicon", settings, sweep)
    assert case["energy_model"] == "midpoint"
    assert ("radiative_model" in case) is (resolved == "bremslib")
    numerics = identity["resolved_parameters"]["transport_numerics"]
    assert ("radiative_model" in numerics) is (resolved == "bremslib")
    if resolved == "bremslib":
        assert case["radiative_cutoff_eV"] == 1000.0
        assert numerics["radiative_cutoff_eV"] == 1000.0


def _synthetic_table(element, atomic_number):
    arrays = synthetic_bremslib_arrays(t1_MeV=np.array([5.0e-3, 1.0e-2, 5.0e-2, 1.0e-1, 2.0e-1]))
    table = prepare_bremslib_table(
        arrays, atomic_number=atomic_number, key=f"bremslib/{element}", digest="0" * 64
    )
    # Inflated so a dozen electrons emit hard photons (as test_hard_radiative_transport).
    return replace(
        table,
        # Exact intended endpoints; log-grid refinement can shift them by an ulp.
        incident_energy_keV=np.r_[5.0, table.incident_energy_keV[1:-1], 200.0],
        scaled_sdcs_mb=table.scaled_sdcs_mb * 1e4,
        scaled_ddcs_mb_sr=table.scaled_ddcs_mb_sr * 1e4,
    )


@pytest.fixture
def synthetic_si_tables(monkeypatch):
    """Inflated 5-200 keV synthetic Si and O tables in place of the released ones."""
    tables = {"Si": _synthetic_table("Si", 14), "O": _synthetic_table("O", 8)}
    monkeypatch.setattr(
        bremslib_tables,
        "load_bremsstrahlung_tables",
        lambda elements, **_kwargs: {e: tables[e] for e in dict.fromkeys(elements) if e in tables},
    )
    return {"Si": tables["Si"]}


def _coupled_case(target=None, **numerics_overrides):
    detector = pr.Detector()
    numerics = pr.Numerics(
        sampling=FixedSampling(cxr_histories=12, brem_histories=12),
        transport=TransportNumerics(energy_model="midpoint"),
        radiation=RadiationNumerics(
            cxr_reflections=pr.config.CxrReflections(n_families=4),
            energy_bins=EnergyBins(
                cxr=np.linspace(1500.0, 2000.0, 20), brem=np.arange(5000.0, 40001.0, 500.0)
            ),
        ),
    )
    physics = pr.Physics(
        elastic_model="mott", bremsstrahlung_model="bremslib", **{**COUPLED, **numerics_overrides}
    )
    if target is None:
        target = pr.geometry.Slab(
            "silicon", thickness_ang=2.0e4, tilt_deg=30.0, footprint=pr.geometry.Footprint(5.0, 5.0)
        )
    scene = pr.Scene(
        pr.Beam(energy_keV=40.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch()),
        target,
        detector,
        physics=physics,
    )
    # The synthetic table starts at 5 keV, so the electrons stop there.
    return replace(api.build_case(scene, numerics), E_cut_lines_keV=5.0, E_cut_brem_keV=5.0)


@pytest.mark.parametrize("straggling", [False, True])
def test_runner_transport_and_scoring_use_the_coupled_mode(synthetic_si_tables, straggling):
    case = _coupled_case(straggling=straggling)
    assert case["radiative_model"] == "bremslib-soft-hard"
    tp = runner._transport_case(case)
    segments = tp["segs"]
    assert segments["radiative"]["model"] == "bremslib-soft-hard"
    assert segments["radiative"]["cutoff_eV"] == 1000.0
    photons = segments["hard_radiative_k_eV"]
    kind = segments["event_kind"]
    assert np.any((kind == EVENT_HARD_RADIATIVE) | ((kind == EVENT_CUTOFF) & (photons > 0)))

    E_brem = tp["E_brem"]
    brem = runner._brem_wide_from_segments(
        segments, E_brem, case, tp["n_hat"], case.get("abs_layers"), Ne=case["Ne_brem"]
    )
    assert brem.shape == E_brem.shape and np.all(np.isfinite(brem)) and np.any(brem > 0.0)
    # Production scores the coupled tracks by expected value, not by photon
    # histogram, from emission tables with the scored lattice share removed.
    emission_tables, record = layer_emission_tables(
        case, None, case["composition"], runner._case_bremslib_tables(case)
    )
    assert record["corrected"] and record["reflections"] > 0
    expected = mc_coupled_brem_spectrum(
        segments,
        E_brem,
        cutoff_eV=1000.0,
        bremslib_tables=emission_tables,
        composition=case["composition"],
        n_hat=tp["n_hat"],
        electron_limit=case["Ne_brem"],
    )
    np.testing.assert_allclose(brem, expected, rtol=1e-12, atol=0.0)
    # The 1 keV cutoff lies below the brem grid, so every on-grid photon is hard.
    soft = mc_soft_brem_spectrum(
        segments,
        E_brem,
        cutoff_eV=1000.0,
        bremslib_tables=synthetic_si_tables,
        composition=case["composition"],
        n_hat=tp["n_hat"],
    )
    np.testing.assert_array_equal(soft, 0.0)
    with pytest.raises(ValueError, match="coupled radiative tracks"):
        mc_brem_spectrum(segments, E_brem, composition=case["composition"], n_hat=tp["n_hat"])

    # The brem repair replays the coupled transport on the same streams.
    np.testing.assert_allclose(runner._brem_for_case(case, E_brem), brem, rtol=1e-10, atol=0.0)


@pytest.mark.slow
def test_grooved_runner_scores_coupled_tracks_with_groove_escape(synthetic_si_tables):
    case = _coupled_case(
        pr.geometry.Slab(
            "silicon",
            thickness_ang=2.0e4,
            tilt_deg=45.0,
            tilt_azim_deg=180.0,
            entrance_face=pr.geometry.BlazedGrooves(2.0e4),
            footprint=Footprint(5.0, 5.0),
        ),
        inelastic_model="continuous",
        straggling=False,
    )
    transport = runner._transport_case(case)
    segments, grid = transport["segs"], transport["E_brem"]
    n_hat, groove = transport["n_hat"], transport["groove"]
    assert segments["radiative"]["model"] == "bremslib-soft-hard"
    assert np.any(segments["hard_radiative_k_eV"] > 0.0)

    actual = runner._brem_wide_from_segments(
        segments, grid, case, n_hat, None, groove=groove, Ne=case["Ne_brem"]
    )
    emission_tables, _ = layer_emission_tables(case, None, case["composition"], synthetic_si_tables)
    options = dict(
        cutoff_eV=case["radiative_cutoff_eV"],
        bremslib_tables=emission_tables,
        composition=case["composition"],
        n_hat=n_hat,
        electron_limit=case["Ne_brem"],
    )
    expected = mc_coupled_brem_spectrum(segments, grid, groove=groove, **options)
    flat_escape = mc_coupled_brem_spectrum(segments, grid, **options)
    assert np.any(actual > 0.0)
    assert np.max(np.abs(expected - flat_escape)) > 1e-6 * np.max(expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    np.testing.assert_allclose(runner._brem_for_case(case, grid), actual, rtol=1e-10)


def test_uncoupled_case_transport_explicitly_selects_uncoupled_radiation(monkeypatch):
    case = build_cases(
        material_sweep("silicon"), 4, 4, bremsstrahlung_model="eedl", radiative_model="uncoupled"
    )[0]
    assert runner._case_radiative_kwargs(case) == {"radiative_model": "uncoupled"}
    seen = {}

    def fake(*_args, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(runner.case_driver, "simulate_trajectories", fake)
    with pytest.raises(RuntimeError, match="stop"):
        runner._transport_case(case)
    assert seen["radiative_model"] == "uncoupled"
    assert "bremslib_tables" not in seen


def test_layered_stack_scores_each_layer_with_its_own_composition(synthetic_si_tables):
    from pyrite.campaign.geometry import Layer, Stack

    case = _coupled_case(
        Stack(
            layers=(Layer("silicon", 5.0e3), Layer("sio2", 2.0e4)),
            tilt_deg=30.0,
            footprint=Footprint(5.0, 5.0),
        ),
        # Amorphous SiO2 has no shell data: keep the historical continuous stopping.
        inelastic_model="continuous",
        straggling=False,
    )
    assert case["abs_layers"] is not None and len(case["abs_layers"]) == 2
    tp = runner._transport_case(case)
    segments = tp["segs"]
    assert set(np.unique(segments["hard_radiative_Z"])) >= {14}
    brem = runner._brem_wide_from_segments(
        segments, tp["E_brem"], case, tp["n_hat"], case["abs_layers"], Ne=case["Ne_brem"]
    )
    assert np.all(np.isfinite(brem)) and np.any(brem > 0.0)
    np.testing.assert_allclose(runner._brem_for_case(case, tp["E_brem"]), brem, rtol=1e-10)


@pytest.mark.slow
def test_pre_adapter_seeded_coupled_baseline(synthetic_si_tables, monkeypatch):
    from tests.helpers.photon_mode_off import assert_photon_mode_off_bitwise
    from tests.helpers.physics_baseline import assert_output_baseline, transport_signature

    # Preserve the deterministic soft loss used by the pre-adapter baseline.
    case = replace(_coupled_case(straggling=False), radiative_moment_model="exact")
    tp, output = assert_photon_mode_off_bitwise(case, monkeypatch)
    continuum = output["brem_wide"]
    assert_output_baseline(
        "coupled", {"transport": transport_signature(tp["segs"]), "brem_wide": continuum.tolist()}
    )


def test_coupled_cuda_factory_bypasses_lut_with_cpu_stub(synthetic_si_tables, monkeypatch):
    """No GPU execution: coupled rows reach the exact factory, never the LUT."""
    import sys
    from types import SimpleNamespace

    class ExactFactoryReached(Exception):
        pass

    def exact(_config=None, _precision="fp64", *, cone=False):
        assert not cone
        raise ExactFactoryReached

    def lut(_config=None):
        pytest.fail("coupled transport must not reach the CUDA LUT factory")

    monkeypatch.delenv("PYRITE_MC_TRANSPORT_CORE", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "pyrite.montecarlo.transport._jit_launch",
        SimpleNamespace(
            make_cuda_transport_core=exact,
            make_cuda_transport_lut_core=lut,
            TransportKernelConfig=lambda nthreads: nthreads,
        ),
    )
    with pytest.raises(ExactFactoryReached):
        runner._transport_case(_coupled_case(), transport_core="cuda")


@pytest.mark.parametrize("block", [5, 7])
def test_streamed_scoring_matches_the_joined_coupled_run(synthetic_si_tables, block):
    # #611: streaming skips the population-wide photon re-completion; the
    # coupled continuum never reads completed directions, so spectra still agree.
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

    case = _coupled_case(straggling=True)
    assert case.get("line_grid_policy") is None
    reference = runner._spectrum_case(
        case, runner._transport_case(case, transport_core="per-electron")
    )
    streamed = run_case_streamed(case, block, transport_core="per-electron")
    for key in ("spec", "spec_characteristic", "brem_wide"):
        np.testing.assert_allclose(streamed[key], reference[key], rtol=1e-12, atol=0.0, err_msg=key)
    assert np.any(streamed["brem_wide"] > 0.0)
    for key in ("eta", "hit_frac", "n_segments"):
        assert streamed[key] == reference[key], key


def test_streamed_blocks_skip_completion_bitwise(synthetic_si_tables, monkeypatch):
    # #864: blocks of a live streamed run skip hard-photon completion. Its own
    # generator leaves transport untouched, so outputs match bit for bit.
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from pyrite.montecarlo.transport import hard_radiative

    case = _coupled_case(straggling=True)
    calls = []
    complete = hard_radiative.complete_hard_radiative_events

    def counted(*args, **kwargs):
        calls.append(1)
        return complete(*args, **kwargs)

    monkeypatch.setattr(hard_radiative, "complete_hard_radiative_events", counted)
    skipped = run_case_streamed(case, 5, transport_core="per-electron")
    assert not calls
    add_fields = hard_radiative.add_radiative_result_fields
    monkeypatch.setattr(
        hard_radiative,
        "add_radiative_result_fields",
        lambda *args, complete=True, **kw: add_fields(*args, complete=True, **kw),
    )
    completed = run_case_streamed(case, 5, transport_core="per-electron")
    assert calls
    assert np.any(skipped["brem_wide"] > 0.0)
    for key in ("spec", "spec_characteristic", "brem_wide", "eta", "hit_frac", "n_segments"):
        np.testing.assert_array_equal(skipped[key], completed[key], err_msg=key)


def test_skipped_completion_leaves_transport_rows_bitwise(synthetic_si_tables):
    from pyrite.montecarlo.transport.api import _simulate_trajectories as simulate_trajectories

    case = _coupled_case()
    kwargs = dict(
        E_cut_keV=case["E_cut_brem_keV"],
        composition=case["composition"],
        seed=case["seed"],
        energy_model="midpoint",
        transport_core="per-electron",
        radiative_model=case["radiative_model"],
        radiative_cutoff_eV=case["radiative_cutoff_eV"],
        bremslib_tables=synthetic_si_tables,
    )
    full = simulate_trajectories(case["E0_keV"], 6, case["thickness_ang"], **kwargs)
    bare = simulate_trajectories(
        case["E0_keV"], 6, case["thickness_ang"], _complete_hard_photons=False, **kwargs
    )
    fields = ("hard_radiative_direction", "hard_radiative_target_momentum_eV_c")
    assert np.any(np.asarray(full["hard_radiative_k_eV"]) > 0.0)
    assert set(full) - set(bare) == set(fields)
    for key, value in bare.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, full[key], err_msg=key)
    # Pair conversion reads the directions; a shell-only cascade keys them by
    # lineage and may skip them (#923).
    with pytest.raises(ValueError, match="pair conversion needs completed"):
        simulate_trajectories(
            case["E0_keV"],
            2,
            case["thickness_ang"],
            secondary_threshold_eV=50.0,
            pair_production_model="penelope-2024",
            _complete_hard_photons=False,
            **kwargs,
        )


@pytest.mark.parametrize(
    ("extra", "resident"),
    [
        ({}, True),
        ({"pair_production_model": "bethe-heitler"}, False),
        ({"positron_transport": True}, False),
        ({"secondary_threshold_eV": 0.0}, False),
    ],
)
def test_coupled_cuda_segments_stay_resident_outside_cascades(
    synthetic_si_tables, monkeypatch, extra, resident
):
    """#905: single-pass coupled rows stay on the device; cascades join on the host."""
    seen = []

    def stop(_transport, keep, *, blockwise=False):
        assert not blockwise
        seen.append(keep)
        raise RuntimeError("stop")

    monkeypatch.setattr(runner, "_case_transport_core", lambda *_args: "cuda")
    monkeypatch.setattr(case_driver, "transport_with_recovery", stop)
    with pytest.raises(RuntimeError, match="stop"):
        runner._transport_case({**_coupled_case(), **extra}, keep_segments_on_device=True)
    assert seen == [resident]


@pytest.mark.parametrize("cascade", [False, True], ids=["cone-copy", "cascade-root"])
def test_resident_coupled_launch_admission(monkeypatch, synthetic_si_tables, cascade):
    from pyrite.montecarlo.transport import _simulate_trajectories as simulate
    from pyrite.montecarlo.transport import host_pass
    from pyrite.montecarlo.transport.secondaries import LaunchState, SecondaryPass

    def checked_core(inputs, launch, start, radiative):
        assert inputs.keep_segments_on_device and radiative
        assert launch is copy_launch and start == 0
        raise RuntimeError("ready for core")

    keys = np.array([123], dtype=np.uint64)
    copy_launch = (
        None
        if cascade
        else LaunchState(
            np.array([[0.0, 0.0, 1.0]]),
            np.array([[0.0, 0.0, 1.0]]),
            np.array([40.0]),
            np.zeros(1),
            np.zeros(1),
            keys,
            keys,
        )
    )
    monkeypatch.setattr(host_pass, "_checked_core", checked_core)
    error = (
        pytest.raises(ValueError, match="cascades join photon rows on the host")
        if cascade
        else pytest.raises(RuntimeError, match="ready for core")
    )
    with error:
        simulate(
            40.0,
            1,
            1e4,
            composition=[("Si", 0.05)],
            energy_model="midpoint",
            transport_core="cuda",
            keep_segments_on_device=True,
            bremslib_tables=synthetic_si_tables,
            _secondary=SecondaryPass(copy_launch, (5.0, 40.0), 0, lineage=True, cascade=cascade),
            **COUPLED,
        )


@pytest.mark.hardware
@pytest.mark.slow
def test_cuda_resident_coupled_cone_copies_match_host_rows(synthetic_si_tables):
    from pyrite.montecarlo.transport import _simulate_trajectories as simulate
    from pyrite.montecarlo.transport.cone_split import ConeSplit
    from tests.montecarlo.test_cone_split import N_HAT, THETA_C, _kw
    from tests.montecarlo.transport.test_transport_continuation_cuda import (
        _HAS_CUDA,
        REFERENCE,
        _assert_identical,
    )

    if not _HAS_CUDA:
        pytest.skip("no CuPy GPU")
    import cupy as cp

    kw = _kw(
        3,
        48,
        E_cut_keV=5.0,
        composition=[("Si", 0.05)],
        transport_core="cuda",
        transport_precision="fp64",
        per_electron_config=REFERENCE,
        bremslib_tables=synthetic_si_tables,
        _cone_split=ConeSplit(N_HAT, THETA_C, 0.05),
        **COUPLED,
    )
    reference = simulate(**kw)
    resident = simulate(**kw, keep_segments_on_device=True)
    copies = resident["cone_split"]["copies"]
    assert isinstance(resident["L_ang"], cp.ndarray)
    assert isinstance(copies["L_ang"], cp.ndarray)
    assert bool(cp.any(copies["hard_radiative_k_eV"] > 0.0))
    _assert_identical(reference, resident)


@pytest.mark.hardware
@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::pyrite._cone_splitting.ConeSplitLowGainWarning")
def test_cuda_streamed_adaptive_coupled_cone_copies_match_retained(
    synthetic_si_tables, monkeypatch
):
    from pyrite._precision import Precision
    from tests.helpers.backend import CUPY_DEVICE_SESSION
    from tests.montecarlo.runner.test_cone_split_option import POLICY, _fold_rtol, _pin_fp64_brem
    from tests.montecarlo.transport.test_streamed_adaptive import _no_headroom

    if not CUPY_DEVICE_SESSION:
        pytest.skip("requires PYRITE_TEST_BACKEND=cuda or rocm for resident scoring")

    n = 2048
    case = {
        **_coupled_case(),
        "seed": 3,
        "Ne": n,
        "Ne_brem": n,
        "elastic_model": "elsepa",
        "cxr_source": "none",
        "cone_split": POLICY.to_dict(),
        "adaptive_precision": Precision(
            target_rse=0.01,
            min_histories=n,
            max_histories=n,
            observables=("brem",),
            band_eV=(5000.0, 20000.0),
        ).to_dict(),
    }
    _pin_fp64_brem(monkeypatch)
    monkeypatch.setenv("PYRITE_STREAMED_ADAPTIVE", "off")
    reference = runner.run_case(case, transport_core="cuda")
    monkeypatch.setenv("PYRITE_STREAMED_ADAPTIVE", "auto")
    # Select the production streaming route on any GPU memory size.
    _no_headroom(monkeypatch)
    with pytest.warns(RuntimeWarning, match="streamed adaptive"):
        streamed = runner.run_case(case, transport_core="cuda")
    assert streamed["_adaptive_route"]["route"] == "streamed"
    assert streamed["adaptive_sampling"]["realized_electrons_brem"] == n
    assert streamed["cone_split"] == reference["cone_split"]
    assert streamed["cone_split"]["copies"] > 0
    assert np.any(streamed["brem_wide"] > 0.0)
    stats = streamed["adaptive_sampling"]["statistics"]["brem"]
    expected = reference["adaptive_sampling"]["statistics"]["brem"]
    assert stats["mean"] > 0.0
    assert stats["mean"] == pytest.approx(expected["mean"], rel=_fold_rtol(1e-12), abs=0.0)
    for key in ("brem", "brem_wide"):
        np.testing.assert_allclose(
            streamed[key], reference[key], rtol=_fold_rtol(1e-12), atol=0.0, err_msg=key
        )


def test_auto_without_tables_warns_about_uncoupled_radiation():
    from pyrite._physics_fallback import PhysicsFallbackWarning
    from pyrite.montecarlo.transport.hard_radiative import validate_radiative_args

    with pytest.warns(PhysicsFallbackWarning, match="uncoupled radiative scoring"):
        assert not validate_radiative_args(
            "auto",
            None,
            None,
            energy_model="midpoint",
            keep_segments_on_device=False,
        )
