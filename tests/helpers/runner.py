from contextlib import contextmanager
from os import environ
from typing import Any

import numpy as np

from tests.helpers.backend import ON_DEVICE


def interpreted_cpu() -> bool:
    """Identify the CI pass through the Python bodies of the Numba kernels."""
    return not ON_DEVICE and environ.get("NUMBA_DISABLE_JIT") == "1"


def replay_thickness_ang(thickness_ang: float, *, interpreted: float) -> float:
    """Shorten tracks for interpreted replay checks while keeping all history boundaries.

    Use only for route comparisons on the same slab. Compiled tests retain
    full depth, as do the statistical and physics fixtures in both tiers.
    """
    return interpreted if interpreted_cpu() else thickness_ang


@contextmanager
def replay_reduction():
    """Avoid interpreted Fourier loops when comparing replay or provenance only."""
    if interpreted_cpu():
        from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_reduction_override

        with bin_reduction_override("pairs"):
            yield
    else:
        yield


def spread_replay_case(n, n_brem, *, material="hopg", thickness_ang=None, **options):
    """Block and shard replay with the same spread, bunch and brem prefix."""
    from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases

    if thickness_ang is None:
        thickness_ang = replay_thickness_ang(1e4, interpreted=1000.0)
    sweep = Sweep(
        material=material,
        thickness_ang=thickness_ang,
        beam=BeamSpec(energy_keV=30.0, energy_spread_frac=1e-3, bunch_length_fs=5.0),
        tilt_deg=30.0,
        n_electrons=n,
        n_electrons_brem=n_brem,
        **options,
    )
    return build_cases(sweep)[0]


@contextmanager
def shard_reference_cache(tmp_path_factory):
    """Keep module-scoped controls out of the user and per-test grid caches."""
    import pytest

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYRITE_CACHE_DIR", str(tmp_path_factory.mktemp("shard-grid")))
        yield


def serial_shard_reference(case, tmp_path_factory, *, include_segments=False):
    """Score the same serial control once for all shard sizes."""
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.realization import TransportRealization, bind_realization
    from pyrite.montecarlo.runner.scheduling import _UNTIMED_OUTPUT_KEYS

    marked = bind_realization(case, TransportRealization())
    with shard_reference_cache(tmp_path_factory):
        reference = runner.run_case(marked, transport_core="per-electron")
        for key in _UNTIMED_OUTPUT_KEYS:
            reference.pop(key, None)
        if include_segments:
            segs = runner._transport_case(marked, transport_core="per-electron")["segs"]
            return marked, reference, segs
    return marked, reference


def fake_out(case: dict[str, Any]) -> dict[str, Any]:
    E = np.arange(*case["E_grid"])
    E_brem = np.arange(*case["E_grid_brem"])

    return {
        "E_grid": E,
        "spec": np.full_like(E, 0.1),
        "brem": np.full_like(E, 0.01),
        "E_grid_brem": E_brem,
        "brem_wide": np.full_like(E_brem, 0.001),
        "eta": 0.05,
    }


def stub_run_cases(
    cases,
    *,
    max_workers=None,
    progress=False,
    callback=None,
    should_stop=None,
    keep_results=True,
    on_timing=None,
    on_activity=None,
    transport_only=False,
    **_unused,
):
    """Synchronous run_cases test double with no Monte Carlo."""

    results = [None] * len(cases)

    for i, case in enumerate(cases):
        if should_stop is not None and should_stop():
            break

        if on_activity is not None:
            on_activity(
                {
                    "phase": "serial_case",
                    "case_index": i,
                    "case": case,
                    "in_flight_case_count": 1,
                }
            )

        out = None if transport_only else fake_out(case)

        if on_timing is not None and out is not None:
            on_timing(
                {
                    "case_index": i,
                    "case": case,
                    "transport_seconds": 0.0,
                    "spectrum_seconds": 0.0,
                    "driver_wait_seconds": 0.0,
                }
            )

        if callback is not None:
            callback(i, case, out)

        if keep_results:
            results[i] = out

    if on_activity is not None:
        on_activity(
            {
                "phase": "idle",
                "case_index": None,
                "case": None,
                "in_flight_case_count": 0,
            }
        )

    return results


def tracking_run_cases_factory(ran: list[str]):
    def tracking_run_cases(cases, *, callback=None, **kwargs):
        ran.extend(case["name"] for case in cases)

        return stub_run_cases(
            cases,
            callback=callback,
            **kwargs,
        )

    return tracking_run_cases
