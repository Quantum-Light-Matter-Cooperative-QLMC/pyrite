"""#702: configuration ownership, canonical imports and stable lowering."""

import os
import pickle
import subprocess
import sys
from dataclasses import fields, replace

import pytest

import pyrite as pr
import pyrite.config as cfg
from pyrite._config_policy import (
    KERNEL_TUNING,
    NUMERICAL_APPROXIMATION,
    NUMERICS_FIELD_OWNERS,
    PHYSICAL_MODEL,
    PHYSICS_FIELD_OWNERS,
    SAMPLING_CONVERGENCE,
)
from pyrite.campaign.lowering import build_case
from pyrite.campaign.profiles import case_content_key
from pyrite.config import FixedSampling


def _scene(numerics):
    return pr.Scene(
        pr.Beam(energy_keV=30.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab(
            "hopg", thickness_ang=1000.0, tilt_deg=30.0, footprint=pr.geometry.Footprint(5.0, 5.0)
        ),
        pr.Detector(),
        physics=cfg.Physics(bremsstrahlung_model="eedl", radiative_model="uncoupled"),
        numerics=numerics,
    )


def test_exhaustive_field_ownership_does_not_drift():
    assert set(PHYSICS_FIELD_OWNERS) == {f.name for f in fields(cfg.Physics)}
    from pyrite._numerics import FLAT_NUMERICS_FIELDS

    assert set(NUMERICS_FIELD_OWNERS) == {f.name for f in fields(cfg.Numerics)} | set(
        FLAT_NUMERICS_FIELDS
    )
    assert set(PHYSICS_FIELD_OWNERS.values()) == {PHYSICAL_MODEL}
    assert set(NUMERICS_FIELD_OWNERS.values()) == {
        KERNEL_TUNING,
        NUMERICAL_APPROXIMATION,
        SAMPLING_CONVERGENCE,
    }


def test_kernel_tuning_alias_and_mirrored_case_identity():
    with pytest.warns(DeprecationWarning, match=r"pyrite\.config\.KernelTuning"):
        assert cfg.ExecutionConfig is cfg.KernelTuning
    assert cfg.KernelTuning is pr.KernelTuning
    kernel = cfg.KernelTuning(transport_core="per-electron", cxr_chunk=7, brem_chunk=3)
    assert type(kernel).__name__ == "KernelTuning"
    assert pickle.loads(pickle.dumps(kernel)) == kernel
    with pytest.warns(DeprecationWarning, match="KernelTuning"):
        old = cfg.Numerics(
            sampling=FixedSampling(cxr_histories=31, brem_histories=17),
            transport_core="per-electron",
            cxr_chunk=7,
            brem_chunk=3,
        )
    new = cfg.Numerics(
        sampling=FixedSampling(cxr_histories=31, brem_histories=17), execution=kernel
    )
    assert new.execution is kernel
    assert old == new
    old_case, new_case = build_case(_scene(old)), build_case(_scene(new))
    assert pickle.dumps(old_case.to_dict(), protocol=5) == pickle.dumps(
        new_case.to_dict(), protocol=5
    )
    assert case_content_key(old_case) == case_content_key(new_case)
    updated = replace(new, execution=replace(kernel, cxr_chunk=8))
    assert updated.execution.cxr_chunk == 8


def test_defaults_and_grouped_forms_lower_identically():
    legacy = cfg.Numerics()
    grouped = cfg.Numerics(
        sampling=cfg.FixedSampling(),
        transport=cfg.TransportNumerics(),
        radiation=cfg.RadiationNumerics(),
        execution=cfg.KernelTuning(),
        variance_reduction=cfg.VarianceReduction(),
    )
    a, b = build_case(_scene(legacy)), build_case(_scene(grouped))
    assert pickle.dumps(a.to_dict(), protocol=5) == pickle.dumps(b.to_dict(), protocol=5)
    assert case_content_key(a) == case_content_key(b)


def test_constructor_takes_only_sections_sampling_and_seed():
    assert [f.name for f in fields(cfg.Numerics)] == [
        "sampling",
        "transport",
        "radiation",
        "execution",
        "variance_reduction",
        "seed",
    ]


def test_canonical_module_does_not_initialize_schedulers_or_backends():
    source = (
        "import sys; import pyrite.config; "
        "assert 'pyrite.montecarlo.runner' not in sys.modules; "
        "assert 'pyrite.execution.dask' not in sys.modules; "
        "assert 'cupy' not in sys.modules; "
        "assert 'distributed' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", source], check=True, env=os.environ.copy())
