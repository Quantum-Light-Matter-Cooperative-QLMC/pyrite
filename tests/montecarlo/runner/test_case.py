"""Typed simulation-case schema and legacy-serialization compatibility."""

import pickle
from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.montecarlo import Case


def _legacy_case(**sweep_kwargs):
    sweep = Sweep(
        material="mose2",
        n_families=4,
        beam=BeamSpec(energy_keV=30.0),
        tilt_deg=5.0,
        **sweep_kwargs,
    )
    case = build_cases(sweep, n_electrons=2, n_electrons_brem=1)[0]
    return case.to_dict() if isinstance(case, Case) else case


def test_case_round_trips_legacy_mapping_byte_for_byte():
    legacy = _legacy_case()

    case = Case(**legacy)

    assert list(case) == list(legacy)
    assert pickle.dumps(case.to_dict(), protocol=5) == pickle.dumps(legacy, protocol=5)


def test_case_process_pickle_preserves_absent_keys():
    case = Case(**_legacy_case())

    restored = pickle.loads(pickle.dumps(case, protocol=5))

    assert restored.to_dict().keys() == case.to_dict().keys()
    # Per value: a whole-dict pickle also records memo sharing (e.g. one dtype object
    # across arrays and numpy scalars) that a round trip legitimately changes.
    for key, value in case.to_dict().items():
        assert pickle.dumps(restored.to_dict()[key], protocol=5) == pickle.dumps(value, protocol=5)


def test_cxr_stokes_identity_changes_only_when_requested():
    from pyrite.campaign.profiles import case_content_key

    payload = _legacy_case()
    ordinary = Case(**payload)
    polarized = Case(**payload, cxr_stokes=True)
    assert "cxr_stokes" not in ordinary
    assert pickle.loads(pickle.dumps(polarized)).to_dict()["cxr_stokes"] is True
    assert case_content_key(ordinary) == case_content_key({**payload, "cxr_stokes": False})
    assert case_content_key(ordinary) != case_content_key(polarized)


def test_case_round_trips_conditional_divergence_keys_in_legacy_order():
    sweep = Sweep(
        material="mose2",
        beam=BeamSpec(energy_keV=30.0),
        tilt_deg=5.0,
        tilt_azim_deg=180.0,
        groove_spacing_ang=2.0e4,
    )
    legacy = build_cases(
        sweep,
        n_electrons=2,
        n_electrons_brem=1,
        coherent_emission=True,
        # Grooves admit neither shell nor coupled transport: spell the legacy fallbacks.
        inelastic_model="continuous",
        straggling=False,
        radiative_model="uncoupled",
    )[0]

    case = Case(**legacy)

    assert list(case.to_dict()) == list(legacy)
    assert case.to_dict()["coherent_emission"] is True


def test_case_is_frozen():
    case = Case(**_legacy_case())

    with pytest.raises(FrozenInstanceError):
        case.seed = 7  # ty: ignore[invalid-assignment]


def test_case_rejects_missing_required_field():
    payload = _legacy_case()
    del payload["crystal"]

    with pytest.raises(TypeError, match="crystal"):
        Case(**payload)


def test_case_rejects_unknown_field():
    payload: dict[str, Any] = _legacy_case()
    payload["unexpected_key"] = True

    with pytest.raises(TypeError, match="unexpected_key"):
        Case(**payload)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"Ne": 0}, "Ne must be a positive integer"),
        ({"E0_keV": -1.0}, "E0_keV must be finite and positive"),
        ({"crystal_width_mm": None}, "crystal_width_mm and crystal_height_mm"),
        ({"coherent_emission": False}, "coherent_emission must be absent or True"),
    ],
)
def test_case_validates_physical_and_divergence_invariants(change, message):
    with pytest.raises(ValueError, match=message):
        Case(**{**_legacy_case(), **change})


def test_run_case_accepts_typed_case_and_legacy_mapping(monkeypatch):
    import pyrite.montecarlo.runner as runner

    case = Case(**_legacy_case())
    seen = []
    monkeypatch.setattr(
        # A transport result is a mapping (the streamed-route key is read from it, #1280).
        runner,
        "_transport_case",
        lambda payload, *args, **kwargs: seen.append(payload) or {},
    )
    monkeypatch.setattr(
        runner, "_spectrum_case", lambda payload, *args, **kwargs: {"case": payload}
    )

    typed = runner.run_case(case)
    legacy = runner.run_case(case.to_dict())

    assert typed["case"] is case
    assert legacy["case"] == case.to_dict()
    assert seen == [case, case.to_dict()]


def test_case_refuses_resonance_local_without_bin_mean():
    """A hand-built or pre-refusal payload cannot run the local grid under node
    quadrature, whose spacing joins lose unbounded yield (#192)."""
    payload = _legacy_case(
        cxr_grid_policy={
            "bandwidth": "resonance-population",
            "resolution": "resonance-local",
            "quadrature": "bin-mean",
        }
    )
    assert Case(**payload).to_dict()["line_quadrature"] == "bin-mean"
    del payload["line_quadrature"]
    with pytest.raises(ValueError, match="needs line_quadrature='bin-mean'"):
        Case(**payload)


@pytest.mark.parametrize(
    "kind", ["legacy", "elsepa", "eedl-fallback", "coupled", "multilayer", "coherent", "cascade"]
)
def test_pre_adapter_case_and_identity_baseline(monkeypatch, identity_pin, kind):
    """Freeze resolved payloads and both cache keys at #485's parent commit."""
    import json
    from pathlib import Path

    from pyrite.xsgen._errors import TableNotFoundError
    from tests.helpers.photon_mode_off import exercise_photon_reference
    from tests.helpers.physics_baseline import resolved_baseline

    def missing(_elements, **_kwargs):
        raise TableNotFoundError("baseline deliberately has no BremsLib installation")

    monkeypatch.setattr("pyrite.xsgen.bremslib.tables.load_bremsstrahlung_tables", missing)
    exercise_photon_reference()
    if kind == "eedl-fallback":
        with pytest.raises(TableNotFoundError, match="BremsLib"):
            resolved_baseline(kind)
        return
    else:
        actual = resolved_baseline(kind)
    path = Path(__file__).parents[2] / "data/physics-baseline/resolved.json"
    expected = json.loads(path.read_text())[kind]
    # JSON conversion preserves field omission while normalizing tuples/arrays.
    actual = json.loads(json.dumps(actual, default=lambda array: array.tolist()))
    assert actual.keys() == expected.keys()
    # The payload is a compatibility fixture: `--update-pins` never rewrites it.
    # The frozen record predates explicit Mott; decode its historical meaning.
    expected["case"].setdefault("elastic_model", "mott")
    assert actual["case"] == expected["case"]
    for field in ("case_content_key", "parameter_sha256"):
        identity_pin.in_file(path, (kind, field), actual[field])


def test_channeling_case_and_identity_baseline(identity_pin):
    """Freeze the planar channeling family's resolved payload and content key (#506)."""
    import json
    import warnings
    from pathlib import Path

    from tests.helpers.physics_baseline import resolved_channeling_baseline

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # the fixture geometry passes every gate
        # ...except the admission table: it runs under the #1105 opt-in.
        warnings.filterwarnings("ignore", "case .* outside the measured admission", UserWarning)
        # ...and the #1148 node-sampling advisory: the frozen payload keeps node lines.
        warnings.filterwarnings("ignore", "planar channeling with off-own-row", UserWarning)
        actual = resolved_channeling_baseline()
    path = Path(__file__).parents[2] / "data/physics-baseline/channeling.json"
    expected = json.loads(path.read_text())
    actual = json.loads(json.dumps(actual, default=lambda array: array.tolist()))
    assert actual.keys() == expected.keys()
    # The frozen record predates explicit Mott; decode its historical meaning.
    expected["case"].setdefault("elastic_model", "mott")
    assert actual["case"] == expected["case"]
    identity_pin.in_file(path, ("case_content_key",), actual["case_content_key"])


def test_node_support_cutoff_restores_old_slots_and_round_trips_new_key():
    from dataclasses import fields

    legacy = Case(**_legacy_case())
    declared = list(fields(Case))
    old_end = next(i for i, field in enumerate(declared) if field.name == "node_support_cutoff")
    old_state = [getattr(legacy, field.name) for field in declared[:old_end]]
    restored = object.__new__(Case)
    restored.__setstate__(old_state)
    assert "node_support_cutoff" not in restored
    assert restored == legacy
    for cutoff in (None, 100.0, "auto"):
        case = Case(**dict(legacy, node_support_cutoff=cutoff))
        assert pickle.loads(pickle.dumps(case)).get("node_support_cutoff") == cutoff
        assert Case(**case.to_dict()) == case


@pytest.mark.parametrize("cutoff", [0.0, -1.0, float("inf"), float("nan")])
def test_node_support_cutoff_rejects_invalid_values(cutoff):
    with pytest.raises(ValueError, match="node_support_cutoff"):
        Case(**dict(_legacy_case(), node_support_cutoff=cutoff))


def test_legacy_frozen_slot_pickle_omission_keeps_mott():
    from pyrite.montecarlo.case import _ABSENT

    case = Case(**_legacy_case())
    object.__setattr__(case, "elastic_model", _ABSENT)
    restored = pickle.loads(pickle.dumps(case))
    assert restored["elastic_model"] == "mott"
    assert pickle.loads(pickle.dumps(restored))["elastic_model"] == "mott"
