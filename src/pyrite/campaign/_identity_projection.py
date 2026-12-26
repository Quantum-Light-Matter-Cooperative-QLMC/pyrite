"""Project structured sweep geometry onto the frozen dataset identity vocabulary."""

import dataclasses
import json
from collections.abc import Mapping
from typing import Any

import numpy as np

from .._continuum_grid import CONTINUUM_GRID_MODEL, STACK_CONTINUUM_GRID_MODEL
from .._energy_grid_encoding import encode_energy_grid
from .._precision import Precision
from ..montecarlo.realization import TransportRealization
from ..results import Settings
from ._continuum_case_grid import automatic_continuum_medium, automatic_continuum_stack_media
from .sweep import (
    TIMEPIX3_DOMEGA_SR,
    TIMEPIX3_DTHETA_OBS_DEG,
    Sweep,
    build_cases,
    target_flat_fields,
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Precision):
        return _jsonable(value.to_dict())
    if isinstance(value, TransportRealization):
        # Its mapping, not its fields: CPU scoring stays implicit (#1387).
        return dict(value)
    if dataclasses.is_dataclass(value):
        names = {"cxr_grid_policy": "line_grid_policy"} if isinstance(value, Sweep) else {}
        return {
            names.get(f.name, f.name): _jsonable(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    if isinstance(value, np.ndarray):
        # A non-object dtype's `.tolist()` is already a plain nested list of
        # int/float/bool -- never a dataclass or Mapping -- so re-walking each
        # element through `_jsonable` is pure overhead. That walk dominated
        # `pyrite prune`/`pyrite checkpoint gc` runtime (minutes) once an
        # energy-grid case field fell back to its full uncompressed array.
        if value.dtype != object:
            return value.tolist()
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _crystallography_payload(sweep: Sweep, crystallography: Mapping[str, Any]) -> dict[str, Any]:
    """Catalog crystal, truncated reflections and the axis the cases resolve."""
    reflections = crystallography["hkl_list"]
    if sweep.max_reflections is not None:
        reflections = reflections[: sweep.max_reflections]
    return {
        "crystal": crystallography["crystal"],
        "hkl_list": _jsonable(reflections),
        "beam_uvw": _jsonable(
            sweep.beam_uvw if sweep.beam_uvw is not None else crystallography["beam_uvw"]
        ),
        "surface_hkl": _jsonable(
            None if sweep.beam_uvw is not None else crystallography["surface_hkl"]
        ),
    }


def _project_target_detector_and_bins(sweep_payload: dict[str, Any], sweep: Sweep) -> None:
    """Replace the nested target, detector and energy bins by their historical flat keys.

    Geometry lives on ``Sweep.target`` in code, but the hashed payload keeps the
    HISTORICAL flat keys -- ``thickness_ang``, ``tilt_deg``, the footprint pair,
    the substrate sugar -- so every pre-existing ``parameter_sha256`` (and its
    checkpoint stem) stays bit-for-bit. The detector and energy bins follow the
    same rule.
    """
    assert sweep.target is not None
    sweep_payload.pop("target", None)
    sweep_payload.update(_jsonable(target_flat_fields(sweep.target)))
    detector_payload = sweep_payload.pop("detector")
    sweep_payload["theta_obs_deg"] = detector_payload["observation_angle_deg"]
    # Explicit reference acceptance has the same historical identity as the
    # implicit Timepix3 aperture. Cases already resolve these exact values.
    acceptance = detector_payload["polar_acceptance_deg"]
    solid_angle = detector_payload["solid_angle_sr"]
    sweep_payload["dtheta_obs_deg"] = None if acceptance == TIMEPIX3_DTHETA_OBS_DEG else acceptance
    sweep_payload["domega_sr"] = None if solid_angle == TIMEPIX3_DOMEGA_SR else solid_angle
    energy_bins = sweep_payload.pop("energy_bins")
    sweep_payload["E_grid_line"] = energy_bins["cxr"]
    sweep_payload["E_grid_line_by_energy"] = energy_bins["cxr_by_energy"]
    sweep_payload["E_grid_brem"] = energy_bins["brem"]
    # A catalog band keeps its historical identity. An explicit uniform grid now
    # stays exact instead of extending to E0, so it must not share that digest (#815).
    brem_band = sweep_payload.pop("brem_band", False)
    if (
        not brem_band
        and sweep.energy_bins.brem is not None
        and isinstance(encode_energy_grid(sweep.energy_bins.brem), tuple)
    ):
        sweep_payload["brem_grid_exact"] = True
    # The automatic continuum grid replaces the band's nodes per case, so its
    # policy is part of the dataset identity (#278); sweeps with a declared grid
    # keep their historical digest.
    if automatic_continuum_medium(sweep) is not None:
        # A stack's grid spans every layer's medium (#1164); a bare slab's is
        # unchanged, so only stacks fork onto the stack model.
        sweep_payload["continuum_grid_model"] = (
            STACK_CONTINUUM_GRID_MODEL
            if automatic_continuum_stack_media(sweep)
            else CONTINUUM_GRID_MODEL
        )
    sweep_payload["e_grid_eV"] = None
    # Response is applied only to response-free source arrays at read time. It must not
    # fork transport/checkpoint identity, which is deliberately reusable by
    # several response models and is the future multi-detector seam.
    detector_payload.pop("response", None)
    # Acceptance objects describe the same historical resolved geometry.
    for key in ("acceptance", "azimuthal_acceptance_deg", "_legacy_acceptance"):
        detector_payload.pop(key, None)
    reserved_detector = {
        key: value
        for key, value in detector_payload.items()
        if key not in {"observation_angle_deg", "polar_acceptance_deg", "solid_angle_sr"}
        and value is not None
    }
    if reserved_detector:
        sweep_payload["detector"] = reserved_detector


def _longitudinal_resolutions(sweep: Sweep, settings: Settings) -> list[Any]:
    """Distinct resolved longitudinal records across the run's cases, in case order."""
    cases = build_cases(
        sweep,
        n_electrons=settings.n_electrons,
        n_electrons_brem=settings.n_electrons_brem,
        coherent_emission=settings.coherent_emission,
    )
    serialized: dict[str, Any] = {}
    for case in cases:
        resolution = case["longitudinal_distribution"]
        key = json.dumps(_jsonable(resolution), sort_keys=True, separators=(",", ":"))
        serialized.setdefault(key, _jsonable(resolution))
    return list(serialized.values())


def _project_beam(sweep_payload: dict[str, Any], sweep: Sweep) -> dict[str, Any]:
    """Replace the nested beam by its historical flat keys; return the popped beam.

    New beam fields join the hash only when they differ from inert defaults,
    like ``n_electrons`` and ``catalog_profile`` (decision 6).
    """
    beam_payload = sweep_payload.pop("beam")
    gdf = sweep.beam.imported_beam()
    if sweep.beam.openpmd is not None:
        sweep_payload["openpmd_source"] = beam_payload["openpmd"]
    elif gdf is not None:
        from ..montecarlo.gdf import GDF_FIELDS

        sweep_payload["gdf_source"] = {key: beam_payload[key] for key in GDF_FIELDS}
        sweep_payload["gdf_source"]["sha256"] = gdf.sha256
        if sweep.beam.gdf_normalization == "gdf_charge":
            assert gdf.absolute_charge_c is not None
            beam_payload["bunch_charge_pc"] = gdf.absolute_charge_c * 1e12
    sweep_payload["energy_keV"] = beam_payload["energy_keV"]
    fwhm_x = beam_payload["transverse_fwhm_x_mm"]
    fwhm_y = beam_payload["transverse_fwhm_y_mm"]
    sweep_payload["beam_fwhm_mm"] = fwhm_x  # legacy isotropic key == x-plane FWHM
    if fwhm_y != fwhm_x:
        sweep_payload["transverse_fwhm_y_mm"] = fwhm_y
    if beam_payload["bunch_length_fs"] is not None:
        sweep_payload["bunch_length_fs"] = beam_payload["bunch_length_fs"]
    if beam_payload["long_shape"] != "gaussian":
        sweep_payload["long_shape"] = beam_payload["long_shape"]
    if beam_payload["long_offsets_fs"] is not None:
        sweep_payload["long_offsets_fs"] = beam_payload["long_offsets_fs"]
    if beam_payload["longitudinal"] is not None:
        sweep_payload["longitudinal"] = beam_payload["longitudinal"]
    return beam_payload


def _project_beam_tail(sweep_payload: dict[str, Any], beam_payload: Mapping[str, Any]) -> None:
    """Divergence-only beam keys hashed after the longitudinal resolutions."""
    if beam_payload["transverse"] is not None:
        sweep_payload["transverse"] = beam_payload["transverse"]
    if beam_payload["rep_rate_hz"] != 5000.0:
        sweep_payload["rep_rate_hz"] = beam_payload["rep_rate_hz"]
    if beam_payload["bunch_charge_pc"] != 1.0:
        sweep_payload["bunch_charge_pc"] = beam_payload["bunch_charge_pc"]
    if beam_payload["energy_spread_frac"] is not None:
        sweep_payload["energy_spread_frac"] = beam_payload["energy_spread_frac"]
    if beam_payload["bunch_front_tilt"] is not None:
        sweep_payload["bunch_front_tilt"] = beam_payload["bunch_front_tilt"]
