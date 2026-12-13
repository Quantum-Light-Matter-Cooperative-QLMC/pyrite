"""Lower validated profile observation tables into frozen domain objects."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from ..config import AngularSampling as PixelScorer
from ..config import Timepix3ResponseNumerics
from ..detectors import (
    AlexS,
    IdealPhotonCounter,
    PixelGrid,
    PlanarDetector,
    PlanarPose,
    TabulatedEfficiency,
    Timepix3,
)
from ..geometry import FilterPlate
from ..instrument import Acquisition, ResolvedObservation
from ..materials import MaterialCatalog


def filter_from_config(row: Mapping[str, object]) -> FilterPlate:
    """Lower one validated ordered-filter row."""
    return FilterPlate(
        material=cast(str, row["material"]),
        thickness_mm=cast(float, row["thickness_mm"]),
        size_mm=cast(tuple[float, float], row["size_mm"]),
        pose=PlanarPose.from_observation(
            cast(float, row["distance_mm"]),
            cast(float, row.get("polar_deg", 90.0)),
            cast(float, row.get("azimuth_deg", 0.0)),
            cast(float, row.get("roll_deg", 0.0)),
            cast(tuple[float, float], row.get("offset_mm", (0.0, 0.0))),
        ),
        name=cast(str | None, row.get("name")),
    )


def _alexs_from_config(row: Mapping[str, object], curves: Mapping[str, Any] | None) -> AlexS:
    """Lower an ALEX-s response, folding the resolved QE curve values in."""
    qe = None
    name = cast(str | None, row.get("qe_curve"))
    if name is not None:
        if curves is None or name not in curves:
            raise ValueError(
                f"ALEX-s qe_curve {name!r} needs the owning catalog's curves; "
                "lower it through resolve_profile_observation or pass curves="
            )
        curve = curves[name]
        qe = TabulatedEfficiency(curve.energy_eV, curve.value, name=name)
    return AlexS(
        sensor_format=cast(tuple[int, int], row["sensor_format"]),
        readout_rate_hz=cast(float, row["readout_rate_hz"]),
        gain_mode=cast(str, row["gain_mode"]),
        sensor_code=cast(str, row["sensor_code"]),
        qe=qe,
    )


def _response_from_config(
    row: Mapping[str, object] | None, curves: Mapping[str, Any] | None = None
):
    if row is None:
        return None
    if row.get("kind") == "ideal":
        return IdealPhotonCounter()
    if row.get("kind") == "alexs":
        return _alexs_from_config(row, curves)
    if row.get("kind") != "timepix3":
        raise ValueError("observation response kind must be 'ideal', 'timepix3' or 'alexs'")
    values = {key: value for key, value in row.items() if key != "kind"}
    if "numerics" in values:
        settings = cast(Mapping[str, object], values["numerics"])
        values["numerics"] = Timepix3ResponseNumerics(**cast(Any, dict(settings)))
    return Timepix3(**cast(dict[str, Any], values))


def physical_detector_from_config(
    row: Mapping[str, object],
    *,
    curves: Mapping[str, Any] | None = None,
) -> PlanarDetector:
    """Lower validated physical geometry and its explicit response.

    ``curves`` is the owning catalog's ``MaterialCatalog.curves``; an ALEX-s
    response that names a ``qe_curve`` needs it.
    """
    pose = PlanarPose.from_observation(
        cast(float, row["distance_mm"]),
        cast(float, row.get("polar_deg", 90.0)),
        cast(float, row.get("azimuth_deg", 0.0)),
        cast(float, row.get("roll_deg", 0.0)),
        cast(tuple[float, float], row.get("offset_mm", (0.0, 0.0))),
    )
    if "size_mm" in row:
        return PlanarDetector(pose=pose, size_mm=cast(tuple[float, float], row["size_mm"]))
    response = cast(Mapping[str, object] | None, row.get("response"))
    return PlanarDetector(
        pose=pose,
        pixels=PixelGrid(
            shape=cast(tuple[int, int], row.get("shape", (256, 256))),
            pitch_mm=cast(tuple[float, float], row.get("pitch_mm", (0.055, 0.055))),
        ),
        response=_response_from_config(response, curves),
    )


def resolve_profile_observation(
    catalog: MaterialCatalog,
    profile_name: str,
    detector_id: str | None = None,
) -> ResolvedObservation | None:
    """Resolve a complete counting observation, or ``None`` for legacy profiles.

    A geometry-only ``physical_detector`` remains the existing material-smoke
    configuration and does not silently acquire exposure/counting semantics.
    Physical geometry and ordered filters belong to the selected profile.
    """
    if profile_name not in catalog.profile_names:
        raise KeyError(f"unknown profile {profile_name!r}; have {list(catalog.profile_names)}")
    detectors = catalog.profile_detector_set(profile_name)
    if detector_id is None:
        detector_id = next(iter(detectors))
    try:
        row = detectors[detector_id]
    except KeyError:
        raise ValueError(
            f"unknown detector {detector_id!r} in profile {profile_name!r}; have {list(detectors)}"
        ) from None
    if row is None or "acquisition" not in row:
        return None
    detector = physical_detector_from_config(row, curves=catalog.curves)
    if isinstance(detector.response, AlexS):
        raise ValueError(
            f"detector {detector_id!r} uses the charge-integrating ALEX-s response, which "
            "has no photon-counting acquisition; remove its [acquisition] table and read "
            "ADU through pyrite.detectors.alexs_response / grating_image"
        )
    if detector.response is None:
        detector = PlanarDetector(
            pose=detector.pose,
            pixels=detector.pixels,
            response=IdealPhotonCounter(),
        )
    scorer_row = cast(Mapping[str, object], row.get("scorer", {}))
    scorer = PixelScorer(
        angular_shape=cast(tuple[int, int], scorer_row.get("angular_shape", (1, 1))),
        reconstruction=cast(Any, scorer_row.get("reconstruction", "nearest_tile")),
    )
    acquisition_row = cast(Mapping[str, object], row["acquisition"])
    acquisition_values = dict(acquisition_row)
    policy = acquisition_values.pop("reporting_bins", None)
    constructor = Acquisition.native if policy == "native" else Acquisition
    acquisition = constructor(**cast(dict[str, Any], acquisition_values))
    filters = tuple(
        filter_from_config(filter_row)
        for filter_row in catalog.profile_filters.get(profile_name, ())
    )
    return ResolvedObservation(
        detector=detector,
        scorer=scorer,
        filters=filters,
        acquisition=acquisition,
    )


def profile_trajectory_scene(profile_name: str, detector_id: str | None = None) -> dict[str, Any]:
    """Snapshot a profile's physical filter/detector geometry for trajectory capture.

    Independent of counting policy: a detector row without ``distance_mm`` has
    no physical pose and is omitted rather than invented.
    """
    from ..instrument.scene import scene_payload
    from ..materials import CATALOG, load_material_catalog

    catalog = CATALOG if profile_name == "standard" else load_material_catalog(profile=profile_name)
    detectors = catalog.profile_detector_set(profile_name)
    row = detectors[detector_id or next(iter(detectors))]
    detector = (
        physical_detector_from_config(row, curves=catalog.curves) if "distance_mm" in row else None
    )
    filters = tuple(filter_from_config(f) for f in catalog.profile_filters.get(profile_name, ()))
    return scene_payload(filters, detector)


__all__ = [
    "filter_from_config",
    "physical_detector_from_config",
    "profile_trajectory_scene",
    "resolve_profile_observation",
]
