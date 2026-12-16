"""Lower opt-in physical photon observations into replayable Case records."""

from dataclasses import asdict, replace


def resolve_photon_transport(scene, case, numerics=None):
    """Leave mode-off Cases untouched; pin enabled geometry, models and data."""
    selection = scene.physics.photon_transport
    if selection is None:
        return case
    from ..montecarlo.runner.case_tables import case_table_markers
    from ..montecarlo.runner.photon_aperture import photon_case_record, prepare_source
    from ..photon_transport import _preflight_scene, _scene_geometry
    from .profiles import case_content_key

    if numerics is not None:
        scene = replace(scene, numerics=numerics)
    detector, numerics = _preflight_scene(scene, allow_cuda=True)
    plates = scene._photon_plates()
    _, aperture, boxes, (width, height) = _scene_geometry(case, detector, plates)
    context = prepare_source(
        case,
        selection,
        aperture,
        boxes,
        width,
        height,
        numerics.execution.transport_core,
        box_materials=[plate.material for plate in plates],
    )
    if scene.assembly is not None:
        manifest = scene.assembly.to_manifest()
        for definition in manifest["definitions"].values():
            for placement in definition.get("placements", ()):
                placement.pop("label", None)
        context["assembly"] = manifest
    if detector.pixels is not None:
        from ..photon_pixels import PIXEL_MODEL, pixel_shape

        pixels = {"model": PIXEL_MODEL, "shape": list(detector.pixels.shape)}
        if scene.acquisition is not None:
            from ..instrument.acquisition import MAX_NATIVE_REPORTING_BINS, electron_count

            pixels["acquisition"] = {
                "response": "ideal-photon-counter.v1",
                "settings": asdict(scene.acquisition),
                "rep_rate_hz": scene.beam.rep_rate_hz,
                "bunch_charge_pc": scene.beam.bunch_charge_pc,
            }
            if len(scene.acquisition.measured_edges_eV) - 1 > MAX_NATIVE_REPORTING_BINS:
                raise ValueError("photon acquisition exceeds 65,536 reporting bins")
            electron_count(
                scene.acquisition,
                rep_rate_hz=scene.beam.rep_rate_hz,
                bunch_charge_pc=scene.beam.bunch_charge_pc,
            )
        pixel_shape(pixels, len(selection.edges_eV) - 1)
        context["pixel_scoring"] = pixels
    source_digest = case_content_key(case, xsgen_tables=case_table_markers(case))
    return replace(case, photon_transport=photon_case_record(case, source_digest, context))


def inspect_filters(assembly, scene):
    """Run production resource preparation and the queue's geometry checks."""
    from .._photon_config import CPU_MODEL, CUDA_MODEL
    from ..montecarlo.transport.photon_navigation import validate_photon_regions
    from ..photon_transport import _scene_geometry
    from .assembly import PhotonSceneInspection
    from .lowering import build_case
    from .model import Scene

    if not isinstance(scene, Scene):
        raise TypeError("expected a Scene")
    filters, analytic = assembly._filter_envelopes(allow_analytic=True)
    actual = (
        scene.assembly._filter_envelopes(allow_analytic=True)
        if scene.assembly is not None
        else (scene.filters, {})
    )
    if actual != (filters, analytic):
        raise ValueError("scene filters must match the assembly paths, order and bodies")
    if scene.physics is None or scene.physics.photon_transport is None:
        raise ValueError("inspection requires enabled photon transport")
    case = build_case(scene)
    record = case["photon_transport"]
    layers, aperture, boxes, (width, height) = _scene_geometry(
        case, scene.detector, scene._photon_plates()
    )
    validate_photon_regions(
        layers, boxes, width_ang=width, height_ang=height, surfaces=(aperture.region(),)
    )
    return PhotonSceneInspection(
        paths=tuple(plate.name for plate in filters),
        backend={CPU_MODEL: "cpu", CUDA_MODEL: "cuda"}[record["model"]],
        charged_feedback=record["selection"]["charged_feedback"],
        observation_identity_digest=record["observation_identity_digest"],
    )
