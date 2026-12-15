"""Saved tracks and measured STL sections share fixed laboratory axes."""

import numpy as np
import pytest

from pyrite.campaign.stl import inspect_stl
from pyrite.detectors import PlanarPose
from pyrite.montecarlo.trajectories import TrajectoryArtifactError, write_trajectory_artifact
from pyrite.montecarlo.trajectory_selection import select_trajectories
from pyrite.plots.plotly.assembly import assembly_figure, stl_figure
from tests.campaign.test_stl import _TETRA, _binary
from tests.montecarlo.runner.test_trajectory_summary import CASE, transport
from tests.plots.test_assembly_3d import _fixture


def _tracks(tmp_path, **overrides):
    scene = dict(
        schema="pyrite.trajectory-scene.v1",
        units="mm",
        frame="lab",
        sample_origin_lab_mm=[10, 20, 30],
    )
    scene.update(overrides)
    rows = transport()
    rows.update(
        vacuum_start_ang=np.array([[0.0, 0.0, 8.0], [0.0, 0.0, 9.0]]),
        vacuum_end_ang=np.array([[0.0, 0.0, 10.0], [0.0, 0.0, 11.0]]),
        vacuum_elec_id=np.array([1, 2]),
    )
    path = write_trajectory_artifact(
        tmp_path / "tracks.h5", rows, case=dict(CASE, tilt_deg=90), scene=scene
    )
    return select_trajectories(path, histories=[1])


def test_selected_steps_in_lab_mm(tmp_path):
    tracks = _tracks(tmp_path)
    fig = assembly_figure(_fixture(), comparison=tracks)
    assert "comparison" in fig.layout.title.text.lower()
    material, vacuum = fig.data[-2:]
    np.testing.assert_allclose(
        (np.array(material.x) - 10) * 1e7, [0, 4, np.nan, 4, 8, np.nan, 1, 5, np.nan], atol=3e-8
    )
    np.testing.assert_allclose((np.array(vacuum.x) - 10) * 1e7, [8, 10, np.nan], atol=3e-8)
    assert vacuum.line.dash == "dash"
    assert material.y[0] == 20 and material.z[0] == 30
    assert material.text[6].startswith("Primary 1 · track 3 · parent 2 · generation 1")
    assert fig.layout.meta["comparison"]["selection"]["history_ids"] == [1]
    assert fig.layout.meta["comparison"]["total_segments"] == 36
    with pytest.raises(TrajectoryArtifactError, match="limit"):
        assembly_figure(_fixture(), comparison=tracks, max_segments=3)


@pytest.mark.parametrize(
    "change", [dict(units="cm"), dict(frame="sample"), dict(assembly_digest="stale")]
)
def test_reject_foreign_comparison(tmp_path, change):
    with pytest.raises(TrajectoryArtifactError):
        assembly_figure(_fixture(), comparison=_tracks(tmp_path, **change))


def test_section_rotated_scaled_tetrahedron(tmp_path):
    path = tmp_path / "part.stl"
    path.write_bytes(_binary(_TETRA))
    mesh = inspect_stl(path, mm_per_unit=2)
    pose = PlanarPose((10, 20, 30), normal=(1, 0, 0), x_axis=(0, 1, 0))
    # Halfway up the 6 mm altitude, the legs measure 1 and 2 mm.
    section = PlanarPose((13, 20, 30), normal=(1, 0, 0), x_axis=(0, 1, 0))
    fig = stl_figure(mesh, pose=pose, section=section, comparison=_tracks(tmp_path))
    cut = fig.data[1]
    points = np.column_stack([cut.x, cut.y, cut.z]).reshape(-1, 3, 3)
    assert np.isnan(points[:, 2]).all()
    vertices, counts = np.unique(points[:, :2].reshape(-1, 3), axis=0, return_counts=True)
    np.testing.assert_array_equal(counts, [2, 2, 2])
    np.testing.assert_allclose(vertices, [[13, 20, 30], [13, 20, 32], [13, 21, 30]])
    assert fig.data[2].x[0] == 10
    with pytest.raises(ValueError, match="vertex"):
        stl_figure(mesh, pose=pose, section=pose)


def test_imported_sections_with_tracks_after_reload(tmp_path):
    import json

    from pyrite.campaign.cad import binding_template, freeze_inspection, inspect_stl_part
    from pyrite.materials.catalog import load_material_catalog
    from pyrite.plots.plotly.assembly import cad_figure

    path = tmp_path / "tetra.stl"
    path.write_bytes(_binary(_TETRA))
    data = inspect_stl_part(path, mm_per_unit=2)
    bindings = binding_template(data)
    bindings["assignments"]["/1"] = dict(exclude="mounting aid")
    catalog = load_material_catalog()
    snapshot = json.loads(json.dumps(freeze_inspection(data, bindings, catalog=catalog)))
    tracks = _tracks(tmp_path)
    fig = cad_figure(snapshot, catalog=catalog, section=PlanarPose((0, 0, 3)), comparison=tracks)
    assert fig.data[0].name == "/1 (excluded)"
    assert fig.data[2].x[0] == 10
    assert np.nanmax(fig.data[1].y) == 2
    assert "unassociated" in fig.layout.title.text
    assert "mounting aid" in fig.to_html()
    snapshot["geometry"]["nodes"]["/1"]["lab_mm"][0][3] = 1
    with pytest.raises(ValueError, match="stale"):
        cad_figure(snapshot, catalog=catalog)
