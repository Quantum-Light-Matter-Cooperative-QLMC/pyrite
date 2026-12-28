"""Synthetic projection, opening and source-to-pixel anchors for a finite slit."""

from dataclasses import replace
from math import erf, pi, sqrt

import numpy as np
import pytest

from pyrite import Beam
from pyrite.beams import PointBunch, PointSpot, TransverseSpot
from pyrite.config import AngularSampling, SlitSampling
from pyrite.detectors import PixelGrid, PlanarDetector, PlanarPose
from pyrite.geometry import Footprint, Slab, Slit
from pyrite.instrument.geometry import planar_detector_rays, ray_box_path_lengths
from pyrite.observations.plan import PixelSampling


def _slit(width=1.0, length=1.0, *, angle=0, roll=0, thickness=0.1):
    return Slit(
        "silicon",
        thickness,
        (6, 8),
        PlanarPose.from_observation(5, angle, roll_deg=roll),
        width_mm=width,
        length_mm=length,
    )


def _beam(spot):
    return Beam(30, transverse=spot, longitudinal=PointBunch())


def _slab():
    return Slab("hopg", 1e5, tilt_deg=60, footprint=Footprint(10, 10))


def test_projection_of_gaussian_on_tilted_slab():
    # Looking along the 60° normal stretches horizontal offsets by sec(60°).
    fwhm = sqrt(8 * np.log(2)) / 2
    source = SlitSampling.from_beam(_beam(TransverseSpot(fwhm)), _slab())
    slit = _slit(angle=60)
    expected = erf(0.5 / sqrt(2)) * erf(1 / sqrt(2))
    assert source.opening_fraction(slit, slit.pose.normal) == pytest.approx(expected, abs=2e-15)
    assert source.depth_mm == 0
    assert source.fwhm_mm == (fwhm, fwhm)


def test_depth_is_normal_to_slab_and_shared_between_axes():
    source = SlitSampling(
        tilt_deg=60, uniform_size_mm=(2, 2), depth_mm=2 / sqrt(3), depth_nodes=128
    )
    slit = _slit(2, 4, angle=60)
    # q_x=2X-sqrt(3)h. Overlap is 1/2 for the first half of depths,
    # then declines linearly to 1/4. The depth quadrature crosses a kink.
    assert source.opening_fraction(slit, slit.pose.normal) == pytest.approx(7 / 16, abs=1e-5)
    # At 45° roll a point has the same offset on both axes. The probability
    # is the allowed fraction of depth once, not its square.
    slit = _slit(sqrt(2), sqrt(2), angle=60, roll=45)
    point = replace(source, uniform_size_mm=None)
    assert point.opening_fraction(slit, slit.pose.normal) == pytest.approx(0.5)


def test_roll_preserves_correlations_for_uniform_and_elliptical_spots():
    slit = _slit(sqrt(2), sqrt(2), roll=45)
    uniform = SlitSampling(uniform_size_mm=(2, 2))
    # |X+Y| <= 1 and |X-Y| <= 1 cut a diamond of area 2 in a square of area 4.
    assert uniform.opening_fraction(slit, (0, 0, 1)) == pytest.approx(0.5, abs=1e-14)
    widths = np.array([0.7, 1.3])
    source = SlitSampling(fwhm_mm=tuple(widths * sqrt(8 * np.log(2))))
    # Integrate in the original quadrant over 0 < y < 1-x.
    x = np.linspace(0, 1, 10001)
    fx = np.exp(-0.5 * (x / widths[0]) ** 2) / (sqrt(2 * pi) * widths[0])
    fy = np.array([erf((1 - u) / (sqrt(2) * widths[1])) for u in x])
    assert source.opening_fraction(slit, (0, 0, 1)) == pytest.approx(
        2 * np.trapezoid(fx * fy, x), abs=1e-8
    )


@pytest.mark.parametrize("gaussian", [False, True])
def test_source_and_opening_limits(gaussian):
    small = (1e-10, 1e-10)
    source = SlitSampling(fwhm_mm=small) if gaussian else SlitSampling(uniform_size_mm=small)
    slit = _slit(length=6, thickness=1e-9)
    for slope, clear in ((0, 1), (0.09, 1), (-0.09, 1), (0.11, 0), (-0.11, 0)):
        assert source.opening_fraction(slit, (slope, 0, 1)) == pytest.approx(clear)
    narrow = replace(slit, width_mm=1e-5)
    if gaussian:
        sigma = 0.25
        source = SlitSampling(fwhm_mm=(sqrt(8 * np.log(2)) * sigma, 0.1))
        expected = np.exp(-0.5 * (0.2 / sigma) ** 2) / (sqrt(2 * pi) * sigma)
    else:
        source = SlitSampling(uniform_size_mm=(1.5, 1))
        expected = 1 / 1.5
    # Tilt the incident ray by a slope of .04, shifting the centre by .2 mm.
    fraction = source.opening_fraction(narrow, (0.04, 0, 1))
    assert fraction / (narrow.width_mm - 0.04 * narrow.thickness_mm) == pytest.approx(
        expected, rel=1e-8
    )


def test_jaw_shear_and_backward_ray():
    source = SlitSampling(uniform_size_mm=(2, 1))
    slit = _slit(thickness=2)
    assert source.opening_fraction(slit, (0.1, 0, 1)) == pytest.approx(0.4)
    assert source.opening_fraction(slit, (0.6, 0, 1)) == 0
    with pytest.raises(ValueError, match="point through"):
        source.opening_fraction(slit, (1, 0, 0))


@pytest.mark.parametrize("axis", ["x", "y"])
def test_point_on_rolled_exit_lip_matches_the_clear_chord(axis):
    pose = PlanarPose.from_observation(100, 45, roll_deg=35)
    slit = replace(_slit(width=0.04, length=0.8), pose=pose)
    tangent, width = (pose.x_axis, slit.width_mm) if axis == "x" else (pose.y_axis, slit.length_mm)
    exit_centre = np.array(pose.center_mm) + np.array(pose.normal) * slit.thickness_mm / 2
    for side in (-1, 1):
        for offset, expected in ((0, 1), (1e-9, 0)):
            ray = exit_centre + side * np.array(tangent) * (width / 2 + offset)
            assert SlitSampling().opening_fraction(slit, ray) == expected
            detector = PlanarDetector(replace(pose, center_mm=tuple(2 * ray)), size_mm=(1, 1))
            chord = ray_box_path_lengths(planar_detector_rays(detector), slit)
            assert (chord[0, 0] == 0) == expected


def test_symmetric_spot_straddles_lip_even_as_it_shrinks():
    slit = replace(_slit(width=1), pose=PlanarPose((0.5, 0, 5)))
    ray = (0, 0, 1)
    assert SlitSampling().opening_fraction(slit, ray) == 1
    for width in (0.1, 1e-9):
        spot = (width, 0.05)
        for source in (SlitSampling(fwhm_mm=spot), SlitSampling(uniform_size_mm=spot)):
            assert source.opening_fraction(slit, ray) == pytest.approx(0.5, abs=1e-14)


def test_opening_requires_forward_intersection_for_each_emitter():
    slit = replace(_slit(width=4, length=4), pose=PlanarPose((0, 0, 0.55)))
    point = SlitSampling(depth_mm=2, depth_nodes=1)
    assert point.opening_fraction(slit, (0, 0, 1)) == 0
    # With a 45 degree normal tilted toward -x, z=x on the entrance
    # face. The upstream half-space retains x <= .5 of [-1,+1].
    uniform = SlitSampling(tilt_deg=45, tilt_azim_deg=180, uniform_size_mm=(2, 1))
    assert uniform.opening_fraction(slit, (0, 0, 1)) == pytest.approx(0.75)
    with pytest.raises(ValueError, match="upstream"):
        uniform._check_plates((slit,))


def test_source_quadrature_pushes_forward_the_beam_and_depth_once():
    beam = _beam(TransverseSpot(0.3, 0.7))
    source = SlitSampling.from_beam(beam, replace(_slab(), tilt_azim_deg=120), depth_mm=None)
    assert source.depth_mm == pytest.approx(0.01)
    nodes, weights = map(np.asarray, zip(*source._origins(), strict=True))
    np.testing.assert_allclose(weights.sum(), 1.0, atol=2e-15)
    u, v, z = nodes.T
    h = -sqrt(3) / 4 * u + 0.75 * v + z / 2
    np.testing.assert_allclose(
        weights @ (nodes[:, :2] ** 2), np.array([0.3, 0.7]) ** 2 / (8 * np.log(2))
    )
    np.testing.assert_allclose([weights @ h, weights @ (h * h)], [0.005, 0.01**2 / 3])
    point = SlitSampling.from_beam(_beam(PointSpot()), _slab())
    ((origin, w),) = point._origins()
    assert w == 1
    np.testing.assert_array_equal(origin, np.zeros(3))
    with pytest.raises(ValueError, match="exceeds"):
        SlitSampling.from_beam(beam, _slab(), depth_mm=0.02)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tilt_deg": 90}, "tilt"),
        ({"depth_mm": float("nan")}, "finite"),
        ({"depth_mm": -1}, "nonnegative"),
        ({"fwhm_mm": (1.0, 1.0), "uniform_size_mm": (1.0, 1.0)}, "choose"),
        ({"source_shape": (0, 1)}, "positive integer"),
        ({"source_shape": (1,)}, "pair"),
        ({"reconstruction": "bilinear_tile"}, "nearest_tile"),
    ],
)
def test_invalid_source(kwargs, message):
    with pytest.raises(ValueError, match=message):
        SlitSampling(**kwargs)


def _spatial(sampling, slit, *, shape=(1, 1), values=None):
    detector = PlanarDetector(PlanarPose((0, 0, 10)), pixels=PixelGrid(shape, (1.0, 1.0)))
    plan = PixelSampling.for_scorer(detector, sampling)
    energy = np.array([1_000.0, 2_000.0])
    spec = (
        np.ones((len(plan.directions_lab), len(energy))) if values is None else np.asarray(values)
    )
    data = dict(
        E_grid=energy,
        E_grid_brem=energy,
        spec_by_direction=spec,
        spec_characteristic_by_direction=spec * 0,
        brem_wide_by_direction=spec,
    )
    return plan.spatial(data, detector=detector, filters=(slit,))


def test_finite_pixel_chords_and_spectral_weights_are_coupled():
    # Two uniform Gauss nodes at x=±1. From x=+1, the ray to P=(0,0,10)
    # crosses x=.6 -> .4 inside the jaws. Offset the slit so only that
    # ray meets the material for half of the thickness.
    slit = replace(_slit(width=1.8, length=4, thickness=2), pose=PlanarPose((-0.4, 0, 5)))
    source = SlitSampling(uniform_size_mm=(2 * sqrt(3), 1), source_shape=(1, 2))
    spatial = _spatial(source, slit, values=[[1, 3], [11, 17]])
    rays = spatial.ray_map
    omega = 10 / 101**1.5
    np.testing.assert_allclose(rays.source_weights_sr[:, 0, 0], [omega / 2] * 2)
    np.testing.assert_allclose(rays.source_paths_mm[:, 0, 0, 0], [0, sqrt(101) / 10])
    mu = np.array([[10 * np.log(2) / sqrt(101), np.inf]])
    spatial = replace(spatial, cxr=replace(spatial.cxr, mu_by_filter_inv_mm=mu))
    np.testing.assert_allclose(
        spatial.row_spectra()[1], [[omega * (1 + 11 / 2) / 2, omega * 3 / 2]]
    )
    np.testing.assert_allclose(spatial.transmission_image(1000), 0.75)
    np.testing.assert_allclose(spatial.transmission_image(2000), 0.5)
    assert spatial.filter_coverage().all()
    assert spatial.pixel_metadata(pixels=[(0, 0)]).tile_direction_lab is None
    assert not rays.source_paths_mm.flags.writeable
    assert not rays.source_weights_sr.flags.writeable


@pytest.mark.parametrize("order", [5, 6, 12])
def test_split_nodes_resolve_a_narrow_opaque_jaw(order):
    slit = _slit(width=0.01, length=2)
    spot = SlitSampling(fwhm_mm=(0.1 * sqrt(8 * np.log(2)), 1e-8), source_shape=(1, order))
    source = spot.with_slit_edges(slit, (0, 0, 10))
    inner, outer = 0.01 / 1.01, 0.01 / 0.99
    np.testing.assert_allclose(source.x_breaks_mm, [-outer, -inner, inner, outer])
    assert source.y_breaks_mm == ()
    assert source == source.with_slit_edges(slit, (0, 0, 10))
    spatial = _spatial(source, slit)
    opaque = replace(spatial.cxr, mu_by_filter_inv_mm=np.full((1, 2), np.inf))
    spatial = replace(spatial, cxr=opaque)
    # Independent integration of g(x) 10/(100+x²)^(3/2) over |x|<inner.
    x = np.linspace(-inner, inner, 10001)
    omega = 10 / (100 + x * x) ** 1.5
    pdf = np.exp(-0.5 * (x / 0.1) ** 2) / (0.1 * sqrt(2 * pi))
    accepted = np.trapezoid(omega * pdf, x)
    np.testing.assert_allclose(spatial.row_spectra()[1], accepted, rtol=1e-9)
    np.testing.assert_allclose(spatial.transmission_image(1000), 0.07888138028494845, rtol=2e-5)


def test_coincident_lips_do_not_create_a_zero_probability_cell():
    slit = _slit(width=0.054, length=2)
    source = SlitSampling(fwhm_mm=(0.1 * sqrt(8 * np.log(2)), 1e-8))
    refined = source.with_slit_edges(slit, (0.027, 0, 10))
    assert len(refined.x_breaks_mm) == 3
    assert refined.x_breaks_mm[-1] == pytest.approx(0.027)
    assert sum(w for _, w in refined._origins()) == pytest.approx(1.0)


def test_split_uniform_origin_probabilities_and_roll():
    slit = _slit(width=0.1, length=4, roll=90)
    source = SlitSampling(uniform_size_mm=(1, 1), source_shape=(2, 3)).with_slit_edges(
        slit, (0, 0, 10)
    )
    assert source.x_breaks_mm == ()
    assert len(source.y_breaks_mm) == 4
    nodes, weights = map(np.asarray, zip(*source._origins(), strict=True))
    np.testing.assert_allclose(weights.sum(), 1)
    np.testing.assert_allclose(weights @ nodes, 0, atol=1e-15)
    np.testing.assert_allclose(weights @ nodes[:, :2] ** 2, 1 / 12)
    with pytest.raises(ValueError, match="beyond"):
        source.with_slit_edges(slit, (0, 0, 1))
    with pytest.raises(ValueError, match="breakpoints"):
        replace(source, x_breaks_mm=(2,))


def test_zero_spot_rows_recover_reference_and_quadrature_preserves_rows():
    slit = _slit(width=4, length=6)
    base = _spatial(AngularSampling((3, 2)), slit, shape=(3, 2))
    point = _spatial(SlitSampling((3, 2)), slit, shape=(3, 2))
    np.testing.assert_array_equal(base.row_spectra()[1], point.row_spectra()[1])
    source = SlitSampling((3, 2), uniform_size_mm=(1, 1), source_shape=(2, 2))
    values = np.tile(np.repeat(np.array([[1.0, 1.0], [2.0, 2.0], [4.0, 4.0]]), 2, axis=0), (4, 1))
    result = _spatial(source, slit, shape=(3, 2), values=values)
    expected = result.ray_map.solid_angle_sr.sum(axis=1) * [1, 2, 4]
    np.testing.assert_allclose(
        result.row_spectra(pixel_chunk=1)[1], np.column_stack([expected] * 2)
    )
    np.testing.assert_array_equal(
        result.row_spectra(pixel_chunk=1)[1], result.row_spectra(pixel_chunk=6)[1]
    )
