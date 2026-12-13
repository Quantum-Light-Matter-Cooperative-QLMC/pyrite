"""First encounter of a local bulk Cherenkov cone with a dielectric slab face.

This internal ray operator starts with photons already emitted at a point.
It models no formation, coherent slab field, later reflections, or transport
integration. The weak-loss approximation uses a real index for ray geometry
and interface power, and the imaginary index for in-medium attenuation.

Validation: cherenkov-optical-escape
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..._planar_geometry import PlanarPose
from ...materials.crystal import HC_EV_ANG
from ...materials.optical_media import CherenkovMedium
from .cherenkov import gated_refractive_index

# Corner constraints in slab-local coordinates, ordered +x, -x, +y, -y.
_SIDE_NORMALS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
_CRITICAL_ROUNDOFF = 8 * np.finfo(float).eps


@dataclass(frozen=True)
class _FirstPassRays:
    """Dimensionless fractions per incident cone ray, in supplied azimuth order.

    The squared norm of `vacuum_amplitude` is the transmitted fraction,
    including bulk survival, in a transverse Cartesian polarization basis.
    At TIR the vacuum amplitude and direction are both zero.
    """

    downstream: bool
    face_mm: np.ndarray
    vacuum_direction: np.ndarray
    vacuum_amplitude: np.ndarray
    absorbed: np.ndarray
    retained: np.ndarray

    @property
    def escaped(self) -> np.ndarray:
        return np.sum(self.vacuum_amplitude**2, axis=-1)


def _slab_point(value: object, size_mm: np.ndarray) -> np.ndarray:
    point = np.asarray(value, dtype=float)
    half_widths = size_mm[:2] / 2
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("Cherenkov emission point must be a finite slab-local 3-vector")
    if np.any(np.abs(point[:2]) >= half_widths) or not 0 <= point[2] <= size_mm[2]:
        raise ValueError("Cherenkov emission point must lie inside the slab and off its edges")
    return point


def _slab_size(value: tuple[float, float, float]) -> np.ndarray:
    size = np.asarray(value, dtype=float)
    if size.shape != (3,) or np.any(~np.isfinite(size) | (size <= 0)):
        raise ValueError("Cherenkov slab width, height and thickness must be finite and positive")
    return size


def _cone_axes(
    velocity_direction: np.ndarray, beta: float, index: float
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Unit track direction, opening cosine/sine and azimuth basis for the local cone."""
    u = np.asarray(velocity_direction, dtype=float)
    if u.shape != (3,) or not np.isclose(np.linalg.norm(u), 1, rtol=0, atol=1e-7):
        raise ValueError("Cherenkov velocity direction must be a unit 3-vector")
    if not 0 < beta < 1 or beta * index <= 1:
        raise ValueError("Cherenkov first-pass tracing requires an above-threshold speed beta < 1")
    u = u / np.linalg.norm(u)
    c = 1 / (beta * index)
    sn = np.sqrt((1 - c) * (1 + c))
    a = np.cross(u, np.eye(3)[np.argmin(np.abs(u))])
    a /= np.linalg.norm(a)
    return u, c, sn, np.column_stack((a, np.cross(u, a)))


def _cone_face(
    point: np.ndarray, size_mm: np.ndarray, center: np.ndarray, transverse: np.ndarray
) -> tuple[bool, float]:
    """Prove that the continuous cone reaches one face before any edge.

    For k(phi) = center + transverse @ (cos phi, sin phi), maximize each
    signed side constraint analytically. The maximum of a linear form L(k)
    is L(center) plus the norm of its two sinusoidal coefficients. A cone
    grazing or straddling the slab plane can reach an unsupported sidewall.

    Validation: cherenkov-optical-escape
    """
    downstream = bool(center[2] > 0)
    normal = np.array([0.0, 0.0, 1.0 if downstream else -1.0])
    if normal @ center <= np.linalg.norm(normal @ transverse):
        raise ValueError("Cherenkov cone grazes the slab plane or can reach a sidewall")
    distance = float(size_mm[2] - point[2] if downstream else point[2])
    margin = np.repeat(size_mm[:2] / 2, 2) - _SIDE_NORMALS @ point
    constraints = distance * _SIDE_NORMALS - margin[:, None] * normal
    if np.any(constraints @ center + np.linalg.norm(constraints @ transverse, axis=1) >= 0):
        raise ValueError("Cherenkov cone reaches a slab sidewall before the flat face")
    return downstream, distance


def _vacuum_ray(
    direction: np.ndarray, polarization: np.ndarray, index: float
) -> tuple[np.ndarray, np.ndarray]:
    """Real-index Fresnel power and Snell refraction at one vacuum interface.

    RP Photonics, Fresnel Equations, amplitude coefficients and normal-flux
    ratio. For incidence/transmission cosines ci and ct, s and p power are
    4*n*ci*ct / (n*ci+ct)^2 and 4*n*ci*ct / (ci+n*ct)^2. At normal incidence
    both reduce to 4*n/(n+1)^2. At or above critical incidence, no propagating
    normal power crosses into vacuum.

    Validation: cherenkov-optical-escape
    """
    ci = np.abs(direction[:, 2])
    tangential = index * direction[:, :2]
    ct_squared = 1 - np.sum(tangential**2, axis=1)
    propagating = ct_squared > _CRITICAL_ROUNDOFF
    ct = np.sqrt(np.where(propagating, ct_squared, 0))
    out = np.column_stack((tangential, np.copysign(ct, direction[:, 2])))
    out[~propagating] = 0

    # s is the same transverse direction on both sides. Its arbitrary
    # normal-incidence orientation drops out because T_s equals T_p there.
    s = np.column_stack((-direction[:, 1], direction[:, 0], np.zeros_like(ci)))
    s_norm = np.linalg.norm(s, axis=1)
    s[s_norm == 0, 1] = 1
    s /= np.where(s_norm > 0, s_norm, 1)[:, None]
    p_in = np.cross(direction, s)
    p_out = np.cross(out, s)
    flux = 2 * np.sqrt(index * ci * ct)
    amp_s = np.sum(polarization * s, axis=1) * flux / (index * ci + ct)
    amp_p = np.sum(polarization * p_in, axis=1) * flux / (ci + index * ct)
    return out, amp_s[:, None] * s + amp_p[:, None] * p_out


def _first_pass_cone(
    medium: CherenkovMedium,
    *,
    size_mm: tuple[float, float, float],
    point_mm: np.ndarray,
    velocity_direction: np.ndarray,
    beta: float,
    energy_eV: float,
    azimuth_rad: np.ndarray,
) -> _FirstPassRays:
    """Trace supplied azimuths of an above-threshold local cone.

    The slab is centred laterally with entrance z=0 and exit z=thickness.
    `size_mm` gives width, height and thickness. Frank–Tamm gives the cone
    opening c=1/(beta*n) and uniform measure dphi/(2*pi). With u along
    velocity and q the azimuthal unit vector, photon direction is
    c*u + sin(theta)*q and its transverse electric vector is
    sin(theta)*u - c*q. Subthreshold points should be skipped upstream.

    Beer–Lambert survival is exp(-4*pi*kappa*length/lambda_vacuum)
    from the index convention n+i*kappa with exp(-i*omega*t). Zero
    extinction gives zero bulk absorption. Every ray partitions into
    absorbed, retained at the first face, and escaped through that face.

    Validation: cherenkov-optical-escape
    """
    size = _slab_size(size_mm)
    point = _slab_point(point_mm, size)
    phi = np.asarray(azimuth_rad, dtype=float)
    if phi.ndim != 1 or not np.all(np.isfinite(phi)):
        raise ValueError("Cherenkov cone azimuths must be a finite vector in radians")
    if not medium.band_eV[0] <= energy_eV <= medium.band_eV[1]:
        raise ValueError("Cherenkov cone energy lies outside the bound photon band")
    epsilon = medium.response.epsilon(energy_eV)
    n = float(gated_refractive_index(energy_eV, epsilon, max_loss_tangent=medium.max_loss_tangent))
    u, c, sn, basis = _cone_axes(velocity_direction, beta, n)
    downstream, distance = _cone_face(point, size, c * u, sn * basis)

    q = np.column_stack((np.cos(phi), np.sin(phi))) @ basis.T
    direction = c * u + sn * q
    polarization = sn * u - c * q
    path = distance / np.abs(direction[:, 2])
    face = point + path[:, None] * direction
    face[:, 2] = size[2] if downstream else 0
    out, amplitude = _vacuum_ray(direction, polarization, n)
    tau = (4 * np.pi * float(np.sqrt(epsilon).imag) * (energy_eV / HC_EV_ANG) * 1e7) * path
    survival = np.exp(-tau)
    reflected = np.maximum(0, 1 - np.sum(amplitude**2, axis=1))
    return _FirstPassRays(
        downstream,
        face,
        out,
        np.sqrt(survival)[:, None] * amplitude,
        -np.expm1(-tau),
        survival * reflected,
    )


def _check_downstream_rectangle(
    pose: PlanarPose, size_mm: tuple[float, float], exit_z_mm: float
) -> None:
    """Validate that the full aperture lies in the downstream half-space."""
    size = np.asarray(size_mm, dtype=float)
    if size.shape != (2,) or np.any(~np.isfinite(size) | (size <= 0)):
        raise ValueError("Cherenkov aperture width and height must be finite and positive")
    center = np.asarray(pose.center_mm)
    x_axis, y_axis = np.asarray(pose.x_axis), np.asarray(pose.y_axis)
    minimum_z = center[2] - (size @ np.abs([x_axis[2], y_axis[2]])) / 2
    if minimum_z < exit_z_mm or pose.normal[2] <= 0:
        raise ValueError("Cherenkov aperture must face and lie wholly beyond the downstream face")


def _downstream_rectangle_hits(
    rays: _FirstPassRays,
    pose: PlanarPose,
    size_mm: tuple[float, float],
    *,
    exit_z_mm: float,
) -> np.ndarray:
    """Intersect escaped rays with a finite, one-sided rectangle in vacuum.

    Positions and pose use the same slab-local frame in mm. A ray's positive
    forward intersection must be within both face-local half widths. For a
    coincident, parallel detector plane this is just a cut on the exit point.
    This is a geometric mask for integration with dphi/(2*pi). No extra
    solid-angle or projected-area multiplier is applied to ray counts.

    Validation: cherenkov-optical-escape
    """
    _check_downstream_rectangle(pose, size_mm, exit_z_mm)
    center = np.asarray(pose.center_mm)
    x_axis, y_axis = np.asarray(pose.x_axis), np.asarray(pose.y_axis)
    delta = center - rays.face_mm
    forward = rays.vacuum_direction @ pose.normal
    distance = (delta @ pose.normal) / np.where(forward > 0, forward, 1)
    local = distance[:, None] * rays.vacuum_direction - delta
    return (
        rays.downstream
        & (forward > 0)
        & (distance >= 0)
        & (np.abs(local @ x_axis) <= size_mm[0] / 2)
        & (np.abs(local @ y_axis) <= size_mm[1] / 2)
    )
