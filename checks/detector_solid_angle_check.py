"""Check detector integration and response on CPU (#344).

Compare the central ray and two 5x5 chip spectra with a separate midpoint
quadrature on the same seed-7 HOPG tracks. Also check signed centroid shifts
and half-height intervals against an independent direct sum on those tracks.
This numerical regression does not calibrate the physical line.
Check aperture width separately against Zhai et al.
2025 SI Eq. (14) and Eagle XO acceptance against the tabulated efficiencies.
The latter tests the operator, not the digitization of the manufacturer's data.

Validation: detector-line-broadening, detector-eaglexo
"""

import numpy as np

from pyrite import DATA_DIR
from pyrite.detectors import eaglexo_response as eagle
from pyrite.materials.crystal import CRYSTALS
from pyrite.montecarlo import (
    aperture_fwhm_eV,
    beta_from_keV,
    detector_directions,
    mc_cxr_spectrum,
    mc_cxr_spectrum_solid_angle,
)
from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories

THETA = np.deg2rad(119.0)
E0_KEV = 25.0
B_002 = 0.8
HKL = ((0, 0, 2), (0, 0, -2))
E_GRID = np.arange(700.0, 1200.0, 1.0)
OMEGA = 0.066  # Zhai SEM solid angle
NE = 300
WIDE_NSIDE = 5  # wide-detector tiling (WIDE_NSIDE**2 directions per spectrum)
SMALL_NSIDE = 5
PEAK_TOL = 1e-9
# Independent full-support calculation on the seed-7 tracks, Queen 28087.
# Each row gives the signed shift (eV), outer span (eV) and interval count.
# The automatic tail allowance is derived in detector-line-broadening.md.
CENTRAL_HALF_HEIGHT = (7.0, 2)
CHIP_REFERENCE = {"wide": (2.401699270, 140.0, 6), "small": (0.060666574, 11.0, 1)}
SHIFT_ATOL_EV = 0.01

info = CRYSTALS["hopg"]
n_atoms = len(info["basis"]) / info["V_cell"]


def _half_height(E, y):
    """Outer bin span and number of disjoint intervals at or above half peak."""
    above = np.flatnonzero(y >= y.max() / 2)
    if not above.size:
        return 0.0, 0
    return float(E[above[-1]] - E[above[0]]), 1 + np.count_nonzero(np.diff(above) > 1)


def _centroid(E, y):
    return float(np.trapezoid(E * y, E) / np.trapezoid(y, E))


def _reference_face(segs, n_side, chip_mm, dist_mm, omega):
    """Untilted square at azimuth zero, with midpoint weights proportional to d/r³.

    Use the projected-area law in validation/detectors/planar-face-solid-angle.md
    directly, without the production chip pose, directions or weights.
    """
    sine, cosine = np.sin(THETA), np.cos(THETA)
    offsets = (np.arange(n_side) - (n_side - 1) / 2) * chip_mm / (n_side * dist_mm)
    weighted = np.zeros_like(E_GRID)
    total = 0.0
    for polar in offsets:
        for transverse in offsets:
            # Lengths in units of d. The common area/d² cancels on normalization.
            radius = np.sqrt(1 + polar**2 + transverse**2)
            ray = np.array([sine + polar * cosine, transverse, cosine - polar * sine]) / radius
            weight = radius**-3
            weighted += weight * mc_cxr_spectrum(segs, E_GRID, "hopg", HKL, n_hat=ray, B_ang2=B_002)
            total += weight
    return omega * weighted / total


def _span(mask):
    bins = E_GRID[mask]
    return bins[-1] - bins[0] if bins.size else 0.0


def _check_profile(reference, spectrum):
    """Propagate the fixed per-bin error to the two reported shape statistics."""
    peak = np.max(reference)
    if (
        spectrum.shape != E_GRID.shape
        or not np.isfinite(reference).all()
        or not np.isfinite(spectrum).all()
        or peak <= 0
        or np.min(reference) < 0
        or np.min(spectrum) < 0
        or np.max(spectrum) <= 0
    ):
        print("invalid face spectrum")
        return False
    relative = np.max(np.abs(spectrum - reference)) / peak
    delta = PEAK_TOL * peak
    # Trapezoid weights on the fixed 1 eV grid. Subtracting the reference
    # centroid leaves only the first moment of the bin errors in the numerator.
    weights = np.ones_like(E_GRID)
    weights[[0, -1]] = 0.5
    area = weights @ reference
    center = (weights * E_GRID) @ reference / area
    error = delta * (weights @ np.abs(E_GRID - center)) / (area - delta * weights.sum())
    # Each bin can move by delta and the half-maximum by another delta/2.
    narrow = _span(reference >= peak / 2 + 1.5 * delta)
    wide = _span(reference >= peak / 2 - 1.5 * delta)
    span, intervals = _half_height(E_GRID, spectrum)
    print(
        f"    reference: max peak-relative error {relative:.3g}, "
        f"centroid {center:.6f} +/- {error:.3g} eV, "
        f"outer half-height span [{narrow:g}, {wide:g}] eV, intervals={intervals}"
    )
    return (
        relative < PEAK_TOL
        and abs(_centroid(E_GRID, spectrum) - center) <= error
        and narrow <= span <= wide
    )


def _check_chip_shape(chip, central, integrated):
    """Compare one fixed chip with the independent seed-7 numerical reference."""
    expected, expected_span, expected_intervals = CHIP_REFERENCE[chip]
    shift = _centroid(E_GRID, integrated) - _centroid(E_GRID, central)
    span, intervals = _half_height(E_GRID, integrated)
    print(
        f"    {chip} centroid shift {shift:+.6f} eV vs {expected:+.6f} +/- {SHIFT_ATOL_EV:g} eV, "
        f"outer half-height span {span:g} eV, intervals={intervals}"
    )
    return (
        abs(shift - expected) <= SHIFT_ATOL_EV
        and _half_height(E_GRID, central) == CENTRAL_HALF_HEIGHT
        and (span, intervals) == (expected_span, expected_intervals)
    )


def _check_aperture(energy_eV, beta, span, width):
    """Zhai SI Eq. (14), beam parallel to z, full polar span in radians."""
    slope = energy_eV * beta * np.sin(THETA) / (1 - beta * np.cos(THETA))
    expected = 2 * np.sqrt(2 * np.log(2)) * slope * span / 3
    print(f"    Eq. (14) FWHM: {width:.6g} eV vs {expected:.6g} eV")
    return (
        np.isclose(width, expected, rtol=1e-12, atol=0)
        and aperture_fwhm_eV(energy_eV, beta, THETA, 0.0) == 0
        and aperture_fwhm_eV(energy_eV, 0.0, THETA, span) == 0
    )


def _check_eagle():
    """Test unit spectral-angular yield with one factor of solid angle and QE."""
    # 100 x 100 Gauss-Legendre integral of d / r^3 over a 27.6 mm square at
    # d = 400 mm, as in docs/validation/detectors/detector-eaglexo.md.
    reference_sr = 0.004755341076760366
    omega = eagle.geometry("4240", distance_m=0.4)["domega_sr"]
    table = np.genfromtxt(DATA_DIR / "eaglexo_qe.csv", delimiter=",")
    energy = table[:, 0]
    ok = np.isclose(omega, reference_sr, rtol=1e-12, atol=0)
    for column, coating in enumerate(("BN", "BEN"), start=1):
        efficiency = table[:, column] / 100
        detected = eagle.EagleResponse(energy, coating=coating).apply(np.full_like(energy, omega))
        expected = reference_sr * efficiency
        print(
            f"    Eagle XO {coating}: max absolute error {np.max(np.abs(detected - expected)):.3g}"
        )
        ok &= np.all((0 <= efficiency) & (efficiency <= 1))
        ok &= np.allclose(detected, expected, rtol=1e-12, atol=0)
    return ok


def main():
    segs = simulate_trajectories(
        E0_KEV,
        NE,
        1e7,
        element="C",
        n_atoms_per_ang3=n_atoms,
        E_cut_keV=5.0,
        seed=7,
        radiative_model="uncoupled",
    )

    # --- 1. regression: n_side=1 == single-angle x Omega -----------------------
    nh1, w1 = detector_directions(THETA, n_side=1, domega_sr=OMEGA)
    spec_int1 = mc_cxr_spectrum_solid_angle(
        segs, E_GRID, "hopg", HKL, n_hats=nh1, weights=w1, B_ang2=B_002
    )
    spec_single = mc_cxr_spectrum(segs, E_GRID, "hopg", HKL, theta_obs_rad=THETA, B_ang2=B_002)
    print("[1] regression n_side=1 vs single-angle x Omega:")
    ok = _check_profile(OMEGA * spec_single, spec_int1)

    # --- 2. wide detector: asymmetric, shifted integrated line -----------------
    print(
        "\n[2] wide chip (20 mm @ 30 mm, Delta-theta ~ "
        f"{np.degrees(2 * np.arctan(10.0 / 30.0)):.0f} deg):"
    )
    nh, w = detector_directions(
        THETA, n_side=WIDE_NSIDE, chip_mm=20.0, dist_mm=30.0, domega_sr=OMEGA
    )
    spec_wide = mc_cxr_spectrum_solid_angle(
        segs, E_GRID, "hopg", HKL, n_hats=nh, weights=w, B_ang2=B_002
    )
    ok &= _check_profile(_reference_face(segs, WIDE_NSIDE, 20.0, 30.0, OMEGA), spec_wide)
    ok &= _check_chip_shape("wide", spec_int1, spec_wide)
    base_peak = float(E_GRID[np.argmax(spec_int1)])
    for n_side, spec in ((1, spec_int1), (WIDE_NSIDE, spec_wide)):
        pk = float(E_GRID[np.argmax(spec)])
        span, _ = _half_height(E_GRID, spec)
        flux = float(np.trapezoid(spec, E_GRID))
        print(
            f"    n_side={n_side:2d}: peak={pk:6.0f} eV  centroid={_centroid(E_GRID, spec):.6f} eV  "
            f"outer half-height span={span:5.0f} eV  flux={flux:.3e}"
        )
    beta = beta_from_keV(E0_KEV)
    dtheta = 2.0 * np.arctan(10.0 / 30.0)
    ap = aperture_fwhm_eV(base_peak, beta, THETA, dtheta)
    ok &= _check_aperture(base_peak, beta, dtheta, ap)

    # --- 3. small Timepix detector: centroid shift ---------------------------------
    print(
        "\n[3] small chip (14 mm @ 400 mm, Timepix-like Delta-theta ~ "
        f"{np.degrees(2 * np.arctan(7.0 / 400.0)):.1f} deg):"
    )
    nh, w = detector_directions(
        THETA, n_side=SMALL_NSIDE, chip_mm=14.0, dist_mm=400.0, domega_sr=9.5e-4
    )
    spec_tp = mc_cxr_spectrum_solid_angle(
        segs, E_GRID, "hopg", HKL, n_hats=nh, weights=w, B_ang2=B_002
    )
    nh0, w0 = detector_directions(THETA, n_side=1, domega_sr=9.5e-4)
    spec_tp0 = mc_cxr_spectrum_solid_angle(
        segs, E_GRID, "hopg", HKL, n_hats=nh0, weights=w0, B_ang2=B_002
    )
    ok &= _check_profile(9.5e-4 * spec_single, spec_tp0)
    ok &= _check_profile(_reference_face(segs, SMALL_NSIDE, 14.0, 400.0, 9.5e-4), spec_tp)
    ok &= _check_chip_shape("small", spec_tp0, spec_tp)
    small_span = 2 * np.arctan(7.0 / 400.0)
    ok &= _check_aperture(
        base_peak, beta, small_span, aperture_fwhm_eV(base_peak, beta, THETA, small_span)
    )
    ok &= _check_eagle()
    print("PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
