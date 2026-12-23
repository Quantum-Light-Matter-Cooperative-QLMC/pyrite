"""Legacy EDS response operators owned by the detector domain."""

import numpy as np

from .._grid_semantics import is_uniform_grid, node_bin_edges_and_widths
from .._native_cpu import load_native_cpu
from ..materials.attenuation import _mu_total_inv_ang

_FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def detector_efficiency(E_eV, polymer_nm=300.0, al_nm=40.0, grid_open=0.78):
    """
    Soft X-ray collection efficiency of a polymer-window SDD (the dominant
    loss below ~2 keV; the Si diode itself is ~fully absorbing there):

        QE(E) = grid_open * T_polymer(E) * T_Al(E)

    computed from EPDL2025 total attenuation for a polyimide film (C22 H10 N2 O5,
    rho = 1.42 g/cm^3) of thickness polymer_nm, an aluminum light-blocking
    coat of al_nm, and the etched-Si support grid (open-area fraction
    grid_open; the grid bars are opaque at these energies). Defaults model a
    Moxtek AP3.3-class window -- the actual Oxford UltimMax window is
    proprietary, so treat the parameters as tunable. Carries the C, N, O
    edge structure (e.g. the deep notch just above the O-K edge at 532 eV).

    Parameters
    ----------
    E_eV
        Photon energy in eV.
    polymer_nm
        Polyimide window thickness in nm.
    al_nm
        Aluminium light-blocking coating thickness in nm.
    grid_open
        Support-grid open-area fraction.

    Returns
    -------
    numpy.ndarray
        Dimensionless efficiency shaped like ``E_eV``.

    Notes
    -----
    Assumes normal incidence and narrow-beam removal. Limits: zero thicknesses
    give ``grid_open``; factors multiply over layers.

    Validation: eds-window-efficiency
    """
    E = np.asarray(E_eV, dtype=float)
    # polyimide C22 H10 N2 O5: formula units per Ang^3 at rho = 1.42 g/cm^3
    n_f = 1.42 / 382.31 * 0.602214076
    mu_poly = sum(
        count * _mu_total_inv_ang([(el, n_f)], E)
        for el, count in (("C", 22), ("H", 10), ("N", 2), ("O", 5))
    )
    n_al = 2.70 / 26.982 * 0.602214076
    mu_al = _mu_total_inv_ang([("Al", n_al)], E)
    # Below the EPDL floor (1 eV, e.g. an E=0 plotting node) the window
    # attenuation is undefined (NaN); treat it as zero -> QE -> grid_open rather
    # than NaN, which would clip the detected spectrum on a log plot. NB this
    # window-transmission model assumes the Si diode is fully absorbing, so it
    # OVERestimates QE above ~20 keV where the Si itself turns transparent -- use
    # the Timepix forward model (plot_timepix_detected) for a faithful hard-X-ray
    # detector response.
    mu_poly = np.nan_to_num(mu_poly, nan=0.0, posinf=0.0, neginf=0.0)
    mu_al = np.nan_to_num(mu_al, nan=0.0, posinf=0.0, neginf=0.0)
    return grid_open * np.exp(-mu_poly * polymer_nm * 10.0 - mu_al * al_nm * 10.0)


def _gaussian_window_probabilities(E, edges, sigma_eV):
    from scipy.special import ndtr

    below = ndtr((edges[0] - E) / sigma_eV)
    above = ndtr((E - edges[-1]) / sigma_eV)
    return below, above


def _gaussian_outside_mass(E, values, sigma_eV):
    """Gaussian-blurred source mass below and above the grid's cell edges.

    Validation: detector-gaussian-blur
    """
    edges, widths = node_bin_edges_and_widths(E)
    source_mass = values * widths
    below_probability, above_probability = _gaussian_window_probabilities(E, edges, sigma_eV)
    below = np.sum(source_mass * below_probability, axis=-1)
    above = np.sum(source_mass * above_probability, axis=-1)
    if values.ndim == 1:
        return float(below), float(above)
    return below, above


def _graded_response_kernel(E, widths, sigma_eV):
    # Each source density contributes in proportion to its own cell width.
    kernel = np.exp(-0.5 * ((E[:, None] - E[None, :]) / sigma_eV) ** 2)
    kernel *= widths[None, :] / (sigma_eV * np.sqrt(2.0 * np.pi))
    return kernel


def _ferrite_convolve_graded(E_grid_eV, spec, fwhm_eV, *, return_outside=False):
    """Require the private Ferrite kernel for a graded-grid CPU comparison."""
    energy = np.asarray(E_grid_eV, dtype=float)
    edges, widths = node_bin_edges_and_widths(energy)
    if is_uniform_grid(energy):
        raise ValueError("Ferrite graded response requires a nonuniform grid")
    values = np.asarray(spec, dtype=float)
    if values.ndim == 0 or values.shape[-1] != energy.size:
        raise ValueError("spectrum last axis must match the energy grid")
    sigma = fwhm_eV / _FWHM_PER_SIGMA
    native = load_native_cpu(force=True)
    kernel_fn = getattr(native, "detector_graded_kernel", None)
    mass_fn = getattr(native, "detector_graded_outside_mass", None)
    if kernel_fn is None or mass_fn is None:
        raise RuntimeError("Graded response requires a pyrite-ferrite wheel with graded kernels.")

    energy = np.require(energy, requirements=["C", "A"])
    flattened = values.reshape(-1, energy.size)
    kernel = kernel_fn(energy, widths, sigma)
    blurred = (flattened @ kernel.T).reshape(values.shape)
    if not return_outside:
        return blurred
    below, above = _gaussian_window_probabilities(energy, edges, sigma)
    low, high = mass_fn(np.require(flattened, requirements=["C", "A"]), widths, below, above)
    if values.ndim == 1:
        return blurred, (float(low[0]), float(high[0]))
    return blurred, (low.reshape(values.shape[:-1]), high.reshape(values.shape[:-1]))


def convolve_detector(E_grid_eV, spec, fwhm_eV, *, return_outside=False):
    """
    Convolve a spectrum with a unit-area Gaussian of the given FWHM [eV].
    Output always matches the input length for ANY fwhm (np.convolve with
    mode="same" returned an OVERSIZED array whenever the kernel outgrew the
    spectrum -- large FWHM on a short grid; truncating the kernel instead
    distorts the lineshape). Edges are zero-padded: counts blurred past the
    grid ends are lost, consistent with a detector band edge.

    On a uniform grid this is exactly the previous sample-space
    ``gaussian_filter1d`` path (bit-for-bit; one sigma in bins is a fixed
    energy width there). On a graded grid, sample-space bins are not a fixed
    energy width, so the kernel is evaluated directly in physical energy and
    each source node is weighted by its own local width
    (:func:`node_bin_edges_and_widths`) rather than one shared ``dE``.

    Parameters
    ----------
    E_grid_eV
        Photon-energy coordinate in eV; need not be uniform.
    spec
        Spectral samples on ``E_grid_eV``.
    fwhm_eV
        Positive Gaussian full width at half maximum in eV.
    return_outside
        If true, also return the photon mass blurred below and above the
        output window. Mass is computed against the midpoint-cell edges of
        ``E_grid_eV`` and has units of ``spec`` times eV.

    Returns
    -------
    numpy.ndarray or tuple
        Convolved spectrum with the same shape and units as ``spec``. With
        ``return_outside=True``, returns ``(spectrum, (below, above))``;
        ``below`` and ``above`` are floats for a one-dimensional spectrum and
        arrays over leading dimensions otherwise.

    Notes
    -----
    Source: convolution with a normalized Gaussian,
    ``sigma = FWHM / (2 sqrt(2 ln 2))``. Limits: ``FWHM -> 0`` returns the input on
    a uniform grid; a flat spectrum stays flat away from the edges.

    Validation: detector-gaussian-blur
    """
    E = np.asarray(E_grid_eV, dtype=float)
    values = np.asarray(spec, dtype=float)
    sigma_eV = fwhm_eV / _FWHM_PER_SIGMA
    if is_uniform_grid(E):
        from scipy.ndimage import gaussian_filter1d

        dE = E[1] - E[0]
        sigma_bins = sigma_eV / dE
        blurred = gaussian_filter1d(values, sigma_bins, mode="constant", cval=0.0)
    else:
        _, widths = node_bin_edges_and_widths(E)
        kernel = _graded_response_kernel(E, widths, sigma_eV)
        flattened = values.reshape(-1, E.size)
        blurred = (flattened @ kernel.T).reshape(values.shape)
    if return_outside:
        return blurred, _gaussian_outside_mass(E, values, sigma_eV)
    return blurred
