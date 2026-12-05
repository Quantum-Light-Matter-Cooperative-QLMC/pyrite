"""Legacy EDS response operators owned by the detector domain."""

import numpy as np

from .._grid_semantics import is_uniform_grid, node_bin_edges_and_widths
from .._util.kernel_backend import kernel_backend, native_rounding_verified
from ..materials.attenuation import _mu_total_inv_ang


def detector_efficiency(E_eV, polymer_nm=300.0, al_nm=40.0, grid_open=0.78):
    """
    Soft X-ray collection efficiency of a polymer-window SDD (the dominant
    loss below ~2 keV; the Si diode itself is ~fully absorbing there):

        QE(E) = grid_open * T_polymer(E) * T_Al(E)

    computed from Henke f2 attenuation for a polyimide film (C22 H10 N2 O5,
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
    """
    E = np.asarray(E_eV, dtype=float)
    # polyimide C22 H10 N2 O5: formula units per Ang^3 at rho = 1.42 g/cm^3
    n_f = 1.42 / 382.31 * 0.602214076
    n_al = 2.70 / 26.982 * 0.602214076
    # Array-valued window parameters use NumPy broadcasting and promotion.
    if (
        kernel_backend() == "rust"
        and "raise" not in np.geterr().values()
        and all(type(value) in (float, int, np.float64) for value in (polymer_nm, al_nm, grid_open))
    ):
        from pyrite import _native

        mu = [
            np.require(_mu_total_inv_ang([(el, density)], E), dtype=float, requirements="C")
            for el, density in (("C", n_f), ("H", n_f), ("N", n_f), ("O", n_f), ("Al", n_al))
        ]
        result = _native.detectors_detector_efficiency(
            np.require(E, requirements="C"), *mu, polymer_nm, al_nm, grid_open
        )
        return result[()] if E.ndim == 0 else result
    mu_poly = sum(
        count * _mu_total_inv_ang([(el, n_f)], E)
        for el, count in (("C", 22), ("H", 10), ("N", 2), ("O", 5))
    )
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


def _gaussian_outside_mass(E, values, sigma_eV):
    """Gaussian-blurred source mass below and above the grid's cell edges."""
    # Broadcasting and strided reductions can change the reference sum order.
    # The Cephes ``ndtr`` twin follows SciPy's fused build (verified on macOS
    # arm64 only).
    if (
        kernel_backend() == "rust"
        and native_rounding_verified("scipy")
        and "raise" not in np.geterr().values()
        and isinstance(E, np.ndarray)
        and E.ndim == 1
        and E.dtype == np.dtype(float)
        and isinstance(values, np.ndarray)
        and values.ndim >= 1
        and values.shape[-1] == E.size
        and values.dtype == np.dtype(float)
        and values.flags.c_contiguous
        and type(sigma_eV) in (float, np.float64)
    ):
        from pyrite import _native

        return _native.detectors_gaussian_outside_mass(
            np.require(E, requirements=("C", "A")),
            np.require(values, requirements=("C", "A")),
            sigma_eV,
        )
    from scipy.special import ndtr

    edges, widths = node_bin_edges_and_widths(E)
    source_mass = values * widths
    below_probability = ndtr((edges[0] - E) / sigma_eV)
    above_probability = ndtr((E - edges[-1]) / sigma_eV)
    below = np.sum(source_mass * below_probability, axis=-1)
    above = np.sum(source_mass * above_probability, axis=-1)
    if values.ndim == 1:
        return float(below), float(above)
    return below, above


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
    """
    E = np.asarray(E_grid_eV, dtype=float)
    values = np.asarray(spec, dtype=float)
    sigma_eV = fwhm_eV / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    if (
        kernel_backend() == "rust"
        and "raise" not in np.geterr().values()
        and _native_convolution_supported(E, values, sigma_eV)
        and native_rounding_verified(
            "ndimage_correlate"
            if is_uniform_grid(E)
            else ("blas_gemv" if values.size == E.size else "blas_gemm")
        )
    ):
        from pyrite import _native

        blurred = _native.detectors_convolve_detector(
            np.require(E, requirements=("C", "A")),
            np.require(values, requirements=("C", "A")),
            float(fwhm_eV),
        )
    elif is_uniform_grid(E):
        from scipy.ndimage import gaussian_filter1d

        dE = E[1] - E[0]
        sigma_bins = sigma_eV / dE
        blurred = gaussian_filter1d(values, sigma_bins, mode="constant", cval=0.0)
    else:
        # Direct quadrature in physical energy: kernel[i, j] is the Gaussian
        # response at E[i] to a unit-density source at E[j], weighted by E[j]'s
        # own local width so density * width is the per-node mass being blurred.
        _, widths = node_bin_edges_and_widths(E)
        kernel = np.exp(-0.5 * ((E[:, None] - E[None, :]) / sigma_eV) ** 2)
        kernel *= widths[None, :] / (sigma_eV * np.sqrt(2.0 * np.pi))
        flattened = values.reshape(-1, E.size)
        blurred = (flattened @ kernel.T).reshape(values.shape)
    if return_outside:
        return blurred, _gaussian_outside_mass(E, values, sigma_eV)
    return blurred


def _native_convolution_supported(E, values, sigma):
    # SciPy accepts differently sized axes. The nonuniform reference reshapes
    # by total size, and reports its own errors for invalid axes and broadcasts.
    if E.ndim != 1 or E.size < 2 or values.ndim == 0 or values.shape[-1] != E.size:
        return False
    if type(sigma) is not np.float64 or not 0.0 < sigma < np.inf:
        return False
    # Keep SciPy's zero-step behavior and allocations above the port's
    # maximum kernel length (2**28 taps).
    step = E[1] - E[0]
    if not 0.0 < step < np.inf or 4.0 * (sigma / step) + 0.5 >= 2**27:
        return False
    # Packed OpenBLAS dgemm accumulation is unverified for several long rows.
    # Strided inputs can select a different BLAS path after reshape. The
    # uniform SciPy path supports either case.
    if not values.flags.c_contiguous or (E.size > 512 and values.size > E.size):
        return is_uniform_grid(E)
    return True
