"""Elastic scattering: Browning free paths, NIST-Mott-calibrated
screened-Rutherford angles, and the analytic SR model.

The ``"mott"`` model reads NIST SRD 64 transport cross-section tables that the
user downloads: NIST Standard Reference Data may not be redistributed without
permission, so PyRITE ships none. :func:`mott_tables_dir` resolves the
``mott.tables_dir`` config key (``PYRITE_MOTT_TABLES_DIR``); a missing table
raises :class:`MottTableUnavailableError` rather than degrading to another
model.
"""

import logging
from functools import cache
from pathlib import Path

import numpy as np
from numba import njit

logger = logging.getLogger(__name__)

A0_SQ_CM2 = 2.8002852e-17  # Bohr radius squared [cm^2] (NIST SRD 64 unit)

#: Config key naming the directory of user-downloaded SRD 64 tables.
MOTT_TABLES_CONFIG_KEY = "mott.tables_dir"
#: Environment override for :data:`MOTT_TABLES_CONFIG_KEY`.
MOTT_TABLES_ENV = "PYRITE_MOTT_TABLES_DIR"
#: Where the tables are downloaded from.
MOTT_SRD64_URL = "https://srdata.nist.gov/srd64/"


class MottTableUnavailableError(FileNotFoundError):
    """``elastic_model="mott"`` needs an SRD 64 table that is not installed."""


def mott_table_filename(element: str) -> str:
    """Return the SRD 64 export file name PyRITE reads for ``element``."""
    return f"DisplayCalcTCSTableFor{element}.csv"


def mott_tables_dir() -> Path | None:
    """Return the configured SRD 64 table directory, or ``None`` when unset.

    Resolves ``mott.tables_dir`` with the usual precedence:
    ``PYRITE_MOTT_TABLES_DIR``, then the config store.
    """
    from ...console.config import resolve

    value = resolve(MOTT_TABLES_CONFIG_KEY).value
    return Path(value).expanduser().resolve() if value else None


def _mott_table_path(element: str) -> Path:
    """Return the configured table for ``element``, or raise naming the fix."""
    root = mott_tables_dir()
    name = mott_table_filename(element)
    if root is not None and (root / name).is_file():
        return root / name
    where = (
        f"{root / name} does not exist"
        if root is not None
        else f"{MOTT_TABLES_CONFIG_KEY} is not set"
    )
    raise MottTableUnavailableError(
        f"elastic_model='mott' needs the NIST SRD 64 transport cross-section table for "
        f"{element}, but {where}. PyRITE does not redistribute NIST SRD 64. Export the "
        f"relativistic transport cross sections for {element} from {MOTT_SRD64_URL} as "
        f"{name}, then point `pyrite config set {MOTT_TABLES_CONFIG_KEY} DIR` "
        f"(or {MOTT_TABLES_ENV}) at that directory; or choose elastic_model='elsepa' "
        "(the default) or 'sr'."
    )


# ---- elastic scattering models ------------------------------------------------
@njit(cache=True)
def _sigma_browning_cm2(Z, E_keV):
    """
    Browning et al., J. Appl. Phys. 76, 2016 (1994): empirical fit to the
    tabulated Mott TOTAL elastic cross sections [cm^2], valid 0.1-30 keV,
    Z <= 92.
    """
    out = np.empty_like(E_keV)

    z17 = Z**1.7
    numerator = 3.0e-18 * z17
    z_exp = 0.005 * z17
    z_squared = 0.0007 * Z * Z

    for i in range(E_keV.size):
        E = E_keV[i]
        sqrt_E = np.sqrt(E)

        out[i] = numerator / (E + z_exp * sqrt_E + z_squared / sqrt_E)
    return out


@njit(cache=True)
def _sigma_browning_cm2_scalar(mott_numer, mott_denom1, mott_denom2, E_i):
    """
    Browning et al., J. Appl. Phys. 76, 2016 (1994): empirical fit to the
    tabulated Mott TOTAL elastic cross sections [cm^2], valid 0.1-30 keV,
    Z <= 92.
    """
    sqrt_E_i = np.sqrt(E_i)

    return mott_numer / (E_i + mott_denom1 * sqrt_E_i + mott_denom2 / sqrt_E_i)


def _alpha_sr_joy(Z, E_keV):
    """Classic analytic screened-Rutherford screening parameter (Joy/Bishop)."""
    return 3.4e-3 * Z**0.67 / E_keV


@njit(cache=True)
def _alpha_sr_joy_scalar(sr_joy_numer, E_keV):
    """Classic analytic screened-Rutherford screening parameter (Joy/Bishop)."""
    return sr_joy_numer / E_keV


@njit(cache=True)
def _alpha_sr_joy_numba(Z, E_keV):
    """Classic analytic screened-Rutherford screening parameter (Joy/Bishop)."""
    out = np.empty_like(E_keV)
    for j in range(E_keV.size):
        out[j] = 3.4e-3 * Z**0.67 / E_keV[j]
    return out


def _alpha_from_first_moment(target):
    """
    Invert <1-cos(theta)> = 2 a [(1+a) ln(1+1/a) - 1] for the screened-
    Rutherford screening parameter a (monotonic; vectorized bisection in
    log10 a). target must lie in (0, 1); values outside are clipped.
    """
    t = np.clip(np.asarray(target, dtype=float), 1e-12, 0.999)
    lo = np.full(t.shape, -12.0)
    hi = np.full(t.shape, 4.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        a = 10.0**mid
        val = 2.0 * a * ((1.0 + a) * np.log1p(1.0 / a) - 1.0)
        small = val < t
        lo = np.where(small, mid, lo)
        hi = np.where(small, hi, mid)
    return 10.0 ** (0.5 * (lo + hi))


def _load_mott_transport(element):
    """
    NIST SRD 64 relativistic Mott TRANSPORT cross sections
    sigma_tr = integral (1-cos theta) dsigma, read from the user-supplied
    ``DisplayCalcTCSTableFor<El>.csv`` in :func:`mott_tables_dir`
    (SRD 64 exports 50 eV - 300 keV, 401 points). Returns (E_eV, sigma_tr_cm2).

    Raises
    ------
    MottTableUnavailableError
        If no table for ``element`` is configured.
    """
    return _read_mott_transport(str(_mott_table_path(element)))


@cache
def _read_mott_transport(path):
    """Parse one SRD 64 transport table (``No, Energy, sigma_tr [a0^2]`` rows)."""
    E, sig = [], []
    with open(path) as f:
        for line in f:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 3 and parts[0].isdigit():
                E.append(float(parts[1]))
                sig.append(float(parts[2]))
    if not E:
        raise ValueError(f"{path}: no SRD 64 transport cross-section rows")
    return np.array(E), np.array(sig) * A0_SQ_CM2


def _mott_alpha_table(element, Z):
    """
    Screening parameter alpha(E) calibrated so the screened-Rutherford
    angular distribution reproduces the NIST Mott transport cross section:
        sigma_tr / sigma_el = <1-cos theta>(alpha)
    with sigma_el from the Browning fit to the Mott totals. Returns
    (log10_E_eV_grid, log10_alpha_grid) for interpolation.

    Raises
    ------
    MottTableUnavailableError
        If no table for ``element`` is configured.
    """
    return _mott_alpha_from_table(str(_mott_table_path(element)), float(Z))


@cache
def _mott_alpha_from_table(path, Z):
    E_eV, sig_tr = _read_mott_transport(path)
    sig_el = _sigma_browning_cm2(Z, E_eV / 1e3)
    alpha = _alpha_from_first_moment(sig_tr / sig_el)
    return np.log10(E_eV), np.log10(alpha)


@njit(cache=True)
def _scatter_rates_mott_scalar(E_i, mott_numer, mott_denom1, mott_denom2):
    sig_i = _sigma_browning_cm2_scalar(mott_numer, mott_denom1, mott_denom2, E_i)
    return sig_i


@njit(cache=True)
def _scatter_rates_sr_scalar(E_i, sr_rate_numer, sr_joy_numer):
    """Per-element elastic scattering rates [1/cm] at energies Ea (one layer)."""
    a = _alpha_sr_joy_scalar(sr_joy_numer, E_i)
    E_i_plus_511 = E_i + 511.0
    E_i_plus_1024 = E_i + 1024.0
    E_i_511_over_1024 = E_i_plus_511 / E_i_plus_1024

    sig_i = sr_rate_numer / (E_i * E_i) / (a * (1.0 + a)) * (E_i_511_over_1024 * E_i_511_over_1024)
    return sig_i


@njit(cache=True)
def _sr_energy_factor_scalar(E_i):
    """Element-independent ``((E + 511)/(E + 1024))^2`` of the analytic SR rate."""
    ratio = (E_i + 511.0) / (E_i + 1024.0)
    return ratio * ratio


@njit(cache=True)
def _sr_step_energy_factor(E_i, mixed, elastic_model_code):
    """:func:`_sr_energy_factor_scalar`, or ``0.0`` where no SR rate reads it.

    Only the analytic SR rates (not mixed, ``elastic_model_code == 0``) use the
    factor, so the Mott, ELSEPA and mixed paths skip the division.
    """
    if mixed or elastic_model_code != 0:
        return 0.0
    return _sr_energy_factor_scalar(E_i)


@njit(cache=True)
def _rate_sr_staged_scalar(E_i, energy_factor, sr_rate_over_joy, sr_joy_numer):
    """Factored :func:`_scatter_rates_sr_scalar` [1/cm] for production CPU cores.

    With ``alpha = J/E``, ``E^2 alpha (1 + alpha) = J (E + J)``, so the rate is
    ``(numer/J) / (E + J) * f(E)``: ``numer/J`` is staged per element (``J > 0``)
    and ``f(E)`` once per step. Physics-equivalent; rounding differs from the
    retained reference at the 1e-16 relative level.

    Validation: electron-transport
    """
    return sr_rate_over_joy / (E_i + sr_joy_numer) * energy_factor


@njit(cache=True)
def _sr_stage_rate_over_joy(L_sr_rate_numer, L_sr_joy_numer):
    """Stage ``numer/J`` per layer element, ``(n_layers, max_el)``; zero for padding."""
    max_el = 1
    for L in range(len(L_sr_rate_numer)):
        max_el = max(max_el, L_sr_rate_numer[L].size)
    staged = np.zeros((len(L_sr_rate_numer), max_el))
    for L in range(len(L_sr_rate_numer)):
        numer, joy = L_sr_rate_numer[L], L_sr_joy_numer[L]
        for i in range(numer.size):
            if joy[i] > 0.0:
                staged[L, i] = numer[i] / joy[i]
    return staged


@njit(cache=True)
def _sample_cos_theta_sr_numba(Z, E_keV, R):
    out = np.empty_like(E_keV)

    Zfac = 3.4e-3 * Z**0.67

    for i in range(E_keV.size):
        alpha = Zfac / E_keV[i]

        out[i] = 1.0 - 2.0 * alpha * R[i] / (1.0 + alpha - R[i])

    return out


@njit(cache=True)
def _sample_cos_theta_from_alpha(alpha, R):
    return 1.0 - 2.0 * alpha * R / (1.0 + alpha - R)


@njit(cache=True)
def _interp_mott_log_alpha_scalar(logE_eV, logE_flat, logA_flat, start, length):
    """Linear interpolation; endpoint clamps safeguard coverage-checked transport."""
    if length <= 0:
        raise ValueError("Mott interpolation table must contain at least one point")

    first = start
    last = start + length - 1
    if logE_eV <= logE_flat[first]:
        return logA_flat[first]
    if logE_eV >= logE_flat[last]:
        return logA_flat[last]

    lo = first
    hi = last
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if logE_flat[mid] <= logE_eV:
            lo = mid
        else:
            hi = mid

    x0 = logE_flat[lo]
    x1 = logE_flat[hi]
    y0 = logA_flat[lo]
    y1 = logA_flat[hi]
    return y0 + (logE_eV - x0) * (y1 - y0) / (x1 - x0)


@njit(cache=True)
def _sample_cos_theta_joy_scalar(Z, E_keV, R):
    alpha = 3.4e-3 * Z**0.67 / E_keV
    return 1.0 - 2.0 * alpha * R / (1.0 + alpha - R)


@njit(cache=True)
def _sample_cos_theta_mott_scalar(E_keV, rng, logE, logA):
    """Polar scattering angle from the screened-Rutherford inversion, with the
    screening parameter from the chosen model."""
    R = rng.random(E_keV.shape)
    alpha = 10.0 ** np.interp(np.log10(E_keV * 1e3), logE, logA)
    return 1.0 - 2.0 * alpha * R / (1.0 + alpha - R)


def _sample_cos_theta(Z, E_keV, rng, elastic_model, element):
    """Polar scattering angle from the screened-Rutherford inversion, with the
    screening parameter from the chosen model: the SRD 64-calibrated table for
    ``elastic_model="mott"``, the analytic Joy/Bishop screening otherwise.
    A ``"mott"`` request for an element without a configured table raises
    :class:`MottTableUnavailableError`; it never degrades to analytic
    screening."""
    R = rng.random(E_keV.shape)
    if elastic_model == "mott":
        logE, logA = _mott_alpha_table(element, Z)
        alpha = 10.0 ** np.interp(np.log10(E_keV * 1e3), logE, logA)
        return 1.0 - 2.0 * alpha * R / (1.0 + alpha - R)
    return _sample_cos_theta_sr_numba(Z, E_keV, R)


def _flatten_mott_tables(mott_tables):
    """Flatten per-layer, per-element Mott tables into the cores' mott_group arrays."""
    n_layers = len(mott_tables)
    max_elements = max(len(layer_tables) for layer_tables in mott_tables)
    # Numba only sees numeric Mott data. Tables are flattened because different
    # elements may have different grid lengths; start/length locate each table.
    mott_has_table = np.zeros((n_layers, max_elements), dtype=np.bool_)
    mott_start = np.zeros((n_layers, max_elements), dtype=np.int64)
    mott_len = np.zeros((n_layers, max_elements), dtype=np.int64)
    mott_logE_chunks = []
    mott_logA_chunks = []
    offset = 0
    for L, layer_tables in enumerate(mott_tables):
        for i_el, table in enumerate(layer_tables):
            if table is None:
                continue
            logE, logA = table
            logE = np.asarray(logE, dtype=float)
            logA = np.asarray(logA, dtype=float)
            if logE.size != logA.size or logE.size == 0:
                raise ValueError("invalid Mott interpolation table")
            mott_has_table[L, i_el] = True
            mott_start[L, i_el] = offset
            mott_len[L, i_el] = logE.size
            mott_logE_chunks.append(logE)
            mott_logA_chunks.append(logA)
            offset += logE.size

    if mott_logE_chunks:
        mott_logE_flat = np.concatenate(mott_logE_chunks)
        mott_logA_flat = np.concatenate(mott_logA_chunks)
    else:
        mott_logE_flat = np.empty(0, dtype=float)
        mott_logA_flat = np.empty(0, dtype=float)
    return mott_has_table, mott_start, mott_len, mott_logE_flat, mott_logA_flat


# ---- ELSEPA tabulated elastic scattering -------------------------------------
def elsepa_angular_pdf(mu, dcs):
    """Normalize tabulated DCS rows into piecewise-linear angular densities.

    For an azimuthally symmetric DCS, ``dOmega = 4*pi*dmu`` with
    ``mu = (1 - cos(theta))/2``, so ``p(mu) = DCS(mu) / integral_0^1 DCS du``.
    The integral is the trapezoid rule on ELSEPA's native grid, matching the
    ``angular_cdf`` stored by :mod:`pyrite.xsgen.elsepa`; returns ``(pdf, cdf)``
    with ``cdf`` the exact integral of the piecewise-linear ``pdf``.

    Validation: elsepa-elastic-sampling
    """
    mu = np.asarray(mu, dtype=np.float64)
    dcs = np.atleast_2d(np.asarray(dcs, dtype=np.float64))
    increments = 0.5 * (dcs[:, :-1] + dcs[:, 1:]) * np.diff(mu)
    norm = increments.sum(axis=1)
    if np.any(~np.isfinite(norm)) or np.any(norm <= 0.0):
        raise ValueError("ELSEPA DCS rows need a positive finite angular integral")
    pdf = dcs / norm[:, None]
    cdf = np.zeros_like(pdf)
    cdf[:, 1:] = np.cumsum(increments, axis=1) / norm[:, None]
    cdf[:, -1] = 1.0
    return pdf, cdf


#: Equal-probability guide cells per ELSEPA angular row. A power of two makes
#: ``xi * cells`` exact, so a cell's bounds ``j / cells`` are exact too. 1024
#: (about 2 ``N_mu`` on the production 606-node grid) is the knee of the #826
#: device microbenchmark; see docs/repo-design/compute/gpu-transport-rawkernel.md.
ELSEPA_GUIDE_CELLS = 1024


def elsepa_guide_table(cdf, cells=ELSEPA_GUIDE_CELLS):
    """Per-row guide table bounding the panel search of :func:`_elsepa_invert_row`.

    ``guide[r, j]`` is the last panel ``k`` in ``[0, n_mu - 2]`` with
    ``cdf[r, k] <= j / cells`` (``0`` for ``j = 0``, ``n_mu - 2`` for
    ``j = cells``). For ``xi`` in cell ``j`` the panel the full bisection
    selects -- the last ``k`` with ``cdf[r, k] <= xi`` -- lies in
    ``[guide[r, j], guide[r, j + 1]]``, and the bisection restricted to that
    window returns the same panel, zero-mass panels and ties included. The
    proof needs the predicate ``cdf[r, k] <= xi`` monotone in ``k``, so a
    row whose interior CDF decreases is rejected. The guide changes which
    CDF entries are read, never the sampled ``mu``.

    Validation: elsepa-elastic-sampling
    """
    cdf = np.atleast_2d(np.asarray(cdf, dtype=np.float64))
    if cells < 1 or cells & (cells - 1):
        raise ValueError("ELSEPA guide cells must be a positive power of two")
    n_mu = cdf.shape[1]
    interior = cdf[:, : n_mu - 1]
    if np.any(np.diff(interior, axis=1) < 0.0):
        raise ValueError("ELSEPA angular CDF rows must be non-decreasing")
    bounds = np.arange(cells + 1, dtype=np.float64) / cells
    guide = np.empty((cdf.shape[0], cells + 1), dtype=np.int32)
    for r in range(cdf.shape[0]):
        guide[r] = np.searchsorted(interior[r], bounds, side="right") - 1
    np.clip(guide, 0, n_mu - 2, out=guide)
    guide[:, 0] = 0
    guide[:, cells] = n_mu - 2
    return guide


def pack_elsepa_tables(elastic_tables, L_ncm3, rate_scales=None):
    """Flatten per-layer, per-element ELSEPA tables into the cores' group.

    ``elastic_tables[L][i]`` is a mapping with ``energy_eV``,
    ``total_elastic_cm2``, ``mu`` and ``dcs_cm2_sr``, one per element of
    layer ``L`` in composition order. ``None`` packs an empty group, which the
    cores never read unless ``elastic_model="elsepa"``.

    Returns ``(has, start, length, logE, log_rate, cdf, pdf, mu, guide)``:
    rates are stored as ``ln(n_cm3 * sigma_el)`` [1/cm] so energy
    interpolation is log-log in the macroscopic cross section; ``guide`` is
    :func:`elsepa_guide_table` of ``cdf``, which only accelerates the panel
    search of :func:`_elsepa_invert_row`. ``rate_scales[L][i]``, when
    given, multiplies that element's rate node by node (atomic-electron
    deflection); the angular density is unchanged.

    Validation: elsepa-elastic-sampling
    Validation: inelastic-angular-deflection
    """
    if elastic_tables is None:
        empty2 = np.zeros((1, 1), dtype=np.float64)
        return (
            np.zeros((1, 1), dtype=np.bool_),
            np.zeros((1, 1), dtype=np.int64),
            np.zeros((1, 1), dtype=np.int64),
            np.zeros(1, dtype=np.float64),
            np.zeros(1, dtype=np.float64),
            empty2,
            empty2,
            np.zeros(1, dtype=np.float64),
            np.zeros((1, 2), dtype=np.int32),
        )
    n_layers = len(elastic_tables)
    if n_layers != len(L_ncm3):
        raise ValueError("elastic_tables needs one entry per transport layer")
    max_el = max(len(row) for row in L_ncm3)
    has = np.zeros((n_layers, max_el), dtype=np.bool_)
    start = np.zeros((n_layers, max_el), dtype=np.int64)
    length = np.zeros((n_layers, max_el), dtype=np.int64)
    logE, log_rate, cdf, pdf = [], [], [], []
    mu_ref = None
    offset = 0
    for L, (layer, ncm3) in enumerate(zip(elastic_tables, L_ncm3, strict=True)):
        if len(layer) != len(ncm3):
            raise ValueError(f"elastic_tables layer {L} needs one table per element")
        for i_el, (table, n_cm3) in enumerate(zip(layer, ncm3, strict=True)):
            energy = np.asarray(table["energy_eV"], dtype=np.float64)
            sigma = np.asarray(table["total_elastic_cm2"], dtype=np.float64)
            mu = np.asarray(table["mu"], dtype=np.float64)
            if mu_ref is None:
                mu_ref = mu
            elif not np.array_equal(mu, mu_ref):
                raise ValueError("every ELSEPA table must share one angular grid")
            if energy.size < 2 or np.any(np.diff(energy) <= 0.0) or np.any(sigma <= 0.0):
                raise ValueError("ELSEPA tables need >= 2 increasing energies, positive sigma")
            row_pdf, row_cdf = elsepa_angular_pdf(mu, table["dcs_cm2_sr"])
            has[L, i_el] = True
            start[L, i_el] = offset
            length[L, i_el] = energy.size
            logE.append(np.log(energy))
            rate = float(n_cm3) * sigma
            if rate_scales is not None:
                rate = rate * rate_scales[L][i_el]
            log_rate.append(np.log(rate))
            cdf.append(row_cdf)
            pdf.append(row_pdf)
            offset += energy.size
    cdf_flat = np.vstack(cdf)
    return (
        has,
        start,
        length,
        np.concatenate(logE),
        np.concatenate(log_rate),
        cdf_flat,
        np.vstack(pdf),
        np.ascontiguousarray(mu_ref),
        elsepa_guide_table(cdf_flat),
    )


def check_elsepa_coverage(elastic_tables, E_min_keV, E_max_keV):
    """Reject a transport energy range outside any ELSEPA table; never extrapolate.

    Validation: elsepa-elastic-sampling
    """
    for layer_tables in elastic_tables or ():
        for table in layer_tables:
            energy_eV = np.asarray(table["energy_eV"], dtype=float)
            lower, upper = float(energy_eV[0]) / 1e3, float(energy_eV[-1]) / 1e3
            if E_min_keV < lower or E_max_keV > upper:
                raise ValueError(
                    f"transport energy range must be within ELSEPA table [{lower:g}, {upper:g}] keV"
                )


def check_mott_coverage(layers, E_min_keV, E_max_keV):
    """Reject transport outside each element's configured SRD 64 energy range.

    Bounds use the parsed energies in eV, converted to transport's keV;
    both endpoints are inclusive. Validation: electron-transport.
    """
    checked = set()
    for _, _, composition in layers:
        for element, _ in composition:
            if element in checked:
                continue
            energy_eV, _ = _load_mott_transport(element)
            lower, upper = float(energy_eV[0]) / 1e3, float(energy_eV[-1]) / 1e3
            if E_min_keV < lower or E_max_keV > upper:
                raise ValueError(
                    f"transport energy range [{E_min_keV:g}, {E_max_keV:g}] keV must be "
                    f"within the Mott SRD 64 table for {element} [{lower:g}, {upper:g}] keV; "
                    'use elastic_model="elsepa"'
                )
            checked.add(element)


@njit(cache=True, _nrt=False)  # read-only: no refcount atomics per step (#2013)
def _elsepa_bracket(logE, logE_flat, start, length):
    """Grid interval and fraction for ``logE``, clamped to the table's ends.

    Validation: elsepa-elastic-sampling
    """
    first = start
    last = start + length - 1
    if logE <= logE_flat[first]:
        return first, 0.0
    if logE >= logE_flat[last]:
        return last - 1, 1.0
    lo = first
    hi = last
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if logE_flat[mid] <= logE:
            lo = mid
        else:
            hi = mid
    return lo, (logE - logE_flat[lo]) / (logE_flat[hi] - logE_flat[lo])


@njit(cache=True, _nrt=False)  # read-only: no refcount atomics per step (#2013)
def _elsepa_rate_scalar(E_keV, logE_flat, log_rate_flat, start, length):
    """Macroscopic elastic cross section [1/cm], log-log in energy.

    Validation: elsepa-elastic-sampling
    """
    row, f = _elsepa_bracket(np.log(E_keV * 1e3), logE_flat, start, length)
    return np.exp(log_rate_flat[row] + f * (log_rate_flat[row + 1] - log_rate_flat[row]))


@njit(cache=True, _nrt=False)  # read-only: no refcount atomics per step (#2013)
def _elsepa_panel(cdf, guide, row, xi):
    """Last panel ``k`` in ``[0, n_mu - 2]`` with ``cdf[row, k] <= xi`` (else 0).

    Bisection over the guide window of ``xi``'s cell
    (:func:`elsepa_guide_table`): the same comparisons as a bisection over
    the whole row, on a window of about two panels instead of ``n_mu``.
    ``xi * cells`` is exact for the power-of-two cell count; out-of-range or
    NaN ``xi`` falls in an end cell, whose window still holds the answer.

    Validation: elsepa-elastic-sampling
    """
    cells = guide.shape[1] - 1
    scaled = xi * cells
    if scaled >= cells:
        cell = cells - 1
    elif scaled > 0.0:
        cell = int(scaled)
    else:
        cell = 0
    lo = guide[row, cell]
    hi = guide[row, cell + 1] + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cdf[row, mid] <= xi:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True, _nrt=False)  # read-only: no refcount atomics per step (#2013)
def _elsepa_invert_row(cdf, pdf, mu, guide, row, xi):
    """Invert one piecewise-linear angular density exactly at ``xi``.

    Within ``[mu_k, mu_k+1]`` the density is linear, so the CDF is quadratic
    in ``t = (mu - mu_k)/dmu``:
    ``F = F_k + dmu*(p_k*t + (p_k+1 - p_k)*t^2/2)``. The root is taken in the
    cancellation-free form ``t = 2r / (b + sqrt(b^2 + 2*dmu*(p_k+1 - p_k)*r))``
    with ``b = dmu*p_k`` and ``r = xi - F_k``. The panel ``k`` comes from the
    guided search :func:`_elsepa_panel`.

    Validation: elsepa-elastic-sampling
    """
    lo = _elsepa_panel(cdf, guide, row, xi)
    dmu = mu[lo + 1] - mu[lo]
    p0 = pdf[row, lo]
    p1 = pdf[row, lo + 1]
    r = xi - cdf[row, lo]
    b = dmu * p0
    disc = b * b + 2.0 * dmu * (p1 - p0) * r
    if disc < 0.0:
        disc = 0.0
    denom = b + np.sqrt(disc)
    t = 2.0 * r / denom if denom > 0.0 else 0.0
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return mu[lo] + t * dmu


@njit(cache=True)
def _geometric_quantile_mix(mu0, mu1, f):
    """``mu0**(1 - f) * mu1**f``: node quantiles mixed geometrically in ``ln E``.

    ``<mu>`` falls roughly as a power of ``E``, so ``ln mu`` is close to linear
    in ``ln E``; a linear mix of the quantiles overshoots that convex law
    between nodes (+3 to +4 % in ``sigma_1`` at 0.1-1 MeV on the native grid,
    #1426), and the geometric mix removes most of it. Returns ``mu0`` at ``f = 0`` and ``mu1`` at ``f = 1``; a product of
    two increasing nonnegative quantiles is increasing in ``xi``, and a zero
    node quantile (``xi = 0``) gives the forward limit ``0``.

    Validation: elsepa-elastic-sampling
    """
    if f <= 0.0:
        return mu0
    if f >= 1.0:
        return mu1
    if mu0 <= 0.0 or mu1 <= 0.0:
        return 0.0
    return mu0 * np.exp(f * np.log(mu1 / mu0))


@njit(cache=True, _nrt=False)  # read-only: no refcount atomics per step (#2013)
def _sample_cos_theta_elsepa(E_keV, xi, logE_flat, cdf, pdf, mu, guide, start, length):
    """Polar deflection cosine from tabulated ELSEPA angular distributions.

    One uniform ``xi`` is inverted on the two bracketing energy nodes and the
    quantiles are mixed geometrically in ``ln E``
    (:func:`_geometric_quantile_mix`). Quantile interpolation keeps the sample
    monotone in ``xi`` and moves the forward peak's width smoothly between
    nodes; at a node it reproduces that node's distribution exactly.

    Validation: elsepa-elastic-sampling
    """
    row, f = _elsepa_bracket(np.log(E_keV * 1e3), logE_flat, start, length)
    mu0 = _elsepa_invert_row(cdf, pdf, mu, guide, row, xi)
    mu1 = _elsepa_invert_row(cdf, pdf, mu, guide, row + 1, xi)
    return 1.0 - 2.0 * _geometric_quantile_mix(mu0, mu1, f)
