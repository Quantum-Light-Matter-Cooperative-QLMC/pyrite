"""Reconstruct the resonant soft-X-ray Be/Si scans of Uglov & Vukolov (2021).

Research only. Forward detection of one constant-speed electron in vacuum
after a flat foil and exit oxide. Use passive local isotropic permittivities
with exp(-i omega t), energies in eV, layer thicknesses in nm, +z downstream.
In the opaque normal-incidence limit the total density in photons/eV/sr per
electron must match arXiv:2103.00579v4, Eqs. (A.1)-(A.9). Vacuum gives zero.

Contracts for the scan in sections 3-4, with leading photon-energy dimension:

* coherency(energy_eV, direction, velocities, weights, layers_nm, substrate)
  returns a real 3x3 polarization tensor per energy whose trace is the mean
  photon density. Directions are unit vectors, velocities in units of c.
* reflectance(energy_eV, grazing_sine, ...) returns s and p power fractions
  for a periodic Mo/B4C mirror on Si, using Parratt (1954).
* scan(...) averages rays and applies the mirror, fold(...) applies filter
  and detector, in counts per sr per electron versus mirror angle.

Validation: xray-cherenkov-uglov-vukolov-2021
"""

import argparse
import json
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
from scipy.constants import Avogadro

from pyrite.materials.crystal import HBARC_EV_ANG, HC_EV_ANG, M_E_EV, R_E_ANG
from pyrite.montecarlo.spectrum.transition_radiation import (
    composition_dielectric,
    ginzburg_frank_interface,
    planar_transition_radiation,
)
from pyrite.validation._pinned import read_pinned

# Fig. 2 explicitly says total energy. The production helper takes kinetic energy.
GAMMA = 5.7e6 / M_E_EV
BETA = np.sqrt(1 - GAMMA**-2)
SOLID_ANGLE = 5.2e-4  # sr, independently reported, not the box area
PINHOLES = 0.015
MASS = {
    "Be": 9.0122,
    "Si": 28.085,
    "Mo": 95.95,
    "Zr": 91.224,
    "B": 10.81,
    "C": 12.011,
    "H": 1.008,
    "N": 14.007,
    "O": 15.999,
}  # g/mol
CXRO = "https://raw.githubusercontent.com/pkienzle/periodictable/c84e81fde0d34e2cf2092c95097787813ae06a9f/periodictable/xsf"
SHA256 = {
    "Be": "3faa000d53c7e974ffd2f070b0a2efd00f110d511a3e8e4011f7ff35c39a4a8c",
    "Si": "e0de4c49ef064ea45e1a45280ce2854212a56202ec5ddd02bdbda4e2fe89f879",
    "Mo": "fb8ccfa0bac4e49cc2df2cb1c6c757536d5c8d49b7a9c409a4e9ff562150ffad",
    "B": "d83807d0f87dfdabbe68e6917e9a4bc9e424608b3df5e70531706b6681b4e3f3",
    "C": "bcf593b59cee89ef4e4e71d98dbce61dd2ef961ec29f0cb0152018a14f5b2449",
    "H": "470dd8087b9893e7d523ff522721d11ce2c023091aaa711a5b320e284f596f4c",
    "N": "06024c69974137e7ed06fbe6c00e6ab1a88d86789f0cd16edfd5a765b6414c41",
    "O": "adb1540b11008383aaef0b8c4f5fb1a2bc5df14f3717ac4d58fc54fff92ba6cb",
}
DABAX_BASE = "https://raw.githubusercontent.com/oasys-kit/DabaxFiles/82de24d6347fea370671e2deace7ae310f940b00"
DABAX = f"{DABAX_BASE}/f1f2_EPDL97.dat"
EPDL_SHA256 = "a9b3174698091d1cdef24b4ddd79ecab5c63e62558971b5ded677e86b3fb3861"


@dataclass(frozen=True)
class Foil:
    element: str
    rho: float  # g/cm³
    thickness_nm: float
    oxide_rho: float
    oxygens: int
    oxide_nm: float  # fitted, not measured
    shift_eV: float
    edge_eV: float
    angle_deg: float  # nominal scan feature, not emission angle


FOILS = (
    Foil("Be", 1.848, 26000, 3.01, 1, 180, 2.8, 111.5, 52),
    Foil("Si", 2.329, 4000, 2.20, 2, 70, 4.5, 99.8, 62),
)


def load_factors(directory: Path, *, download=False):
    """Read only hash-verified data. DABAX #UF1ADD = 0 and CXRO both give full f1."""

    def read(name, url, digest):
        return read_pinned(
            directory / name,
            url,
            digest,
            download=download,
            missing=FileNotFoundError,
            hint="use --download to fetch reference data",
        )

    blocks = read("f1f2_EPDL97.dat", DABAX, EPDL_SHA256).split(b"#S ")[1:]
    low = {block.split(None, 2)[1].decode(): block.splitlines()[1:] for block in blocks}
    tables = {}
    for el, digest in SHA256.items():
        name = el.lower() + ".nff"
        data = read(name, f"{CXRO}/{name}", digest)
        cx = np.loadtxt(BytesIO(data), skiprows=1).T
        # Exclude f1 sentinel below 29 eV and unrelated high-energy duplicate edges.
        tables[el] = np.loadtxt(low[el]).T, cx[:, (cx[0] >= 29) & (cx[0] <= 500)]
    return tables


def dielectric(tables, energy_eV, rho, counts, *, shifts=None):
    """Independent-atom susceptibility, Uglov & Vukolov §2 and Henke et al. Eq. (3).

    Use the term linear in density in n² with the passive exp(-i omega t)
    sign. No extrapolation or interpolation across the 30 eV splice. Zero
    density gives vacuum. Shift the cation factor only, not the wavelength.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    mass = sum(MASS[el] * count for el, count in counts.items())
    density = rho * Avogadro * 1e-24 / mass  # formula units/Å³
    total = np.zeros_like(energy_eV, dtype=complex)
    for el, count in counts.items():
        energy = energy_eV - (shifts or {}).get(el, 0.0)
        for table, mask in zip(tables[el], (energy < 30, energy >= 30), strict=True):
            e, f1, f2 = table
            total[mask] += count * np.interp(
                energy[mask], e, f1 - 1j * f2, left=np.nan, right=np.nan
            )
    if not np.isfinite(total).all() or (total.imag > 0).any():
        raise ValueError("Missing or non-passive scattering factor")
    return 1 - R_E_ANG / np.pi * (HC_EV_ANG / energy_eV) ** 2 * density * total


def coherency(energy_eV, direction, velocities, weights, layers_nm, substrate=1.0):
    """Real linear-polarization tensor per eV per sr per electron.

    Uglov & Vukolov Appendix A with the finite-foil and tilted straight-track
    extension of tr-detected-omission-bound. Average outer products for
    independent electrons. All interfaces of one electron interfere. For a
    matched vacuum stack every component vanishes.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    layers = [(eps, 10 * nm) for eps, nm in layers_nm]
    scale = energy_eV * direction[2] ** 2 / (16 * np.pi**4)
    tensor = np.zeros((len(energy_eV), 3, 3))
    for velocity, weight in zip(velocities, weights, strict=True):
        _, field = planar_transition_radiation(
            energy_eV, direction, velocity, layers, substrate, return_amplitude=True
        )
        tensor += weight * (field[:, :, None] * field[:, None, :].conj()).real
    return scale[:, None, None] * tensor


def reflectance(energy_eV, grazing_sine, mo, carbide, silicon, *, pairs=100, mix_nm=0.925):
    """Specular power (s,p) of the Fig. 5 mirror by Parratt (1954) recursion.

    Each period from vacuum down is carbide, mixture, Mo, mixture. Intermixing
    replaces equal thicknesses of the adjacent materials. Use additive volumes
    for 5 Mo atoms per B4C. Zero pairs recovers the bare Si Fresnel reflectance.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    v_mo = 5 * MASS["Mo"] / 10.28
    v_carbide = (4 * MASS["B"] + MASS["C"]) / 2.52
    mixed = (v_mo * mo + v_carbide * carbide) / (v_mo + v_carbide)
    pure_nm = 7.56 / 2 - mix_nm
    tangential2 = 1 - grazing_sine**2
    q = [np.sqrt(eps - tangential2 + 0j) for eps in (carbide, mixed, mo, silicon)]
    phase = [
        np.exp(2j * energy_eV * k * 10 * d / HBARC_EV_ANG)
        for k, d in zip(q[:3], [pure_nm, mix_nm, pure_nm], strict=True)
    ]

    def fresnel(above, below):
        return (above - below) / (above + below)

    result = []
    for adm in (q, [k / e for k, e in zip(q, (carbide, mixed, mo, silicon), strict=True)]):
        # Map the reflection below a period to its top. The nominal carbide
        # at the bottom has zero thickness and combines with the Si boundary.
        bottom = fresnel(adm[0], adm[3])
        # Each step r -> phase * (f + r) / (1 + f*r) is fractional linear.
        # Power the period map, retaining only decaying propagation factors.
        period = np.eye(2)
        for j, k in ((1, 0), (2, 1), (1, 2), (0, 1)):
            f = fresnel(adm[j], adm[k])
            step = np.empty((*np.broadcast_shapes(f.shape, phase[j].shape), 2, 2), complex)
            step[..., 0, 0], step[..., 0, 1] = phase[j], phase[j] * f
            step[..., 1, 0], step[..., 1, 1] = f, 1
            period = step @ period
        matrix = np.linalg.matrix_power(period, pairs)
        r = (matrix[..., 0, 0] * bottom + matrix[..., 0, 1]) / (
            matrix[..., 1, 0] * bottom + matrix[..., 1, 1]
        )
        surface = fresnel(grazing_sine, adm[0])
        result.append(np.abs((surface + r) / (1 + surface * r)) ** 2)
    return tuple(result)


def beam(order, sigma=0.01):
    """Uglov & Vukolov §4. Independent normal slopes in rad with variance 1e-4.

    Tensor Gauss-Hermite weights sum to one. Zero spread gives the axial beam.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(order)
    x, y = np.meshgrid(sigma * nodes, sigma * nodes)
    slopes = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)])
    return BETA * slopes / np.linalg.norm(slopes, axis=1)[:, None], np.outer(
        weights, weights
    ).ravel() / (2 * np.pi)


def aperture(order):
    """Uniform rectangular acceptance of §3, with normalized solid-angle weights.

    Azimuth x and downward elevation y form dΩ = cos(y) dx dy. Order one
    samples only the central ray at 6.5 degrees.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    nodes, weights = np.polynomial.legendre.leggauss(order)
    elevation = np.radians(6.5 + 0.74 * nodes)
    norm = weights.sum() * (weights @ np.cos(elevation))
    for x, wx in zip(np.radians(0.67 * nodes), weights, strict=True):
        for y, wy in zip(elevation, weights, strict=True):
            ray = np.array([np.sin(x) * np.cos(y), np.sin(y), np.cos(x) * np.cos(y)])
            yield ray, wx * wy * np.cos(y) / norm


def energy_grid(refine=1):
    """Composite midpoint bins, split at the EPDL/CXRO join. Return eV and widths."""
    bounds = [12, 30, 80, 95, 120, 165, 400]
    counts = np.array([360, 200, 150, 1000, 225, 470]) * refine
    panels = [
        np.linspace(a, b, n, endpoint=False)
        for a, b, n in zip(bounds[:-1], bounds[1:], counts, strict=True)
    ]
    edges = np.concatenate([*panels, [bounds[-1]]])
    widths = np.diff(edges)
    return edges[:-1] + widths / 2, widths


def detector(tables, energy_eV):
    """§3 SEM-6 efficiency and intact NC transmission at normal incidence.

    Interpolate two efficiencies, hold outside them down to the 12 eV cutoff.
    Use 200 nm cellulose trinitrate, absorption only (Henke et al. optical
    theorem). With Im chi = 0 the filter is transparent.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    eta = np.interp(energy_eV, [77.1, 96.7], [0.065, 0.069])
    eta[energy_eV < 12] = 0
    eps = dielectric(tables, energy_eV, 1.60, {"C": 6, "H": 7, "N": 3, "O": 11})
    return eta, np.exp(-2000 * energy_eV / HBARC_EV_ANG * eps.imag)


def mirror_media(tables, energy):
    """§3 mirror materials, using the same vacuum limit as the foil.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    return (
        dielectric(tables, energy, 10.28, {"Mo": 1}),
        dielectric(tables, energy, 2.52, {"B": 4, "C": 1}),
        dielectric(tables, energy, 2.329, {"Si": 1}),
    )


def targets(tables, energy, foil, sensitivity):
    """Finite §3 foil plus exit oxide (§4) and controlled alternatives.

    The oxide film vanishes in the bare case. The semi-infinite substrate
    omits the entrance face as in Appendix A.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    el = foil.element
    bulk = dielectric(tables, energy, foil.rho, {el: 1})
    oxide = dielectric(
        tables, energy, foil.oxide_rho, {el: 1, "O": foil.oxygens}, shifts={el: foil.shift_eV}
    )
    film = (bulk, foil.thickness_nm)
    coating = (oxide, foil.oxide_nm)
    cases = {"coated": ([film, coating], 1.0)}
    if sensitivity:
        density = foil.rho * Avogadro * 1e-24 / MASS[el]
        chantler = composition_dielectric([(el, density)], energy)
        cases["bare"] = ([film], 1.0)
        cases["opaque"] = ([coating], bulk)
        cases["parallel"] = ([film, coating], 1.0)
        cases["chantler"] = ([(chantler, foil.thickness_nm), coating], 1.0)
    return cases


def scan(energy, angles_deg, media, cases, *, ray_order=3, beam_order=5):
    """Accepted spectral density after the mirror, before the filter and CEM.

    Uglov & Vukolov §3 and Fig. 5. The rotation axis is vertical, the normal
    horizontal. Resolve each ray in its own mirror basis. If both reflectances
    are unity the result reduces to the mean incident trace.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    angles = np.radians(angles_deg)
    normals = np.column_stack([np.cos(angles), np.zeros_like(angles), np.sin(angles)])
    reflected = {key: np.zeros((angles.size, energy.size)) for key in cases}
    incident = {key: np.zeros_like(energy) for key in cases}
    for ray, fraction in aperture(ray_order):
        s = np.cross(ray, normals)
        s /= np.linalg.norm(s, axis=1)[:, None]
        p = np.cross(s, ray)
        rs, rp = reflectance(energy, (normals @ ray)[:, None], *media)
        for key, (layers, sub) in cases.items():
            velocities, weights = beam(1 if key == "parallel" else beam_order)
            tensor = coherency(energy, ray, velocities, weights, layers, sub)
            incident[key] += fraction * np.trace(tensor, axis1=1, axis2=2)
            for pol, refl in ((s, rs), (p, rp)):
                density = np.einsum("ai,eij,aj->ae", pol, tensor, pol)
                reflected[key] += fraction * refl * density
    return incident, reflected


def fold(reflected, widths, efficiency, intact, pinholes=PINHOLES):
    """Fig. 11 counts/sr/electron. An opaque filter passes only the holes.

    The two aperture fractions are mutually exclusive. Use eV widths with
    photon densities per eV, without another photon energy factor.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    return reflected @ (widths * efficiency * (pinholes + (1 - pinholes) * intact))


def measured(foil):
    """Digitized Fig. 11 markers, half-bars and authors' fit in plotted units."""
    path = Path(__file__).with_name("reference") / "uglov_vukolov_2021_fig11.csv"
    data = np.genfromtxt(
        path,
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
        missing_values="",
        filling_values=-1,
    )
    selected = data[data["foil"] == foil.element]
    left, x0, y0, scale = (
        (65, 103.5, 670.5, 184) if foil.element == "Be" else (75, 115.5, 664.5, 551 / 3)
    )
    angle = left - (selected["x_px"] - x0) / 31.5
    y = (y0 - selected["y_px"]) / scale
    bar = selected["halfbar_px"]
    fit = selected["fit_px"]
    return (
        angle,
        y,
        np.where(bar > 0, bar / scale, np.nan),
        np.where(fit > 0, (y0 - fit) / scale, np.nan),
    )


def source_peak(tables, foil):
    """Table 1 diagnostic for the bare, semi-infinite exit at normal incidence.

    Scan the single-interface limit of Eq. (A.1), retaining absorption even
    outside the lossless §2 threshold. The intensity length is half the
    field length. Attenuation vanishes for a transparent propagating mode.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    energy = np.arange(90000, 125001, 5) / 1000
    eps = dielectric(tables, energy, foil.rho, {foil.element: 1})
    above = energy[eps.real - 1 >= GAMMA**-2]
    theta = np.radians(np.arange(0, 20.01, 0.025))
    # Bound temporary arrays while searching the entire edge region.
    best = (-np.inf, 0, 0)
    for start in range(0, energy.size, 250):
        group = slice(start, start + 250)
        density = ginzburg_frank_interface(eps[group], BETA, theta[:, None], energy[group])
        i, j = np.unravel_index(density.argmax(), density.shape)
        best = max(best, (density[i, j], i, start + j))
    value, i, j = best
    q = np.sqrt(eps[j] - np.sin(theta[i]) ** 2)
    length = HBARC_EV_ANG / (20 * energy[j] * q.imag)
    return dict(
        outer_threshold_eV=[above[0], above[-1]],
        energy_eV=energy[j],
        emission_deg=np.degrees(theta[i]),
        photons_per_eV_sr=value,
        intensity_length_nm=length,
        entrance_field_factor=np.exp(-foil.thickness_nm / (2 * length)),
    )


def mirror_check(tables):
    """Fig. 10 ideal specular s response at four grazing angles, without a foil.

    Report the first multilayer peak separately from ordinary soft reflection.
    Matched layers give the Fresnel limit of reflectance().

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    angles = [40, 52, 62, 75]
    energy = np.r_[12.0, np.arange(8000, 15001) / 100]
    rs, _ = reflectance(energy, np.sin(np.radians(angles))[:, None], *mirror_media(tables, energy))
    return {
        str(angle): dict(energy_eV=energy[1 + row[1:].argmax()], peak=row[1:].max(), at_12eV=row[0])
        for angle, row in zip(angles, rs, strict=True)
    }


def reflected_peak(tables, foil):
    """Fig. 7 photons/sr/electron before adding the filter and detector.

    Bare semi-infinite exit, no beam or acceptance spread, 30-400 eV.
    The substrate matches the one-interface limit of Appendix A.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    e, de = energy_grid()
    angles = foil.angle_deg + np.arange(-30, 31) / 10
    bulk = dielectric(tables, e, foil.rho, {foil.element: 1})
    _, central = scan(
        e, angles, mirror_media(tables, e), {"exit": ([], bulk)}, ray_order=1, beam_order=1
    )
    return _peak(angles, fold(central["exit"], de, e >= 30, 1.0), foil.angle_deg)


def calculate(tables, foil, angles, *, refine=False):
    """Return scans in Fig. 11 units and spectra at the reported mirror setting.

    The intact and leak-only arms give the zero-hole and opaque-NC limits.
    The ramp is an alternative low-energy efficiency through the §3 anchors.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    e, de = energy_grid(2 if refine else 1)
    eta, nc = detector(tables, e)
    media = mirror_media(tables, e)
    cases = targets(tables, e, foil, sensitivity=not refine)
    incident, reflected = scan(
        e, angles, media, cases, ray_order=5 if refine else 3, beam_order=7 if refine else 5
    )
    curves = {key: 1e5 * fold(r, de, eta, nc) for key, r in reflected.items()}
    r = reflected["coated"]
    curves["intact"] = 1e5 * fold(r, de, eta, nc, 0)
    curves["holes"] = 1e5 * fold(r, de, eta, 0)
    curves["above_30"] = 1e5 * fold(r, de, eta * (e >= 30), nc)
    curves["ramp"] = 1e5 * fold(r, de, eta * np.minimum(1.0, (e - 12) / (77.1 - 12)), nc)
    nominal = np.argmin(abs(angles - foil.angle_deg))
    spectra = {
        "energy_eV": e,
        "width_eV": de,
        "efficiency": eta,
        "transmission": nc,
        "coated": incident["coated"],
        "detected": r[nominal] * eta * (PINHOLES + (1 - PINHOLES) * nc),
    }
    if not refine:
        spectra["bare"] = incident["bare"]
        curves["bare_intact"] = 1e5 * fold(reflected["bare"], de, eta, nc, 0)
    return curves, spectra


def _at_data(foil, angles, curves):
    x, y, _bar, _fit = measured(foil)
    return y, {k: np.interp(x, angles, v) for k, v in curves.items()}


def _shared_fraction(runs, *, sidebands=False):
    """One unweighted effective leak fit across both scans, no scale or offset."""
    slope, residual = [], []
    for foil, (angles, curves, _) in runs.items():
        y, predictions = _at_data(foil, angles, curves)
        select = abs(measured(foil)[0] - foil.angle_deg) > 3 if sidebands else slice(None)
        slope.extend((predictions["holes"] / PINHOLES - predictions["intact"])[select])
        residual.extend((y - predictions["intact"])[select])
    return np.clip(np.dot(slope, residual) / np.dot(slope, slope), 0, 1)


def _peak(angles, y, centre):
    local = np.flatnonzero(abs(angles - centre) <= 3)
    i = local[y[local].argmax()]
    return {"angle_deg": angles[i], "height": y[i]}


def _rmse(y, model):
    return np.sqrt(np.mean((y - model) ** 2))


def _save(path, columns):
    np.savetxt(
        path,
        np.column_stack(list(columns.values())),
        header=",".join(columns),
        fmt="%.10g",
        comments="",
        delimiter=",",
    )


def summarize(output, foil, angles, curves, spectra, fraction):
    """Use all digitized points for residuals, only the local feature for peak height."""
    x, y, bar, author = measured(foil)
    curves["refit"] = (1 - fraction) * curves["intact"] + fraction / PINHOLES * curves["holes"]
    _, models = _at_data(foil, angles, curves)
    _save(
        output / f"{foil.element}-points.csv",
        dict(angle_deg=x, measured=y, halfbar=bar, paper_fit=author, **models),
    )
    _save(output / f"{foil.element}-scan.csv", dict(angle_deg=angles, **curves))
    _save(output / f"{foil.element}-spectrum.csv", spectra)
    mask = np.isfinite(author)
    axis = spectra["energy_eV"]
    line = np.flatnonzero(abs(axis - foil.edge_eV) <= 5)
    peak = _peak(angles, curves["coated"], foil.angle_deg)
    data_peak = _peak(x, y, foil.angle_deg)
    return dict(
        measured=data_peak,
        peak={
            key: _peak(angles, curve, foil.angle_deg)
            for key, curve in curves.items()
            if key not in ("holes", "chantler")
        },
        chantler_max_deg=angles[curves["chantler"].argmax()],
        rmse={key: _rmse(y, v) for key, v in models.items() if key != "holes"},
        shape_rmse=_rmse(y / data_peak["height"], models["coated"] / peak["height"]),
        paper_fit_rmse=_rmse(y[mask], author[mask]),
        counts_per_macropulse=peak["height"] * 1e-5 * SOLID_ANGLE * 2.5e7,
        detected_line_eV=axis[line[spectra["detected"][line].argmax()]],
        incident_line_eV={k: axis[line[spectra[k][line].argmax()]] for k in ("bare", "coated")},
        at_reported_angle={
            key: np.interp(foil.angle_deg, angles, curve) for key, curve in curves.items()
        },
    )


def run(tables, output, *, refine=False):
    runs = {}
    summary = {"mirror_s": mirror_check(tables)}
    for foil in FOILS:
        x = measured(foil)[0]
        grid = np.arange(np.floor(x.min()), np.ceil(x.max()) + 0.1, 0.5)
        angles = np.unique(np.r_[x, grid, foil.angle_deg + np.arange(-30, 31) / 10])
        curves, spectra = calculate(tables, foil, angles)
        runs[foil] = angles, curves, spectra
        info = dict(bare_source=source_peak(tables, foil), fig7=reflected_peak(tables, foil))
        if refine:
            # Double energy resolution and raise both quadrature orders.
            sample = np.unique(np.append(x, foil.angle_deg))
            refined, _ = calculate(tables, foil, sample, refine=True)
            coarse = np.interp(sample, angles, curves["coated"])
            info["max_refinement_change"] = np.max(np.abs(refined["coated"] / coarse - 1))
        summary[foil.element] = info
    fraction = _shared_fraction(runs)
    summary["effective_fraction"] = fraction
    summary["sideband_fraction"] = _shared_fraction(runs, sidebands=True)
    for foil, data in runs.items():
        summary[foil.element].update(summarize(output, foil, *data, fraction))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary, runs


def plot(path, runs, fraction):
    """Draw calculated spectra and the measured Fig. 11 scans on separate axes."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    ink, blue, rust = "#162c40", "#006da3", "#bd4a16"
    fig = Figure(figsize=(11, 7.3), layout="constrained")
    axes = fig.subplots(2, 2, sharey="row")
    for (foil, (angles, curves, spectra)), (source, panel) in zip(
        runs.items(), axes.T, strict=True
    ):
        for ax in (source, panel):
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#8898a5")
            ax.tick_params(colors=ink)
            ax.grid(axis="y", color="#dee5eb", lw=0.7)
            ax.set_axisbelow(True)

        oxide = "BeO" if foil.element == "Be" else "SiO₂"
        title = f"{foil.thickness_nm / 1000:g} µm {foil.element}   /   {foil.oxide_nm} nm {oxide}"
        source.set_title(title, color=ink, weight="bold", pad=10)
        source.plot(spectra["energy_eV"], 1e3 * spectra["bare"], "--", color=ink, label="Bare foil")
        source.plot(
            spectra["energy_eV"], 1e3 * spectra["coated"], color=blue, lw=2, label="With oxide"
        )
        source.axvline(
            foil.edge_eV, color=rust, ls=":", lw=1.5, label=f"Assigned {foil.edge_eV:g} eV"
        )
        source.set(
            xlim=(foil.edge_eV - 7, foil.edge_eV + 4), ylim=(0, 10), xlabel="Photon energy (eV)"
        )
        source.legend(loc="upper left", frameon=False, fontsize=9)
        x, y, bar, _ = measured(foil)
        panel.errorbar(
            x, y, bar, fmt="o", ms=4, capsize=2, color=ink, lw=0.9, label="Fig. 11 data", zorder=5
        )
        panel.plot(angles, curves["coated"], color=blue, lw=2, label="Total, 1.5% holes")
        panel.plot(angles, curves["holes"], color=blue, lw=1.6, ls=":", label="Holes only, 1.5%")
        panel.plot(
            angles,
            curves["refit"],
            color=rust,
            ls="--",
            lw=1.7,
            label=f"Total, {fraction:.2%} effective fit",
        )
        panel.set(xlim=(angles.max(), angles.min()), ylim=(0, 3.5), xlabel="Mirror angle (degrees)")
    axes[0, 0].set_ylabel("Accepted photons per electron\n(10⁻³ eV⁻¹ sr⁻¹)")
    axes[1, 0].set_ylabel("Detected counts per electron\n(10⁻⁵ sr⁻¹)")
    fig.legend(
        *axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False
    )
    with rc_context({"svg.hashsalt": "xray-cherenkov-588"}):
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={"Date": None})
    # Matplotlib leaves a space at the end of each path segment.
    path.write_text(svg.getvalue().replace(" \n", "\n"), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("scratch/xray-cherenkov-588"))
    parser.add_argument("--tables", type=Path, default=Path("scratch/xray-cherenkov-588/tables"))
    parser.add_argument("--download", action="store_true", help="Fetch missing hash-pinned factors")
    parser.add_argument(
        "--refine", action="store_true", help="Repeat the measured angles with finer quadrature"
    )
    args = parser.parse_args()
    tables = load_factors(args.tables, download=args.download)
    args.output.mkdir(exist_ok=True, parents=True)
    summary, runs = run(tables, args.output, refine=args.refine)
    plot(args.output / "xray-cherenkov-588.svg", runs, summary["effective_fraction"])
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
