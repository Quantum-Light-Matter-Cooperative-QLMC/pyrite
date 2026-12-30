"""Reconstruct Knulst et al. (2001), Appl. Phys. Lett. 79, 2999, Figs. 2 and 4.

Research diagnostic. One straight 5 MeV kinetic electron crosses a bare
10 µm Si foil in vacuum at normal incidence. The forward field includes both
boundaries and the absorbing bulk. Use passive exp(-i omega t), eV and nm.
In the opaque limit the source becomes the Ginzburg–Frank exit interface.

* source(energy_eV, ray, silicon, thickness_nm=...) returns a 3x3 real
  polarization tensor per eV per sr per beam electron, energy axis first.
* mirror(energy_eV, grazing_sine, mo, silicon, ...) gives s,p power fractions
  for the Mo/Si stack of Knulst (2004), Table 4.1.
* scan(energy_eV, angles_deg, mo, silicon, targets, order=...) integrates the
  detector patch at 5 and 10 degrees. The mirror angles are from its plane.
* fold(reflected, energy_eV, widths, film, film_99, ...) integrates reflected
  photons/eV/electron to photons/electron and diode amperes. Report 99 eV
  photon equivalents separately from both actual photon integrals.

Run with python -m checks.xray_cherenkov_knulst --download on first use.
No production material, transport or weak-loss optical source is involved.

Validation: xray-cherenkov-knulst-2001
"""

import argparse
import json
from io import BytesIO, StringIO
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from checks.xray_cherenkov_588 import CXRO, DABAX_BASE, SHA256, _save, coherency, dielectric
from pyrite.materials.atomic import load_henke
from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.spectrum.transition_radiation import beta_from_kinetic_eV
from pyrite.validation._pinned import read_pinned

VIEWS = (5, 10)
GAMMA = 1 + 5e6 / M_E_EV  # Knulst p. 2999 quotes about 11
BETA = beta_from_kinetic_eV(5e6)
OMEGA_SR = 1 / 62**2  # 1 cm² at 62 cm
BEAM_A = 8.2e-6
GAIN_99 = 5.0  # collected electrons per incident photon, thesis §4.1.4
GAIN_SHIFTS_EV = {"gain_fig4_6": 0.0, "gain_early": -0.5, "gain_late": 0.5}
REFERENCE = Path(__file__).with_name("reference")
HENKE_SHA256 = "fa76dce2adcdad7265e5c9dfbab2db9b3cf88703d6adfaff23d339bd0cbf4e91"
PAPER_SCALE = {5: 2.4, 10: 0.6}


def measurements(view):
    """Fig. 4 background-subtracted squares, half-bars and unscaled circles.

    Return grazing degrees, then three arrays in 10^-7 photons per electron.
    Pixel calibrations and the Fig. 5.3 circle cross-check are in reference/README.md.
    """
    data = np.loadtxt(REFERENCE / "knulst_2001_fig4.csv", delimiter=",", skiprows=1)
    alpha, _, y, half_bar, theory = data[data[:, 0] == view, 1:].T
    origin, scale = {5: (627.5, 10.64), 10: (312.5, 37.32)}[view]
    zero = origin - 0.15 * (80 - alpha) / 2
    return alpha, (zero - y) / scale, half_bar / scale, theory


def mirror_readings():
    """Fig. 2b line centres as {grazing degrees: (photon eV, power fraction)}."""
    angle, x, y = np.loadtxt(REFERENCE / "knulst_2001_fig2b.csv", delimiter=",", skiprows=1).T
    u = (x - 145.5) / 755
    energy = 95 + 10 * u
    power = (602.5 + u - y) / 360
    return {a: (energy[angle == a], power[angle == a]) for a in np.unique(angle)}


def load_factors(directory, *, download=False):
    """DABAX Henke (2002, full f1) and the denser CXRO Si table from #588."""

    def read(name, base, digest):
        return read_pinned(
            directory / name,
            f"{base}/{name}",
            digest,
            download=download,
            missing=FileNotFoundError,
            hint="use --download to fetch the pinned factors",
        )

    blocks = read("f1f2_Henke.dat", DABAX_BASE, HENKE_SHA256).split(b"#S ")[1:]
    tables = {}
    for block in blocks:
        element = block.split(None, 2)[1].decode()
        if element in {"Si", "Mo", "Zr"}:
            data = np.loadtxt(block.splitlines()[1:]).T
            # Only the high branch of #588's 30 eV splice is used here.
            tables[element] = (data, data)
    modern = np.loadtxt(BytesIO(read("si.nff", CXRO, SHA256["Si"])), skiprows=1).T
    modern = modern[:, (modern[0] > 29) & (modern[0] < 500)]
    return tables, modern


def foil_models(energy, tables, modern):
    """Henke et al. Eq. (3), passive first-order epsilon at 2.329 g/cm³.

    Change the emitting Si alone. Re-sample modern f1,f2 on the older grid to
    isolate resolution. Coincident grids give identical linear interpolants.
    The shape-preserving cubic alternative uses the original Henke nodes.

    Validation: xray-cherenkov-knulst-2001
    """
    historical = tables["Si"][1]
    knots = historical[0]
    band = (knots > 35) & (knots < 250)
    interpolate = PchipInterpolator(knots[band], historical[1:, band], axis=1, extrapolate=False)
    cubic = np.vstack((energy, interpolate(energy)))
    knots = knots[(knots >= modern[0, 0]) & (knots <= modern[0, -1])]
    sparse = np.array([knots, *(np.interp(knots, modern[0], f) for f in modern[1:])])
    # Despite the legacy name this returns Chantler/FFAST full f1,f2 at
    # native knots. Use the same linear interpolation for every table.
    chantler = load_henke("Si")
    return {
        "henke": dielectric(tables, energy, 2.329, {"Si": 1}),
        "pchip": dielectric({"Si": (cubic, cubic)}, energy, 2.329, {"Si": 1}),
        "cxro": dielectric({"Si": (modern, modern)}, energy, 2.329, {"Si": 1}),
        "resampled": dielectric({"Si": (sparse, sparse)}, energy, 2.329, {"Si": 1}),
        "chantler": dielectric({"Si": (chantler, chantler)}, energy, 2.329, {"Si": 1}),
    }


def energy_grid(refine=1, *, knots=()):
    """Midpoint eV and widths. Resolve the sparse 99.7–99.9 eV edge separately."""
    bounds = [60, 90, 95, 99, 100.5, 105, 120, 150]
    counts = [120, 100, 400, 600, 450, 300, 120]
    panels = [
        np.linspace(a, b, n * refine, endpoint=False)
        for (a, b), n in zip(pairwise(bounds), counts, strict=True)
    ]
    extra = np.asarray(knots)
    extra = extra[(extra > bounds[0]) & (extra < bounds[-1])]
    edges = np.unique(np.concatenate([*panels, extra, [bounds[-1]]]).round(9))
    widths = np.diff(edges)
    return edges[:-1] + widths / 2, widths


def aperture(order):
    """Knulst pp. 3000–3001, local rays and solid angles for one detector.

    A rectangular tangent plane has full polar width 0.93° and a transverse
    width of 1 cm at 62 cm. Normalize its Jacobian to A/r². Order one gives
    the central ray with the full detector solid angle.

    Validation: xray-cherenkov-knulst-2001
    """
    nodes, weights = np.polynomial.legendre.leggauss(order)
    u, v = np.meshgrid(np.tan(np.radians(0.93 / 2)) * nodes, 0.5 / 62 * nodes)
    rays = np.column_stack([u.ravel(), v.ravel(), np.ones(u.size)])
    norm = np.linalg.norm(rays, axis=1)
    areas = np.outer(weights, weights).ravel() / norm**3
    yield from zip(rays / norm[:, None], OMEGA_SR * areas / areas.sum(), strict=True)


def source(energy_eV, ray, silicon, thickness_nm=10000):
    """One finite vacuum/Si/vacuum field, in photons/eV/sr/electron.

    Knulst p. 3000 and Uglov & Vukolov Appendix A, extended to a finite
    normal track by the #103 planar solve. The thick absorbing limit is the
    exit interface. A zero-thickness film cancels coherently.

    Validation: xray-cherenkov-knulst-2001
    """
    return coherency(energy_eV, ray, [np.array([0.0, 0.0, BETA])], [1.0], [(silicon, thickness_nm)])


def mirror(energy_eV, grazing_sine, mo, silicon, *, pairs=51, sigma_nm=0.76):
    """Mo/Si s,p power by Parratt recursion with Névot–Croce damping.

    Knulst thesis Table 4.1, Mo on top. Interpret the interfusion thickness
    as rms width at each interface. The last Si merges with the Si substrate.
    For one smooth period recover a single Mo film on Si.

    Validation: xray-cherenkov-knulst-2001
    """
    if pairs < 1:
        raise ValueError("the mirror must have at least one Mo/Si pair")
    k = 10 * energy_eV / HBARC_EV_ANG
    g = grazing_sine
    q_mo = np.sqrt(mo - 1 + g**2 + 0j)
    q_si = np.sqrt(silicon - 1 + g**2 + 0j)
    phase_mo = np.exp(2j * k * q_mo * 6.52 * (1 - 0.617))
    phase_si = np.exp(2j * k * q_si * 6.52 * 0.617)
    rough = -2 * (k * sigma_nm) ** 2
    top = np.exp(rough * g * q_mo)
    buried = np.exp(rough * q_mo * q_si)
    result = []
    for m, s in ((q_mo, q_si), (q_mo / mo, q_si / silicon)):
        f = buried * (m - s) / (m + s)
        vacuum = top * (g - m) / (g + m)
        r = phase_mo * f
        for _ in range(pairs - 1):
            r = phase_si * (r - f) / (1 - f * r)
            r = phase_mo * (r + f) / (1 + f * r)
        result.append(np.abs((vacuum + r) / (1 + vacuum * r)) ** 2)
    return tuple(result)


def scan(energy_eV, angles_deg, mo, silicon, targets, *, order=3):
    """Accepted and mirror-reflected densities per eV per electron, Figs. 2–4.

    The mirror scans across the observation plane (thesis Figs. 4.2–4.3).
    Rotate local rays into the beam frame about y. At the centre the radial
    field is s-polarized. Unit s,p reflectance preserves the incident density.

    Validation: xray-cherenkov-knulst-2001
    """
    alpha = np.radians(angles_deg)
    normals = np.column_stack([np.zeros_like(alpha), np.cos(alpha), np.sin(alpha)])
    spectra = {
        (view, name): (np.zeros(energy_eV.size), np.zeros((alpha.size, energy_eV.size)))
        for view in VIEWS
        for name in targets
    }
    for ray, sr in aperture(order):
        s = np.cross(ray, normals)
        s /= np.linalg.norm(s, axis=1)[:, None]
        p = np.cross(s, ray)
        rs, rp = mirror(energy_eV, (normals @ ray)[:, None], mo, silicon)
        for view in VIEWS:
            theta = np.radians(view)
            c, t = np.cos(theta), np.sin(theta)
            rotation = np.array([[c, 0, t], [0, 1, 0], [-t, 0, c]])
            for name, foil in targets.items():
                incident, reflected = spectra[view, name]
                tensor = sr * source(energy_eV, rotation @ ray, foil)
                incident += tensor.trace(axis1=1, axis2=2)
                for pol, power in ((s, rs), (p, rp)):
                    basis = pol @ rotation.T
                    reflected += power * np.einsum("ai,eij,aj->ae", basis, tensor, basis)
    return spectra


def transmission(energy_eV, silicon, zirconium):
    """Knulst p. 3000, 100 nm Si + 200 nm Zr on the diode at normal incidence.

    First-order Henke absorption only, no optional 150 nm test filter.
    Lossless films transmit unit intensity.

    Validation: xray-cherenkov-knulst-2001
    """
    optical_depth = energy_eV * (1000 * silicon.imag + 2000 * zirconium.imag) / HBARC_EV_ANG
    return np.exp(-optical_depth)


def plotted_gains(energy_eV):
    """Knulst thesis Fig. 4.6, solid curve in collected electrons per photon.

    Interpolate the log-log drawing, setting the unresolved tail to zero.
    Translate by ±0.5 eV to test sensitivity to the poorly resolved edge.
    This curve already includes both films. Zero shift recovers its vertices.

    Validation: xray-cherenkov-knulst-2001
    """
    e, gain = np.loadtxt(REFERENCE / "knulst_2004_fig4_6.csv", delimiter=",", skiprows=1).T
    return {
        name: np.exp(
            np.interp(
                np.log(energy_eV - shift), np.log(e), np.log(gain), left=-np.inf, right=-np.inf
            )
        )
        for name, shift in GAIN_SHIFTS_EV.items()
    }


def readout(photons, gain, *, beam_A=BEAM_A):
    """Current in A and photon equivalents per beam electron, thesis §4.1.4.

    Each bin contributes photons per beam electron times collected electrons
    per photon. At the quoted gain of five the equivalents equal the input
    photon count. Keep the same denominator for every response alternative.

    Validation: xray-cherenkov-knulst-2001
    """
    collected = photons @ gain
    return {"current_A": beam_A * collected, "equivalent": collected / GAIN_99}


def fold(reflected, energy_eV, widths, film, film_99, *, beam_A=BEAM_A):
    """Photons per electron and photocurrent magnitude in A, Knulst p. 3001.

    Use the AXUV-100 response of thesis §4.1.4, 3.7 eV per pair before
    losses, about 5 collected electrons per 99 eV photon including the filter.
    Assume a constant collection factor relative to the ideal filtered gain.
    A monochromatic 99 eV input returns its incident photon count in equivalents.

    Validation: xray-cherenkov-knulst-2001
    """
    photons = reflected * widths
    ideal = film * energy_eV / 3.7
    gain = ideal * (GAIN_99 / (film_99 * 99 / 3.7))
    return {
        "reflected": photons.sum(axis=-1),
        "transmitted": (photons * film).sum(axis=-1),
        "ideal_A": beam_A * (photons @ ideal),
        **readout(photons, gain, beam_A=beam_A),
    }


def compare(model):
    """Unweighted Fig. 4 comparison at the actual settings, in plotted units.

    Keep peak normalization, per-view least squares and a single pooled
    least-squares multiplier distinct. Never rescale a prediction in place.
    """
    result = {}
    numerator = denominator = 0.0
    for view in VIEWS:
        alpha, data, _, _ = measurements(view)
        pred = model[view]
        scale = (data @ pred) / (pred @ pred)
        numerator += data @ pred
        denominator += pred @ pred
        result[view] = {
            "peak_deg": alpha[pred.argmax()],
            "peak": pred.max(),
            "rms": np.sqrt(np.mean((data - pred) ** 2)),
            "shape_rms": np.sqrt(np.mean((data / data.max() - pred / pred.max()) ** 2)),
            "scale": scale,
            "scaled_rms": np.sqrt(np.mean((data - scale * pred) ** 2)),
        }
    result["common_scale"] = numerator / denominator
    for view in VIEWS:
        residual = measurements(view)[1] - result["common_scale"] * model[view]
        result[view]["common_rms"] = np.sqrt(np.mean(residual**2))
    result["shift_deg"] = result[10]["peak_deg"] - result[5]["peak_deg"]
    result["peak_ratio_10_over_5"] = result[10]["peak"] / result[5]["peak"]
    return result


def calculate(tables, modern, angles, *, refine=1, order=3):
    """Hold the entire apparatus fixed across the Si foil alternatives."""
    knots = np.concatenate([*(t[1][0] for t in tables.values()), modern[0], load_henke("Si")[0]])
    energy, widths = energy_grid(refine, knots=knots)
    models = foil_models(energy, tables, modern)
    silicon = models["henke"]
    mo = dielectric(tables, energy, 10.28, {"Mo": 1})
    zirconium = dielectric(tables, energy, 6.52, {"Zr": 1})
    film = transmission(energy, silicon, zirconium)
    ref = np.array([99.0])
    film_99 = transmission(
        ref, dielectric(tables, ref, 2.329, {"Si": 1}), dielectric(tables, ref, 6.52, {"Zr": 1})
    )[0]
    spectra = scan(energy, angles, mo, silicon, models, order=order)
    gains = plotted_gains(energy)
    signals = {}
    for key, (incident, reflected) in spectra.items():
        values = fold(reflected, energy, widths, film, film_99)
        values["incident"] = incident
        signals[key] = values
        view, name = key
        if name == "henke":
            for label, mask in (
                ("fig2_band", (energy >= 95) & (energy < 105)),
                ("below_edge", energy < 99.7),
            ):
                signals[view, label] = fold(reflected, energy, widths, film * mask, film_99)
            for label, gain in gains.items():
                signals[view, label] = readout(reflected * widths, gain)
    return energy, widths, film, film_99, models, signals


def mirror_check(tables, energy, widths, film, film_99, signals):
    """Check the four Fig. 2b curves independently of the measured squares.

    Compare the polarization mean at the published knots. Also apply each
    digitized profile as a scalar to the accepted beam over their common
    95.5–104 eV support. A constant unit profile preserves the photon count.

    Validation: xray-cherenkov-knulst-2001
    """
    result = {}
    mask = (energy >= 95.5) & (energy < 104)
    for angle, (e, power) in mirror_readings().items():
        mo = dielectric(tables, e, 10.28, {"Mo": 1})
        si = dielectric(tables, e, 2.329, {"Si": 1})
        rs, rp = mirror(e, np.sin(np.radians(angle)), mo, si)
        profile = np.interp(energy[mask], e, power)
        folded = {}
        for view in VIEWS:
            density = signals[view, "henke"]["incident"][mask]
            values = fold(density * profile, energy[mask], widths[mask], film[mask], film_99)
            folded[view] = values["equivalent"] * 1e7
        result[float(angle)] = {
            "knots": len(e),
            "rms_power": np.sqrt(np.mean(((rs + rp) / 2 - power) ** 2)),
            "digitized_peak_eV": e[power.argmax()],
            "digitized_peak_R": power.max(),
            "scalar_fold_1e7": folded,
        }
    ref = np.array([96.72])
    rs, rp = mirror(
        ref,
        np.sin(np.radians(88.5)),
        dielectric(tables, ref, 10.28, {"Mo": 1}),
        dielectric(tables, ref, 2.329, {"Si": 1}),
    )
    result[88.5]["R_96.72_eV"] = (rs[0] + rp[0]) / 2
    return result


def report(output, tables, modern, *, refine=False):
    """Write the absolute signal chain, sensitivity scans and unweighted comparisons."""
    angles = np.arange(60, 88.51, 0.25)
    energy, widths, film, film_99, models, signals = calculate(tables, modern, angles)
    cases = [*models, "fig2_band", "below_edge", *GAIN_SHIFTS_EV]
    points = measurements(5)[0]
    positions = np.searchsorted(angles, points)
    counts = {
        name: {v: signals[v, name]["equivalent"][positions] * 1e7 for v in VIEWS} for name in cases
    }
    fits = {name: compare(values) for name, values in counts.items()}
    paper = {v: measurements(v)[3] for v in VIEWS}
    measured = {v: measurements(v)[1] for v in VIEWS}
    summary = {
        "gamma": GAMMA,
        "beta": BETA,
        "solid_angle_sr": OMEGA_SR,
        "beam_A": BEAM_A,
        "transmission_99_eV": film_99,
        "ideal_pairs_99_eV": 99 * film_99 / 3.7,
        "mirror": mirror_check(tables, energy, widths, film, film_99, signals),
        "measured": {
            v: {"peak_deg": points[m.argmax()], "peak": m.max()} for v, m in measured.items()
        },
        "measured_shift_deg": points[measured[10].argmax()] - points[measured[5].argmax()],
        "measured_ratio_10_over_5": measured[10].max() / measured[5].max(),
        "paper": compare(paper),
        "paper_scale": PAPER_SCALE,
        "paper_dashed_rms": {
            v: np.sqrt(np.mean((PAPER_SCALE[v] * paper[v] - measured[v]) ** 2)) for v in VIEWS
        },
        "comparison": fits,
    }
    spectra = {
        "energy_eV": energy,
        "width_eV": widths,
        "transmission": film,
        "gain": GAIN_99 * energy * film / (99 * film_99),
        **plotted_gains(energy),
    }
    for view in VIEWS:
        _, data, bars, circles = measurements(view)
        nominal = signals[view, "henke"]
        peaks = fits["henke"][view]
        values = nominal["equivalent"]
        peaks["model_peak_to_88.5_deg"] = angles[values.argmax()]
        peaks["current_at_sampled_peak_pA"] = nominal["current_A"][positions].max() * 1e12
        peaks["rms_to_paper_circles"] = np.sqrt(np.mean((circles - counts["henke"][view]) ** 2))
        for name in models:
            incident = signals[view, name]["incident"]
            spectra[f"{name}_{view}deg_per_eV"] = incident
            fits[name][view]["source_peak_eV"] = energy[incident.argmax()]
        _save(
            output / f"points-{view}.csv",
            {
                "mirror_deg": points,
                "measured": data,
                "half_bar": bars,
                "paper": circles,
                "paper_dashed": PAPER_SCALE[view] * circles,
                **{k: c[view] for k, c in counts.items()},
                "shared_fit": fits["henke"]["common_scale"] * counts["henke"][view],
                "separate_fit": peaks["scale"] * counts["henke"][view],
            },
        )
        _save(
            output / f"scan-{view}.csv",
            {
                "mirror_deg": angles,
                **{k: value for k, value in nominal.items() if k != "incident"},
                **{name: signals[view, name]["equivalent"] for name in cases[1:]},
            },
        )
    _save(output / "spectra.csv", spectra)
    if refine:
        fine = calculate(tables, modern, points, refine=2, order=5)[-1]
        summary["refinement_max_abs_1e7"] = {
            name: {
                v: np.max(np.abs(1e7 * fine[v, name]["equivalent"] - counts[name][v]))
                for v in VIEWS
            }
            for name in cases
        }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return angles, signals, summary


def plot(path, angles, signals):
    """Fixed predictions in Fig. 4 units and shapes relative to each sampled peak."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    ink, blue, rust = "#182433", "#00699c", "#b54c20"
    fig = Figure(figsize=(10.4, 6.8), layout="constrained")
    panels = fig.subplots(2, 2, sharex=True)
    for col, view in enumerate(VIEWS):
        x, data, bar, circles = measurements(view)
        top, shape = panels[:, col]
        top.set_title(f"{view}° observation", loc="left", weight="bold", color=ink)
        top.set_ylim((-3, 27) if view == 5 else (-1.5, 8.5))
        shape.set(ylim=(-0.31, 1.24), xlabel="Mirror grazing angle (degrees)")
        for ax, scale in ((top, 1), (shape, data.max())):
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e2e8ed", lw=0.8)
            ax.axhline(0, lw=0.7, color="#86949f")
            ax.axvspan(80, 83, color="#eff2f5", lw=0)
            ax.set(xticks=np.arange(60, 81, 4), xlim=(82.5, 59.5))
            ax.errorbar(
                x,
                data / scale,
                bar / scale,
                fmt="s",
                lw=1,
                ms=4,
                capsize=2,
                color=ink,
                label="Measured",
                zorder=4,
            )
        top.plot(
            x,
            circles,
            "o",
            color="#697c87",
            markerfacecolor="white",
            ms=5.5,
            mew=1.3,
            label="Paper calculation",
            zorder=3,
        )
        for name, color, style, label in (
            ("henke", blue, "-", "Historical Si"),
            ("cxro", rust, "--", "Updated Si"),
        ):
            y = 1e7 * signals[view, name]["equivalent"]
            top.plot(angles, y, color=color, ls=style, lw=2, label=label)
            shape.plot(angles, y / y[np.searchsorted(angles, x)].max(), color=color, ls=style, lw=2)
        top.plot(
            angles,
            1e7 * signals[view, "gain_fig4_6"]["equivalent"],
            color="#7d4192",
            ls=":",
            lw=2.3,
            label="Historical Si, thesis gain",
        )
    panels[0, 0].set_ylabel("Signal per electron\n(10⁻⁷ photon equivalents)")
    panels[1, 0].set_ylabel("Fraction of sampled peak")
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncols=5, columnspacing=1.4, frameon=False
    )
    with rc_context({"svg.hashsalt": "knulst-2001"}):
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={"Date": None})
    path.write_text(svg.getvalue().replace(" \n", "\n"), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("scratch/knulst-2001"))
    parser.add_argument("--tables", type=Path, default=Path("scratch/knulst-2001/tables"))
    parser.add_argument("--download", action="store_true", help="Fetch missing hash-pinned factors")
    parser.add_argument(
        "--refine", action="store_true", help="Check energy and angular convergence"
    )
    args = parser.parse_args()
    tables, modern = load_factors(args.tables, download=args.download)
    args.output.mkdir(parents=True, exist_ok=True)
    angles, signals, summary = report(args.output, tables, modern, refine=args.refine)
    plot(args.output / "knulst-2001.svg", angles, signals)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
