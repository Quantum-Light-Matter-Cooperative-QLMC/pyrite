"""Report-only #440 comparisons of existing models. Run as a module from the repo root.

Validation: high-energy-full-track, finite-foil-soft-radiation
"""

import argparse
import json
import re
from io import BytesIO
from pathlib import Path

import numpy as np

from checks.mev_full_track.compare import (
    HIGH_CASES,
    REFERENCE,
    TARGETS,
    _egs_arrays,
    _geant4_arrays,
)
from pyrite._util.hashing import file_sha256
from pyrite.montecarlo.transport.hard_radiative import (
    _partition_cells,
    _seltzer_berger_partition,
    build_radiative_partition,
    hard_radiative_photon_at_energy,
)
from pyrite.validation.brem_sources import load_seltzer_berger
from pyrite.xsgen._run import run_program
from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
from pyrite.xsgen.sbethe.deck import SbetheDeck
from pyrite.xsgen.sbethe.parse import parse_stopping
from pyrite.xsgen.sources import resolve_source
from pyrite.xsgen.toolchain import build

# NIST ESTAR text interface, collision MeV cm²/g at 300 and 1000 MeV.
ESTAR = {"Si": {300: 2.006, 1000: 2.099}, "W": {300: 1.498, 1000: 1.576}}
ESTAR_DELTA = {"Si": {300: 8.325, 1000: 10.72}, "W": {300: 7.433, 1000: 9.771}}


def scaled(p):
    return np.interp(FRACTIONS, p.photon_grid_eV / p.incident_energy_eV, p.scaled_sdcs_mb)


def switch(table, sb, plasma, length):
    """Compare the two sides at equal reduced energy, using a 1 keV cut."""
    report = {}
    for name, wp, x0 in (
        ("vacuum", 0, None),
        ("dielectric", plasma, None),
        ("joint", plasma, length),
    ):
        low, high = [
            build_radiative_partition(
                table,
                t,
                1e3,
                plasma_energy_eV=wp,
                seltzer_berger=sb,
                radiation_length_ang=x0 if t > 1e8 else None,
            )
            for t in (1e8, np.nextafter(1e8, np.inf))
        ]

        # The last directly tabulated BremsLib node in the extension is 0.95.
        tip_low, tip_high = [
            build_radiative_partition(
                table,
                t,
                0.95 * t,
                plasma_energy_eV=wp,
                seltzer_berger=sb,
                radiation_length_ang=x0 if t > 1e8 else None,
            ).hard_stopping_cs_eV_cm2
            for t in (low.incident_energy_eV, high.incident_energy_eV)
        ]
        report[name] = dict(
            tip_change_over_low_total=(tip_high - tip_low) / low.total_stopping_cs_eV_cm2,
            hard_rate_ratio=high.hard_rate_cs_cm2 / low.hard_rate_cs_cm2,
            soft_stopping_ratio=high.soft_stopping_cs_eV_cm2 / low.soft_stopping_cs_eV_cm2,
            total_stopping_ratio=high.total_stopping_cs_eV_cm2 / low.total_stopping_cs_eV_cm2,
            scaled_sdcs_ratios=(scaled(high) / scaled(low)).tolist(),
        )
    return report


def quiet_losses(raw, case, index, energy):
    """Reapply the no-recorded-photon selection separately within each shard."""
    losses = {"pyrite": [], "egsnrc": []}
    for j in range(10):
        _, exit_egs, _, emitters_egs, _ = _egs_arrays(
            raw / f"{case}_{j}.log.gz", case, 101 + index + 4 * j, brems="NIST"
        )
        with np.load(raw / f"{case}_highenergy-flight_{j}.npz") as shard:
            meta = json.loads(str(shard["meta"]))
            if (meta["case"], meta["first_batch"], meta["transport_core"]) != (
                case,
                200 * j,
                "highenergy-flight",
            ):
                raise ValueError(f"wrong flight shard {case} {j}")
            for code, exits, ids in (
                ("pyrite", shard["E_exit_eV"], shard["photon_primary"]),
                ("egsnrc", exit_egs, emitters_egs),
            ):
                if (
                    exits.shape != (10000,)
                    or not np.issubdtype(ids.dtype, np.integer)
                    or np.any((ids < 0) | (ids >= 10000))
                    or not np.all(np.isfinite(exits))
                ):
                    raise ValueError(f"invalid primary range {case} {j}")
                mask = np.bincount(ids.astype(np.int64), minlength=10000) == 0
                losses[code].append((energy * 1e6 - exits[mask]) / 1e3)
    return {
        code: dict(count=sum(map(len, parts)), median_keV=float(np.median(np.concatenate(parts))))
        for code, parts in losses.items()
    }


def stopping(raw):
    controls = {r["case"]: r for r in json.loads((REFERENCE / "geant4_sb_only.json").read_text())}
    decks = {}
    records = {}
    for i, (case, (target, energy)) in enumerate(HIGH_CASES.items()):
        element, rho, _, cm = TARGETS[target]
        if element not in decks:
            decks[element] = _stopping_deck(element, rho, 173.0 if element == "Si" else 727.0)
        table, logs = decks[element]
        # Both beam energies are nodes on the original electron grid.
        (node,) = np.flatnonzero(table.energy_ev == energy * 1e6)
        (terms,) = logs[logs[:, 0] == energy * 1e6]
        thickness_ang = cm * 1e8
        ref = controls[case]
        records[case] = dict(
            **quiet_losses(raw, case, i, energy),
            geant4=dict(
                count=ref["no_emission_primaries"],
                median_keV=ref["no_emission_median_loss_eV"] / 1e3,
            ),
            estar_keV=ESTAR[element][energy] * rho * cm * 1e3,
            corrected_keV=table.stopping_ev_per_angstrom[node] * thickness_ang / 1e3,
            no_shell_keV=table.stopping_no_shell_ev_per_angstrom[node] * thickness_ang / 1e3,
            shell_per_electron=terms[4],
            sbethe_delta=2 * terms[5],
            estar_delta=ESTAR_DELTA[element][energy],
        )
    return records


# E146 hep-ex/9703016v1, Figs. 11(e,f), 12(b), 13(b). Each pair of windows
# has equal log width. See README for vector marker extraction and baselines.
WINDOWS = ((1, 20, 5), (10, 20, 5), (25, 43, 10))


def e146_shapes(source):
    """Read marker coordinates as text only. Each panel has a linear y axis.

    The plotting program draws some points twice in 11(f). Use one height
    per bin, verify horizontal registration and exclude the clipped low end.
    """
    digests = {
        11: "e0b05dcea3f16587c409c8d2ebfc981ba5c3259189fbcf47c3bd935114e51874",
        12: "e95de018fc00b2f67fcb1599f79c23fa657efc7bc783a2da6caf03b952a9c576",
        13: "a143e283c64caa8c546816dbfdcc2351051896e093a6b20b2ca71bd83b890a77",
    }
    figures = {}
    for number, digest in digests.items():
        path = source / f"fig{number}.ps"
        if file_sha256(path) != digest:
            raise ValueError(f"unexpected E146 source {path}")
        figures[number] = " ".join(path.read_text(encoding="ascii").split())
    result = {}
    for number, panel, x0, y0, width in (
        (11, "fig11e", 1179, 204, 726),
        (11, "fig11f", 1928, 204, 725),
        (12, "fig12b", 1123, 721, 839),
        (13, "fig13b", 1123, 721, 839),
    ):
        plot = figures[number].split(f"{x0} {y0} C ")[1].split(" NC ")[0]
        bins = {}
        for x, y in re.findall(r"(\d+) (\d+) m20", plot):
            position = (int(x) - x0) * 85 / width - 0.5
            index = round(position)
            height = int(y) - y0
            if abs(position - index) > 0.15 or bins.setdefault(index, height) != height:
                raise ValueError(f"ambiguous E146 marker in {panel}")
        ratios = []
        for a, b, n in WINDOWS if number == 11 else WINDOWS[:2]:
            if panel == "fig11f" and a == 1:
                ratios.append(None)
            else:
                ratios.append(
                    sum(bins[a + i] for i in range(n)) / sum(bins[b + i] for i in range(n))
                )
        result[panel] = ratios
    return result


def gold(table, sb, source):
    rows = json.loads((REFERENCE / "finite_foil.json").read_text())
    foil = next(
        r for r in rows if r["material"] == "Au" and r["angular_radius_over_inverse_gamma"] == 80
    )
    result = e146_shapes(source)
    edges = 2e5 * 10 ** (np.arange(54) / 25)
    for name, wp, length in (
        ("vacuum", 0, None),
        ("dielectric", foil["plasma_eV"], None),
        ("joint", foil["plasma_eV"], 3.344e7),
    ):

        def rate(cut, wp=wp, length=length):
            return build_radiative_partition(
                table,
                foil["kinetic_eV"],
                edges[cut],
                seltzer_berger=sb,
                plasma_energy_eV=wp,
                radiation_length_ang=length,
            ).hard_rate_cs_cm2

        result[name] = [(rate(a) - rate(a + n)) / (rate(b) - rate(b + n)) for a, b, n in WINDOWS]
    for j, depth in enumerate(foil["thickness_um"]):
        total = np.asarray(foil["per_log_eV"]["mean"])[:, j, foil["components"].index("total")]
        centers = np.sqrt(edges[:25] * edges[1:26])
        spectrum = np.interp(np.log(centers), np.log(foil["energy_eV"]), total)
        result[f"foil_{depth}um"] = [
            spectrum[a : a + n].sum() / spectrum[b : b + n].sum() for a, b, n in WINDOWS[:2]
        ]
    return result


FRACTIONS = (0.001, 0.5, 0.9, 0.99, 1.0)


def _moments(p):
    return [p.hard_rate_cs_cm2, p.soft_stopping_cs_eV_cm2, p.total_stopping_cs_eV_cm2]


def handoff(table, sb, plasma, length):
    """Sample the actual selector in eV, including both neighboring FP64 inputs.

    Validation: seltzer-berger-partition, high-energy-brem-angular
    """
    rows = []
    for t in (np.nextafter(1e8, 0), 1e8, np.nextafter(1e8, np.inf), 1.01e8):
        selected = build_radiative_partition(
            table,
            t,
            1e3,
            plasma_energy_eV=plasma,
            seltzer_berger=sb,
            radiation_length_ang=length if t > 1e8 else None,
        )
        angles = []
        for x in (0.001, 0.5, 0.99):
            photon = hard_radiative_photon_at_energy(
                selected.table, t, x * t, np.array([0.0, 0.0, 1.0]), 0.5, 0.0, schiff_angles=True
            )
            angles.append(float(np.arccos(photon.direction[2])))
        rows.append(dict(energy_eV=t, moments=_moments(selected), median_rad=angles))
    return rows


def overlap(table, sb):
    """Vacuum comparison at fixed T. Force the upper source only for diagnostics.

    Re-grid both spectra on the same k/T knots to test photon interpolation.
    Their original grids determine the primary ratios.
    Validation: seltzer-berger-partition
    """
    records = {}
    for mev in (30, 50, 80, 90, 99, 100):
        t = mev * 1e6
        low = build_radiative_partition(table, t, 1e3)
        high = _seltzer_berger_partition(sb, table, t, 1e3, 0, None)
        grid = np.union1d(t * sb.kappa, [1e3, 0.95 * t])
        low_common = _partition_cells(
            table, t, 1e3, 0, grid, np.interp(grid, low.photon_grid_eV, low.scaled_sdcs_mb)
        )

        records[mev] = dict(
            moment_ratios=(np.divide(_moments(high), _moments(low))).tolist(),
            common_grid_ratios=(np.divide(_moments(high), _moments(low_common))).tolist(),
            shape_ratios=(scaled(high) / scaled(low)).tolist(),
        )
    return records


def _stopping_deck(element, rho, excitation):
    source = resolve_source("sbethe")
    deck = SbetheDeck(
        name=element,
        composition={14 if element == "Si" else 74: 1.0},
        density_g_cm3=rho,
        mean_excitation_eV=excitation,
    )
    run = run_program(
        build(source, "sbethe"),
        data_dirs=source.data_dirs,
        stdin_text=deck.render(),
        outputs=("stp.dat", "stplogb.dat"),
    )
    return parse_stopping(run.outputs["stp.dat"]), np.loadtxt(BytesIO(run.outputs["stplogb.dat"]))


def stopping_controls(element, rho, mass, cm, table, sb, plasma, length):
    """One-factor launch sensitivities, in keV through the specified normal depth.

    SBETHE BETHE and stplogb.dat subtract C/Z and delta/2 with the same
    coefficient. Recover it from the printed loss divided by its stopping log.
    Equal density terms leave the loss unchanged. Subcut losses vanish at zero depth.
    Validation: sbethe-corrected-stopping, seltzer-berger-partition
    """
    excitation = 173.0 if element == "Si" else 727.0
    base, logs = _stopping_deck(element, rho, excitation)
    matched, _ = _stopping_deck(element, 2.33, excitation) if element == "Si" else (base, logs)
    shifted, _ = _stopping_deck(element, rho, excitation * 1.01)
    rows = {}
    for mev in (300, 1000):
        t = mev * 1e6
        (i,) = np.flatnonzero(base.energy_ev == t)
        (terms,) = logs[logs[:, 0] == t]
        scale = cm * 1e5
        loss = base.stopping_ev_per_angstrom[i] * scale
        coefficient = loss / (terms[2] + terms[3] - terms[4] - terms[5] + terms[6] + terms[7])

        def soft(cut, wp, x0, energy=t):
            return (
                build_radiative_partition(
                    table,
                    energy,
                    cut,
                    plasma_energy_eV=wp,
                    seltzer_berger=sb,
                    radiation_length_ang=x0,
                ).soft_stopping_cs_eV_cm2
                * rho
                * cm
                * 6.02214076e23
                / mass
                / 1e3
            )

        rows[mev] = dict(
            corrected=loss,
            remove_shell_shift=coefficient * terms[4],
            remove_density_shift=coefficient * terms[5],
            estar_delta_shift=coefficient * (terms[5] - ESTAR_DELTA[element][mev] / 2),
            matched_density_loss=matched.stopping_ev_per_angstrom[i] * scale,
            excitation_plus_1pct_shift=shifted.stopping_ev_per_angstrom[i] * scale - loss,
            vacuum_subcut=[soft(c, 0, None) for c in (990.0, 1000.0, 10000.0)],
            joint_subcut=[soft(c, plasma, length) for c in (990.0, 1000.0, 10000.0)],
        )
    return rows


def diagnostics():
    tables = load_bremsstrahlung_tables(["W", "Si"])
    sb = load_seltzer_berger()
    report = {}
    for element, rho, mass, cm in TARGETS.values():
        table = tables[element]
        plasma = 28.816 * np.sqrt(rho * table.atomic_number / mass)
        length = {"W": 3.504e7, "Si": 9.37e8}[element]
        report[element] = dict(
            bremslib=table.key,
            overlap=overlap(table, sb),
            handoff=handoff(table, sb, plasma, length),
            stopping_keV=stopping_controls(element, rho, mass, cm, table, sb, plasma, length),
        )
    return report


def matched_controls(raw):
    """Geant4 with eBrem and direct pairs off, EGSnrc NIST with two AP settings.

    Use zero-emission histories, so soft radiative energy remains in EGSnrc.
    Validation: sbethe-corrected-stopping
    """
    rows = {}
    for index, (case, (target, energy)) in enumerate(HIGH_CASES.items()):
        density = 19.3 if target == "w" else 2.330
        _, exits, _, ids, _ = _geant4_arrays(raw / f"{case}.log.gz")
        if len(ids) or exits.size != 100000:
            raise ValueError(f"expected 100000 nonradiating Geant4 primaries for {case}")
        log = (raw / f"{case}.txt").read_text()
        process = np.array(
            [line.split() for line in re.findall(r"^STOP2065 (.+)$", log, re.MULTILINE)], float
        )
        if (
            process.shape != (6, 4)
            or not np.array_equal(process[:, 0], np.repeat([np.nextafter(energy, 0), energy], 3))
            or not np.allclose(process[:, 1], [990.0, 1000.0, 10000.0] * 2)
            or not np.all(process[:, 2:] > 0)
            or not np.allclose(process[:, 2], process[0, 2], rtol=1e-10)
            or not np.allclose(process[:3, 3], process[3:, 3], rtol=1e-10)
        ):
            raise ValueError(f"unexpected process readback for {case}")
        rows[case] = dict(
            density_g_cm3=density,
            penioni_keV=process[0, 2],
            penbrem_keV=process[:3, 3].tolist(),
            discrete_off_median_keV=float(np.median((energy * 1e6 - exits) / 1e3)),
        )
        for arm, cut in enumerate((1, 10)):
            path = raw / f"e{4 * arm + index}.log.gz"
            _, exits, _, ids, _ = _egs_arrays(
                path, case, 101 + index, brems="NIST", density=density, cut_MeV=cut * 1e-3
            )
            losses = (energy * 1e6 - exits[np.bincount(ids, minlength=10000) == 0]) / 1e3
            rows[case][f"egs_{cut}keV"] = dict(
                count=losses.size, median_keV=float(np.median(losses))
            )
    return rows


def summed_energy(intensity):
    """Independent Poisson photon counts on a uniform energy lattice.

    Anthony et al. Sec. V, Monte Carlo (hep-ex/9703016), sum before
    smearing. For rates v_j per primary use the compound Poisson PGF
    exp(sum v_j (z**j - 1)). With no photons all mass is at zero.
    Pad to 16 band widths so wrapping needs at least 17 photons.
    Validation: e146-response
    """
    if np.any(intensity < 0) or intensity.sum() > 1:
        raise ValueError("expected nonnegative rates totaling at most one")
    n = 16 * len(intensity)
    transform = np.fft.rfft(intensity, n=n)
    return np.fft.irfft(np.exp(transform - intensity.sum()), n=n)[: len(intensity)]


def _response(energy, gain=1.0, light_keV=30.0):
    """Gaussian photoelectron limit and E146 log-bin smoothing, Secs. III–V.

    Conditional variance is light_keV times the deposited keV. For vanishing
    variance the distribution concentrates at the deposited energy.
    Validation: e146-response
    """
    from scipy.special import ndtr

    edges = 200 * 10 ** (np.arange(55) / 25)
    centers = np.sqrt(edges[1:] * edges[:-1])
    sigma = np.sqrt(energy * light_keV)
    counts = np.diff(ndtr((edges[:, None] / gain - energy) / sigma), axis=0)
    w = 0.25 * np.clip(np.log10(5000 / centers[1:-1]), 0, 1)
    counts[1:-1] += w[:, None] * (counts[:-2] - 2 * counts[1:-1] + counts[2:])
    return np.array([counts[i : i + n].sum(axis=0) for a, b, n in WINDOWS for i in (a, b)])


def _foil_counts(
    record,
    response,
    energy,
    mu_au,
    window,
    veto_per_um,
    *,
    component="total",
    path=0.5,
    pileup=True,
):
    """Response per incident electron at each depth, using a fixed escape path.

    E146 Sec. V counts interacting photons as lost. Apply narrow-beam
    transmission to the coherent yield as a sensitivity test only. At zero
    path the Au factor is one. Validation: e146-response
    """
    data = np.asarray(record["per_log_eV"]["mean"])[:, :, record["components"].index(component)]
    rates = []
    step = energy[1] - energy[0]
    for depth, values in zip(record["thickness_um"], data.T, strict=True):
        spectrum = np.interp(np.log(energy * 1e3), np.log(record["energy_eV"]), values)
        intensity = spectrum * step / energy * window * np.exp(-mu_au * depth * path * 1e-3)
        intensity[energy < 10] = 0
        if pileup:
            intensity = summed_energy(np.r_[0.0, intensity])[1:] * np.exp(-depth * veto_per_um)
        rates.append((response @ intensity).reshape(3, 2))
    return np.array(rates)


def _ratios(counts):
    # E146 subtracts spectra before forming ratios. Both are per incident electron.
    spectra = np.concatenate((counts, [counts[7] - counts[4]]))
    return spectra[:, :, 0] / spectra[:, :, 1]


def _ratio_se(values):
    """Delete one independent seed at a time, keeping all depths paired."""
    n = len(values)
    total = values.sum(axis=0)
    jack = np.stack([_ratios((total - v) / (n - 1)) for v in values])
    # Delete-one variance is (n - 1) times the population variance of the ratios.
    return np.sqrt((n - 1) * jack.var(axis=0))


def blank_windows(source):
    """Read E146 Fig. 4(b) step heights, without executing PostScript.

    The 885-unit vertical span represents 0.3 counts per thousand per
    logarithmic energy. Integrate over a bin before adding to the fold.
    A common additive spectrum cancels in the per-primary subtraction.
    Validation: e146-response
    """
    path = source / "fig4.ps"
    if file_sha256(path) != "bfd68fafd7780869402ca7a9f0916ecf2e795cb30e048ee63dec95ff4bd3d90e":
        raise ValueError("unexpected E146 blank source")
    text = " ".join(path.read_text(encoding="ascii").split())
    panel = text.split("839 885 1123 721 C 1123 721 m ")[1].split(" s NC")[0]
    spectra = []
    for curve in panel.split(" s [12 12] 0 sd 1123 721 m "):
        height = 0
        bins = []
        for step, axis in re.findall(r"(-?\d+) ([XY])", curve):
            if axis == "Y":
                height += int(step)
            else:
                bins.extend([height] * round(int(step) * 85 / 839))
        if len(bins) != 85 or min(bins) < 0 or height != 0:
            raise ValueError("incomplete blank histogram")
        rates = np.asarray(bins) * 0.3 / 885 / 1000 * np.log(10) / 25
        spectra.append([[rates[i : i + n].sum() for i in (a, b)] for a, b, n in WINDOWS])
    return np.array(spectra)


def foil_report(raw, source, step=2.0):
    """Report sensitivity of the three E146 windows, with replicate SE."""
    from pyrite.materials.attenuation import linear_attenuation_inv_mm

    energy = np.arange(step, 40000 + step, step)
    mu = linear_attenuation_inv_mm("gold", energy * 1000)
    window = np.exp(-0.64 * linear_attenuation_inv_mm("aluminum", energy * 1000))
    sb = load_seltzer_berger()
    table = load_bremsstrahlung_tables(["Au"])["Au"]
    response = _response(energy)
    blank, corrected = blank_windows(source)
    report = dict(blank=blank.tolist(), corrected_blank=corrected.tolist())
    depths = [3.0, 3.8, 4.6, 22.54, 23.0, 23.46, 196.0, 200.0, 204.0]
    for group, radius in enumerate((22, 3.13, 80)):
        paths = [raw / f"foil{4 * group + j}.json" for j in (0, 2)]
        paths += [raw / f"extra{2 * group + j}.json" for j in range(2)]
        records = [json.loads(path.read_text()) for path in paths]
        for j, r in enumerate(records):
            if (
                r["kinetic_eV"],
                r["material"],
                r["thickness_um"],
                r["seed"],
                r["angular_radius_over_inverse_gamma"],
                r["histories"],
                r["angular_nodes"],
                r["energy_limits_eV"],
            ) != (8e9, "Au", depths, 20650 + 2 * j, radius, 128, 128, [1e4, 4e7]) or len(
                r["energy_eV"]
            ) != 56:
                raise ValueError("wrong foil geometry, quadrature or seed")
        first = records[0]
        high = build_radiative_partition(
            table,
            8e9,
            4e7,
            seltzer_berger=sb,
            plasma_energy_eV=first["plasma_eV"],
            radiation_length_ang=3.344e7,
        )
        veto = high.hard_rate_cs_cm2 * 19.32 * 6.02214076e23 / 196.96657 * 1e-4

        def fold(matrix=response, tail=veto, runs=records, **options):
            return np.stack(
                [_foil_counts(r, matrix, energy, mu, window, tail, **options) for r in runs]
            )

        values = fold() + blank
        mean = values.mean(axis=0)
        row = report[str(radius)] = dict(
            ratios=_ratios(mean).tolist(),
            se=_ratio_se(values).tolist(),
            counts=mean.tolist(),
        )
        if group == 0:
            row["controls"] = {
                key: _ratios(fold(**kwargs).mean(axis=0) + blank)[[1, 4, 7, 9]].tolist()
                for key, kwargs in (
                    ("exit", dict(path=0)),
                    ("entry", dict(path=1)),
                    ("single", dict(pileup=False)),
                    ("no_veto", dict(tail=0)),
                    ("scattering", dict(component="scattering")),
                    ("gain_low", dict(matrix=_response(energy, 0.9))),
                    ("gain_high", dict(matrix=_response(energy, 1.1))),
                    ("double_variance", dict(matrix=_response(energy, light_keV=60))),
                )
            }
            row["controls"]["no_blank"] = _ratios(mean - blank)[[1, 4, 7, 9]].tolist()
            row["controls"]["corrected_blank"] = _ratios(mean - blank + corrected)[
                [1, 4, 7, 9]
            ].tolist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?")
    parser.add_argument("e146", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnostics", action="store_true")
    mode.add_argument("--matched", action="store_true")
    mode.add_argument("--foil", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.diagnostics:
        report = diagnostics()
    elif args.raw is None:
        parser.error("provide raw or --diagnostics")
    elif args.matched:
        report = matched_controls(args.raw)
    elif args.e146 is None:
        parser.error("provide the e146 directory")
    elif args.foil:
        report = foil_report(args.raw, args.e146)
    else:
        report = original_report(args.raw, args.e146)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def original_report(raw, source):
    tables = load_bremsstrahlung_tables(["W", "Si", "Au"])
    sb = load_seltzer_berger()
    jumps = {}
    for element, rho, mass, _ in TARGETS.values():
        plasma = 28.816 * np.sqrt(rho * tables[element].atomic_number / mass)
        jumps[element] = switch(tables[element], sb, plasma, {"Si": 9.37e8, "W": 3.504e7}[element])
    return dict(switch=jumps, stopping=stopping(raw), gold=gold(tables["Au"], sb, source))


if __name__ == "__main__":
    main()
