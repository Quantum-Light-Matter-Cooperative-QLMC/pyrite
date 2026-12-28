"""Reference spectra and measured L-line ratios for #196 (CPU, report only).

    pixi run --locked python checks/relaxation_references.py scratch/reference

See the characteristic-radiation validation record for sources and downloads.
Exit 2 for absent external tables, 1 for bad data. A report is not a pass.

Validation: characteristic-radiation
"""

import argparse
from pathlib import Path

import numpy as np
import xraydb
from tabulate import tabulate

from pyrite._util.hashing import file_sha256
from pyrite.datasets import DatasetNotFoundError
from pyrite.montecarlo.eadl_relaxation import _branching_scales
from pyrite.montecarlo.spectrum.characteristic import load_characteristic_cross_sections
from pyrite.montecarlo.spectrum.ionization_systematic import _line_production_cm2

FILES = {
    "pdrelax.p11": "5f1c6de6bf63b817981ddc565f7393eaac9daf820698f431b8fb3483a93e120c",
    "Cu_spectrum_diagram.txt": "5f93b33514c7b9ead916516ed97b82d761c4e4579e124f9b93551dc5866777b3",
    "Cu_spectrum_auger.txt": "f65076329b2df83400446b85c0e6cd9101b1a1ce784b055b6b49a5907e568862",
}
CUTOFF_EV = 50.0
KLM = ("K", "L1", "L2", "L3", "M1", "M2", "M3", "M4", "M5")
# Active parents in pdrelax.p11 above 50 eV. Outer daughters are terminal
# for the K/L/M photon counts. Si has no active M subshell.
CASES = {"Si": (14, KLM[:4]), "Cu": (29, KLM[:7]), "Au": (79, KLM)}
CU_ORBITALS = ("1s", "2s", "2p", "3s", "3p")
BANDS = ("K", "L", "M", "Ka", "2p-3d", "2p-3s", "Mg")


def _bands(parent, final):
    """Shell totals and transition subsets, on either source's labels."""
    p = parent in ("L2", "L3", "2p")
    return np.array(
        [
            parent in ("K", "1s"),
            parent[0] in ("L", "2"),
            parent[0] in ("M", "3"),
            parent in ("K", "1s") and final in ("L2", "L3", "2p"),
            p and final in ("M4", "M5", "3d"),
            p and final in ("M1", "3s"),
            parent == "M3" and final == "N5",
        ],
        dtype=float,
    )


def reference_spectrum(parents, events):
    """Photons per hole from independent single-hole branches, energies in eV.

    Condition on the first decay. A branch contributes its own photon plus
    the expected spectrum of each daughter (twice for a repeated shell).
    No active daughters gives direct emission. The grouped Cu data allow
    same-orbital returns, so solve the balance rather than sorting shells.
    """
    n = len(parents)
    mass = np.zeros(n)
    daughters = np.zeros((n, n))
    photons = np.zeros((n, len(BANDS)))
    for parent, holes, probability, energy in events:
        if parent not in parents:
            continue
        if not 0 <= probability <= 1 or len(holes) not in (1, 2) or not np.isfinite(energy):
            raise ValueError(f"invalid reference branch for {parent}")
        i = parents.index(parent)
        mass[i] += probability
        for hole in holes:
            if hole in parents:
                daughters[i, parents.index(hole)] += probability
        if len(holes) == 1 and energy > CUTOFF_EV:
            photons[i] += probability * _bands(parent, holes[0])
    # Both sources print six significant digits. Normalize only roundoff.
    if not np.allclose(mass, 1.0, rtol=0, atol=1e-5):
        raise ValueError(f"incomplete reference branches for {parents}: {mass}")
    return np.linalg.solve(np.diag(mass) - daughters, photons)


def _pdrelax(path):
    """PENELOPE RELAXW fields Z, IS0, IS1, IS2, probability, energy (eV)."""
    entries = {z: [] for z, _ in CASES.values()}
    # Shell 30 ('free') and N or higher shells cannot feed K/L/M.
    labels = {**dict(enumerate(KLM, 1)), 14: "N5"}  # M gamma ends at N5
    with path.open(encoding="ascii") as stream:
        next(stream)
        for line in stream:
            z, initial, first, second, probability, energy, *_ = line.split()
            if int(z) not in entries or int(initial) > len(KLM):
                continue
            holes = tuple(labels.get(i, "outer") for i in (int(first), int(second)) if i)
            entries[int(z)].append((labels[int(initial)], holes, float(probability), float(energy)))
    return entries


def _copper_mcdf(directory):
    """Guerra et al., POLEN v1.1, Dataset Guide Eq. (7), photon/electron counts.

    Column 15 includes statistical weights and both partial widths. Column
    16 is energy weighted and would give the wrong number of daughters.
    """
    for kind in ("diagram", "auger"):
        with (directory / f"Cu_spectrum_{kind}.txt").open(encoding="ascii") as stream:
            next(stream)
            for line in stream:
                fields = line.split("\t")
                holes = tuple(fields[7].strip().split("_"))
                yield fields[1].strip(), holes, float(fields[14]), float(fields[13])


def _production_spectrum(table, parents):
    if table.recommended_cutoff_eV != CUTOFF_EV:
        raise ValueError("production and reference cutoffs differ")
    weights = np.array(
        [
            _bands(i, j)
            for i, j in zip(table.line_initial_shell, table.line_final_shell, strict=True)
        ]
    )
    spectrum = table.line_yield_per_vacancy @ weights
    indices = table.ionization_shell_labels.index
    if parents == CU_ORBITALS:
        # Match the statistical initial 2p and 3p mixtures, 2:4 states.
        return np.array(
            [
                spectrum[indices("K")],
                spectrum[indices("L1")],
                (spectrum[indices("L2")] + 2 * spectrum[indices("L3")]) / 3,
                spectrum[indices("M1")],
                (spectrum[indices("M2")] + 2 * spectrum[indices("M3")]) / 3,
            ]
        )
    return spectrum[[indices(p) for p in parents]]


def kll_fractions(branches):
    """P(KLL | K Auger), then 2s², 2s2p and 2p² hole fractions within KLL.

    Each Auger event contributes once, independent of the order of the
    daughters. Conditioning removes the K fluorescence yield.
    """
    total = 0.0
    kll = np.zeros(3)
    for holes, probability in branches:
        total += probability
        if all(h in ("L1", "L2", "L3", "2s", "2p") for h in holes):
            kll[sum(h in ("L2", "L3", "2p") for h in holes)] += probability
    return kll.sum() / total, *(kll / kll.sum())


def _compare_kll(copper):
    # EGS5 241010, egs5_block_data_atom.f, cumulative DFKAUG(j,14)
    # for j = 1, 3, 6. The sixth outcome exhausts the K Auger distribution.
    rows = [("Si", "EGS5", 1.0, 0.2523, 0.7034 - 0.2523, 1 - 0.7034)]
    mcdf = kll_fractions((h, p) for i, h, p, _ in copper if i == "1s" and len(h) == 2)
    rows.append(("Cu", "MCDF", *mcdf))
    for el in ("Si", "Cu"):
        relaxation = load_characteristic_cross_sections(el).relaxation
        labels = dict(zip(relaxation.shell_designators, relaxation.shell_labels, strict=True))
        k = relaxation.subshells[relaxation.shell_labels.index("K")]
        model = kll_fractions(
            ((labels[i], labels[j]), p)
            for i, j, p in zip(k.auger_first, k.auger_second, k.auger_probability, strict=True)
        )
        rows.append((el, "PyRITE", *model))
    _report(("K hole", "Source", "KLL/Auger", "ss/KLL", "sp/KLL", "pp/KLL"), sorted(rows))


def gold_m_reference():
    """Au M3–5 photons per M1–5 hole. Carreras et al. (2020), Sec. IV B,
    Table III Au [43] only (Kaur–Mittal fit to McGuire). With zero transfer
    only the primary's fluorescence remains. No K/L primaries here.
    """
    transfer = np.zeros((5, 5))
    transfer[0, 1:] = 0.156, 0.594, 0.067, 0.113
    transfer[1, 2:] = 0.113, 0.675, 0.094
    transfer[2, 3:] = 0.119, 0.777
    transfer[3, 4] = 0.047
    return np.linalg.solve(np.eye(5) - transfer, np.eye(5)[:, 2:] * [0.00419, 0.0263, 0.0253])


def gold_m_production(au):
    """Compare like emitting subshells to the Au M reference."""
    m_rows = [au.ionization_shell_labels.index(s) for s in KLM[4:]]
    emitters = [au.relaxation_shell_labels.index(s) for s in KLM[6:]]
    # Count each emitter before combining the two origins of M zeta.
    return au.vacancy_transfer[m_rows][:, emitters] * au.shell_fluorescence_yield[m_rows[2:]]


def _report(headers, rows):
    values = np.array([row[2:] for row in rows], dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("negative or non-finite comparison")
    print(tabulate(rows, headers=headers, floatfmt=".6g"), end="\n\n")


def _compare_spectra(directory):
    data = _pdrelax(directory / "pdrelax.p11")
    copper = list(_copper_mcdf(directory))
    rows = []
    for element, (z, parents) in CASES.items():
        table = load_characteristic_cross_sections(element)
        references = [("pdrelax", parents, data[z])]
        if element == "Cu":
            references.append(("MCDF", CU_ORBITALS, copper))
        for name, shells, events in references:
            ref = reference_spectrum(shells, events)
            model = _production_spectrum(table, shells)
            for p, a, b in zip(shells, ref, model, strict=True):
                rows.extend([(element + " " + p, name, *a), (element + " " + p, "PyRITE", *b)])
    print("Photons above 50 eV per vacancy. Last four columns overlap the totals.")
    _report(("Primary", "Source", *BANDS), rows)
    _compare_kll(copper)

    model = gold_m_production(load_characteristic_cross_sections("Au"))
    rows = []
    for p, a, b in zip(KLM[4:], gold_m_reference(), model, strict=True):
        rows.extend([(p, "Kaur-Mittal", *a), (p, "PyRITE", *b)])
    _report(("Au hole", "Source", "M3", "M4", "M5"), rows)


def _lines(table, yields, *labels):
    return yields[..., [table.line_labels.index(label) for label in labels]].sum(axis=-1)


def _f23(table):
    """Direct nonradiative L2 to L3 transfer, excluding the L2-L3 photon."""
    shells = table.relaxation.subshells
    l2, l3 = (shells[table.relaxation_shell_labels.index(s)] for s in ("L2", "L3"))
    target = (table.relaxation_fluorescence_yields or {}).get(l2.shell_designator)
    _, scale = _branching_scales(l2, target)
    feeds = (l2.auger_first == l3.shell_designator) | (l2.auger_second == l3.shell_designator)
    return l2.auger_probability[feeds].sum() * scale


def _copper_ratios(table):
    """Cu 3d line proxies for the statistical 2:1 excitation of Magnuson et al.

    The first excludes all feeding. The second counts all cascading L3 holes
    as diagram emitters. They coincide without L2 to L3 transfer.
    """
    i, j = (table.ionization_shell_labels.index(s) for s in ("L2", "L3"))
    yields = table.line_yield_per_vacancy
    alpha = _lines(table, yields, "La1", "La2")
    beta = _lines(table, yields, "Lb1")
    return _f23(table), 2 * alpha[j] / beta[i], (2 * alpha[j] + alpha[i]) / beta[i]


def _compare_branches():
    # Sepúlveda et al. (2017), Table 2, "This work". Each pair comes from
    # one subshell, so its vacancy population and fluorescence yield cancel.
    rows = []
    for el, ll, la, eta, beta in (
        ("Fe", 0.1795, 0.821, 0.105, 0.90),
        ("Ni", 0.1200, 0.880, 0.083, 0.92),
    ):
        rows.append((el, "measured", ll / la, eta / beta))
        for mode in ("eadl", "elam"):
            t = load_characteristic_cross_sections(el, fluorescence_yields=mode)
            y = t.line_yield_per_vacancy
            l2, l3 = (y[t.ionization_shell_labels.index(s)] for s in ("L2", "L3"))
            rows.append(
                (
                    el,
                    mode,
                    _lines(t, l3, "Ll") / _lines(t, l3, "La1", "La2"),
                    _lines(t, l2, "Ln") / _lines(t, l2, "Lb1"),
                )
            )
        # xraydb's own radiative fractions are a separate comparison.
        lines = xraydb.xray_lines(el)
        alpha = lines["La1"].intensity + lines["La2"].intensity
        rows.append(
            (
                el,
                "xraydb",
                lines["Ll"].intensity / alpha,
                lines["Ln"].intensity / lines["Lb1"].intensity,
            )
        )
    _report(("Metal", "Source", "Ll/La", "Leta/Lb1"), rows)


def _compare_transfer():
    # Guerra et al. (2018), Tables II–III, TW (expt.). The separate xraydb
    # row uses its direct CK coefficient as well as its fluorescence yields.
    rows = [("Ni", "measured", 0.66, 0.0033, 0.0067)]
    for mode in ("eadl", "elam"):
        ni = load_characteristic_cross_sections("Ni", fluorescence_yields=mode)
        indices = [ni.ionization_shell_labels.index(s) for s in ("L2", "L3")]
        rows.append(("Ni", mode, _f23(ni), *ni.shell_fluorescence_yield[indices]))
    ck = xraydb.ck_probability("Ni", "L2", "L3", total=False)
    rows.append(("Ni", "xraydb", ck, *(xraydb.xray_edge("Ni", s).fyield for s in ("L2", "L3"))))
    _report(("Metal", "Source", "f23", "omega2", "omega3"), rows)

    # Sorensen et al. (1991), Table IV and Magnuson et al. (1997), Table I text.
    rows = [("Cu", "measured", 0.8, 4.48, 4.64)]
    for mode in ("eadl", "elam"):
        cu = load_characteristic_cross_sections("Cu", fluorescence_yields=mode)
        rows.append(("Cu", mode, *_copper_ratios(cu)))
    # A distinct data comparison, not PyRITE's yield-only switch.
    f23 = xraydb.ck_probability("Cu", "L2", "L3", total=False)
    lines = xraydb.xray_lines("Cu")
    ratio = (
        xraydb.xray_edge("Cu", "L3").fyield
        * (lines["La1"].intensity + lines["La2"].intensity)
        / (xraydb.xray_edge("Cu", "L2").fyield * lines["Lb1"].intensity)
    )
    rows.append(("Cu", "xraydb", f23, 2 * ratio, (2 + f23) * ratio))
    _report(("Metal", "Source", "f23", "main L3/L2", "inclusive L3/L2"), rows)


def gold_l_observables(table, energy_keV):
    """Au Lα production [barn] and photon ratios, Barros et al. Eqs. (7)–(13).

    One row per electron energy. Lℓ/α and γ2/γ3 cancel the entire emitting
    subshell population, including feeding from above the K edge.
    """
    y = _line_production_cm2(table, energy_keV * 1000) * 1e24
    alpha = _lines(table, y, "La1", "La2")
    return np.column_stack(
        (
            alpha,
            _lines(table, y, "Ll") / alpha,
            _lines(table, y, "Lg1", "Lg2", "Lg3") / alpha,
            _lines(table, y, "Ln") / alpha,
            _lines(table, y, "Lg2") / _lines(table, y, "Lg3"),
        )
    )


def _compare_gold(bote_salvat):
    # Barros et al. (2015), Table 4: electron energy [keV] and measured
    # production cross sections [barn]. The unresolved beta group is not beta1.
    energy, alpha, ll, gamma, eta = np.array(
        [
            (51.07, 187, 10.7, 18.7, 2.1),
            (56.46, 178, 9.7, 18.0, 1.8),
            (61.07, 183, 9.5, 18.0, 2.4),
            (65.85, 190, 10.2, 18.9, 2.7),
            (70.45, 177, 9.0, 17.7, 1.9),
            (79.96, 155, 7.6, 15.7, 1.6),
            (89.88, 150, 7.9, 15.1, 1.6),
            (100.43, 147, 7.9, 15.5, 2.0),
        ]
    ).T
    # Fig. 6(b), blue markers on the linear 0–2.5 scale, rounded to 0.01.
    # This ratio isolates L1. It cannot be recovered from the Table 4 sum.
    gamma23 = (0.25, 1.24, 0.94, 1.15, 1.07, 1.43, 0.98, 1.95)
    rows = list(
        zip(
            energy,
            ["measured"] * len(energy),
            alpha,
            ll / alpha,
            gamma / alpha,
            eta / alpha,
            gamma23,
            strict=True,
        )
    )
    models = [("eadl", "eedl"), ("elam", "eedl")]
    if bote_salvat:
        models.append(("eadl", "bote-salvat"))
    for mode, ionization in models:
        t = load_characteristic_cross_sections(
            "Au", fluorescence_yields=mode, ionization_model=ionization
        )
        for e, row in zip(energy, gold_l_observables(t, energy), strict=True):
            rows.append((e, f"{mode}/{ionization}", *row))
    print("Measured Lg2/Lg3 read from Fig. 6(b), other measurements from Table 4.")
    _report(("Au keV", "Source", "La [b]", "Ll/La", "Lg/La", "Leta/La", "Lg2/Lg3"), sorted(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="Directory containing " + ", ".join(FILES))
    parser.add_argument(
        "--bote-salvat", action="store_true", help="Also vary the Au primary ionization model"
    )
    args = parser.parse_args(argv)
    directory = args.directory
    for filename, digest in FILES.items():
        path = directory / filename
        if not path.is_file():
            print(f"SKIP: missing {path}")
            return 2
        if file_sha256(path) != digest:
            print(f"SHA-256 mismatch for {path}")
            return 1
    try:
        _compare_spectra(directory)
        _compare_branches()
        _compare_transfer()
        _compare_gold(args.bote_salvat)
    except DatasetNotFoundError as exc:
        print(f"SKIP: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
