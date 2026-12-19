"""3-100 MeV full-track transport: PyRITE against Geant4 TestEm5 (issue #439).

``reduce-geant4 RAW_DIR`` reads each ``<case>.log.gz`` (``EXIT`` and ``EBREM``
lines from ``patch_tracking.py`` and the #182 emission patch) and its
``<case>_h1_h63.csv`` track-length histogram into ``reference/<case>.json``.
``reduce-pyrite RAW_DIR`` merges each case's ``<case>_pyrite_<shard>.npz``
shards from ``pyrite_bench.py`` into ``results/<case>.json``; with
``--variant point`` it merges the point-nucleus control shards
(``run_control.sbatch``) into ``results/<case>_point.json``. Both use the
same per-primary observables, so standard errors come from per-primary sums.

``compare`` (the default) applies the gates fixed before the PyRITE results
were inspected. An observable passes when ``|PyRITE - Geant4| <=
max(0.05 |Geant4|, 3 sigma)``, sigma combining both standard errors (the #439
acceptance: reference uncertainty or 5 %, whichever is larger). Gated:

* fraction of primaries not transmitted;
* mean continuous deposit per primary, ``E0 - E_exit - sum k``;
* mean energy loss of transmitted primaries;
* mean and rms polar exit angle of transmitted primaries;
* primary bremsstrahlung energy per primary for ``k >= 10 keV`` and
  ``k >= 100 keV``, and the photon count for ``k >= 100 keV``.

Reported, not gated: photon counts above 1 and 10 keV (PenBrem has no
Ter-Mikaelian suppression, which reaches ``gamma hbar omega_p`` ~ 16 keV for
W at 100 MeV); the isolated model check (BremsLib vacuum moments on Geant4's
own primary track-length spectrum against Geant4's photons); the
implementation check (PyRITE's realized hard photons against BremsLib moments
with the coupled plasma energy on PyRITE's own track-length spectrum); and
Kolmogorov distances of the binned loss, angle and photon spectra.

Validation: mev-full-track-transport, high-energy-full-track

Run:
  pixi run python checks/mev_full_track/compare.py reduce-geant4 RAW_DIR
  pixi run python checks/mev_full_track/compare.py reduce-pyrite RAW_DIR
  pixi run python checks/mev_full_track/compare.py [--output REPORT.json]
  pixi run python checks/mev_full_track/compare.py suppression [--output REPORT.json]
"""

import argparse
import gzip
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
RESULTS = HERE / "results"
TARGETS = {"w": ("W", 19.3, 183.84, 100e-4), "si": ("Si", 2.329, 28.085, 1000e-4)}
ENERGIES_MEV = (3, 10, 30, 50, 100)
CASES = {f"{t}_{e}mev": (t, float(e)) for t in TARGETS for e in ENERGIES_MEV}
HIGH_CASES = {f"{t}_{e}mev": (t, float(e)) for t in TARGETS for e in (300, 1000)}
PHOTON_THRESHOLDS_EV = (1e3, 1e4, 1e5, 1e6)
GATED = (
    "not_transmitted",
    "deposit_eV",
    "transmitted_loss_eV",
    "theta_mean_rad",
    "theta_rms_rad",
    "photon_energy_ge_10keV_eV",
    "photon_energy_ge_100keV_eV",
    "photon_count_ge_100keV",
)
REL_TOLERANCE = 0.05
EGS_BREMS = {"BH": (0, "egsnrc"), "NIST": (1, "egsnrc_nist")}


def _mean_se(values):
    values = np.asarray(values, float)
    if values.size == 0:
        return 0.0, 0.0
    se = values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else 0.0
    return float(values.mean()), float(se)


def _edges(E0_eV):
    return {
        "loss": np.linspace(3.0, np.log10(E0_eV), 81),
        "theta": np.linspace(-5.0, np.log10(np.pi), 81),
        "photon": np.linspace(3.0, np.log10(E0_eV), 81),
    }


def observables(E0_eV, fate, E_exit_eV, cos_exit, photon_primary, photon_k_eV):
    """Per-primary observables, their means and standard errors, and spectra.

    ``fate``: 0 transmitted, 1 reflected, 2 absorbed, 3 side exit.
    Validation: high-energy-full-track-mean-angle
    """
    n = fate.size
    k_sum = np.bincount(photon_primary, weights=photon_k_eV, minlength=n)
    out = {"primaries": int(n)}
    for i, name in enumerate(("transmitted", "reflected", "absorbed", "side")):
        out[f"n_{name}"] = int(np.count_nonzero(fate == i))
    out["not_transmitted"] = _mean_se(fate != 0)
    out["deposit_eV"] = _mean_se(E0_eV - E_exit_eV - k_sum)
    t = fate == 0
    loss = E0_eV - E_exit_eV[t]
    theta = np.arccos(np.clip(cos_exit[t], -1.0, 1.0))
    out["transmitted_loss_eV"] = _mean_se(loss)
    out["theta_mean_rad"] = _mean_se(theta)
    mean_sq, se_sq = _mean_se(theta**2)
    rms = np.sqrt(mean_sq)
    out["theta_rms_rad"] = (float(rms), float(se_sq / (2.0 * rms)) if rms > 0 else 0.0)
    for threshold in PHOTON_THRESHOLDS_EV:
        keep = photon_k_eV >= threshold
        label = f"{threshold / 1e3:g}keV".replace("1000keV", "1MeV")
        count = np.bincount(photon_primary[keep], minlength=n)
        energy = np.bincount(photon_primary[keep], weights=photon_k_eV[keep], minlength=n)
        out[f"photon_count_ge_{label}"] = _mean_se(count)
        out[f"photon_energy_ge_{label}_eV"] = _mean_se(energy)
    edges = _edges(E0_eV)
    out["hist"] = {
        "loss": np.histogram(np.log10(np.maximum(loss, 1.0)), edges["loss"])[0].tolist(),
        "theta": np.histogram(np.log10(np.maximum(theta, 1e-12)), edges["theta"])[0].tolist(),
        "photon": np.histogram(np.log10(photon_k_eV), edges["photon"])[0].tolist(),
    }
    out["edges"] = {k: v.tolist() for k, v in edges.items()}
    return out


def _parse_h63(path):
    """TestEm5 ASCII CSV: per-bin ``Sw`` (summed step length, um), no under/overflow."""
    rows = [line for line in Path(path).read_text().splitlines() if line and line[0] != "#"]
    header = rows[0].split(",")
    sw = np.array([float(r.split(",")[header.index("Sw")]) for r in rows[1:]])
    return sw[1:-1]


def _geant4_arrays(log_path):
    exits, photons = {}, []
    with gzip.open(log_path, "rt") as handle:
        for line in handle:
            body = line.split("> ", 1)[1] if line.startswith("G4WT") else line
            if body.startswith("EXIT "):
                f = body.split()
                exits[int(f[1])] = ({"T": 0, "R": 1, "A": 2}[f[2]], float(f[3]), float(f[4]))
            elif body.startswith("EBREM "):
                f = body.split()
                photons.append((int(f[1]), float(f[3])))
    events = np.array(sorted(exits))
    if not np.array_equal(events, np.arange(events.size)):
        raise SystemExit(f"{log_path}: EXIT events are not 0..N-1")
    fate, E_exit, cos_exit = (np.array(c) for c in zip(*(exits[e] for e in events), strict=True))
    fate = fate.astype(np.int8)
    # A primary that left through the 1 cm side faces is neither transmitted
    # nor reflected in TestEm5 but keeps its energy; stopped primaries end at 0.
    fate[(fate == 2) & (E_exit > 0.0)] = 3
    ph = np.array(sorted(set(photons))) if photons else np.zeros((0, 2))
    return fate, E_exit, cos_exit, ph[:, 0].astype(np.int64), ph[:, 1]


def _egs_arrays(log_path, case, seed, *, brems="BH", density=None, cut_MeV=0.001):
    """Read EGSnrc v2026 primary fates and creation scores, converting MeV to eV.

    Validation: high-energy-full-track
    """
    with gzip.open(log_path, "rt") as f:
        log = f.read()
    target, energy = HIGH_CASES[case]
    rm = 0.51099896430969238
    rho = TARGETS[target][1] if density is None else density
    brems_id, _ = EGS_BREMS[brems]
    for tag, expected in [
        ("audit", [rm, rm + 0.01, cut_MeV, rho, energy, 1, brems_id, 1, 0]),
        ("transport", [rm + 0.01, energy + 0.01, 0.05, 1e6, 1, 0]),
    ]:
        rows = re.findall(rf"^PYRITE {tag} (.+)$", log, re.MULTILINE)
        if (
            len(rows) != 1
            or len(rows[0].split()) != len(expected)
            or not np.allclose(list(map(float, rows[0].split())), expected, rtol=1e-7, atol=1e-10)
        ):
            raise ValueError(f"{log_path}: inconsistent {tag}")
    for key, bound in [("UE", energy + rm + 0.01), ("UP", energy + 0.01)]:
        values = re.findall(rf"\b{key}\s*=\s*(\S+) MeV", log)
        if values != [f"{bound:.5E}"]:
            raise ValueError(f"{log_path}: inconsistent {key} bound")
    for pattern in [
        rf"Brems cross sections +{brems}",
        rf"initial seeds\s*= 440 {seed}",
        r"iunrst:\s*3",
        r"iaprim:\s*0",
        r"Brems angular sampling +KM",
        r"Atomic relaxations +Off",
        r"Number of electron CH steps:\s*0",
    ]:
        if not re.search(rf"^\s*{pattern}\s*$", log, re.MULTILINE):
            raise ValueError(f"{log_path}: missing {pattern}")
    terminals = re.findall(r"^PYRITE terminal (.+)$", log, re.MULTILINE)
    if len(terminals) != 10000:
        raise ValueError(f"{log_path}: incomplete terminal rows")
    rows = np.array([row.split() for row in terminals])
    if rows.shape != (10000, 4) or not np.array_equal(rows[:, 0].astype(int), np.arange(1, 10001)):
        raise ValueError(f"{log_path}: invalid primary sequence")
    codes = {"transmitted": 0, "backscattered": 1, "stopped": 2, "side_exited": 3}
    fate = np.array([codes[x] for x in rows[:, 1]], dtype=np.int8)
    exits = rows[:, 2].astype(float) * 1e6
    cosines = rows[:, 3].astype(float)
    ph = np.array(
        [line.split() for line in re.findall(r"^PYRITE photon (.+)$", log, re.MULTILINE)],
        dtype=float,
    )
    if ph.ndim != 2 or ph.shape[1] != 2 or not np.all(ph[:, 0] == np.floor(ph[:, 0])):
        raise ValueError(f"{log_path}: missing or malformed photon scores")
    primary = ph[:, 0].astype(int) - 1
    k = ph[:, 1] * 1e6
    if not (
        np.all((primary >= 0) & (primary < 10000))
        and np.all((k >= cut_MeV * 1e6) & (k <= energy * 1e6))
        and np.all(np.abs(cosines) <= 1 + 1e-10)
        and np.all((exits >= 0) & (exits <= energy * 1e6))
    ):
        raise ValueError(f"{log_path}: invalid high-energy score")
    if np.any(exits + np.bincount(primary, weights=k, minlength=len(fate)) > energy * 1e6 + 0.01):
        raise ValueError(f"{log_path}: energy exceeds incident beam")
    return fate, exits, cosines, primary, k


def reduce_egsnrc(raw_dir, *, brems="BH"):
    """Independent primary-only reference. No h63 track-length diagnostic."""
    REFERENCE.mkdir(exist_ok=True)
    _, suffix = EGS_BREMS[brems]
    for i, (case, (_, energy)) in enumerate(HIGH_CASES.items()):
        parts = []
        for j in range(10):
            fate, exits, cosines, primary, k = _egs_arrays(
                raw_dir / f"{case}_{j}.log.gz", case, 101 + i + 4 * j, brems=brems
            )
            parts.append((fate, exits, cosines, primary + j * 10000, k))
        scores = observables(
            energy * 1e6, *(np.concatenate(col) for col in zip(*parts, strict=True))
        )
        record = dict(
            case=case,
            code=f"egsnrc-v2026-{brems.lower()}-km",
            media_input_limit_MeV=1001 if energy == 1000 else 999,
            E0_eV=energy * 1e6,
            **scores,
        )
        (REFERENCE / f"{case}_{suffix}.json").write_text(json.dumps(record, allow_nan=False) + "\n")
        print(f"{case}: {scores['primaries']} EGSnrc primaries")


def reduce_geant4(raw_dir, cases=CASES):
    REFERENCE.mkdir(exist_ok=True)
    for case, (_, E0) in cases.items():
        fate, E_exit, cos_exit, ph_primary, ph_k = _geant4_arrays(raw_dir / f"{case}.log.gz")
        if case in HIGH_CASES and fate.size != 100000:
            raise ValueError(f"{case}: expected 100000 reference histories")
        record = {"case": case, "code": "geant4-11.4.2-testem5-empenelope", "E0_eV": E0 * 1e6}
        record.update(observables(E0 * 1e6, fate, E_exit, cos_exit, ph_primary, ph_k))
        record["track_length_um"] = _parse_h63(raw_dir / f"{case}_h1_h63.csv").tolist()
        (REFERENCE / f"{case}.json").write_text(json.dumps(record) + "\n")
        print(f"{case}: {fate.size} primaries, {ph_k.size} photons")


def _bulk_model_readback(log_path, model, lpm):
    with gzip.open(log_path, "rt") as stream:
        header = []
        electron_brem = False
        for line in stream:
            if line.startswith("eBrem:"):
                electron_brem = bool(re.match(r"eBrem:\s+for e-\s", line))
            elif electron_brem and not line.strip():
                break
            elif electron_brem:
                header.append(line)
    block = "".join(header)
    if model == "native":
        required = (
            "LPM flag: 1 for E > 1 GeV",
            "PenBrem : Emin=    0 eV  Emax=    1 GeV",
            "eBremLPM : Emin=    1 GeV Emax=  100 TeV",
        )
        if not all(token in block for token in required):
            raise ValueError(f"{log_path}: unexpected native electron bremsstrahlung readback")
        return
    upper = "eBremLPM" if model == "rel" else "eBremSB"
    patterns = (
        (
            rf"LPM flag: {int(lpm)} for E > 1 GeV",
            r"eBremSB\s+: Emin=\s+0 eV\s+Emax=\s+1 GeV",
        )
        if model == "sb-only"
        else (
            rf"LPM flag: {int(lpm)} for E > 0\.1 GeV",
            r"PenBrem\s+: Emin=\s+0 eV\s+Emax=\s+100 MeV",
            rf"{upper}\s+: Emin=\s+100 MeV",
        )
    )
    for pattern in patterns:
        if not re.search(pattern, block):
            raise ValueError(f"{log_path}: electron bremsstrahlung readback lacks {pattern}")


def reduce_geant4_bulk(raw_dir, *, sb_only=False):
    """Reduce the native #440 bulk controls in their own benchmark cohort."""
    arms = (("sb", "sb", False), ("rel-off", "rel", False), ("rel-on", "rel", True))
    if sb_only:
        arms = (("sb-only", "sb-only", False),)
    records = []
    for case, (_, energy) in HIGH_CASES.items():
        for arm, model, lpm in arms:
            log = raw_dir / arm / case / f"{case}.log.gz"
            _bulk_model_readback(log, model, lpm)
            arrays = _geant4_arrays(log)
            if arrays[0].size != 100_000:
                raise ValueError(f"{log}: expected 100000 primary histories")
            scores = observables(energy * 1e6, *arrays)
            if sb_only:
                # Separate continuous losses from the effect of hard photon recoil.
                _, exit_eV, _, emitters, _ = arrays
                quiet = np.bincount(emitters, minlength=exit_eV.size) == 0
                scores["no_emission_primaries"] = int(quiet.sum())
                scores["no_emission_median_loss_eV"] = float(
                    np.median(energy * 1e6 - exit_eV[quiet])
                )
            records.append(
                dict(
                    case=case,
                    code="geant4-11.4.2-testem5-bulk-no-direct-pairs",
                    arm=arm,
                    lpm_flag=lpm,
                    E0_eV=energy * 1e6,
                    **scores,
                )
            )
    return records


def _result_path(case, variant):
    return RESULTS / (f"{case}.json" if variant == "pyrite" else f"{case}_{variant}.json")


def _read_shards(shards, case, E0, variant, *, strict):
    parts, offset, track, metas = [], 0, None, []
    for shard, path in enumerate(shards):
        with np.load(path) as d:
            parts.append(
                (
                    d["fate"],
                    d["E_exit_eV"],
                    d["cos_exit"],
                    d["photon_primary"] + offset,
                    d["photon_k_eV"],
                )
            )
            offset += d["fate"].size
            track = d["track_length_um"] if track is None else track + d["track_length_um"]
            meta = json.loads(str(d["meta"]))
            if strict and (
                meta["case"] != case
                or meta["first_batch"] != 200 * shard
                or meta["Ne"] != 10000
                or not np.array_equal(d["track_edges_keV"], np.linspace(0, E0 * 1e3, 1001))
                or d["fate"].size != 10000
                or meta["transport_core"] != variant
            ):
                raise ValueError(f"{path}: wrong high-energy shard or batch range")
            if strict and metas:
                varying = {"first_batch", "runtime_s"}
                keys = (set(meta) | set(metas[0])) - varying
                if any(meta.get(k) != metas[0].get(k) for k in keys):
                    raise ValueError(f"{path}: inconsistent physics metadata")
            metas.append(meta)
    return parts, track, metas


def reduce_pyrite(raw_dir, variant="pyrite", cases=CASES):
    RESULTS.mkdir(exist_ok=True)
    for case, (_, E0) in cases.items():
        shards = sorted(
            raw_dir.glob(f"{case}_{variant}_*.npz"), key=lambda p: int(p.stem.split("_")[-1])
        )
        if case in HIGH_CASES and [p.stem.split("_")[-1] for p in shards] != list(
            map(str, range(10))
        ):
            raise ValueError(f"{case}: expected all ten high-energy shards")
        if not shards:
            print(f"{case}: no shards")
            continue
        parts, track, metas = _read_shards(shards, case, E0, variant, strict=case in HIGH_CASES)
        fate, E_exit, cos_exit, ph_primary, ph_k = (
            np.concatenate(c) for c in zip(*parts, strict=True)
        )
        record = {"case": case, "code": "pyrite", "E0_eV": E0 * 1e6, "shards": len(shards)}
        record.update(
            observables(E0 * 1e6, fate, E_exit, cos_exit, ph_primary.astype(np.int64), ph_k)
        )
        record["track_length_um"] = track.tolist()
        keep = ("sbethe", "elsepa", "bremslib", "radiative", "density_per_ang3", "thickness_ang")
        record["meta"] = {k: metas[0][k] for k in keep}
        record["meta"]["elastic_override"] = metas[0].get("elastic_override")
        # Shards written before the key existed ran the per-electron core.
        cores = {m.get("transport_core", "per-electron") for m in metas}
        if len(cores) != 1:
            raise RuntimeError(f"{case}: shards mix transport cores {sorted(cores)}")
        record["meta"]["transport_core"] = cores.pop()
        record["runtime_s"] = sum(m["runtime_s"] for m in metas)
        _result_path(case, variant).write_text(json.dumps(record) + "\n")
        print(f"{case}: {fate.size} primaries from {len(shards)} shards")


def _model_moments(case, track_um, plasma_eV, thresholds_eV, *, lpm=None):
    """Total hard energy and count above each threshold on a binned track spectrum."""
    from pyrite.materials._transport_data import TRANSPORT_ELEMENTS
    from pyrite.montecarlo.transport.hard_radiative import build_radiative_partition
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

    target, E0 = (HIGH_CASES if case in HIGH_CASES else CASES)[case]
    if lpm is None:
        lpm = plasma_eV > 0
    sb = None
    if case in HIGH_CASES:
        from pyrite.validation.brem_sources import load_seltzer_berger

        sb = load_seltzer_berger()
    element, rho, _A, _ = TARGETS[target]
    table = load_bremsstrahlung_tables([element])[element]
    n_cm3 = rho * 6.02214076e23 / TRANSPORT_ELEMENTS[element]["A"]
    # 100 merged bins: each partition restages the table, and these checks
    # are reported, not gated (bin-centre error ~E0/200 on a smooth moment).
    track = np.asarray(track_um).reshape(100, -1).sum(axis=1)
    centres = (np.arange(track.size) + 0.5) * E0 * 1e6 / track.size
    energy = np.zeros(len(thresholds_eV))
    count = np.zeros(len(thresholds_eV))
    for T, length_um in zip(centres, track, strict=True):
        if length_um <= 0.0 or T <= 1.0e4:
            continue
        for j, threshold in enumerate(thresholds_eV):
            if threshold >= T:
                continue
            length = {"si": 9.37e8, "w": 3.504e7}[target] if T > 1e8 and lpm else None
            part = build_radiative_partition(
                table,
                T,
                threshold,
                plasma_energy_eV=plasma_eV,
                seltzer_berger=sb,
                radiation_length_ang=length,
            )
            energy[j] += part.hard_stopping_cs_eV_cm2 * n_cm3 * length_um * 1e-4
            count[j] += part.hard_rate_cs_cm2 * n_cm3 * length_um * 1e-4
    return energy, count


def suppression_report(case, reference, result):
    """Fold four bulk models through each recorded track ensemble without resampling histories.

    The separate controls diagnose the input radiation law. They are neither
    finite-slab spectra nor independent transport comparisons.
    """
    if case not in HIGH_CASES or any(
        record["case"] != case
        or record["primaries"] != 100_000
        or record["E0_eV"] != HIGH_CASES[case][1] * 1e6
        for record in (reference, result)
    ):
        raise ValueError(f"{case}: incomplete or mismatched high-energy data")
    plasma = result["meta"]["radiative"]["plasma_energy_eV_by_layer"][0]
    arms = (
        ("vacuum", 0.0, False),
        ("dielectric", plasma, False),
        ("lpm", 0.0, True),
        ("joint", plasma, True),
    )
    populations = {}
    for engine, record in (("pyrite", result), ("geant4", reference)):
        track = np.asarray(record["track_length_um"], dtype=float)
        if (
            track.shape != (1000,)
            or not np.all(np.isfinite(track) & (track >= 0))
            or not track.any()
        ):
            raise ValueError(f"{case}: invalid {engine} track spectrum")
        populations[engine] = {}
        for model, plasma_eV, lpm in arms:
            energy, count = _model_moments(
                case, track / record["primaries"], plasma_eV, PHOTON_THRESHOLDS_EV, lpm=lpm
            )
            populations[engine][model] = {
                "energy_eV_per_primary": energy.tolist(),
                "count_per_primary": count.tolist(),
            }
    return {"case": case, "thresholds_eV": PHOTON_THRESHOLDS_EV, "tracks": populations}


def compare_nist():
    """Pairwise summaries for the three engines on the matched high-energy cases."""
    report = []
    photon_counts = tuple(f"photon_count_ge_{band}" for band in ("1keV", "10keV", "1MeV"))
    for case, (_, energy) in HIGH_CASES.items():
        paths = {
            "pyrite": _result_path(case, "highenergy-flight"),
            "geant4": REFERENCE / f"{case}.json",
            "egsnrc_nist": REFERENCE / f"{case}_egsnrc_nist.json",
        }
        scores = {engine: json.loads(path.read_text()) for engine, path in paths.items()}
        if any(
            r["primaries"] != 100000 or r["case"] != case or r["E0_eV"] != energy * 1e6
            for r in scores.values()
        ):
            raise ValueError(f"{case}: incomplete or mismatched high-energy data")
        if scores["egsnrc_nist"]["code"] != "egsnrc-v2026-nist-km":
            raise ValueError(f"{case}: expected the NIST/KM cohort")
        edges = scores["pyrite"]["edges"]["photon"]
        shape = {}
        for engine, record in scores.items():
            hist = record["hist"]["photon"]
            if record["edges"]["photon"] != edges or len(hist) != len(edges) - 1 or sum(hist) <= 0:
                raise ValueError(f"{case}: incompatible {engine} photon histogram")
            shape[engine] = np.cumsum(hist) / sum(hist)
        pairs = []
        for lhs, rhs in combinations(scores, 2):
            metrics = {}
            for name in (*GATED, *photon_counts, "photon_energy_ge_1MeV_eV"):
                a, sa = scores[lhs][name]
                b, sb = scores[rhs][name]
                se = float(np.hypot(sa, sb))
                metrics[name] = dict(
                    lhs=a,
                    rhs=b,
                    delta_se=se,
                    ratio=a / b if b else None,
                    z=(a - b) / se if se else None,
                )
            distance = float(np.max(np.abs(shape[lhs] - shape[rhs])))
            pairs.append(dict(lhs=lhs, rhs=rhs, photon_cdf_distance=distance, metrics=metrics))
        report.append(dict(case=case, pairs=pairs))
    return report


def _summary(beam, arrays):
    """Compact primary moments and a separate energy audit (energies in eV)."""
    fate, exits, cosines, ids, k = arrays
    n = len(fate)
    if not (
        all(x.shape == (n,) for x in (fate, exits, cosines))
        and np.all(np.isin(fate, (0, 1, 2, 3)))
        and np.all((exits >= 0) & (exits <= beam))
        and np.all(np.abs(cosines) <= 1 + 1e-10)
        and np.all((ids >= 0) & (ids < n))
        and np.all((k > 0) & (k <= beam))
    ):
        raise ValueError("invalid primary or photon records")
    photons = np.bincount(ids, weights=k, minlength=n)
    residual = beam - exits - photons
    if np.min(residual) < -0.01:
        raise ValueError("outgoing energy exceeds incident beam")
    result = observables(beam, *arrays)
    del result["hist"], result["edges"]
    result.update(
        exit_eV=_mean_se(exits),
        photons_eV=_mean_se(photons),
        min_residual_eV=float(residual.min()),
        emitting_primaries=int(np.count_nonzero(photons)),
        residual_above_1MeV=int(np.count_nonzero(residual > 1e6)),
    )
    return result


def _held_out_reference(directory, case, energy, target, pairs, *, early_switch=False):
    macro = (directory / "run.mac").read_text().splitlines()
    off = "/process/inactivate ePairProd"
    if (
        (off in macro) == pairs
        or f"/gun/energy {energy} MeV" not in macro
        or (
            not pairs
            and not macro.index("/run/initialize")
            < macro.index(off)
            < macro.index("/run/beamOn 100000")
        )
    ):
        raise ValueError(f"wrong pair setting or launch for {case}")
    path = directory / f"{case}.log.gz"
    with gzip.open(path, "rt") as f:
        log = f.read()
    target_text = "100 um  of Tungsten" if target == "w" else "1 mm  of Silicon"
    expected = [
        "geant4-11-04-patch-02",
        f"The run was 100000 e- of {energy // 1000} GeV through {target_text}",
        "Energy thresholds :  gamma  990 eV     e-  9.54965 GeV",
    ]
    _bulk_model_readback(path, "rel" if early_switch else "native", True)
    ion = re.search(r"^eIoni:\s+for e- .*?\n\n", log, re.MULTILINE | re.DOTALL)
    if (
        not ion
        or "MollerBhabha : Emin=    1 GeV Emax=  100 TeV" not in ion[0]
        or ("PYRITE BREM_CONTROL rel 100 MeV" in log) != early_switch
        or not all(token in log for token in expected)
    ):
        raise ValueError(f"unexpected reference models, cuts or geometry for {case}")
    arrays = _geant4_arrays(path)
    if (
        log.count("EXIT ") != 100000
        or len(arrays[0]) != 100000
        or len(arrays[3]) != log.count("EBREM ")
    ):
        raise ValueError(f"incomplete or duplicate scores for {case}")
    return _summary(energy * 1e6, arrays)


def _flight_summary(raw, case, energy, variant, count):
    paths = [raw / f"{case}_{variant}_{j}.npz" for j in range(count)]
    parts, _, metas = _read_shards(paths, case, energy, variant, strict=True)
    arrays = tuple(np.concatenate(c) for c in zip(*parts, strict=True))
    pooled = _summary(energy * 1e6, arrays)
    pooled["physics"] = {
        k: v for k, v in metas[0].items() if k not in {"case", "first_batch", "Ne", "runtime_s"}
    }
    batches = []
    for j, (fate, exits, angles, ids, k) in enumerate(parts):
        per_shard = _summary(energy * 1e6, (fate, exits, angles, ids - 10000 * j, k))
        batches.append([per_shard[name][0] for name in GATED])
    return pooled, np.array(batches)


def qualification(raw):
    """Retain the eight native gates and both control arms separately.

    Paired SE uses ten independent common-seed shard differences. The
    pooled comparison always uses the original per-primary estimators.
    Validation: high-energy-full-track
    """
    records = {}
    for target, energy in ((t, e) for t in TARGETS for e in (3000, 10000, 99, 100, 101)):
        case = f"{target}_{energy}mev"
        holdout = energy > 1000
        baseline, primary = _flight_summary(
            raw, case, energy, "highenergy-flight", 10 if holdout else 2
        )
        row = records[case] = dict(beam_eV=energy * 1e6, flight=baseline)
        if not holdout:
            continue
        ref_index = (2 if target == "si" else 0) + int(energy == 10000)
        for arm, prefix, offset in (
            ("testem5", "g", 0),
            ("no_pairs", "g", 4),
            ("early_switch", "rel", 4),
        ):
            reference = _held_out_reference(
                raw / f"{prefix}{ref_index + offset}",
                case,
                energy,
                target,
                offset == 0,
                early_switch=arm == "early_switch",
            )
            row[arm] = reference
            row[f"{arm}_failures"] = [
                name for name in GATED if not _gate(baseline[name], reference[name])[0]
            ]
        refined, control = _flight_summary(raw, case, energy, "highenergy-refined", 10)
        flight_physics, control_physics = baseline["physics"], refined["physics"]
        # A paired grid study must change only the core tag and the moment table.
        nominal = flight_physics["radiative"]
        changed = control_physics["radiative"]["moment_table_sha256"]
        if changed == nominal["moment_table_sha256"] or control_physics != dict(
            flight_physics,
            transport_core="highenergy-refined",
            radiative=dict(nominal, moment_table_sha256=changed),
        ):
            raise ValueError(f"{case}: unmatched refinement metadata")
        row["refined"] = refined
        row["paired_se"] = dict(
            zip(GATED, (control - primary).std(axis=0, ddof=1) / np.sqrt(10), strict=True)
        )
        row["refinement_flags"] = [
            name
            for name in GATED
            if abs(refined[name][0] - baseline[name][0])
            > max(0.01 * abs(baseline[name][0]), 3 * row["paired_se"][name])
        ]
    return records


def _gate(ours, reference):
    (a, sa), (b, sb) = ours, reference
    sigma = float(np.hypot(sa, sb))
    return abs(a - b) <= max(REL_TOLERANCE * abs(b), 3 * sigma), sigma


def compare(output, variant="pyrite"):
    report, failed = [], False
    for case in HIGH_CASES if variant in ("highenergy", "highenergy-flight") else CASES:
        ref_path, ours_path = REFERENCE / f"{case}.json", _result_path(case, variant)
        if not (ref_path.exists() and ours_path.exists()):
            if case in HIGH_CASES:
                raise FileNotFoundError(f"{case}: need both {ref_path} and {ours_path}")
            print(f"{case}: missing reference or result, skipped")
            continue
        ref, ours = json.loads(ref_path.read_text()), json.loads(ours_path.read_text())
        if case in HIGH_CASES and any(
            r["primaries"] != 100000 or r["case"] != case or r["E0_eV"] != HIGH_CASES[case][1] * 1e6
            for r in (ref, ours)
        ):
            raise ValueError(f"{case}: incomplete or mismatched high-energy data")
        row = {"case": case, "gated": {}, "reported": {}}
        for name in GATED:
            (a, sa), (b, sb) = ours[name], ref[name]
            ok, sigma = _gate(ours[name], ref[name])
            failed |= not ok
            row["gated"][name] = dict(
                pyrite=a,
                geant4=b,
                ratio=a / b if b else None,
                z=(a - b) / sigma if sigma else None,
                pass_=ok,
            )
        for name in ("photon_count_ge_1keV", "photon_count_ge_10keV", "photon_energy_ge_1MeV_eV"):
            (a, sa), (b, sb) = ours[name], ref[name]
            sigma = float(np.hypot(sa, sb))
            row["reported"][name] = dict(
                pyrite=a, geant4=b, ratio=a / b if b else None, z=(a - b) / sigma if sigma else None
            )
        for name in ("loss", "theta", "photon"):
            ca = np.cumsum(ours["hist"][name]) / max(np.sum(ours["hist"][name]), 1)
            cb = np.cumsum(ref["hist"][name]) / max(np.sum(ref["hist"][name]), 1)
            row["reported"][f"ks_{name}"] = float(np.max(np.abs(ca - cb)))
        model = "vacuum_partition" if case in HIGH_CASES else "bremslib"
        thresholds = (1e4, 1e5)
        N_ref, N_ours = ref["primaries"], ours["primaries"]
        iso_E, iso_N = _model_moments(case, ref["track_length_um"], 0.0, thresholds)
        plasma = ours["meta"]["radiative"].get("plasma_energy_eV_by_layer", [0.0])[0]
        imp_E, imp_N = _model_moments(case, ours["track_length_um"], plasma, thresholds)
        for j, label in enumerate(("10keV", "100keV")):
            g4_E, g4_sE = ref[f"photon_energy_ge_{label}_eV"]
            g4_N, g4_sN = ref[f"photon_count_ge_{label}"]
            py_E, py_sE = ours[f"photon_energy_ge_{label}_eV"]
            py_N, py_sN = ours[f"photon_count_ge_{label}"]
            row["reported"][f"isolated_energy_ge_{label}"] = dict(
                **{model: iso_E[j] / N_ref},
                geant4=g4_E,
                ratio=iso_E[j] / N_ref / g4_E,
                z=(iso_E[j] / N_ref - g4_E) / g4_sE,
            )
            row["reported"][f"isolated_count_ge_{label}"] = dict(
                **{model: iso_N[j] / N_ref},
                geant4=g4_N,
                ratio=iso_N[j] / N_ref / g4_N,
                z=(iso_N[j] / N_ref - g4_N) / g4_sN,
            )
            row["reported"][f"implementation_energy_ge_{label}"] = dict(
                partition=imp_E[j] / N_ours,
                realized=py_E,
                ratio=py_E / (imp_E[j] / N_ours),
                z=(py_E - imp_E[j] / N_ours) / py_sE,
            )
            row["reported"][f"implementation_count_ge_{label}"] = dict(
                partition=imp_N[j] / N_ours,
                realized=py_N,
                ratio=py_N / (imp_N[j] / N_ours),
                z=(py_N - imp_N[j] / N_ours) / py_sN,
            )
        row["fractions"] = {
            code: {
                k: rec[f"n_{k}"] / rec["primaries"]
                for k in ("transmitted", "reflected", "absorbed", "side")
            }
            for code, rec in (("pyrite", ours), ("geant4", ref))
        }
        row["pass"] = all(v["pass_"] for v in row["gated"].values())
        report.append(row)
        print(f"{case:10s} {'PASS' if row['pass'] else 'FAIL'}")
        for name, v in row["gated"].items():
            print(
                f"   {name:28s} {v['pyrite']:.6g} / {v['geant4']:.6g}  ratio {v['ratio'] if v['ratio'] is None else round(v['ratio'], 4)}  z {v['z'] if v['z'] is None else round(v['z'], 2)}  {'ok' if v['pass_'] else 'FAIL'}"
            )
        for name, v in row["reported"].items():
            if isinstance(v, dict):
                print(
                    f"   ({name}) ratio {v['ratio']:.4f} z {v['z']:.2f}"
                    if v.get("ratio") is not None
                    else f"   ({name}) n/a"
                )
            else:
                print(f"   ({name}) {v:.4f}")
    if output:
        Path(output).write_text(json.dumps(report, indent=1) + "\n")
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "mode",
        nargs="?",
        default="compare",
        choices=(
            "compare",
            "compare-nist",
            "qualify",
            "reduce-geant4",
            "reduce-geant4-bulk",
            "reduce-geant4-sb-only",
            "reduce-pyrite",
            "reduce-egsnrc",
            "suppression",
        ),
    )
    parser.add_argument("raw_dir", nargs="?", type=Path)
    parser.add_argument("--output")
    parser.add_argument(
        "--variant",
        default="pyrite",
        help="shard tag: pyrite (production) point (point-nucleus control), or highenergy / highenergy-flight (#440 cohorts)",
    )
    parser.add_argument("--egs-brems", choices=EGS_BREMS, default="BH")
    args = parser.parse_args(argv)
    if args.egs_brems != "BH" and args.mode != "reduce-egsnrc":
        parser.error("--egs-brems requires reduce-egsnrc")
    if args.mode == "qualify":
        if args.raw_dir is None or not args.output:
            parser.error("qualify needs RAW_DIR and --output")
        Path(args.output).write_text(
            json.dumps(qualification(args.raw_dir), indent=2, allow_nan=False) + "\n"
        )
        return 0
    if args.mode in ("suppression", "compare-nist"):
        suppression_variant = (
            "highenergy-flight" if args.variant == "highenergy-flight" else "highenergy"
        )
        rows = (
            compare_nist()
            if args.mode == "compare-nist"
            else [
                suppression_report(
                    case,
                    json.loads((REFERENCE / f"{case}.json").read_text()),
                    json.loads(_result_path(case, suppression_variant).read_text()),
                )
                for case in HIGH_CASES
            ]
        )
        report = json.dumps(rows, indent=2, allow_nan=False) + "\n"
        if args.output:
            Path(args.output).write_text(report)
        else:
            print(report, end="")
        return 0
    cases = HIGH_CASES if args.variant in ("highenergy", "highenergy-flight") else CASES
    if args.mode == "reduce-egsnrc":
        if args.variant != "highenergy" or args.raw_dir is None:
            parser.error("reduce-egsnrc needs RAW_DIR and --variant highenergy")
        reduce_egsnrc(args.raw_dir, brems=args.egs_brems)
        return 0
    if args.mode in ("reduce-geant4-bulk", "reduce-geant4-sb-only"):
        if args.raw_dir is None or not args.output:
            parser.error(f"{args.mode} needs RAW_DIR and --output")
        rows = reduce_geant4_bulk(args.raw_dir, sb_only=args.mode == "reduce-geant4-sb-only")
        records = ",\n".join(json.dumps(row, allow_nan=False) for row in rows)
        Path(args.output).write_text(f"[\n{records}\n]\n")
        return 0
    if args.mode == "reduce-geant4":
        reduce_geant4(args.raw_dir, cases)
        return 0
    if args.mode == "reduce-pyrite":
        reduce_pyrite(args.raw_dir, args.variant, cases)
        return 0
    return compare(args.output, args.variant)


if __name__ == "__main__":
    sys.exit(main())
