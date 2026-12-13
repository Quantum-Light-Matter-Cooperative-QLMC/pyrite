"""Run bounded, cold EGSnrc A/B checks on the two 100 keV forward anchors."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from pyrite._util.hashing import canonical_json_digest
from pyrite.perf._spectral_primary import (
    finish_shard,
    freeze_population,
    population_statistics,
    reduce_block,
    stream_key,
)
from pyrite.perf.benchmark_matrix import load_spectral_manifest
from pyrite.perf.comparison import (
    resolve_spectral_request,
    spectral_bin_indices,
    spectral_comparison_record,
)

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "geant4_performance" / "forward-spectral-2bs.json"
CONTRACT_SHA256 = "9f48d85f4e6be742eec885925c068cfd066aff3f6535090b214797d423fdbdd2"
REVISION = "bd49a47aae3938f49f4100b8e018091861408b19"
# Effective RM in the pinned backend, including rounding of its Fortran literal.
REST_MEV = 0.51099896430969238
TERMINALS = ("transmitted", "backscattered", "side_exited", "stopped")
TRANSMITTED_ENERGY = "transmitted_energy_keV"
SOURCE_FIELDS = ("source_count", "source_energy_keV")
SOURCE_TOTALS = ("source_yield", "source_energy")
SKIN = 1_000_000
BREMS_CROSS_SECTIONS = {"BH": 0, "NIST": 1}


def resolve(material, workload):
    manifest = load_spectral_manifest(MANIFEST)
    request = resolve_spectral_request(
        manifest, f"spectral-v1-{material}-100kev-tr0.1-0deg", workload, "ss", width_mm=10
    )
    if request["contract_sha256"] != CONTRACT_SHA256:
        raise ValueError("EGSnrc adapter has not been audited against this forward contract")
    return request


def total_mev(kinetic_kev):
    return REST_MEV + kinetic_kev / 1000


def seed_pair(namespace, stream):
    """Map a frozen substream to two legal, positive egs++ RANMAR seeds."""
    quotient, remainder = divmod(stream_key(namespace, stream), 30_080)
    return 1 + quotient % 31_327, 1 + remainder


def engine_input(request, shard, seed, estepe, brems="BH"):
    scene, geometry = request["scene"], request["geometry"]
    half_x = geometry["width_x_mm"] / 20
    half_y = geometry["width_y_mm"] / 20
    depth = geometry["z_max_mm"] / 10
    kinetic_mev = scene["energy_keV"] / 1000
    cutoff = total_mev(request["physics"]["electron_tracking_cutoff_keV"])
    return f"""pyrite box maxima cm = {half_x} {half_y} {depth}
pyrite score creation = {int(request["workload"] == "B")}

:start run control:
    ncase = {shard["count"]}
:stop run control:

:start geometry definition:
    :start geometry:
        name = slab
        library = egs_ndgeometry
        type = EGS_XYZGeometry
        x-planes = {-half_x} {half_x}
        y-planes = {-half_y} {half_y}
        z-planes = 0 {depth}
        :start media input:
            media = slab
        :stop media input:
    :stop geometry:
    simulation geometry = slab
:stop geometry definition:

:start media definition:
    ae = {cutoff}
    ap = 0.001
    ue = {total_mev(scene["energy_keV"] + 10)}
    up = {kinetic_mev + 0.01}
    :start slab:
        elements = {scene["composition"][0]["element"]}
        number of atoms = 1
        rho = {scene["density_g_cm3"]}
        stopping powers = unrestricted collision and restricted radiative
        bremsstrahlung correction = KM
    :stop slab:
:stop media definition:

:start source definition:
    :start source:
        name = pencil
        library = egs_parallel_beam
        charge = -1
        direction = 0 0 1
        :start spectrum:
            type = monoenergetic
            energy = {kinetic_mev}
        :stop spectrum:
        :start shape:
            type = point
            position = 0 0 0
        :stop shape:
    :stop source:
    simulation source = pencil
:stop source definition:

:start rng definition:
    type = ranmar
    initial seeds = {seed[0]} {seed[1]}
:stop rng definition:

:start MC transport parameter:
    Global ECUT = {cutoff}
    Global PCUT = {kinetic_mev + 0.01}
    ESTEPE = {estepe}
    XIMAX = 0.5
    Boundary crossing algorithm = exact
    Skin depth for BCA = {SKIN}
    Electron-step algorithm = PRESTA_II
    Spin effects = On
    Brems cross sections = {brems}
    Brems angular sampling = KM
    Electron Impact Ionization = Off
    Atomic relaxations = Off
    Bound Compton scattering = Off
    Rayleigh scattering = Off
    Photon cross sections = xcom
:stop MC transport parameter:
"""


def make_population(request, runtime, estepe, histories, batches, namespace):
    workload = request["workload"]
    if workload == "A":
        exact = (*TERMINALS, TRANSMITTED_ENERGY)
        fine = ("source_count",)  # shared transport-only placeholder
        edges = np.geomspace(1.0, request["scene"]["energy_keV"], 257).tolist()
        projections = {}
    else:
        exact, fine = SOURCE_TOTALS, SOURCE_FIELDS
        edges = request["fine_edges_keV"]
        projections = {
            name: {"fine": field, "bins": [0, len(edges) - 1]}
            for name, field in zip(exact, fine, strict=True)
        }
    identity = canonical_json_digest(
        {"request": request["request_sha256"], "runtime": runtime, "estepe": estepe}
    )
    return freeze_population(
        scene=identity,
        arm="egsnrc",
        role="pilot",
        namespace=namespace,
        edges_keV=edges,
        exact=exact,
        fine=fine,
        projections=projections,
        shards=[
            dict(id=f"b{i}", batch=f"b{i}", stream=f"b{i}", start=i * histories, count=histories)
            for i in range(batches)
        ],
    )


def event_scores(log, request, count):
    """Convert complete engine histories to the benchmark's per-primary units."""
    terminal_rows = [
        row.split() for row in re.findall(r"^PYRITE terminal (.+)$", log, re.MULTILINE)
    ]
    if len(terminal_rows) != count:
        raise ValueError("expected exactly one terminal row per primary")
    exact = {name: np.zeros(count) for name in (*TERMINALS, TRANSMITTED_ENERGY)}
    endpoint = request["scene"]["energy_keV"]
    for i, (primary, terminal, energy) in enumerate(terminal_rows):
        kev = float(energy) * 1000
        if (
            int(primary) != i + 1
            or terminal not in TERMINALS
            or not 0 <= kev <= endpoint + 1e-6
            or (terminal == "stopped" and kev != 0)
        ):
            raise ValueError(f"invalid terminal row for primary {i + 1}")
        exact[terminal][i] = 1
        if terminal == "transmitted":
            exact[TRANSMITTED_ENERGY][i] = kev

    photons = np.zeros((count, 256))
    rows = re.findall(r"^PYRITE photon (.+)$", log, re.MULTILINE)
    if request["workload"] == "A":
        if rows:
            raise ValueError("unexpected photon scores for transport-only workload")
        return exact, {"source_count": photons}
    energies = np.zeros_like(photons)
    if rows:
        raw = np.array([row.split() for row in rows])
        ids = raw[:, 0].astype(int) - 1
        if np.any((ids < 0) | (ids >= count)):
            raise ValueError("photon belongs to an unknown primary")
        kev = raw[:, 1].astype(float) * 1000
        bins = spectral_bin_indices(request, kev)
        accepted = bins >= 0
        loc = (ids[accepted], bins[accepted])
        np.add.at(photons, loc, 1)
        np.add.at(energies, loc, kev[accepted])
    return {}, dict(zip(SOURCE_FIELDS, (photons, energies), strict=True))


def audit(log, request, seed, estepe, brems="BH"):
    """Refuse threshold, material, RNG or transport-control drift in readback."""
    scene = request["scene"]
    ecut = total_mev(request["physics"]["electron_tracking_cutoff_keV"])
    expected = [
        (
            REST_MEV,
            ecut,
            0.001,
            scene["density_g_cm3"],
            scene["energy_keV"] / 1000,
            1,
            BREMS_CROSS_SECTIONS[brems],
            1,
            0,
        ),
        (ecut, (scene["energy_keV"] + 10) / 1000, estepe, SKIN, 1, 0),
    ]
    actual = []
    for tag, values in zip(("audit", "transport"), expected, strict=True):
        rows = re.findall(rf"^PYRITE {tag} (.+)$", log, re.MULTILINE)
        row = tuple(map(float, rows[0].split())) if len(rows) == 1 else ()
        if len(row) != len(values) or not np.allclose(row, values, rtol=1e-7, atol=1e-10):
            raise ValueError(f"EGSnrc {tag} differs from pinned controls: {row!r}")
        actual.append(row)
    seeds = re.findall(r"^\s*initial seeds\s*= (\d+) (\d+)\s*$", log, re.MULTILINE)
    if seeds != [(str(seed[0]), str(seed[1]))]:
        raise ValueError("EGSnrc RANMAR seed readback differs from the frozen shard")
    log_checks = {
        "iunrst": r"^\s*iunrst:\s*3\s*$",
        "iaprim": r"^\s*iaprim:\s*0\s*$",
        "brems_cross_sections": rf"^Brems cross sections +{brems}\s*$",
        "brems_angular": r"^Brems angular sampling +KM\s*$",
        "atomic_relaxations": r"^Atomic relaxations +Off\s*$",
        "condensed_history_steps": r"^Number of electron CH steps:\s*0\s*$",
    }
    for name, pattern in log_checks.items():
        if len(re.findall(pattern, log, re.MULTILINE)) != 1:
            raise ValueError(f"EGSnrc log does not confirm pinned {name}")
    composition = scene["composition"][0]
    materials = re.findall(
        r"^estar::egsEstar: Formula is (\w+) with fraction ([0-9.]+)$", log, re.MULTILINE
    )
    if len(materials) != 1 or materials[0][0] != composition["element"]:
        raise ValueError("EGSnrc reported a different slab element")
    return dict(
        native=actual[0],
        transport=actual[1],
        seeds=seed,
        atomic_weight_g_mol=float(materials[0][1]),
        condensed_history_steps=0,
        brems_cross_sections=brems,
    )


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def runtime_identity(source, binary, config):
    revised = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True)
    if revised.strip() != REVISION:
        raise ValueError(f"EGSnrc checkout must be pinned to {REVISION}")
    subprocess.run(["git", "-C", source, "diff", "--quiet", "HEAD", "--", "HEN_HOUSE"], check=True)
    hen_house = source / "HEN_HOUSE"
    machine = config.stem
    dso = hen_house / "egs++" / "dso" / machine
    dependencies = sorted((hen_house / "data").glob("*.data"))
    dependencies.extend(
        dso / f"lib{name}.so" for name in ("egspp", "egs_ndgeometry", "egs_parallel_beam")
    )
    dependencies.extend((config, config.with_name(f"egspp_{machine}.conf")))
    app = HERE / "egsnrc"
    return dict(
        revision=REVISION,
        executable_sha256=sha256(binary),
        application_sha256={name: sha256(app / name) for name in ("pyrite_slab.cpp", "Makefile")},
        dependencies={str(path.relative_to(hen_house)): sha256(path) for path in dependencies},
    )


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def run_shard(out, binary, source, config, request, population, shard, seed, estepe, brems):
    app = out / shard["id"] / "pyrite_slab"
    app.mkdir(parents=True)
    (app / "request.egsinp").write_text(engine_input(request, shard, seed, estepe, brems))
    command = [
        str(binary),
        "-a",
        "pyrite_slab",
        "-e",
        str(app.parent),
        "-H",
        str(source / "HEN_HOUSE"),
        "-i",
        "request",
    ]
    env = {
        **os.environ,
        "EGS_HOME": str(app.parent) + "/",
        "HEN_HOUSE": str(source / "HEN_HOUSE") + "/",
        "EGS_CONFIG": str(config),
    }
    start = time.perf_counter()
    with (app / "run.log").open("w") as log:
        subprocess.run(command, cwd=app, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.perf_counter() - start
    log = (app / "run.log").read_text()
    controls = audit(log, request, seed, estepe, brems)
    exact, fine = event_scores(log, request, shard["count"])
    block = reduce_block(population, shard["id"], shard["start"], exact=exact, fine=fine)
    evidence = finish_shard(population, shard["id"], [block])
    write_json(app / "primary.json", evidence)
    write_json(
        app / "run.json",
        {
            "command": command,
            "timing_boundary": "cold native subprocess including startup and raw output",
            "wall_s": elapsed,
            "serial_worker_count": 1,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "controls": controls,
        },
    )
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("silicon", "tungsten"))
    parser.add_argument("workload", choices=("A", "B"))
    parser.add_argument("--source", type=Path, required=True, help="pinned EGSnrc checkout")
    parser.add_argument("--config", type=Path, required=True, help="EGS_CONFIG used for the build")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--namespace", required=True, help="unique name for this RNG population")
    parser.add_argument("--histories", type=int, default=1000, help="histories per batch")
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--estepe", type=float, choices=(0.05, 0.025), default=0.05)
    parser.add_argument(
        "--brems-cross-sections",
        choices=BREMS_CROSS_SECTIONS,
        default="BH",
        help="use NIST for the campaign or BH to reproduce the original pilot",
    )
    args = parser.parse_args()
    if not 2 <= args.histories <= 10_000 or not 1 <= args.batches <= 3:
        parser.error("bounded check requires 2–10000 histories per batch and 1–3 batches")

    source, binary, config = (path.resolve() for path in (args.source, args.binary, args.config))
    runtime = runtime_identity(source, binary, config)
    brems = args.brems_cross_sections
    if brems != "BH":
        # Historical BH runtimes encode the default by omission.
        runtime["brems_cross_sections"] = brems
    request = resolve(args.material, args.workload)
    population = make_population(
        request, runtime, args.estepe, args.histories, args.batches, args.namespace
    )
    seeds = [seed_pair(population["namespace"], shard["stream"]) for shard in population["shards"]]
    if len(seeds) != len(set(seeds)):
        raise ValueError("reused EGSnrc RANMAR seed")
    out = args.output.resolve()
    out.mkdir(parents=True)
    write_json(out / "request.json", request)
    write_json(out / "runtime.json", runtime)
    write_json(out / "population.json", population)
    shards = [
        run_shard(out, binary, source, config, request, population, shard, seed, args.estepe, brems)
        for shard, seed in zip(population["shards"], seeds, strict=True)
    ]
    evidence = spectral_comparison_record(population, shards=shards)
    write_json(out / "evidence.json", evidence)
    population_statistics(evidence)  # verify consumer readback
    files = sorted(path for path in out.rglob("*") if path.is_file())
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha256(path)}  {path.relative_to(out)}\n" for path in files)
    )


if __name__ == "__main__":
    main()
