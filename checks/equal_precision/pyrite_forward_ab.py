"""Generate bounded PyRITE A/B records paired with frozen Geant4 reference layouts."""

import argparse
import os
import resource
import time
from pathlib import Path

import numpy as np
from egsnrc_adapter import TRANSMITTED_ENERGY, resolve, write_json
from pyrite_adapter import table_provenance, transport_scores

from pyrite._util.hashing import file_sha256
from pyrite.montecarlo.transport import TransportLUTConfig, _simulate_trajectories
from pyrite.perf._spectral_primary import (
    admit_populations,
    finish_shard,
    freeze_population,
    population_statistics,
    pyrite_seed,
    reduce_block,
)
from pyrite.perf.comparison import spectral_bin_indices, spectral_comparison_record
from pyrite.validation.check_records import _revision_for
from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
from pyrite.xsgen.elsepa.catalog import resolve_layer_tables
from pyrite.xsgen.sbethe.catalog import resolve_composition_table


def score_block(request, tracks, count, bins):
    exact = transport_scores(tracks, count)
    exact[TRANSMITTED_ENERGY] = exact.pop("transmitted_energy_keV_per_primary")
    source_count = np.zeros((count, bins))
    if request["workload"] == "A":
        return exact, {"source_count": source_count}

    photon_eV = tracks["hard_radiative_k_eV"]
    has_photon = photon_eV > 0
    energies = photon_eV[has_photon] / 1000
    indices = spectral_bin_indices(request, energies)
    accepted = indices >= 0
    cells = (tracks["electron_id"][has_photon][accepted], indices[accepted])
    source_energy = np.zeros_like(source_count)
    np.add.at(source_count, cells, 1)
    np.add.at(source_energy, cells, energies[accepted])
    return {}, {"source_count": source_count, "source_energy_keV": source_energy}


def transport_inputs(request):
    scene, geometry = request["scene"], request["geometry"]
    element = scene["composition"][0]
    name = element["element"]
    composition = [(name, element["number_density_ang3"])]
    elastic = resolve_layer_tables(composition)
    stopping = resolve_composition_table(scene["material"], composition)
    brem = load_bremsstrahlung_tables([name])
    controls = request["engines"]["pyrite"]
    options = dict(
        E0_keV=scene["energy_keV"],
        composition=composition,
        thickness_ang=scene["thickness_um"] * 1e4,
        crystal_width_mm=geometry["width_x_mm"],
        crystal_height_mm=geometry["width_y_mm"],
        beam_dir=np.array(geometry["beam"]["direction"], dtype=float),
        E_cut_keV=request["physics"]["electron_tracking_cutoff_keV"],
        energy_model="midpoint",
        max_dE_frac=controls["max_fractional_energy_loss_per_step"],
        max_steps=400_000,
        elastic_model="elsepa",
        elastic_tables=[[dict(entry.arrays) for entry in elastic]],
        stopping_tables=[stopping.arrays()],
        atomic_electron_deflection="kawrakow",
        straggling=False,
        radiative_model=controls["radiative"],
        radiative_cutoff_eV=1000 * controls["hard_soft_separator_keV"],
        bremslib_tables=brem,
        radiative_moments="table",
        transport_core="per-electron",
        transport_precision="fp64",
        transport_lut_config=TransportLUTConfig(enabled=False),
    )
    tables = table_provenance(elastic, stopping, brem, [name])
    metadata = {
        key: value
        for key, value in options.items()
        if key
        not in ("elastic_tables", "stopping_tables", "bremslib_tables", "transport_lut_config")
    }
    metadata["beam_dir"] = metadata["beam_dir"].tolist()
    return options, tables, metadata


def run(request, reference, output, histories):
    if reference["scene"] != request["request_sha256"] or reference["arm"] != "geant4":
        raise ValueError("Geant4 reference is bound to a different request")
    population = freeze_population(
        scene=reference["scene"],
        arm="pyrite",
        role="pilot",
        namespace=f"1897/pyrite/ab/{reference['scene']}",
        edges_keV=reference["edges_keV"],
        exact=reference["exact"],
        fine=reference["fine"],
        projections=reference["projections"],
        shards=[
            dict(id=f"b{i}", batch=f"b{i}", stream=f"b{i}", start=i * histories, count=histories)
            for i in range(3)
        ],
    )
    admit_populations(reference, population)
    output.mkdir(parents=True)
    write_json(output / "request.json", request)
    write_json(output / "population.json", population)
    options, tables, controls = transport_inputs(request)
    write_json(
        output / "inputs.json",
        dict(
            controls=controls,
            tables=tables,
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            revision=_revision_for(Path(__file__).resolve().parents[2]),
            adapter_sha256=file_sha256(Path(__file__)),
            block_primaries=500,
            timing_boundary="serial transport and scoring with no explicit warm-up",
        ),
    )
    evidence = []
    for shard in population["shards"]:
        started = time.perf_counter()
        blocks = []
        seed = pyrite_seed(population["namespace"], shard["stream"])
        for offset in range(0, histories, 500):
            count = min(500, histories - offset)
            tracks = _simulate_trajectories(Ne=count, seed=seed, _electron_start=offset, **options)
            exact, fine = score_block(request, tracks, count, len(population["edges_keV"]) - 1)
            blocks.append(
                reduce_block(
                    population, shard["id"], shard["start"] + offset, exact=exact, fine=fine
                )
            )
        record = finish_shard(population, shard["id"], blocks)
        evidence.append(record)
        write_json(output / f"{shard['id']}.json", record)
        write_json(
            output / f"{shard['id']}-run.json",
            dict(
                seed=seed,
                wall_s=time.perf_counter() - started,
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
    record = spectral_comparison_record(population, shards=evidence)
    population_statistics(record)
    write_json(output / "evidence.json", record)
    files = sorted(output.iterdir())
    (output / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(path)}  {path.name}\n" for path in files)
    )


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("silicon", "tungsten"))
    parser.add_argument("workload", choices=("A", "B"))
    parser.add_argument("geant4_evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--histories", type=int, choices=range(2, 10001), default=10_000, metavar="2–10000"
    )
    args = parser.parse_args()
    request = resolve(args.material, args.workload)
    evidence = json.loads(args.geant4_evidence.read_text())
    population_statistics(evidence)
    run(request, evidence["population"], args.output, args.histories)


if __name__ == "__main__":
    main()
