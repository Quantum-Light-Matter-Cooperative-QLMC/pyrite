#!/bin/bash
# #1665 smoke on qlmc-queen: Geant4 shards as primary spectral evidence.
# Usage: sbatch primary_smoke.sbatch [OUT_ROOT]   (from a pinned deployment)
# 1. Raw-audited frozen stress-test shard: native moments == direct raw pass.
# 2. Three frozen pilot shards (W 300 keV, D, 30 deg, 1 keV floor) sealed and
#    admitted by merge_population, with population statistics.
# 3. Per-primary reduction cost: the #1663 job 17311 stream configuration
#    (W 1 MeV, D, 30 deg, 10 keV floor, 28 threads) at 1e5 (x2) and 1e6.
#SBATCH --job-name=g4-primary-1665
#SBATCH --partition=cpu-dedicated
#SBATCH --nodelist=qlmc-queen
#SBATCH --cpus-per-task=28
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --output=g4-primary-1665-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
./preflight || exit 1
source checks/geant4_performance/env.sh
pixi install --locked -e default
out="${1:-$HOME/runs/1665}/$SLURM_JOB_ID"
mkdir -p "$out"
cp .pyrite-sync "$out/sync.json"
lscpu > "$out/cpu.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
sha256sum "$G4BENCH" > "$out/g4bench.sha256"
py() { pixi run --as-is -e default python "$@"; }
adapter=checks/geant4_performance/geant4_spectral.py
case=spectral-v1-tungsten-300kev-tr0.3-0deg

# Freeze the populations: scene = resolved request digest, one batch per shard.
py - "$out" "$case" <<'EOF'
import json, sys
from pathlib import Path
from pyrite.perf._spectral_primary import freeze_population
from pyrite.perf.benchmark_matrix import load_spectral_manifest
from pyrite.perf.comparison import resolve_spectral_request

out, case = Path(sys.argv[1]), sys.argv[2]
manifest = load_spectral_manifest(Path("checks/geant4_performance/forward-spectral-2bs.json"))
req = resolve_spectral_request(manifest, case, "D", "ss", half_angle_deg=30, score_floor_keV=1)
layout = dict(
    scene=req["request_sha256"],
    arm="geant4",
    edges_keV=req["fine_edges_keV"],
    exact=["escape_yield", "escape_energy", "transmitted", "escape_entrance_count"],
    fine=["escape_count", "escape_energy_keV"],
    projections={
        "escape_yield": dict(fine="escape_count", bins=[0, 256]),
        "escape_energy": dict(fine="escape_energy_keV", bins=[0, 256]),
    },
)
def shards(n, count):
    return [dict(id=f"b{i}", batch=f"b{i}", stream=f"b{i}", start=i * count, count=count)
            for i in range(n)]
pops = dict(
    audit=freeze_population(role="stress-test", namespace="smoke-1665/2bs/audit",
                            shards=shards(1, 5000), **layout),
    pilot=freeze_population(role="pilot", namespace="smoke-1665/2bs/pilot",
                            shards=shards(3, 20000), **layout),
)
for name, pop in pops.items():
    (out / f"population-{name}.json").write_text(json.dumps(pop))
EOF

# 1. raw audit through the frozen-shard path
py "$adapter" run "$case" --workload D --half-angle 30 --floor 1 --warmup 0 --threads 8 \
    --purpose stress-test --population "$out/population-audit.json" --population-shard b0 \
    --raw-audit --executable "$G4BENCH" --output "$out/audit.json"

# 2. frozen pilot shards, then admission and statistics
for i in 0 1 2; do
    py "$adapter" run "$case" --workload D --half-angle 30 --floor 1 --warmup 0 --threads 28 \
        --purpose pilot --population "$out/population-pilot.json" --population-shard "b$i" \
        --shard-index "$i" --executable "$G4BENCH" --output "$out/pilot-$i.json"
done
py - "$out" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
from pyrite.perf._spectral_primary import merge_population, population_statistics

out = Path(sys.argv[1])
pop = json.loads((out / "population-pilot.json").read_text())
shards = [json.loads((out / f"pilot-{i}.primary.json").read_text()) for i in range(3)]
evidence = merge_population(pop, shards)
(out / "pilot-evidence.json").write_text(json.dumps(evidence))
stats = population_statistics(evidence)
exact = pop["exact"]
summary = dict(
    n=stats["n"],
    exact={name: dict(mean=float(stats["mean"][i]),
                      rse=float(np.sqrt(stats["variance_mean"][i]) / stats["mean"][i])
                      if stats["mean"][i] else None,
                      **stats["diagnostics"][name]) for i, name in enumerate(exact)},
    batches=[dict(id=b["id"], n=b["n"], escape_yield=b["mean"][0]) for b in evidence["batches"]],
)
(out / "pilot-summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
print(json.dumps(summary["exact"]["escape_yield"], default=float))
EOF

# 3. per-primary reduction cost against #1663 job 17311 (same scene and threads)
for tag in 100000-a 100000-b 1000000; do
    n=${tag%-*}
    /usr/bin/time -v pixi run --as-is -e default python "$adapter" run \
        spectral-v1-tungsten-1000kev-tr0.3-0deg --workload D --half-angle 30 \
        --floor 10 --histories "$n" --warmup $(( n / 100 )) --seed 41 --threads 28 \
        --purpose profiling --executable "$G4BENCH" --output "$out/stream-$tag.json" \
        2> "$out/stream-$tag.time"
done
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
