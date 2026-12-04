#!/bin/bash
# #1665 Geant4-arm Baseline D plan on qlmc-queen (W 300 keV, D, 30 deg, 1 keV floor).
# Usage: sbatch primary_plan.sbatch [OUT_ROOT]   (from a pinned deployment)
# 1. Frozen variance pilot: 16 shards x 250k (16 independent batches), sealed and admitted by merge_population.
# 2. Profiling ladder (one frozen population per run) to locate the throughput
#    saturation onset, then two saturated profiling repeats.
# 3. precision_plan.py --spectral: core bins frozen from the pilot over 32
#    predeclared 8-bin groups; fixed-N, fixed-budget and equal-precision outcomes.
#SBATCH --job-name=g4-plan-1665
#SBATCH --partition=cpu-dedicated
#SBATCH --nodelist=qlmc-queen
#SBATCH --cpus-per-task=28
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --output=g4-plan-1665-%j.log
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
ladder=(20000 100000 500000 2000000)
repeats=(4000000 4000000)

# Freeze every population before any transport: scene = resolved request digest.
py - "$out" "$case" "${ladder[*]}" "${repeats[*]}" <<'EOF'
import json, sys
from pathlib import Path
from pyrite.perf._spectral_primary import freeze_population
from pyrite.perf.comparison import resolve_spectral_request

out, case = Path(sys.argv[1]), sys.argv[2]
ladder, repeats = map(int, sys.argv[3].split()), map(int, sys.argv[4].split())
manifest = json.loads(Path("checks/geant4_performance/forward-spectral-v1.json").read_text())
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
pops = {"pilot": freeze_population(role="pilot", namespace="plan-1665/pilot",
                                   shards=shards(16, 250_000), **layout)}
for n in ladder:
    pops[f"ladder-{n}"] = freeze_population(
        role="profiling", namespace=f"plan-1665/ladder/{n}", shards=shards(1, n), **layout)
for i, n in enumerate(repeats):
    pops[f"repeat-{i}"] = freeze_population(
        role="profiling", namespace=f"plan-1665/repeat/{i}", shards=shards(1, n), **layout)
for name, pop in pops.items():
    (out / f"population-{name}.json").write_text(json.dumps(pop))
EOF

# 1. variance pilot (cold, source co-tallied), then admission
for i in $(seq 0 15); do
    py "$adapter" run "$case" --workload D --half-angle 30 --floor 1 --warmup 0 --threads 28 \
        --purpose pilot --population "$out/population-pilot.json" --population-shard "b$i" \
        --shard-index "$i" --executable "$G4BENCH" --output "$out/pilot-$i.json"
done
py - "$out" <<'EOF'
import json, sys
from pathlib import Path
from pyrite.perf._spectral_primary import merge_population

out = Path(sys.argv[1])
pop = json.loads((out / "population-pilot.json").read_text())
shards = [json.loads((out / f"pilot-{i}.primary.json").read_text()) for i in range(16)]
(out / "pilot-evidence.json").write_text(json.dumps(merge_population(pop, shards)))
EOF

# 2. profiling: warm requests (declared request only) at the ladder, then repeats
run_profile() {
    local name=$1 n=$2
    py "$adapter" run "$case" --workload D --half-angle 30 --floor 1 --warmup $(( n / 100 )) \
        --threads 28 --purpose profiling --population "$out/population-$name.json" \
        --population-shard b0 --executable "$G4BENCH" --output "$out/$name.json"
}
for n in "${ladder[@]}"; do run_profile "ladder-$n" "$n"; done
for i in "${!repeats[@]}"; do run_profile "repeat-$i" "${repeats[$i]}"; done

# 3. specification from measured evidence, then the plan
py - "$out" "${ladder[*]}" "${#repeats[@]}" <<'EOF'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
ladder = [int(n) for n in sys.argv[2].split()]
repeats = [f"repeat-{i}" for i in range(int(sys.argv[3]))]
def load(name):
    return json.loads((out / f"{name}.json").read_text())
def rate(rec):
    return rec["timings_s"]["warm_request"] / rec["shard"]["histories"]
runs = {f"ladder-{n}": load(f"ladder-{n}") for n in ladder}
runs.update({name: load(name) for name in repeats})
floor = min(rate(rec) for rec in runs.values())
# Saturation onset: smallest ladder count whose rate and every larger one is
# within 5% of the best measured rate.
onset = next(n for i, n in enumerate(ladder)
             if all(rate(runs[f"ladder-{m}"]) <= 1.05 * floor for m in ladder[i:]))
def repeat(name):
    rec = runs[name]
    return dict(
        id=name,
        status="ok",
        population=json.loads((out / f"population-{name}.json").read_text()),
        n=rec["shard"]["histories"],
        elapsed_s=rec["timings_s"]["warm_request"],
        peak_memory_bytes=rec["memory"]["peak_rss_kib"] * 1024,
        peak_device_bytes=0,
    )
cpu = next(line.split(":", 1)[1].strip() for line in (out / "cpu.txt").read_text().splitlines()
           if line.startswith("Model name"))
build = runs[repeats[0]]["bounds"]["runtime"]["build"]
spec = dict(
    core=dict(yield_field="escape_count", energy_field="escape_energy_keV",
              groups=[[8 * g, 8 * g + 8] for g in range(32)], coverage=0.95),
    options=dict(
        fixed_n=8_000_000, batches=8, repeats=3, alpha=0.05,
        confirmation_namespace="plan-1665/confirmation",
        limits=dict(budget_s=4 * 3600.0, max_n=200_000_000,
                    max_host_bytes=16 * 2**30, max_device_bytes=0),
        other_populations=[json.loads((out / f"population-ladder-{n}.json").read_text())
                           for n in ladder],
    ),
    timings=dict(geant4=dict(
        timing_boundary=dict(
            start="g4bench BeamOn after warm-up (worker barrier)",
            stop="merged worker reduction complete",
            synchronized=True,
            included_phases=["transport", "scoring", "reduction"],
            excluded_phases=["setup", "output", "warmup"],
        ),
        timing_repeats=[repeat(name) for name in repeats],
        saturation_n=onset,
        memory_margin=1.25,
        hardware=f"qlmc-queen {cpu}, 28 threads",
        runtime=f"g4bench Geant4 {build['g4version']} sha256 {runs[repeats[0]]['executable_sha256']}",
    )),
)
(out / "plan-spec.json").write_text(json.dumps(spec, indent=1) + "\n")
(out / "ladder.json").write_text(json.dumps(
    {name: dict(n=rec["shard"]["histories"], warm_s=rec["timings_s"]["warm_request"],
                s_per_primary=rate(rec), peak_rss_kib=rec["memory"]["peak_rss_kib"])
     for name, rec in runs.items()} | {"saturation_n": onset}, indent=1) + "\n")
EOF
py checks/geant4_performance/precision_plan.py --spectral "$out/plan-spec.json" \
    "$out/pilot-evidence.json" --output "$out/plan.json"
py - "$out" <<'EOF'
import json, sys
from pathlib import Path

plan = json.loads((Path(sys.argv[1]) / "plan.json").read_text())
arm = plan["arms"]["geant4"]
print(json.dumps(dict(
    core=plan["core"]["core"], coverage=plan["core"]["coverage_achieved"],
    precision=arm["precision"], scenarios=arm["scenarios"]), indent=1, default=str)[:6000])
EOF
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
