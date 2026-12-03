#!/bin/bash
# #1663 acceptance smoke on qlmc-queen, submitted from a pinned deployment.
# Usage: sbatch spectral_smoke.sbatch [OUT_ROOT]
# 1. Raw-audited A/B/C/D requests (streaming tally == direct raw calculation).
# 2. Three independent D shards merged without raw concatenation.
# 3. Memory and timing across N: legacy raw recorder vs streaming tally.
#SBATCH --job-name=g4-spectral-1663
#SBATCH --partition=cpu-dedicated
#SBATCH --nodelist=qlmc-queen
#SBATCH --cpus-per-task=28
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=g4-spectral-1663-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
./preflight || exit 1
source checks/geant4_performance/env.sh
pixi install --locked -e default
out="${1:-$HOME/runs/1663}/$SLURM_JOB_ID"
mkdir -p "$out"
cp .pyrite-sync "$out/sync.json"
lscpu > "$out/cpu.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
sha256sum "$G4BENCH" > "$out/g4bench.sha256"
py() { pixi run --as-is -e default python "$@"; }
adapter=checks/geant4_performance/geant4_spectral.py
case=spectral-v1-tungsten-300kev-tr0.3-0deg

# 1. raw audit, every workload, cold (warmup 0) so cold_serialized_request is reported
for spec in "A" "B --floor 1" "C --half-angle 15 --floor 10" "D --half-angle 30 --floor 1"; do
    read -ra opts <<< "$spec"
    w=${opts[0]}
    py "$adapter" run "$case" --workload "${opts[@]}" --histories 5000 --warmup 0 --seed 21 \
        --threads 8 --purpose stress-test --raw-audit --executable "$G4BENCH" \
        --output "$out/audit-$w.json"
done

# 2. independent shards
for i in 0 1 2; do
    py "$adapter" run "$case" --workload D --half-angle 30 --floor 1 --histories 20000 \
        --first-primary $(( i * 20000 )) --shard-index "$i" --warmup 0 --seed $(( 31 + i )) \
        --threads 10 --purpose accuracy-reference --executable "$G4BENCH" \
        --output "$out/shard-$i.json"
done
py "$adapter" merge "$out"/shard-{0,1,2}.json --expected-histories 60000 --output "$out/merged.json"
if py "$adapter" merge "$out"/shard-{0,2}.json --output "$out/gap.json" 2> "$out/gap.err"; then
    echo "gap merge was accepted" >&2
    exit 1
fi

# 3. memory/timing across N at 28 threads (queen CPUEfctv=28)
for n in 10000 100000 1000000; do
    # Whole adapter process tree (Python reduction included) for both recorders.
    /usr/bin/time -v pixi run --as-is -e default python checks/geant4_performance/geant4_bench.py \
        w-1MeV-100um \
        --histories "$n" --warmup $(( n / 100 )) --seed 41 --threads 28 \
        --executable "$G4BENCH" --tally absorbing --accuracy-only \
        --output "$out/legacy-$n.json" 2> "$out/legacy-$n.time"
    /usr/bin/time -v pixi run --as-is -e default python "$adapter" run \
        spectral-v1-tungsten-1000kev-tr0.3-0deg --workload D --half-angle 30 \
        --floor 10 --histories "$n" --warmup $(( n / 100 )) --seed 41 --threads 28 \
        --purpose profiling --executable "$G4BENCH" --output "$out/stream-$n.json" \
        2> "$out/stream-$n.time"
done
for n in 10000 100000; do
    py "$adapter" run spectral-v1-tungsten-1000kev-tr0.3-0deg --workload D --half-angle 30 \
        --floor 10 --histories "$n" --warmup $(( n / 100 )) --seed 41 --threads 28 \
        --purpose stress-test --raw-audit --raw-photon-capacity 200000 \
        --executable "$G4BENCH" --output "$out/rawaudit-$n.json"
done
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
