#!/usr/bin/env bash
#SBATCH --partition=cpu-dedicated
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
./preflight || exit 1
: "${G4_PREFIX:?set the pinned Geant4 installation}" "${OUTPUT:?set a new output directory}"
ulimit -c 0
export G4LEDATA="$G4_PREFIX/share/Geant4/data/EMLOW8.8"
export G4ENSDFSTATEDATA="$G4_PREFIX/share/Geant4/data/ENSDFSTATE3.0"
data_root="${G4_AUX_DATA:-$G4_PREFIX/share/Geant4/data}"
export G4LEVELGAMMADATA="$data_root/PhotonEvaporation6.1.2"
export G4RADIOACTIVEDATA="$data_root/RadioactiveDecay6.1.2"
export G4PARTICLEXSDATA="$data_root/G4PARTICLEXS4.2"
for dataset in "$G4LEDATA" "$G4ENSDFSTATEDATA" "$G4LEVELGAMMADATA" "$G4RADIOACTIVEDATA" "$G4PARTICLEXSDATA"; do
  test -d "$dataset" || { printf 'Missing Geant4 data directory %s\n' "$dataset" >&2; exit 1; }
done
mkdir "$OUTPUT"
source_dir="$PWD/checks/faddegon_pb"
export CASE_FILE="$source_dir/geant4-case.txt"
export BENCHMARK_EXE="$OUTPUT/build/faddegon_pb_geant4"
cmake -S "$source_dir" -B "$OUTPUT/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$G4_PREFIX" -DGeant4_DIR="$G4_PREFIX/lib/cmake/Geant4" \
  -DCMAKE_CXX_COMPILER="$G4_PREFIX/bin/x86_64-conda-linux-gnu-g++"
cmake --build "$OUTPUT/build" --parallel "$SLURM_CPUS_PER_TASK"
printf 'source_revision=%s\nslurm_job=%s\n' "$CODE_SHA" "$SLURM_JOB_ID" > "$OUTPUT/run.txt"
sha256sum "$CASE_FILE" "$BENCHMARK_EXE" "$G4_PREFIX"/lib/libG4{processes_core,run,materials,global}.so \
  >> "$OUTPUT/run.txt"
for dataset in "$G4LEDATA" "$G4ENSDFSTATEDATA" "$G4LEVELGAMMADATA" "$G4RADIOACTIVEDATA" "$G4PARTICLEXSDATA"; do
  (
    cd "$(dirname "$dataset")"
    find "$(basename "$dataset")" -type f -print0 | sort -z | xargs -0 sha256sum
  )
done > "$OUTPUT/geant4-data.sha256"
export LD_LIBRARY_PATH="$G4_PREFIX/lib"
if [[ ${TAG_LAYERS:-0} == 1 ]]; then export TAG_FLAG=--tag-layers; else export TAG_FLAG=""; fi
"$BENCHMARK_EXE" "$CASE_FILE" 8192 10421 "$OUTPUT/smoke.csv" ${TAG_FLAG:+"$TAG_FLAG"} > "$OUTPUT/smoke.log" 2>&1
grep -q '^complete 8192 seed 10421 ' "$OUTPUT/smoke.log"
test "$(wc -l < "$OUTPUT/smoke.csv")" -gt 1
seq 0 15 | xargs -n 1 -P "$SLURM_CPUS_PER_TASK" bash -c '
  set -euo pipefail
  shard=$1
  seed=$((1042000 + 1009 * shard))
  "$BENCHMARK_EXE" "$CASE_FILE" 32768 "$seed" "$OUTPUT/shard-$shard.csv" ${TAG_FLAG:+"$TAG_FLAG"} \
    > "$OUTPUT/shard-$shard.log" 2>&1
  grep -q "^complete 32768 seed $seed " "$OUTPUT/shard-$shard.log"
' run-shard
(
  cd "$OUTPUT"
  sha256sum shard-*.csv > tallies.sha256
)
