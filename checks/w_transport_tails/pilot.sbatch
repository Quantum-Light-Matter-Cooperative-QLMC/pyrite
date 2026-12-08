#!/bin/bash
#SBATCH --partition=cpu-dedicated
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:30:00
set -euo pipefail
./preflight
: "${G4_PREFIX:?set the pinned Geant4 installation}" "${OUTPUT:?set a new output directory}"
: "${PYRITE_CATALOG:?set the transport catalog explicitly}"
export PATH="$HOME/.pixi/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export G4LEDATA="$G4_PREFIX/share/Geant4/data/EMLOW8.8"
export G4ENSDFSTATEDATA="$G4_PREFIX/share/Geant4/data/ENSDFSTATE3.0"
export LD_LIBRARY_PATH="$G4_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir "$OUTPUT"
printf 'source_revision=%s\nslurm_job=%s\n' "$CODE_SHA" "$SLURM_JOB_ID" > "$OUTPUT/run.log"
pixi install --locked -e runtime-cpu
cmake -S checks/geant4_performance/g4bench -B "$OUTPUT/build" -DCMAKE_BUILD_TYPE=Release \
  -DPYRITE_PINNED_PILOT=ON -DCMAKE_PREFIX_PATH="$G4_PREFIX" \
  -DGeant4_DIR="$G4_PREFIX/lib/cmake/Geant4" \
  -DCMAKE_CXX_COMPILER="$G4_PREFIX/bin/x86_64-conda-linux-gnu-g++" > "$OUTPUT/configure.log"
cmake --build "$OUTPUT/build" -j 2 > "$OUTPUT/build.log"
(
  cd "$G4_PREFIX"
  sha256sum lib/libG4processes_core.so lib/libG4materials.so lib/libG4global.so
) > "$OUTPUT/geant4-libraries.sha256"
g4="$OUTPUT/build/g4bench"
energy=${1:-30}
histories=${2:-128}
seed=${3:-104031}
run_python=(pixi run --as-is -e runtime-cpu python -m)
reduce() {
  local label=$1
  shift
  "${run_python[@]}" checks.w_transport_tails.reduce "$energy" "$histories" \
    "$OUTPUT/$label.npz" "$@"
}
run_g4() {
  local label=$1
  shift
  "$g4" --transport-capture 1 --material W --energy-kev "$((1000 * energy))" \
    --thickness-um 100 --warmup 0 --histories "$histories" --seed "$seed" \
    --output "$OUTPUT/$label" "$@" > "$OUTPUT/$label.log"
  reduce "$label" "$OUTPUT/$label.t0.rows"
}
run_pyrite() {
  local label=$1
  shift
  "${run_python[@]}" checks.w_transport_tails.capture_pyrite "$energy" "$histories" "$seed" \
    "$OUTPUT/$label" "$@" > "$OUTPUT/$label.log"
  reduce "$label" "$OUTPUT/$label.rows"
}
# Trace which data files the initialized elastic/radiative arms actually read.
for elastic in ss gs wvi; do
  strace -qq -e trace=openat -o "$OUTPUT/opens-$elastic.txt" "$g4" \
    --transport-capture 1 --material W --energy-kev "$((1000 * energy))" \
    --thickness-um 100 --warmup 0 --histories 1 --seed "$seed" --elastic "$elastic" \
    --output "$OUTPUT/trace-$elastic" > "$OUTPUT/trace-$elastic.log"
done
sed -n 's/^.*openat(.*"\([^"]*\)".*) *= *[0-9][0-9]*$/\1/p' "$OUTPUT"/opens-*.txt \
  | awk -v prefix="$G4_PREFIX/share/Geant4/data/" 'index($0, prefix) == 1 {print substr($0, length(prefix) + 1)}' \
  | sort -u > "$OUTPUT/geant4-data-files.txt"
test -s "$OUTPUT/geant4-data-files.txt"
(
  cd "$G4_PREFIX/share/Geant4/data"
  while IFS= read -r file; do sha256sum -- "$file"; done < "$OUTPUT/geant4-data-files.txt"
) > "$OUTPUT/geant4-data.sha256"
run_g4 ss --brem-angular 2bs
run_g4 ss-modified-tsai --brem-angular modified-tsai
run_g4 ss-no-recoil --no-brem-recoil 1
run_g4 ss-radiation-off --radiation-off 1
run_g4 ss-step --step-dr 0.05 --step-final-um 10
run_g4 ss-tables --bins-per-decade 28
run_g4 gs --elastic gs
run_g4 wvi --elastic wvi
run_pyrite pyrite-ss
run_pyrite pyrite-step --max-de-frac 0.0125
run_pyrite pyrite-mixed --mixed
run_pyrite pyrite-radiation-off --radiation-off
# Only top-level study products enter the evidence manifest.
(
  cd "$OUTPUT"
  sha256sum -- ./*.rows ./*.npz ./*.log ./*.sha256 build/g4bench > SHA256SUMS
)
