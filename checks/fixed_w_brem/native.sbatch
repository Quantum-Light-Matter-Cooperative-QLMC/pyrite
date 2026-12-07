#!/bin/bash
#SBATCH --partition=cpu-dedicated
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:12:00
set -euo pipefail
./preflight
: "${G4_PREFIX:?set the pinned Geant4 installation}" "${OUTPUT:?set a new output directory}"
export G4LEDATA="$G4_PREFIX/share/Geant4/data/EMLOW8.8"
export G4ENSDFSTATEDATA="$G4_PREFIX/share/Geant4/data/ENSDFSTATE3.0"
mkdir "$OUTPUT"
cmake -S checks/fixed_w_brem -B "$OUTPUT/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$G4_PREFIX" -DGeant4_DIR="$G4_PREFIX/lib/cmake/Geant4" \
  -DCMAKE_CXX_COMPILER="$G4_PREFIX/bin/x86_64-conda-linux-gnu-g++" > "$OUTPUT/configure.log"
cmake --build "$OUTPUT/build" -j 2 > "$OUTPUT/build.log"
probe="$OUTPUT/build/fixed_w_brem"
printf 'source_revision=%s\nslurm_job=%s\n' "$CODE_SHA" "$SLURM_JOB_ID" > "$OUTPUT/run.log"
(
  cd "$OUTPUT/build"
  sha256sum fixed_w_brem
) >> "$OUTPUT/run.log"
(
  cd "$G4_PREFIX"
  sha256sum lib/libG4processes_core.so lib/libG4materials.so lib/libG4global.so
) >> "$OUTPUT/run.log"
export LD_LIBRARY_PATH="$G4_PREFIX/lib"
# Trace one call per state to discover the actual data files opened by the probe.
strace -qq -e trace=openat -o "$OUTPUT/opens.log" "$probe" 1 > "$OUTPUT/smoke.csv"
sed -n 's/^.*openat(.*"\([^"]*\)".*) *= *[0-9][0-9]*$/\1/p' "$OUTPUT/opens.log" \
  | awk -v prefix="$G4_PREFIX/share/Geant4/data/" 'index($0, prefix) == 1 {print substr($0, length(prefix) + 1)}' \
  | sort -u > "$OUTPUT/data-files.txt"
(
  cd "$G4_PREFIX/share/Geant4/data"
  while IFS= read -r data; do sha256sum "$data"; done < "$OUTPUT/data-files.txt"
) > "$OUTPUT/geant4-data.sha256"
test -s "$OUTPUT/geant4-data.sha256"
"$probe" 500000 > "$OUTPUT/native.csv"
