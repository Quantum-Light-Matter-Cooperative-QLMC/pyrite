#!/bin/bash
#SBATCH --partition=cpu-dedicated
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=00:25:00
set -euo pipefail
./preflight
: "${G4_PREFIX:?set the pinned Geant4 installation}" "${OUTPUT:?set the campaign directory}"
: "${PYRITE_CATALOG:?set the transport catalog explicitly}"
export PATH="$HOME/.pixi/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export G4LEDATA="$G4_PREFIX/share/Geant4/data/EMLOW8.8"
export G4ENSDFSTATEDATA="$G4_PREFIX/share/Geant4/data/ENSDFSTATE3.0"

energy=$1
histories=$2
seed_base=$3
shift 3
arms=("$@")
task=${SLURM_ARRAY_TASK_ID:-0}
arm=${arms[task % ${#arms[@]}]}
seed=$((seed_base + task / ${#arms[@]}))
final="$OUTPUT/$arm/$seed"
mkdir -p "$OUTPUT/$arm"
if [[ -f "$final/SHA256SUMS" ]]; then
  (cd "$final" && sha256sum --check --quiet SHA256SUMS)
  exit
fi
dest=$(mktemp -d "$OUTPUT/$arm/.$seed.$SLURM_JOB_ID.XXXXXX")
printf 'source_revision=%s\njob=%s\nenergy_MeV=%s\nhistories=%s\nseed=%s\narm=%s\n' \
  "$CODE_SHA" "$SLURM_JOB_ID" "$energy" "$histories" "$seed" "$arm" > "$dest/run.log"

# All tasks in this campaign share a build and a locked runtime installation.
(
  flock -x 9
  if [[ ! -f "$OUTPUT/setup.ok" ]]; then
    pixi install --locked -e runtime-cpu
    cmake -S checks/geant4_performance/g4bench -B "$OUTPUT/build" -DCMAKE_BUILD_TYPE=Release \
      -DPYRITE_PINNED_PILOT=ON -DCMAKE_PREFIX_PATH="$G4_PREFIX" \
      -DGeant4_DIR="$G4_PREFIX/lib/cmake/Geant4" \
      -DCMAKE_CXX_COMPILER="$G4_PREFIX/bin/x86_64-conda-linux-gnu-g++" > "$OUTPUT/configure.log"
    cmake --build "$OUTPUT/build" -j 1 > "$OUTPUT/build.log"
    sha256sum "$OUTPUT/build/g4bench" | cut -d ' ' -f 1 > "$OUTPUT/g4bench.sha256"
    (
      cd "$G4_PREFIX"
      sha256sum lib/libG4processes_core.so lib/libG4materials.so lib/libG4global.so
    ) > "$OUTPUT/geant4-libraries.sha256"
    touch "$OUTPUT/setup.ok"
  fi
) 9>"$OUTPUT/setup.lock"

py=(pixi run --as-is -e runtime-cpu python -m)
case "$arm" in
  dpwa) options=(--elastic ss) ;;
  dpwa-tsai) options=(--brem-angular modified-tsai) ;;
  dpwa-no-recoil) options=(--no-brem-recoil 1) ;;
  dpwa-radiation-off) options=(--radiation-off 1) ;;
  dpwa-step) options=(--step-dr 0.0125 --step-final-um 2.5) ;;
  dpwa-em14) options=(--bins-per-decade 14) ;;
  dpwa-em28) options=(--bins-per-decade 28) ;;
  dpwa-em56) options=(--bins-per-decade 56) ;;
  dpwa-numeric-7) options=(--transport-event-seeds 1 --bins-per-decade 7) ;;
  dpwa-numeric-28) options=(--transport-event-seeds 1 --bins-per-decade 28) ;;
  dpwa-numeric-56) options=(--transport-event-seeds 1 --bins-per-decade 56) ;;
  dpwa-numeric-112) options=(--transport-event-seeds 1 --bins-per-decade 112) ;;
  dpwa-numeric-224) options=(--transport-event-seeds 1 --bins-per-decade 224) ;;
  dpwa-numeric-448) options=(--transport-event-seeds 1 --bins-per-decade 448) ;;
  dpwa-numeric-step1) options=(--transport-event-seeds 1 --bins-per-decade 112 --step-dr 0.00001 --step-final-um 0.02) ;;
  dpwa-numeric-step2) options=(--transport-event-seeds 1 --bins-per-decade 112 --step-dr 0.000005 --step-final-um 0.01) ;;
  pyrite-numeric-step1) options=(--max-de-frac 0.00001 --max-steps 1100000 --batch 4) ;;
  pyrite-numeric-step2) options=(--max-de-frac 0.000005 --max-steps 2100000 --batch 2) ;;
  pyrite-numeric-elsepa2) options=(--elsepa-energy-subdivisions 2) ;;
  pyrite-numeric-elsepa4) options=(--elsepa-energy-subdivisions 4) ;;
  gs) options=(--elastic gs) ;;
  gs-step) options=(--elastic gs --msc-range-factor 0.02 --step-dr 0.0125 --step-final-um 2.5) ;;
  wvi) options=(--elastic wvi) ;;
  wvi-step) options=(--elastic wvi --msc-range-factor 0.01 --step-dr 0.0125 --step-final-um 2.5) ;;
  gs-numeric-base|wvi-numeric-base)
    options=(--elastic "${arm%%-*}" --transport-event-seeds 1 --bins-per-decade 112) ;;
  gs-numeric-1|gs-numeric-2|gs-numeric-3|wvi-numeric-1|wvi-numeric-2|wvi-numeric-3)
    case "$arm" in
      gs-numeric-1) factor=0.02 ;;
      gs-numeric-2) factor=0.005 ;;
      gs-numeric-3) factor=0.00125 ;;
      wvi-numeric-1) factor=0.01 ;;
      wvi-numeric-2) factor=0.0025 ;;
      wvi-numeric-3) factor=0.000625 ;;
    esac
    options=(--elastic "${arm%%-*}" --transport-event-seeds 1 --bins-per-decade 112
      --msc-range-factor "$factor") ;;
  gs-numeric-cap4|gs-numeric-cap1|gs-numeric-cap025|wvi-numeric-cap4|wvi-numeric-cap1|wvi-numeric-cap025)
    case "${arm##*-}" in
      cap4) cap=4 ;;
      cap1) cap=1 ;;
      cap025) cap=0.25 ;;
    esac
    options=(--elastic "${arm%%-*}" --transport-event-seeds 1 --bins-per-decade 112
      --transport-max-step-um "$cap") ;;
  pyrite) options=() ;;
  pyrite-step) options=(--max-de-frac 0.003125) ;;
  pyrite-radiation-off) options=(--radiation-off) ;;
  pyrite-mixed) options=(--mixed) ;;
  pyrite-mixed-step) options=(--mixed --max-de-frac 0.0125 --mixed-max-step-um 0.25) ;;
  pyrite-mixed-numeric-base) options=(--mixed) ;;
  pyrite-mixed-numeric-1) options=(--mixed --mixed-max-step-um 0.25) ;;
  pyrite-mixed-numeric-2) options=(--mixed --mixed-max-step-um 0.0625) ;;
  pyrite-mixed-numeric-3) options=(--mixed --mixed-max-step-um 0.015625) ;;
  *) printf 'Unknown #1040 arm %s\n' "$arm" >&2; exit 2 ;;
esac

raw="$dest/track.rows"
if [[ "$arm" == pyrite* ]]; then
  "${py[@]}" checks.w_transport_tails.capture_pyrite "$energy" "$histories" "$seed" \
    "$dest/track" "${options[@]}" > "$dest/transport.log"
else
  LD_LIBRARY_PATH="$G4_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$OUTPUT/build/g4bench" --transport-capture 1 --material W --energy-kev "$((1000 * energy))" \
    --thickness-um 100 --warmup 0 --histories "$histories" --seed "$seed" \
    --output "$dest/track" "${options[@]}" > "$dest/transport.log"
  mv "$dest/track.t0.rows" "$raw"
fi
"${py[@]}" checks.w_transport_tails.reduce "$energy" "$histories" "$dest/occupation.npz" "$raw"
printf 'raw_bytes=%s\n' "$(stat -c %s -- "$raw")" >> "$dest/run.log"
artifacts=(occupation.npz run.log transport.log)
if [[ "$arm" != *-numeric-* ]] || (( seed - seed_base < ${KEEP_RAW_SEEDS:-2} )); then
  zstd -q -1 --rm "$raw"
  artifacts+=(track.rows.zst)
else
  rm -- "$raw"
fi
(
  cd "$dest"
  sha256sum "${artifacts[@]}" > SHA256SUMS
)
mv -T "$dest" "$final"
