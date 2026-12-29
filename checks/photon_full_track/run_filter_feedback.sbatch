#!/bin/bash
#SBATCH --job-name=filter2063
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00
# Submit with the exports from pyrite remote sync --pin. See README.md.
set -euo pipefail
export PATH="$HOME/.pixi/bin:$PATH"
export PYRITE_MC_BACKEND=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
cd "${PYRITE_HOME:?}"
./preflight || exit 1
echo "Code $CODE_SHA"
check="$PYRITE_HOME/checks/photon_full_track"
root="$HOME/runs/2063"
mode=$1
shard=${SLURM_ARRAY_TASK_ID:-0}
work="$root/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
if [[ $mode == setup ]]; then
    pixi install --locked -e runtime-cpu
    setup="$work"
else
    setup="$root/$2"
    printf -v work '%s/shard-%04d' "$work" "$shard"
fi
mkdir -p "$work"
cd "$work"
printf '%s\n' "$CODE_SHA" > revision
run_check() {
    pixi run --as-is -e runtime-cpu --manifest-path "$PYRITE_HOME" python "$check/filter_feedback.py" "$@"
}
run_python_score() {
    local label=$1 seed=$2
    shift 2
    /usr/bin/time -f '%e %M' -o "$label.resources" pixi run --as-is -e runtime-cpu \
        --manifest-path "$PYRITE_HOME" python "$check/filter_feedback.py" pyrite "$label.json.gz" \
        --events 8 --seed "$seed" "$@"
}
# Use an isolated copy of the #2048 filtered build inputs. Pin source and
# library contents independently of their host-specific paths.
previous=$(cat "$HOME/runs/2048/22917/build-directory.txt")
g4="$previous/geant4-env"
export MAMBA_ROOT_PREFIX="$previous/mamba" CONDA_PKGS_DIRS="$previous/packages"
reference() {
    /usr/bin/time -f '%e %M' -o "$1.resources" pixi exec --spec micromamba --channel conda-forge \
        micromamba run -p "$g4" "$setup/build/TestEm5" "$work/$1.mac" > "$1.log" 2>&1
}
run_reference_score() {
    local label=$1 seed=$2
    shift 2
    local args=(--events 25000 --seed "$seed" "$@")
    run_check macro "$label.mac" "${args[@]}"
    reference "$label"
    gzip "$label.log"
    run_check reduce "$label.json.gz" --log "$label.log.gz" --macro "$label.mac" "${args[@]}"
}
source_hash() {
    (cd "$1" && { find include src -type f -print0; printf 'CMakeLists.txt\0TestEm5.cc\0'; } \
        | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
}
if [[ $mode == setup ]]; then
    cp -a "$(cat "$HOME/runs/2048/23064/build-directory.txt")/filtered" TestEm5
    test "$(source_hash TestEm5)" = ca39567c1f23f30e6207484e268eafa398a204a6ee297c09edec597e457985d9
    patch --batch --fuzz=0 -p1 -d TestEm5 < "$check/filter-lineage.patch"
    source_hash TestEm5 > patched.sha256
    (cd "$g4" && sha256sum lib/libG4*.so) > libraries.sha256
    (cd "$g4/share/Geant4/data" && find EMLOW8.8 -type f -print0 | LC_ALL=C sort -z \
        | xargs -0 sha256sum | sha256sum) > emlow.sha256
    cmake -S TestEm5 -B build -DCMAKE_BUILD_TYPE=Release \
        -DGeant4_DIR="$g4/lib/cmake/Geant4" -DCMAKE_PREFIX_PATH="$g4" \
        -DCMAKE_CXX_COMPILER="$g4/bin/x86_64-conda-linux-gnu-g++"
    cmake --build build -j "$SLURM_CPUS_PER_TASK"
    sha256sum build/TestEm5 > executable.sha256
    run_check probes
    for name in forward reverse miss; do reference "$name"; done
    run_check verify-paths
    run_reference_score geant4 20630100
    run_reference_score geant4-veto 20630101 --veto
    run_python_score pyrite 20630000 --verify-untagged
    run_python_score pyrite-veto 20630000 --veto
    sha256sum -- revision *.json* *.resources *.mac *.log* *.sha256 > SHA256SUMS
else
    test -s "$setup/paths.json"
    if [[ $mode == geant4 ]]; then
        (cd "$setup" && sha256sum --check executable.sha256)
        (cd "$g4" && sha256sum --quiet --check "$setup/libraries.sha256")
        run_reference_score geant4 "$(($3 + shard))"
        sha256sum revision geant4.* > SHA256SUMS
    elif [[ $mode == pyrite ]]; then
        run_python_score pyrite "$(($3 + shard))"
        sha256sum revision pyrite.* > SHA256SUMS
    else
        exit 2
    fi
fi
