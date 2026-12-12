#!/bin/bash
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=01:20:00
set -euo pipefail

source "$1"
backend="$2"
env_name="$3"
route="$4"
cd "$PYRITE_HOME"
./preflight
export PATH="$HOME/.pixi/bin:$PATH"
if [[ "$backend" == rocm ]]; then
    set +u
    source checks/rocm/env.sh
    set -u
fi
export PYRITE_MC_BACKEND="$backend" PYRITE_MC_TRANSPORT_CORE=per-electron PYRITE_MATH=reproducible
export NUMBA_THREADING_LAYER=threadsafe NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export STREAM_GRID=final STREAM_CXR=mc MALLOC_MMAP_THRESHOLD_=16777216 PYRITE_FP64=0
issue=1694
if [[ "$route" == ranges ]]; then
    issue=1962
    export PYRITE_MC_TRANSPORT_PRECISION=fp64
elif [[ "$route" == baseline || "$route" == baseline-physical-cores ]]; then
    issue=1959
    export PYRITE_MC_TRANSPORT_PRECISION=fp64
fi
out="$HOME/runs/$issue/$SLURM_JOB_ID"
mkdir -p "$out"
hash_scope=(-maxdepth 1)
if [[ "$route" == qualification || "$route" == promotion ]]; then
    hash_scope=()
fi
trap 'cd "$out"; find . "${hash_scope[@]}" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS' EXIT
printf 'source=%s lock=%s catalog=%s\n' "$CODE_SHA" "$(sha256sum pixi.lock)" "$PYRITE_CATALOG"
pixi install --locked -e "$env_name"
pixi run --as-is -e "$env_name" pyrite tables verify > "$out/tables.txt" 2>&1
find "$PYRITE_CATALOG" -type f -print0 | sort -z | xargs -0 -r sha256sum > "$out/catalog.sha256"
probe_route="$route"
case "$route" in
    contrast|width|production|refusals|qualification|producers|promotion) probe_route=process ;;
    baseline-physical-cores) probe_route=baseline ;;
esac
probe=(pixi run --as-is -e "$env_name" python -m checks.gpu_feeding_probe "$probe_route" --backend "$backend")
run() {
    local tag="$1"
    shift
    echo "starting $route $tag $(date -Iseconds)"
    "${probe[@]}" --output "$out/$tag.json" "$@" > "$out/$tag.log" 2>&1 ||
        { cat "$out/$tag.log"; return 1; }
    cat "$out/$tag.log"
}

if [[ "$route" == baseline || "$route" == baseline-physical-cores ]]; then
    probe=(srun --cpu-bind=cores "${probe[@]}")
    srun --cpu-bind=cores bash -c 'taskset -pc $$; lscpu -e=CPU,CORE,SOCKET,NODE' > "$out/cpu-topology.txt"
    nvidia-smi -q > "$out/nvidia-smi.txt"
    baseline() {
        local tag="$1" histories="$2" cases="$3"
        local size=$((histories / 2))
        if (( size > 262144 )); then size=262144; fi
        local arms=(resident stream-5000 stream-auto "stream-$size" "overlap-$size" joined-cpu)
        if (( cases > 1 )); then arms+=(thread-4 thread-6 process-4); fi
        local options=()
        if [[ "$route" == baseline-physical-cores ]]; then
            arms=(resident thread-6 private-8 private-12 private-16)
            options+=(--baseline-physical-cores)
        fi
        local arm
        for arm in "${arms[@]}"; do
            run "$tag-first-$arm" --histories "$histories" --cases "$cases" \
                "${options[@]}" --baseline-first-use "$arm"
        done
        run "$tag-warm" --histories "$histories" --cases "$cases" "${options[@]}" --repeats 7
    }
    if [[ "$route" == baseline-physical-cores ]]; then
        baseline private-40k-12 40000 12
        baseline private-20k-24 20000 24
        exit 0
    fi
    baseline sweep-40k-12 40000 12
    baseline sweep-20k-24 20000 24
    baseline single-40k 40000 1
    export STREAM_CXR=none
    baseline sweep-brem-40k-12 40000 12
    baseline single-brem-40k 40000 1
    exit 0
fi

if [[ "$route" == ranges ]]; then
    lscpu -e=CPU,CORE,SOCKET,NODE > "$out/cpu-topology.txt" 2>&1 ||
        echo 'CPU topology unavailable, see affinity in JSON' >&2
    status=0
    for cxr in off on; do
        if [[ "$cxr" == off ]]; then export STREAM_CXR=none; else export STREAM_CXR=mc; fi
        run "ranges-cxr-$cxr-1024" --histories 1024 --range-block 128 --workers 4 --cases 4 --repeats 5 || status=1
        run "ranges-cxr-$cxr-40k" --histories 40000 --range-block 5000 --workers 4 --cases 4 --repeats 5 || status=1
    done
    exit "$status"
fi

if [[ "$route" == width || "$route" == production || "$route" == refusals || "$route" == qualification || "$route" == producers || "$route" == promotion ]]; then
    lscpu > "$out/lscpu.txt"
    cat /proc/self/cgroup > "$out/cgroup-memory.txt"
    pixi run --as-is -e "$env_name" python -c 'from pyrite.montecarlo.transport.host_memory import _cgroup_headroom_bytes, _cgroup_limit_bytes; print("limit", _cgroup_limit_bytes(), "headroom", _cgroup_headroom_bytes())' >> "$out/cgroup-memory.txt"
    if [[ "$route" == width ]]; then
        run width-lines --histories 20000 --cases 24 --contrast-block 5000 --width-screen --repeats 7
    elif [[ "$route" == production ]]; then
        nvidia-smi -q > "$out/nvidia-smi.txt"
        screen=(--contrast-block 5000 --production-screen --repeats 7)
        run production-20k-24 --histories 20000 --cases 24 "${screen[@]}"
        run production-40k-12 --histories 40000 --cases 12 "${screen[@]}"
        export STREAM_CXR=none
        run production-cxr-off-40k-12 --histories 40000 --cases 12 "${screen[@]}"
    elif [[ "$route" == refusals ]]; then
        run production-refusals --histories 20000 --cases 8 --production-refusals
    elif [[ "$route" == qualification ]]; then
        nvidia-smi -q > "$out/nvidia-smi.txt"
        run production-replay --histories 20000 --cases 8 --production-replay
        run production-40k-12 --histories 40000 --cases 12 --contrast-block 5000 --production-screen --repeats 7
    elif [[ "$route" == producers ]]; then
        nvidia-smi -q > "$out/nvidia-smi.txt"
        lscpu -e=CPU,CORE,SOCKET,NODE > "$out/cpu-topology.txt"
        run producers-40k-12 --histories 40000 --cases 12 --producer-sweep --repeats 10
    else
        nvidia-smi -q > "$out/nvidia-smi.txt"
        run public-six-20k --histories 20000 --cases 8 --production-replay
        run public-six-40k --histories 40000 --cases 8 --production-replay
    fi
    exit 0
fi

if [[ "$route" == contrast ]]; then
    run overlap-lines --histories 20000 --contrast-block 5000 --repeats 7
    export STREAM_CXR=none
    run overlap-brem --histories 20000 --contrast-block 5000 --repeats 5
    exit 0
fi

if [[ "$route" != public ]]; then
    run small --histories 1024
    run small-host --histories 1024 --trace --repeats 1
fi
run large --histories 20000
run heterogeneous --histories 20000 40000
run heterogeneous-host --histories 20000 40000 --trace --repeats 1
run injected-host --histories 20000 --trace --delay 3 --repeats 1

if [[ "$backend" == cuda ]]; then
    export TMPDIR="$out/nsys-tmp"
    mkdir -p "$TMPDIR"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
        --output="$out/heterogeneous-device" "${probe[@]}" --trace --nvtx --repeats 1 \
        --histories 20000 40000 --output "$out/heterogeneous-device.json" \
        > "$out/heterogeneous-device.log" 2>&1
    nsys export --type sqlite --force-overwrite=true --output="$out/heterogeneous-device.sqlite" \
        "$out/heterogeneous-device.nsys-rep"
else
    if command -v rocprofv3 >/dev/null; then
        rocprofv3 --kernel-trace --memory-copy-trace --output-format json --output-directory "$out" \
            -- "${probe[@]}" --trace --repeats 1 --histories 20000 40000 \
            --output "$out/heterogeneous-device.json" > "$out/heterogeneous-device.log" 2>&1
    else
        echo 'rocprofv3 unavailable on allocation' > "$out/heterogeneous-device.log"
    fi
fi
