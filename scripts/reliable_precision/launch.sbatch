#!/bin/bash
# Supply the target's GPU partition, resources, wall clock and output log to sbatch.
set -euo pipefail
action=$1
root=$2
science=$3
export PATH="$HOME/.pixi/bin:$PATH"
./preflight
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "$action" == run && ! -f "$root/seal.json" ]]; then
    pixi run --locked -e runtime-cpu python -m scripts.reliable_precision.driver \
        seal "$root" --bundle "$4" --science "$science"
fi
pixi run --locked -e runtime-cpu python -m scripts.reliable_precision.driver \
    "$action" "$root" --science "$science"
pixi run --locked -e runtime-cpu python -m scripts.reliable_precision.driver audit "$root"
