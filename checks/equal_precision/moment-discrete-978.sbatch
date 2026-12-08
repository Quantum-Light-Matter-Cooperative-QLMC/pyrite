#!/bin/bash
# Submit one array per core from the clean pinned deployment (24 tasks each).
# Apply the exports from pyrite remote sync --pin before submission.
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
./preflight
export PATH="$HOME/.pixi/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
core=${CORE:?}
case "$core" in
    per-electron) env=runtime-cpu; export PYRITE_MC_BACKEND=cpu PYRITE_MC_TRANSPORT_PRECISION=fp64 ;;
    cuda) env=runtime-nvidia; export PYRITE_MC_BACKEND=cuda PYRITE_MC_TRANSPORT_PRECISION=mixed ;;
    *) exit 2 ;;
esac
# Install both locked environments and prepare stopping tables on the head
# node before submitting the arrays. The dedicated CPU node lacks gfortran.
policy=checks/equal_precision/moment-discrete-978.json
out="${OUT:?}/$core"
mkdir -p "$out"
read -r index seed case_id n batch cutoff < <(pixi run --as-is -e "$env" python -c '
import json, sys
p = json.load(open(sys.argv[1]))
index, seed_index = divmod(int(sys.argv[2]), len(p["seeds"]))
case_id, case = list(p["cases"].items())[index]
print(index, p["seeds"][seed_index], case_id, *case[sys.argv[3]], case["cutoff_eV"])
' "$policy" "$SLURM_ARRAY_TASK_ID" "$core")
printf 'Revision %s, case %s, seed %s, core %s, hosts %s\n' "${CODE_SHA:?}" "$case_id" "$seed" "$core" "$SLURM_JOB_NODELIST"
if [[ $core == cuda ]]; then nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; fi
variants=(exact table refined)
if (( seed % 2 == 0 )); then variants=(refined table exact); fi
for variant in "${variants[@]}"; do
    stem="$out/${case_id/:/-cut}-$seed-$variant"
    pixi run --as-is -e "$env" python checks/equal_precision/benchmark_moment_production.py \
        "$variant" "$stem-audit.json" "${case_id%%:*}" --cutoff-ev "$cutoff" \
        --histories "$n" --seed "$seed" --core "$core" --batch-histories "$batch" \
        --scratch-mib 4096 --probe-electrons 0 --max-steps 20000 --max-de-frac 0.05 \
        --output "$stem.json" > "$stem.log" 2>&1
    pixi run --as-is -e "$env" python -c '
import hashlib, json, os, sys
from pathlib import Path
path, protocol = map(Path, sys.argv[1:])
record = json.loads(path.read_bytes())
record["qualification_978"] = dict(
    revision=os.environ["CODE_SHA"], precision=os.environ["PYRITE_MC_TRANSPORT_PRECISION"],
    job_id=os.environ["SLURM_JOB_ID"], protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
)
temp = path.with_suffix(".tmp")
temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
temp.replace(path)
' "$stem.json" "$policy"
done
