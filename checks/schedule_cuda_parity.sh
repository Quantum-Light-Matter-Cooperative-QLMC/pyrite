#!/bin/bash
# Weekly lab-host entry point. Run from cron against a dedicated synced checkout.
# Evidence, locks and job logs live outside the checkout, which other sessions
# may delete or resync: VALIDATION_344_DIR (default ~/runs/344-validation).
set -euo pipefail
# Cron PATH is /usr/bin:/bin; the lab SLURM clients live in /usr/local/bin.
export PATH="$HOME/.pixi/bin:$PATH:/usr/local/bin"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
evidence="${VALIDATION_344_DIR:-$HOME/runs/344-validation}"
mkdir -p "$evidence"
# Serialize cron/manual invocations, then refuse to accumulate pending jobs.
exec 9>"$evidence/submit.lock"
flock -n 9 || exit 0
active=$(squeue --noheader --user "$(id -un)" --name validation-344 --format '%i')
if [[ -n "$active" ]]; then
    echo "$(date -u +%FT%TZ) skipped: validation-344 already queued/running ($active)"
    exit 0
fi
# gpu-cuda only: the plain gpu partition also spans the ROCm node.
# Keep jobs mutually exclusive even against a concurrent manual submission.
job=$(VALIDATION_344_DIR="$evidence" sbatch --parsable --dependency=singleton \
    --partition=gpu-cuda --gres=gpu:1 --export=ALL \
    --output="$evidence/validation-344-%j.log" checks/scheduled_cuda_parity.sbatch)
# The synced tree is not a repository; `pyrite remote sync` stamps its revision.
revision=$(sed -n 's/^code_revision: //p' .pyrite-sync 2>/dev/null || true)
printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$job" "${revision:-unknown}" \
    >> "$evidence/submissions.tsv"
echo "Submitted validation-344 job $job"
