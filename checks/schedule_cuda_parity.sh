#!/bin/bash
# Pass --main from cron to fetch and pin main. With no arguments, run the
# checkout containing this launcher (for a manual rehearsal of a chosen SHA).
# Evidence, locks and job logs live outside the checkout, which other sessions
# may delete or resync: VALIDATION_344_DIR (default ~/runs/344-validation).
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --main ) ]]; then
    echo "usage: schedule_cuda_parity.sh [--main]" >&2
    exit 2
fi
# Cron PATH is /usr/bin:/bin; the lab SLURM clients live in /usr/local/bin.
export PATH="$HOME/.pixi/bin:$PATH:/usr/local/bin"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
batch="$PWD/checks/scheduled_cuda_parity.sbatch"
evidence="${VALIDATION_344_DIR:-$HOME/runs/344-validation}"
mkdir -p "$evidence"
evidence=$(cd "$evidence" && pwd -P)
# Serialize cron/manual invocations, then refuse to accumulate pending jobs.
exec 9>"$evidence/submit.lock"
flock -n 9 || exit 0
active=$(squeue --noheader --user "$(id -un)" --name validation-344 --format '%i')
if [[ -n "$active" ]]; then
    echo "$(date -u +%FT%TZ) skipped: validation-344 already queued/running ($active)"
    exit 0
fi

if [[ ${1:-} == --main ]]; then
    nodes=$(sinfo --noheader --partition=gpu-cuda --format='%a %t')
    # A trailing '-' marks backfill planning. Queue behind that reservation.
    if ! grep -Eq '^up ((idle|mix|alloc)-?|plnd)$' <<< "$nodes"; then
        echo "No available gpu-cuda node for validation-344: $nodes" >&2
        exit 1
    fi

    # Never fetch into a deployment or fall back to last week's checkout.
    # FETCH_HEAD names the exact revision selected by this successful fetch.
    base="$evidence/weekly"
    repo=https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite.git
    if [[ ! -e "$base/source" ]]; then
        git init -q "$base/source"
        git -C "$base/source" remote add origin "$repo"
    fi
    cd "$base/source"
    if [[ ! -d .git || $(git config --get remote.origin.url) != "$repo" ]]; then
        echo "Unexpected validation checkout at $PWD" >&2
        exit 1
    fi
    changes=$(git status --porcelain)
    if [[ -n "$changes" ]]; then
        echo "Refusing to change dirty validation checkout at $PWD" >&2
        exit 1
    fi
    GIT_TERMINAL_PROMPT=0 git -c credential.helper= fetch -q --no-tags --depth=1 "$repo" refs/heads/main
    revision=$(git rev-parse --verify 'FETCH_HEAD^{commit}')
    git checkout -q --detach "$revision"
    echo "Preparing validation-344 for main $revision"

    # Use the lab host as its own transfer target. Isolate the submitter
    # from stored targets, catalog overrides and other active deployments.
    host=$(hostname -s)
    env -i HOME="$HOME" PATH="$PATH" PYRITE_CONFIG_DIR="$base/config" \
        PYRITE_REMOTE_HOST="$host" PYRITE_REMOTE_DIR="$base" PYRITE_HOME="$PWD" \
        PYRITE_CATALOG="$PWD/src/pyrite/data/catalog" PYRITE_USER_CATALOG="$base/user-catalog" \
        pixi run --locked -e runtime-cpu pyrite remote sync --pin
    cd "$base/deployments/${revision:0:12}"
    export CODE_SHA="$revision"
    ./preflight
else
    revision=$(sed -n 's/^code_revision: //p' .pyrite-sync 2>/dev/null || true)
fi

# gpu-cuda only: the plain gpu partition also spans the ROCm node.
# SLURM snapshots the launcher's batch script. SLURM_SUBMIT_DIR selects the
# code under test even if another main commit lands while the job is queued.
job=$(VALIDATION_344_DIR="$evidence" sbatch --parsable --dependency=singleton \
    --partition=gpu-cuda --gres=gpu:1 --export=ALL \
    --output="$evidence/validation-344-%j.log" "$batch")
printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$job" "${revision:-unknown}" \
    >> "$evidence/submissions.tsv"
echo "Submitted validation-344 job $job"
