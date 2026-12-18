---
name: remote-gpu-jobs
description: Use when preparing sweeps, heavy Monte Carlo, or GPU-bound PyRITE work; route compute to lab box through pyrite remote instead of local WSL.
---

# Remote GPU Jobs

Never run heavy sweep locally; WSL multiprocessing can OOM/crash.

## Pre-flight

Run before every submission; most failed remote runs were stale state.

1. Checkpoint first: with push authority, commit, push and open a draft PR
   (or ask the user to run Claude Code's `/ship`) so a session limit cannot
   strand the code behind a running job.
2. Code identity: commit the code under test and record `git rev-parse HEAD`
   in the job name or log. Benchmark and qualification jobs use
   `pyrite remote sync --pin` from a clean checkout. Use
   `pyrite run --remote --deployment SHA12` for generated jobs.
   Do not deploy benchmarks with manual `git archive` or rsync checkouts.
3. Scheduler: `ssh <host> sinfo -p gpu`; do not submit to a `drain`/`down`
   node (`--exclude=<node>`). A job pending for minutes is checked with
   `squeue`/`sacct`, not waited on.
4. Environment: the box needs `pixi` (default `~/.pixi/bin/pixi`, target
   field `pixi`); install-mode jobs run `pixi install --locked -e <env>` from
   the synced `pixi.lock`. Existing vendor defaults stay unchanged. Prefer
   explicit `runtime-cpu`, `runtime-nvidia`, or `runtime-amd` for production
   simulations; retain developer environments for tests and plots.
   For opt-in `env_transfer=pack` targets, submit from the contributor
   environment with `pixi-pack` installed; check `pixi-unpack` on compute-node
   PATH, shared cache space, and transfer host. AMD source builds are not packable.
   The queue unpacks offline and logs the lock hash; do not install on-node.
5. Ad-hoc `sbatch` scripts must enter the pinned deployment, apply the exports
   printed by `sync --pin`, and run `./preflight || exit 1` as the first check
   before any install or benchmark work. For install-mode jobs, add
   `$HOME/.pixi/bin` to `PATH`, run `pixi install --locked -e <env>` once, and
   launch Python with `pixi run --as-is -e <env>`. Set `--mem`. The `gpu`
   partition rejects `--exclusive`.
6. Record job IDs in the issue's `## Progress` section and keep working; post
   results when the job ends. To collect results without a live session, a
   headless follow-up works:
   `claude -p "Collect results of job <id> for issue #<n> and update its Progress section"`.

## Run

1. Run `pyrite remote sync` only when an explicit standalone sync is needed;
   submission syncs by default.
2. Submit with `pyrite run [PROFILE] --remote`; use `-m MATERIAL` for one member.
3. Observe with `pyrite remote job status`, `pyrite remote job logs --follow`, or `pyrite remote job attach`.
4. Pull results with `pyrite remote pull <profiles-or-stems...>`.
5. Cancel with `pyrite remote job stop <job-id>`; later submission resumes checkpoints.

Default ~60-minute SLURM chunks provide scheduler yield points and checkpoint
resume; override with `pyrite run ... --remote --chunk-minutes N` (remote only). `--chunk-minutes 0` monopolizes one allocation;
use only with confirmed box availability.
