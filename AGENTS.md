# PyRITE agent contract

Keep replies terse; preserve technical substance. Fragments OK. Drop filler,
pleasantries, and hedging. Use normal clarity for security, irreversible
actions, or ambiguity. Code, commits, PR text, quotations, and user-requested
prose keep required format.

## Start here

- Read the `docs/repo_map.md` front page before source exploration; open the
  `docs/repo-map/` detail page for the area you touch.
- Use Serena for symbol-level navigation: definitions, references, callers, and
  call sites across the CLI/domain boundary. Use `rg` or direct reads for exact
  text, non-code, generated files, and targeted searches. `src/` is ~340k lines;
  prefer Serena for cross-file symbol relationships and avoid broad source dumps.
  Serena starts with `--project-from-cwd`, so every worktree is pre-activated:
  skip `activate_project`, onboarding, and the instructions manual unless
  troubleshooting Serena. No hook forces Serena use (`serena-hooks remind`
  denied ordinary Read-before-Edit loops); choosing the right tool is on you.
- `README.md` owns science/install/primary workflow. Before writing docs,
  classify the reader's need (tutorial, how-to, reference, or explanation),
  find the canonical page, and follow `docs/repo-design/documentation.md`.
  Use `tutorial-authoring` for `docs/notebooks/`, `documentation-maintenance`
  for other docs; preserve API ownership, units, evidence and stable links.
  Backlog: GitHub Issues
  (`gh issue list`). Status labels (one per open issue): `needs-triage`,
  `backlog`, `active`, `gated`, `paused`. Area labels: `physics`, `cli`,
  `api`, `notebooks`, `tests`, `performance`, `remote`, `geometry`,
  `validation`, `materials`, `infrastructure`, `refactor`. Type: built-in
  `bug`/`enhancement`/`documentation`/`question`. Legacy `status:backlog`/`status:active` equal
  their bare forms; replace them with the bare label when editing an issue.
- Use Context7 only for current external-library docs. Headroom shapes agent and
  tool output; it is not a shell wrapper or code index. Do not use Tokensave or
  RTK.

## Canonical commands

Use project runner; never bare `pytest`, `.venv/bin/python`, or path-hack imports.
Discover task entry points with `pixi task list -e <environment>`.
Prefer `pixi run --locked verify-quick` for focused static gates (no docs or
pytest), `pixi run --locked verify` for the full non-test gate, and
`pixi run --locked test PATH` or `pixi run --locked test-suite SUITE` for tests.
Existing `pyrite-dev` commands below remain supported; task wrappers preserve
argument forwarding, suite ownership, and adaptive worker policy.
`quality`, `test-physics`, and `packaging` are focused opt-in environments;
use `default`/`py314` for full test coverage, not lean `runtime-*` environments.
After manifest edits run `pixi lock` and `pixi run --locked doctor --lock`.
If the lock blocks activation, `python3 src/pyrite/devtools/workspace_doctor.py --lock`
is a stdlib-only diagnostic exception to the normal interpreter rule. Do not
bypass a stale lock with `--frozen`. CI matrices come from
`src/pyrite/devtools/suite_inventory.py`, not duplicate YAML suite lists.

```bash
pixi run pyrite-dev test path/to/test.py -k test_name
pixi run pyrite-dev test-suite transport
pixi run pyrite-dev test-suite transport-collisions
pixi run pyrite-dev test-suite transport-cascades
pixi run pyrite-dev test-suite transport-runner
pixi run pyrite-dev test-suite spectrum
pixi run pyrite-dev test-suite spectrum-coherent
pixi run pyrite-dev test-suite spectrum-brem
pixi run pyrite-dev test-suite quantum
pixi run pyrite-dev test-suite channeling
pixi run pyrite-dev test-suite energy-grid
pixi run pyrite-dev test-suite materials
pixi run pyrite-dev test-suite xsgen
pixi run pyrite-dev test-suite core
pixi run pyrite-dev test-suite cli
pixi run pyrite-dev test-suite apps
pixi run pyrite-dev test-suite packaging
pixi run pyrite-dev test --slow path/to/test.py
pixi run pyrite-dev lint
pixi run pyrite-dev format
pixi run pyrite-dev typecheck
pixi run pyrite-dev check-lines
pixi run pyrite-dev complexity --check
pixi run pyrite-dev nbstrip
pixi run pyrite-dev docs
pixi run pyrite-dev verify
pixi run pyrite-dev precommit
```

`pixi run` uses the `default` environment (Python 3.13, every dependency
group). Others: `-e py314`, `-e docs`, GPU `-e nvidia|amd|intel`, `-e svml`
(Intel SVML Numba; restrictive terms in `docs/development/licenses/LICENSE-SVML.md`), `-e viz`. Layout
and channel policy: `docs/repo-design/development-workspace.md`. Never use
`uv`, `pip install` into `.pixi/`, or another interpreter. If the package cache
is not writable, set `PIXI_CACHE_DIR=/tmp/pyrite-pixi-cache`. Remote targets
with `env_transfer=pack` are an explicit exception to editable checkout
installation: build a project wheel on the submitter, then let `pixi-unpack`
install it into a content-keyed prefix outside `.pixi/` without network access.
The docs
feature keeps marimo's internal uv tool/cache dirs under `.pixi/`, so sandboxed
docs builds need no extra setup.

## Choose tests by impact

Start with the changed behavior's test node or owning module. Trace callers and
consumers before selecting neighboring tests; use a domain suite only when the
change spans that domain or its shared fixtures. Never default to the full
suite, `core`, or `integration` for a local edit. `core` is a residual partition,
not an aggregate safety check. Re-run only after a new change, failure, or
unresolved concern. Inert docs/guidance edits need their relevant static checks,
not simulation tests.

| Changed surface | Smallest useful coverage; widen only if affected |
|---|---|
| Flight integration, beam/RNG, geometry | Matching `tests/montecarlo/transport/` modules; add affected runner/segment/spectrum consumers when event or trajectory contracts change. Broader: `transport`. |
| Collision/stopping/straggling physics | Matching atomic, shell, elastic or stopping tests. Broader: `transport-collisions`; radiative flights, secondaries, pair/positron cascades: `transport-cascades`. |
| Runner/resource/trajectory plumbing | Matching adaptive/block/dispatch/artifact tests. Broader: `transport-runner`. |
| Radiation scoring/reduction | Matching spectrum tests; add affected grid/result consumers for changed grid/shape/normalization contracts. Broader: `spectrum` for shared/incoherent CXR, `spectrum-coherent` for coherent/temporal, `spectrum-brem` for bremsstrahlung. These are disjoint, not aggregates. |
| Quantum channeling physics | Bound-state, density-matrix, MCWF, scattering-operator or dipole-emission module. Broader: `quantum`. |
| Channeling integration | Matching selection/handoff/replay/producer tests. Broader: `channeling`; add quantum solver tests only if that physics changed. |
| Energy-grid policy/artifacts | Matching `tests/energy-grid/` modules and affected spectrum consumers. Broader: `energy-grid`; CLI wiring stays in `cli`. |
| Catalog/materials/tables | Matching `tests/materials/` or `tests/xsgen/` modules; use `regen-golden` only for authorized catalog changes and check affected grid/transport consumers. Broader: `materials`/`xsgen`. |
| CLI or app | Affected command/app module, plus owning domain tests only if underlying behavior changed. Broader: `cli`/`apps`. |
| Checkpoints/results/instrument/API | Matching modules under `tests/checkpoint/`, `results/`, `observations/`, `detectors/`, `instrument/`, `campaign/`, or `scan/`; add concrete serialization/public callers, not all of `core`. |
| Developer runner/suite ownership | `tests/dev/test_dev_cli.py`; packaging/import changes add corresponding public export/package tests. Broader: `packaging`. |

Select slow tests explicitly by node ID, or put `--slow` before test paths;
do not enable every slow test just to exercise one changed path. Full
`pyrite-dev test --slow` and CPU `test --slow --numba --cov` are explicit
release/audit operations; CI runs every primary domain with slow tests on both
supported Python versions. `verify` runs types, lint/format checks, source
line budgets, the complexity ratchet, API checks, docs, and import-linter; it
never runs pytest or changes formatting. HTML docs builds validate and render
cached tutorial outputs without executing tutorials. Explicit capture uses
`docs/_notebooks.py`; prefer native Marimo sessions plus their small `.marimo`
page descriptors. Retain legacy `.ipynb` captures until individually promoted.
Do not add duplicate authored tutorials or separate HTML/provenance exports.

## Work rules

- The vendored `marimo-pair` skill uses upstream environment examples. In
  this repository, replace its `uv run` and `.venv` commands with
  `pixi run --locked` in the appropriate environment. Do not edit its
  hash-recorded upstream files or the generated skill mirror for this override.
- Make smallest owning change. Preserve unrelated dirty-tree work.
- Prefer reusable logic in `src/pyrite/`; keep marimo apps thin. Keep notebook
  sources output-free; tutorial snapshot regeneration follows `tutorial-authoring`.
  Run `pixi run marimo check <app.py>` after marimo edits.
- Invoke matching repo skill for CLI, notebooks, Monte Carlo, performance,
  physics, docs, runtime, remote GPU, regression, catalog-golden, or backlog
  work.
- CLI changes preserve documented command/help/output/exit contracts and
  regenerate `docs/repo-design/cli/cli-reference.md`.
- Never bump the version outside a release PR (`docs/repo-design/releasing.md`,
  `release` skill). A PR that changes default numerical output bumps the
  relevant `*_MODEL` marker or `tables-*-N` tag in that PR.
- Heavy sweeps/GPU work use `pyrite remote`; never run locally.
- Add imports with first use. Verify with smallest useful command.
- See the [checks helper lookup](checks/README.md#reusing-helpers-and-adding-a-check)
  before adding a durable check. Use ignored `scratch/` for disposable probes.
- A new or renamed `checks/*.py` must, in the same commit, get a
  `CHECK_LEDGER_IDS` entry in `src/pyrite/validation/check_records.py` (its
  ledger ids, or `()`) and rows in both `checks/README.md` tables (catalog
  and cost). Any new `scripts/` entry needs a row in `scripts/README.md`.
  Then run `tests/dev/test_validation_check_records.py`; CI `core` fails otherwise.
- Public API changes follow [the API checklist](docs/development/api-policy.md#before-approving-a-public-feature):
  owner/status, canonical imports and aliases, compatibility, units/defaults,
  dependencies, docs/tests, and serialization/scientific identity. Update
  `src/api-surface.toml`; run `pyrite-dev api check` and `api check --imports`.
- After editing `src/pyrite/` routines, run `pyrite-dev complexity --check`. On
  a new or worsened CC > 20 routine, simplify it; if the branching is inherent,
  run `complexity --write` and justify each added/raised baseline entry in the
  PR. Never split code only to pass the metric. Policy:
  `docs/repo-design/complexity.md`.
- New tests >5 s wall or with large peak RSS get `@pytest.mark.slow`
  (default runs skip them; CI runs them). Check with `--durations=0`.
- When a `*_MODEL` marker or `tables-*-N` tag changes, re-mint identity pins in
  one pass: `pyrite-dev test-suite identity-pins --update-pins`, review the
  `tests/data/identity-pins.json` / physics-baseline diff, then `rg` for any
  other derived digest outside that registry.

## Shell, runs, and shipping

- Claude Code's tool shell is pinned to bash (`CLAUDE_CODE_SHELL` in
  `.claude/settings.json`), but other agents and humans may run zsh, which
  does not word-split unquoted `$var`:
  `for f in $files` loops once over the whole string. Write commands that
  behave the same in bash and zsh: arrays (`files=(a b)`; `"${files[@]}"`),
  newline loops (`cmd | while IFS= read -r f; do ...; done`), or
  `xargs -0`/`git ... -z`; never rely on splitting a string variable.
  Wrap bash-only scripts in `bash -c '...'`; zsh also aborts on unmatched
  globs, so quote patterns passed to `rg`, `git` and `find`. Run `gh` from
  inside the worktree.
- Never mask a gate's exit code: no `| tail`/`| grep` on lint, test or verify
  without `set -o pipefail`; prefer `cmd > scratch/x.log 2>&1; echo rc=$?`.
- Local tests: `pyrite-dev test` sizes workers by memory; never raise `-n`.
  That budget is a heuristic, not a memory limit. Full `--slow` audits and
  isolated multi-GiB tests belong on the remote box; see the measured
  [slow-test audit](docs/repo-design/compute/slow-test-audit.md). Parallel
  runs already default BLAS/OpenMP to 1 thread per worker (caller env wins);
  benchmark larger thread counts explicitly.
  Cap heavy local probes with
  `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 ...`.
  After a squash/rebase with no content change, rerun only focused tests;
  leave domain suites to CI.
- Format only changed paths (`pixi run --locked ruff format <paths>`); CI formats PRs.
  Preview or fix ordinary Python with `pixi run --locked lint-diff <paths>` or
  `pixi run --locked lint-fix <paths>`. Repo-wide `fix`/`fmt` only when asked.
  Never override the nested Ruff configs in `src/pyrite/apps`, `docs/notebooks`,
  `docs/examples`, or `docs/demo`: lint fixes are disabled there because cell
  returns and final expressions are Marimo graph wiring. Review findings by
  hand and run `pixi run --locked marimo check <app.py>` after edits. New Marimo
  sources must live in a protected directory. Never enable unsafe fixes globally.
  CLI flags override the repository Ruff config: `--select` re-enables ignored rules, and
  `--fixable`/`--extend-fixable` bypass the Marimo fix ban. One-off fixes name
  exact codes, skip Marimo paths, and get reviewed and tested ([Ruff policy](docs/repo-design/development-workspace.md#ruff-policy)).
- Kill processes by PID (`pgrep -a`, then `kill <pid>`); never `pkill`/`killall`
  patterns, which can match the agent's own shell. Never `git add .`/`-A`.
  `.agents/hooks/guard_bash.sh` blocks these and non-lease force pushes.
- Ship in checkpoints: with push authority, commit, push and open a draft PR
  before any remote/GPU job or long check, so a session limit strands only
  evidence. Before pushing, verify, rebase onto `main`, and check remote/PR
  state; record progress in the issue. In Claude Code, `/ship` does this
  publishing (see Task dispatch).
- Remote runs start with the `remote-gpu-jobs` pre-flight (synced SHA, node
  state, `pixi` on PATH, explicit catalog env). Record job IDs in the issue's
  `## Progress` section instead of blocking on them.
- Zotero: an empty search or children listing is not proof of absence. Retry,
  search attachments by parent title/DOI, then ask the user before concluding a
  source or SI is missing.

## Task dispatch

- Use `triage` for new `>user<` prose, GitHub issues labeled `needs-triage` or
  with no status label, or `/triage <text>` direct input. It turns the task into a canonical
  GitHub issue (executable body, area/type labels, `backlog`,
  native dependency relations), then stops for review. It never implements and
  creates no branches, worktrees, task docs, commits, or pushes.
- Use `dispatch-task` to route reviewed backlog work. It creates or reuses the
  linked `issue-<n>-<slug>` branch/worktree (`.worktrees/`), moves the issue to
  `active`, writes explicit authority/acceptance handoff, then selects:
  `implement-task-lite` for small mechanical slices, `implement-task` for
  normal checklist slices, or `lead-task` for complex/integrating ownership.
  It also owns landed teardown: close the issue, promote durable content, hand
  worktree/ref removal to `repo-cleanup`.
- Claude Code's built-in `/ship` publishes a branch: it commits and pushes,
  opens a PR if the branch has none, reviews it and fixes real problems, then
  watches CI, conflicts and review comments until the PR is merged or closed.
  It never merges. Only the user can start it; an agent asked to ship tells
  the user to type `/ship`. The user starting it grants push/PR for the
  current branch only. Other agents publish by hand (see "Ship in checkpoints").
- Example model tiers: Haiku/Luna → lite; Sonnet/Terra → normal;
  Opus/Sol/Fable/K3 → lead. Risk and scope override model label.
- Use `repo-cleanup` for git hygiene. It rebases requested branches onto
  `main`, prunes stale worktree/tracking entries, removes clean worktrees on
  merged branches, and `-d` deletes fully merged locals. It deletes a merged
  remote branch only with explicit authority, and never pushes otherwise
  without explicit instruction.
- Task type stays separate: workers also invoke matching CLI, notebook,
  physics, performance, docs, remote, regression, or scientific skill.
- Direct user invocation of a worker skill permits task-local checkpoint
  commits unless user says otherwise; never permits push or delegation, and
  permits issue writing and remote compute only for `lead-task`. Supervisors may pass only authority they hold.
- Checkpoint only independently valid slices: focused checks pass, scoped diff
  reviewed, explicit paths staged. Never `git add .`; never mix unrelated WIP.

## Backlog and physics

Backlog is tracked in GitHub Issues (`gh issue list`/`gh issue view`), not a
repo file. One issue per item, with one status label plus area/type labels;
the issue body is the sole task record (goal, scope, plan checklist,
acceptance, decisions).
`dispatch-task` closes an issue when its task lands. Cross-task agent plans
live only in `.agents/records/plans/`, outside the public documentation tree; see
`.agents/records/README.md`. `issue-audit` audits backlog/branch consistency
read-only.

New/edited physics requires source equation, assumptions, limiting case,
`Validation: <id>`, and ledger row. Fresh context verifies it; only human marks
`signed-off`. Agent task "done" for a claim is `rederived` or `anchored` per
the task, never `signed-off`; human sign-off is tracked only in #277 (see
`docs/validation/methodology.md`).
