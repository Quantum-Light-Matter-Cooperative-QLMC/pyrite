# Source complexity baseline

`pyrite-dev complexity` reports source complexity and enforces one narrow
ratchet: no new or worsened routine above cyclomatic complexity (CC) 20. It
exposes new branching without blocking on historical debt or rewarding
metric-only rewrites. Implementation: `pyrite.devtools.complexity`; baseline:
`docs/repo-design/complexity-baseline.json`.

```bash
pyrite-dev complexity                    # inventory, CC/MI and cognitive complexity
pyrite-dev complexity --metric cyclomatic # Radon-only report
pyrite-dev complexity --metric cognitive  # cognitive report with matching CC locations
pyrite-dev complexity --suggest --top 20  # read-only suggestions for cognitive hotspots
pyrite-dev complexity --json             # full per-routine scores, not just hotspots
pyrite-dev complexity --churn 300        # add git churn over the last 300 commits
pyrite-dev complexity --scope tests      # analyze tests separately (report only)
pyrite-dev complexity --subsystem execution --metric cognitive
pyrite-dev complexity --check            # ratchet; also run by `pyrite-dev verify`
pyrite-dev complexity --write            # rewrite the baseline, print its changes
```

## Tools and scope

| Measure | Tool | Role |
|---|---|---|
| Per-routine CC | Radon, pinned `radon==6.0.1` in the `lint` group | Gate (`--check`) and report |
| Cognitive complexity | Complexipy, pinned `complexipy==9.0.0` in `lint` | Informational only |
| Maintainability index (MI) | Radon `mi_visit` | Informational only |
| Line inventory | `scc` on `PATH`, or `PYRITE_SCC=/path/to/scc` | Informational, optional |
| Churn | `git log --numstat --no-renames`, scope pathspec only | Informational, opt-in |

A missing Radon fails with the `pixi install` command that restores it. A missing or
failing `scc` is reported in the inventory line and never fails a run; point
`PYRITE_SCC` at the installed binary when a launcher wrapper (a snap shim that
fails DBus setup, say) breaks. No local install path is hardcoded.

The source scope is `src/pyrite`; `--scope tests` scans `tests/` separately and
cannot be ratcheted. Use `--subsystem DIR` to report on an existing subdirectory
relative to the selected scope. Counts, line inventory, and optional churn
then cover that subtree. The baseline check and refresh always scan the full
source scope. Paths containing `vendor`, `build`, `dist`, `_build`,
`__pycache__`, `.venv`, `venv`, `site-packages`, `node_modules`, `.worktrees`
or `.git` are skipped. Every `def`, including methods, closures, and defs inside
nested classes, is scored once by file, line, and column; class aggregates are
not reported. A file that does not parse is listed as a parse failure: the
report exits 1, `--check` fails, and `--write` refuses to run.

Each report states the scope, `git` HEAD, Radon and Python versions, threshold,
and exclusions. Output is sorted, so the same tree and tool versions give the
same report. `--check` scans without MI and takes a few seconds.

## Cognitive complexity (pilot)

Complexipy penalizes nested control flow, complementing Radon's path count.
The default report includes both tools; `--metric cyclomatic` does not import
Complexipy. `--check` and `--write` remain exclusively Radon operations, and
no Complexipy snapshots or automatic fixes are used. The Python API analyzes
only files successfully parsed by the existing scan, with inline ignores
disabled; any cognitive scan failure is visible and makes the report exit 1.

The JSON report includes all Radon routines and all Complexipy function
records, source ranges, cross-tool matches and unmatched counts. Cognitive
report schema 2 adds the following advisory fields:

- `identity`: module path and Radon dotted lexical name, or null when no
  unambiguous one-to-one match exists. Matching requires the full qualified
  name (normalizing Complexipy's `::`) and source-range containment.
- `identity_stability`: `unique` or `ordinal`. Repeated Radon names and
  descendants of repeated function definitions are order-dependent, including
  the first occurrence. Unique names survive unrelated line insertions, not
  arbitrary renames or moves. Repeated classes and semantic rewrites can still
  change identity; these keys are not proof of semantic equivalence.
- `match_status` and `match_candidates`: distinguish missing candidates,
  ambiguous ranges and competing claims. No arbitrary tie is selected.
- `coverage`: counts match statuses, identity stability and unmatched Radon
  reasons, with per-definition details. `nested_in_matched` indicates a
  lexical ancestor with a containing range; `match_conflict`, `scan_failed`
  and `unexplained` require investigation. A nested record is not assigned
  an independent cognitive score.

Complexipy includes nested functions in enclosing scores and may start at a
decorator, unlike Radon. The matched CC is the outer routine's score, not a
sum of nested CC scores. Do not interpret a matched location as metric parity.
An unmatched routine has no invented cognitive or cyclomatic score.

Cognitive thresholds >15, >20, >30, >50 and >100 are reported as counts.
A future ratchet above 30 is a candidate only after reviewing nested functions,
decorators, repeated names, async functions and coverage differences. Keep
baseline updates explicit and reviewed; do not weaken the existing kernel
exceptions or refactor numerical kernels just to reduce a metric. Suggestions
are read-only, restricted to displayed hotspots, and require human review.

## Advisory PR review

The separate **Cognitive complexity review** GitHub Actions workflow compares
committed PR head with its merge base on source-changing PRs. Locally, run:

```bash
pixi run --locked -e py314 python -m pyrite.devtools.cognitive_diff \
    --base origin/main --json /tmp/cognitive-diff.json
```

Only changed `src/pyrite` Python files are analyzed, using their Git blobs
rather than the working tree. Both sides use the same locked analyzer and
schema 2 matching rules; dependency upgrades do not compare scores from two
analyzer versions. Unchanged files need no scoring. Complexipy's CLI delta
cache is not used by this Python-API path, so previous runs cannot supply
stale baseline scores. The ordinary Pixi environment cache is reused.

New or worsened scores above 30 and improvements or removals of previous
hotspots appear in the job summary. Removed identities may be moves or
renames, not resolved debt. Ordinal identities and transitions between
independent and nested scoring are listed for manual review, not treated as
score deltas. Matching or coverage conflicts exclude the affected files;
failed scans refuse comparison. The JSON artifact includes every reported
change and coverage warning; the summary caps displayed rows per category.

The job is nonblocking, read-only, and does not update either baseline or
post PR comments. Do not make it a required branch check. A failed analysis
is visible as unavailable, not a clean result. The existing Radon gate is
unchanged, and numerical kernel scores remain informational here.

## Ratchet policy

A *hotspot* is a routine with CC above 20, Radon ranks D–F. Baseline entries
are keyed by module path and dotted lexical name (`Class.method`,
`outer.inner`); a repeated name in one module, such as a property setter, gets
`#2`, `#3` in source order. Line numbers are not part of the key, so edits
elsewhere in a file do not disturb it.

| Current state | `--check` |
|---|---|
| Hotspot at its baseline CC | Pass |
| Hotspot above its baseline CC | Fail: worsened |
| Hotspot with no baseline entry | Fail: new |
| Baseline entry below its CC, or no longer a hotspot | Pass; suggests `--write` |
| Parse failure, or Radon version differs from the baseline's | Fail |

Moves and renames change the key, so a moved hotspot fails as new, and the
message names resolved baseline entries with the same leaf name or CC as
possible origins. Accepting it means `--write`, which prints every added,
raised, lowered, and removed entry; the baseline diff carries the move into
review, so debt cannot disappear silently. Resolved and improved entries
are removed or lowered by the next `--write`, locking in the improvement.

Prefer simplifying a new or worsened routine. When the branching is inherent,
run `--write` and justify each added or raised entry in the PR. Do not split a
routine only to pass the gate.

## Kernel exceptions

Entries may carry an `exception` note, which `--write` keeps while the routine
remains a hotspot. Exceptions are capped at their recorded CC like every other
entry. Three numerical kernels carry one: the CPU transport body
(`make_cpu_transport_core.body`), the exact CUDA kernel (`_transport_kernel`)
and the LUT kernel (`_transport_lut_kernel`). Their current CC caps are the
entries in `complexity-baseline.json`; this page does not repeat them.
Restructuring them needs RNG-stream, event-order, CPU/GPU parity, and
performance evidence; parity work stays in #344.

Secondary cleanup candidates (`perf/performance_analysis.py` and
`console/dashboard/render.py`, MI near 0 with CC 44 hotspots) are recorded in
the baseline as ordinary debt. Their refactors need separate scope.

## Limitations

- CC counts decision paths. It does not measure bugs, and it is not the number
  of tests a routine needs.
- MI depends on comments and line counts, so it says nothing about correctness.
  There is no aggregate MI or mean-CC gate.
- `scc` complexity is a per-file count of branch tokens. It does not equal Radon
  CC, and `scc` code-line totals differ from physical line counts.
- Test lines of code are not coverage; coverage is #538's scope.
- Churn counts moves as full deletes plus adds and is not a gate.
- Radon skips lambdas, and its CC can change between releases, which is why
  the baseline pins its version.
- Source size (`pyrite-dev check-lines`) remains a separate gate: reusable
  Python modules have a 1,250-line ceiling; marimo notebook entry points under
  `src/pyrite/apps/` have a 4,000-line ceiling. Entry points construct a top-level
  `marimo.App`; importing marimo alone does not exempt app helpers. Notebook
  cells, controls and explanatory text can stay together, while reusable
  computation still belongs in library modules. Guides, documentation examples
  and other files outside the package are not subject to this source-size gate;
  judge their length by the workflow they teach rather than a code-module cap.
  The complexity report still counts modules at 1,100 lines or more; the
  high-CC ratchet applies to notebook routines too.
