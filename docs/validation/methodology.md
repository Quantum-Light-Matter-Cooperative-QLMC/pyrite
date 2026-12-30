# Physics validation system

How we get from *"the spectra match the literature"* to *"every load-bearing equation has been personally certified"* before publication. The driving rationale, the full phased plan, and the task backlog live in the author's notes; this file is the in-repo spec so any contributor (human or agent) can operate the system.

## Why output-matching isn't enough

Agreement with Zhai/Feranchuk is necessary but not sufficient — it can hide **compensating errors** (two mistakes that cancel in the one quantity plotted), **narrow-regime agreement** (right at the one point checked, wrong elsewhere in the sweep), and **tuned coincidences**. Publication trust needs **provenance** (every formula traces to a derivation), **independent verification** (re-derived by someone other than the implementer), and **coverage** (across the parameter space, not one point).

## The pieces

- **The ledger** — [physics validation ledger](physics-validation-ledger.md) is the single source of truth: one record per atomic physics claim, keyed by a stable `id`, anchored on `file::symbol`. The unit of trust is the **equation, not the module**. An anchor names the definition site, not a re-export; use its repository-relative path. The ledger is split into domain parts (`docs/validation/ledger-*.md`) listed by that index; edit the part that owns the claim, then regenerate the compact views with `pyrite-dev validation-ledger --write`.
- **In-code back-reference** — every annotated physics function carries a `Validation: <id>` marker in its docstring, tying code↔ledger both ways. Multiple IDs may be comma-separated and wrapped. Class fields use their owning class's docstring; bare Python module anchors use the module docstring. The ledger's `Code` field accepts `file.py::symbol`, shorthand `::symbol`, and brace lists. Definition sites must resolve locally; re-exports are not function owners. Run the symbol-level coverage and status checks with:
  ```bash
  pyrite-dev test tests/dev/test_validation_ledger.py
  ```
  The check parses source without importing it, including optional GPU modules. Catalog/data records carry provenance in their data metadata; research and proposed records have no implementation marker requirement. For records explicitly labelled `measurement only`, the check owns the marker, while Python references after `against` identify the measured system. Markers link claims to owners; they do not certify the claim.
- **Re-derivation write-ups** — `docs/validation/<domain>/<id>.md` holds each independent derivation, its diff against the implementation, and the adjudication. Domain directories mirror the physics hierarchy where practical; the ledger is the location authority. Write and format the math per the [LaTeX/MyST style rules](formatting-style.md).
- **Anchors** — regression tests (mostly under `checks/`) that pin a claim to a reference value with a tolerance.

### Scheduled validation evidence and CPU/CUDA parity (#344)

The main CI workflow runs on PRs, pushes to `main`, and weekly on Sundays at
06:53 UTC. CPU tests with compiled JIT remain enabled in the regular matrix.
Pushes to `main`, weekly runs, and manual dispatches partition the primary
test suites with `NUMBA_DISABLE_JIT=1` and `PYRITE_ONLINE_TESTS=1`.
Each module runs once in this tier. The inventory in
`src/pyrite/devtools/suite_inventory.py` groups short transport and runner
replays by suite. Mixed scattering and straggling share a job. Grid,
coupled transport, cone-splitting and angular heatmap checks each have
separate jobs. Channeling and quantum share a job
independent of the spectrum suites. The compiled matrix keeps the primary
suite layout. Some interpreted replay tests use shorter tracks while
preserving the block boundaries, split populations and grid decisions they
exercise. See the [test cost audit](../repo-design/compute/slow-test-audit.md#december-2026-ci-costs).
The PR runtime quickstart uses [fast final scoring](../repo-design/compute/math-mode.md#tests-and-ci).
Three interpreted CPU tests also opt in per call. They check the reduced
Python guide, the beam peak shift and the copper Kα line on the continuum
grid. The beam tail and direct continuum checks retain reproducible scoring.
The quickstart on other events and the correctness matrices default to
reproducible math. Separate default and SVML jobs compare the two modes.
Weekly runs and manual dispatches with `-f slow=true` add
`--slow`. Use `pyrite-dev test --numba` to select JIT-disabled mode locally.
Each shard uploads a `numba-junit-<shard>-<run-id>` artifact with timing XML
for completed suites and flushed worker events and stack samples for
interrupted suites. The suite step has a shorter timeout than the job to
give diagnostic uploads time after a timeout. Run the job on a branch with
`gh workflow run CI --ref <branch>` and append `-f slow=true` to rehearse
the weekly tier.
Live COD lattice checks retry throttled fetches and skip, naming the cause,
when COD stays unreachable.
GitHub-hosted runners never run CUDA. The independent Monday 07:17 UTC
`validation-evidence.yml` workflow collects a bounded CPU-only evidence set,
including its manifest and a regenerated *preview* of the ledger status summary.
The default producers check bremsstrahlung angular shape, transition-radiation
omission, analytic longitudinal-coherence/recoil limits, and EEDL shell
ionization against pinned Bote–Salvat references. It also runs the bounded
Dans-Diffraction crystallography and xraylib cascade gates. The workflow's
locked `oracle` dependency group provisions both; an unavailable optional
oracle records a skip rather than a pass. The bounded full-default
channeling-modulated emission gate also runs; it records a skip if none of its
prescribed energies exercises the conditional lossless-comb comparison.
The run uploads the records and output for 90 days; failures turn the job red.
The CPU refresh and lab parity probe set `PYRITE_MATH=reproducible` in every
producer process. The manifest and parity report record this setting so an
operator's fast-mode preference cannot silently change the reference.

In a repository checkout, run or extend the manifest explicitly:

```bash
pixi run --locked python checks/refresh_validation_evidence.py \
  --output-dir /tmp/pyrite-evidence-344 --check checks/brem_source_comparison.py
```

Some `checks/` producers require external oracles, reviewed golden artifacts,
or expensive GPU jobs. The refresh driver accepts only reviewed CPU recipes
with explicit failure gates. Its exact recipe arguments, including pinned
reference downloads for the source/shell comparisons, are declared in
`CPU_RECIPES`; each manifest records arguments and elapsed wall seconds.
The refresh rejects nonfinite numeric fields and requires a UTC timestamp.
Exit code 2 counts as a skip only when the producer log contains a line
starting with `SKIP:` or `RESULT: SKIP`. Missing scripts and command-line
errors also exit 2 and must fail the refresh.
Mapped diagnostic-only producers are refused before execution, including
explicit `--check` and direct `refresh()` publication calls. `--all-mapped`
is refused until every selected producer has a reviewed recipe. See the producer
inventory in `checks/README.md` for
execution routes and verdict-review prerequisites. A skipped check is never
recorded as a pass. Neither artifacts nor automated records grant human
sign-off, and **the checked-in status summary is not modified by cron**.
After reviewing recorded provenance, a maintainer may run the collector with
`--publish`, which copies its records into `docs/validation/check-records/`
and regenerates `status-summary.md` locally; that change requires ordinary
code review before reaching `main`.

#### Lab-host CUDA parity

The probe compares CPU FP64 with CUDA FP64 and FP32 on the same trajectories
for three seeded cases. It checks line, bremsstrahlung, characteristic and
coherent spectra. Peak-relative and integrated errors must both stay within
`1e-5` for FP64 and 3% for FP32. These are provisional regression limits.
The probe isolates scoring and cannot establish statistical or cross-code
agreement.

Deploy the reviewed launcher from a clean checkout with
`pixi run --locked pyrite remote sync --pin --target TARGET`. Use a lab
target with a dedicated directory such as `~/pyrite-validation`. Keep the
reported deployment and its 12-character revision. On the lab host, run
the following command once with `LAUNCHER` set to that deployment directory.

```bash
/bin/bash "$LAUNCHER/checks/schedule_cuda_parity.sh" --main
```

The `--main` path requires Git access to the public repository, Pixi,
`flock`, SLURM, the lab's scientific data and noninteractive SSH from the
submitter to its own short hostname. It fetches `refs/heads/main` into
`~/runs/344-validation/weekly/source`, runs `pyrite remote sync --pin`
on the host and submits from `weekly/deployments/<main-sha12>`. The
launcher supplies the batch script. The selected deployment supplies the
probe, catalog, data and `pixi.lock`. Preflight checks the pin at submission
and again in the allocation. A failed fetch, dirty source checkout or
failed sync stops the run. To rehearse the launcher's own revision, omit
`--main`.

Check the job and report before switching the Monday 08:17 host-local cron
entry. Replace the existing entry in place, substituting the reviewed
launcher's 12-character revision below. An old launcher may ignore
`--main` and keep testing its last sync.

```text
17 8 * * 1 mkdir -p "$HOME/runs/344-validation" && PATH=/usr/local/bin:/usr/bin:/bin /bin/bash "$HOME/pyrite-validation/deployments/<launcher-sha12>/checks/schedule_cuda_parity.sh" --main >> "$HOME/runs/344-validation/cron.log" 2>&1
```

The host and cron service must be running. The wrapper serializes submissions
and skips an existing `validation-344` job. SLURM's singleton dependency
also serializes jobs of that name for the same user. The `gpu-cuda`
partition excludes the ROCm node. Remove the entry to disable recurring runs.

Evidence lives outside the checkout in `~/runs/344-validation` (override
with `VALIDATION_344_DIR`). After each run, review the following files.

- `cron.log` records launcher output and submission failures.
- `submissions.tsv` records UTC submission time, job ID and tested revision.
- `validation-344-<job-id>.log` and SLURM accounting show execution failures.
- `<job-id>/report.json` should name the submitted revision and pass all 24
  comparisons. The same directory holds spectrum snapshots and subprocess logs.

Copy reviewed evidence back from the host. The job sends no alerts and
does not publish to GitHub or the ledger.

The first lab run (2026-11-10, RTX 5080, `f95c0c65`) passed every case.
Maximum FP64 error was `8e-16`. FP32 peak and integrated errors reached
`8.3e-4` and `1.0e-4`. On 2026-12-28, jobs 26046 and 26054 also passed,
but 26046 repeated the Dec 21 revision (`51a94de61`). After a manual sync
to `58868402e`, job 26054 reached `6.28e-16` peak and `6.16e-16` integrated
error in FP64, and `9.55e-4` and `1.11e-4` in FP32. These scoring cases
did not reproduce the 1.9% difference in #298. That discrepancy was traced
to the CPU [finite-footprint exit rule](geometry/finite-transverse-crystal.md)
and fixed before these runs in [PR #405](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/pull/405).

On 2026-12-29, a one-off `--main` rehearsal with launcher `a69a3199ef8d`
fetched `7f5421ff6903` on King. Job 26173 passed all 24 comparisons in
49 seconds. The submission, deployment manifest and report agreed on
the full revision. All nine snapshots matched job 26054 byte for byte.
Use the recorded revision to check freshness even when scores are identical.
The rehearsal left the installed cron entry unchanged.

### Optional external crystallography oracle

The [default Pixi environment](../repo-design/development-workspace.md)
includes the optional validation dependencies. Older evidence records keep
the commands used at the time. From a current checkout, run the pinned
`Dans_Diffraction` check with the following command.

```bash
pixi run --locked python checks/dans_diffraction_oracle.py
```

The program returns nonzero for a missing backend, non-finite result, or threshold violation. It tightly compares shared Waasmaier–Kirfel non-resonant factors and separately bounds Chantler/FFAST versus independent Henke/CXRO dispersive factors at 1, 2, 3, and 8 keV. This external comparison is implementation evidence; it does not replace fresh-context re-derivation or human sign-off.

### Optional external relaxation-cascade oracle

Run the pinned, validation-only xraylib backend with:

```bash
pixi run --locked python checks/xraylib_cascade_oracle.py
```

It feeds xraylib's photoionization primaries into both xraylib's Kissel full cascade and PyRITE's EADL cascade, and gates per-subshell vacancy enhancement at 10% and K-alpha and Au L3 line cross sections at 5% for Si, Cu and Au. Other lines are reported, because they carry the recorded EADL-versus-Krause yield disagreement. xraylib's nonradiative topology is EADL97, so the comparison checks PyRITE's implementation independently but its EADL data only partly. It does not replace fresh-context re-derivation or human sign-off.

## Status lifecycle

```text
unverified → filtered → rederived → anchored → signed-off
                  ↓          ↓          ↓
                       discrepancy  (any failed check — tracked loudly)
```

| status        | meaning                                                                                            |
| ------------- | -------------------------------------------------------------------------------------------------- |
| `unverified`  | ledgered, nothing checked yet                                                                      |
| `filtered`    | units + limiting cases + sign/convention checks pass                                               |
| `rederived`   | an independent fresh-context derivation matches the implementation                                 |
| `anchored`    | a regression test pins it to a reference value, green in CI                                        |
| `signed-off`  | **a human** read the source and the diff and certified it — the only state that gates publication  |
| `discrepancy` | a check failed; under investigation                                                                |

Hardware or source availability blockers belong in the record’s `Notes`, not in a separate status. Use `unverified` until the claim has the evidence required for a lifecycle status; operator bookkeeping tests alone do not validate detector hardware.

## Workflow

**Cheap filters first** (before any expensive re-derivation): dimensional consistency, limiting cases (η→0, t→∞, non-relativistic, single-segment→closed-form), sign/symmetry/convention. Survivors advance; failures go straight to `discrepancy`.

**Adversarial re-derivation** (the core of independent verification):

1. Pick an `unverified`/`filtered` id.
2. A **fresh context — ideally a different model — that has NOT seen the implementation** gets only `{the cited source, what the function should compute, its signature}` and writes the independent expression to the domain path recorded in the ledger.
3. Diff the independent expression against the code (symbolic/dimensional; numeric where possible).
4. The author adjudicates → `signed-off` or `discrepancy`.

**Pin it or lose it:** every `signed-off`/`anchored` claim has a regression test so a future edit can't silently break certified physics.

## Independent-verifier contract

The verifier receives a validation `id`, `file::symbol`, and/or diff. Use the ledger to resolve any missing identifiers. Independence is mandatory: the verifier must be a fresh context that did not write the implementation.

Follow this order:

1. Read only the ledger row and derivation docstring. Record the cited source and equation, intended quantity, signature, units, assumptions, and stated limiting case. Do not read the implementation body yet.
2. Apply cheap filters: dimensional consistency, limiting cases, and sign/symmetry/convention checks. A failure is immediately a `discrepancy`.
3. Starting from the source and signature, derive the expression independently in the ledgered `docs/validation/<domain>/<id>.md`, formatted per the [LaTeX/MyST style rules](formatting-style.md). The derivation must precede inspection of the implementation body so the code cannot anchor the result.
4. Read the implementation and compare it symbolically and dimensionally; compare at one or more numeric points when feasible. Use independent reference data or `checks/` anchors rather than implementation helpers.
5. Report the verdict and a suggested ledger edit. Never apply `signed-off`; that transition belongs to a human.

The verifier may write only the ledgered validation document. It must not modify the code under review. Missing `Validation:` markers or ledger rows are findings, not invitations to repair the implementation in the verification context.

## Verifier output

Return this concise structure:

```markdown
- **Claim**: `<id>` — `<file::symbol>` — `<source + equation>`
- **Filters**: units `<pass/failure>`; limits `<pass/failure>`; signs/conventions `<pass/failure>`
- **Re-derivation**: `matches` | `differs` — `<exact divergent term or convention>`
- **Verdict**: `filtered` | `rederived` | `discrepancy`
- **Write-up**: `docs/validation/<domain>/<id>.md`
- **Suggested ledger change**: `<proposed row edit or none; the task owner applies it, never as signed-off>`
```

For a discrepancy, identify the first exact factor, sign, exponent, unit, or convention that diverges. Do not substitute a general narrative for that diff.

## Rules for contributors (human or agent)

- Every physics function carries a derivation docstring: **source (paper + eq #), assumptions, ≥1 limiting case, and a `Validation: <id>` marker.** No "trust me" formulas.
- New physics lands **with** a ledger row + a limiting-case test, or it doesn't land.
- Verification is done by a **different context/model** than the one that wrote the code.
- Only a **human** moves a claim to `signed-off`.

## Agent done criteria

For agent task work, a new or edited ledger claim is done at the status the task targets, never at `signed-off`:

- **`rederived`** — derivation/verification tasks: a fresh-context verifier returned `rederived` and the task owner (not the verifier) applied it to the ledger row.
- **`anchored`** — tasks that also pin the claim: `rederived` plus a regression test against a reference value, green, named in the row's `Anchor` field.

Issue acceptance items name the target status per claim id (e.g. "`<id>` ledger row at `anchored`"). Never write a `signed-off` acceptance item, and never keep a task issue open awaiting sign-off. Human sign-off is tracked only by the single standing ledger-review issue ([#277](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/277)), which a human works through independently of task issues.

## Design note

The ledger is plain markdown (not an in-code decorator DSL + generator) on purpose: a physicist edits a table, not a parser; it renders on GitHub; it's git-diffable; and an agent can update it and grep for gaps with no tooling. The ledger/source coverage regression checks every listed Python owner for its matching `Validation:` marker, and checks status vocabulary against this methodology. These checks run with the normal test suite to prevent the observed traceability drift from recurring.
