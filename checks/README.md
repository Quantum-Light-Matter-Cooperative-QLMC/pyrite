# Developer physics checks

Standalone, potentially slow validation anchors. These are not application
entry points and are not part of the fast unit-test suites. The validation
ledger remains authoritative; a successful check is evidence, not human
sign-off.

The canonical check-to-ledger mapping is `pyrite.validation.check_records.CHECK_LEDGER_IDS`.
The `refresh_validation_evidence.py` driver runs a small scheduled CPU manifest
of explicit pass/fail checks (not report-only diagnostics),
collects isolated JSONL records, and writes a preview summary + manifest for review.
The `scheduled_cuda_parity.py` probe compares line, bremsstrahlung, characteristic,
and coherent spectra on three identical seeded segment records, across CPU FP64,
CUDA FP64 and CUDA FP32. Run it via `scheduled_cuda_parity.sbatch` on the lab box.
Use `schedule_cuda_parity.sh --main` on the lab host to fetch and pin the
current main revision. Without arguments, the wrapper tests its own checkout.
It skips duplicate jobs and records the tested revision and job ID. See
[lab-host CUDA parity](../docs/validation/methodology.md#lab-host-cuda-parity)
for deployment, scheduling and report review. The orchestration and parity
probes have no independent ledger-claim mapping.
Use the collector to preserve normal output and write dated JSONL evidence:

```bash
pyrite-dev validation-records -- checks/dans_diffraction_oracle.py
```

On remote workers, use the collector's `--output-dir`; copy reviewed records into
`docs/validation/check-records/` before regenerating the status summary. The collector
marks exit code 0 as pass, 2 (explicit skip) or 75 (missing remote/cache
prerequisite) as skip, and any other nonzero exit as fail.
The scheduled refresh also requires a producer log line starting with
`SKIP:` or `RESULT: SKIP` for exit 2. This keeps interpreter and argument
errors from replacing reviewed evidence. A pinned deployment reads its own
`.pyrite-sync` revision even inside another Git checkout.

Records carry the git revision but not the compute backend. Several anchors are
host-only -- flight-grouped incoherent CXR has no device port -- so run the
collector with `PYRITE_MC_BACKEND=cpu` unless a check documents otherwise; a
CUDA-pinned shell records a spurious `fail` for those.

`transport_core_goldens.py` has no committed baseline record. It compares
against a golden directory captured from an earlier revision (`--dir`), which is
a local working artifact, so capture-then-check on one revision is circular and
its `electron-transport` claim stays `missing` until a reviewed golden set is
run through the collector.

## Reusing helpers and adding a check

Keep temporary experiments in ignored `scratch/`. For a durable reproduction
under `checks/`, add its `CHECK_LEDGER_IDS` mapping and document its inputs,
cost, output and verdict in the two tables below. Resolve the normal runtime or
remote entry point before moving code shared by a staged wrapper.

- Use `pyrite._util.hashing.file_sha256` for a file digest where PyRITE is installed.
- Look in `pyrite.validation` for validation adapters and spectral error metrics,
  and `pyrite.perf` for timing, memory and benchmark helpers.
- Keep single-study helpers alongside the study. The Fourier probes share
  device labeling and report formatting in `_fourier_probe.py` and resolve
  fixed-history profiles with `adaptive_block_size_1252.profile_case`.

Review similarity with
`pixi run --locked python checks/code_duplication.py checks --min-nodes 25`.
The report compares function bodies for review. The CI reuse rule only gates
known SHA-256 and spectral-error copies in checks that already import PyRITE.
For independent references, standalone setup paths and frozen evidence that
must keep an exact implementation, put
`# check-reuse: allow RULE - reason` directly above the matching definition.
Use the rule name from the diagnostic and identify the execution or evidence
constraint. Scripts with no PyRITE import are outside the rule.

## Faddegon Pb air-removal diagnostic

Replay the exploratory pair, or collect the independent repeat after checking
the transferred shard hashes against the remote files. Keep the two samples
separate. The repeat uses batches 40000–48191 and reads only
`{baseline,vacuum}/cylinder-0.npz` through `cylinder-127.npz` under the supplied
directory. Smoke files contribute no counts.

```bash
pixi run --locked python checks/faddegon_pb/paired.py checks/faddegon_pb/layers-24586-24588-24590.npz
pixi run --locked python checks/faddegon_pb/paired.py scratch/repeat.npz --collect scratch/independent
```

Counts and means list air first, vacuum second. Changes are vacuum minus air.
The primary comparison uses 0.760–1.780 MeV in the 1 m, 3.5°–4.5° ring.
Yield changes and their paired MC standard errors are in photons per steradian
per incident electron. Pb births in that band, total yield above 145 keV and
mean forward entry angle in degrees are secondary diagnostics. See the
[analysis and limits](../docs/validation/radiation-physics/faddegon-lead-bremsstrahlung.md#photon-origins-in-the-complete-apparatus).

## Free-threaded scoring lanes

The #2013 experiment reruns the four #2009 arms through the production
history-GPU feed with experimental scoring lanes
([design](../docs/repo-design/compute/thread-fed-gpu-pipeline.md#experimental-scoring-lanes-2013)).
Every arm holds the exclusive runner lease, per-lane scorer reservations and
upload claims. Two-lane arms use the lane feed depth (`workers + lanes + 1`),
and the coordinator folds results in history order. The probe times scoring,
samples the pool after each timed fence and replays stored rows in the
score-only arms. Do not use it for admission or checkpoint qualification.

Use a pinned Linux CUDA 13 deployment with verified tables. On the submit
host, run `pixi run --locked pyrite remote sync --pin` from a clean commit.
On the cluster, apply the printed exports, then run

```bash
cd "$PYRITE_HOME"
sbatch checks/free_threaded_lanes.sbatch
```

Select the partition and node with site-specific Slurm flags. To run the CXR-on
timing pass alone inside an allocation, use
`pixi run --locked -e py314t python -m checks.free_threaded_lanes --output scratch/mc.json`.
Set `STREAM_CXR=none` for CXR off. Add `--nsys` for four separate warmed
captures. Use `--preflight` alone to check the interpreter, imports and
40k case setup without launching CUDA work.

Leave `PYTHON_GIL` and `-X gil` unset. Gemmi 0.7.5 enables the GIL on
import, so a short-lived GIL-enabled child parses CIFs before bench setup.
The environment builds endf-parserpy without its optional C++ extension.
If a previous build cached that extension, use a fresh build cache for
`PIXI_CACHE_DIR=$(mktemp -d) pixi reinstall --locked -e py314t endf-parserpy`
and repeat preflight. The check rejects any GIL fallback during the run.

Read `mc.json` and `none.json` separately. Rep 0 warms each arm. The
remaining seven pairs alternate order. Speedup is one-lane time divided
by two-lane time. Check the spread, per-lane counts and host overlap
before interpreting gains. Host overlap includes stream waits. Nsight
statistics sum observed lane-thread call durations per case above the
1 µs OS runtime threshold. Lock time includes idle waits. Stack-attributed
`take_gil` and `driver_ioctl` are subsets of lock and ioctl time.
Missing evidence is null. Inspect unresolved stacks in the saved traces.
Only reproducible speedups with bitwise parity justify production design.

For a fixed device, `lane_streams_created` should stop at two after the
first two-lane warm-up. `lane_streams_reused` counts subsequent stream
checkouts. Both counters are cumulative within the process. Plot
`pool_reserved_bytes` and `pool_live_bytes` in sample order. The difference
is cached storage. Look for sustained growth after warm-up across the
same arms and compare the spectrum digest against the unpatched run with
the same catalog, precision and GPU.

## Retired probes

| Probe | Reproduction and evidence |
|---|---|
| Trajectory trame smoke | The saved viewer uses ParaView. The [original probe and inputs](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/tree/fdc7f9bddbfc2b02e0e35b73b89a776e8abfd9a5/checks) and the [viewer decision and measurements](../docs/repo-design/storage/trajectory-scenes.md) preserve the historical smoke. |
| Full-fiber tail-search candidate benchmark | The accepted pilot/refinement route has maintained [coarse/fine tests](../tests/energy-grid/test_line_grid_coarse_fine_1527.py) and [pilot tests](../tests/energy-grid/test_line_grid_pilot_1527.py). The [original benchmark](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/3aeef2d4ad433ae39f1d8241e2e6f53527e546fd/checks/fiber_tail_search_1527.py) reproduces the candidate comparison from [#1527 job 16307](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1527). |

## Check catalog

| Artifact | Purpose |
|---|---|
| `w_transport_tails` | #1040 W primary transport pilot. `capture_pyrite.py` captures electron rows, `reduce.py` retains primary-level occupation and terminal observables, `merge.py` pools independent shards, `numerical.py` evaluates paired rare-tail refinements, `projection_audit.py` bounds midpoint error on saved SS tracks, `replay.py` applies common source and escape controls, `replay_summary.py` reports paired kernel contrasts, `summarize.py` reports precision, and `pilot.sbatch` runs transport-only arms. |
| `cxr_launch_2008/` (`replay.py`, `replay.sbatch`) | Fixed-grid CUDA CXR launch attribution and paired finite-prism fusion benchmark (#2008). Covers joined, blocked and short-tail scoring with bitwise parity and recovery checks. [Reproduction and evidence](cxr_launch_2008/README.md). |
| `free_threaded_lanes.py`, `free_threaded_lanes.sbatch`, `_lane_trace.py` | [Free-threaded scoring lanes](#free-threaded-scoring-lanes) compare one and two CUDA submitters with live CPU transport and replayed rows. |
| `_fourier_probe.py` | CUDA device access and JSON formatting shared by the Fourier probes. Import only. |
| `code_duplication.py` | Duplicated function bodies across tracked Python files (#1467): AST comparison after normalizing names, docstrings, parameters and locals, ranked by redundant AST nodes; `--min-nodes`, `--include-tests`, `--include-marimo`. Pair with pylint `symilar` for copied blocks inside functions. Code-health report only, no physics verdict. |
| `orientation_draws_1899.py` | Fixed-budget pilot of fiber-roll and mosaic-tilt draws coordinated across primaries (#1899): `tails` splits frozen-path variance into orientation, path and interaction parts and rescores the largest primaries on dense panels, `spectra` scores paired arms on fresh transports, `live` runs the streamed path with automatic line grids, `summarize` reports replicate variance ratios and whole-spectrum bootstrap errors. |
| `beam_entry_rqmc_1898.py` | Fixed-budget additive Si pilot with a shared four-family reflection set (#1898). Use `--production-reflections` to measure the automatic selector separately. Saves independent spectra, source provenance, populations and timings, with an optional paired-continuation diagnostic. Use `--summarize` to aggregate saved replicates. |
| `cpu_algorithms/` (`compare.py`, `explore.py`) | Paired CPU work and accuracy measurements. Compare unchanged scientific digests under standard scheduling or measure opt-in final scoring separately. See the [audit and commands](cpu_algorithms/README.md). |
| `gpu_algorithms/` (`workloads.py`, `compare.py`, `explore.py`) | Compare synchronized CuPy timings, device memory and scientific results for retained and streamed cases, photon flights, line tables and axial channeling. Explore the [GPU audit](gpu_algorithms/README.md) offline. |
| `native_cpu_audit.py`, `native_cpu_audit/` | Bounded CPU route inventory, repeated complete-case/scorer/queue/MCWF profiles and thread-topology protocol (#1432). See the directory README for budgets, evidence and coverage gaps. No physics verdict. |
| `cxr_mask_1716.py`, `cxr_mask_1716.sbatch` | Dense and early-pair-masked CPU CXR comparison on pinned Cu, layered MoS₂/Si and high-occupancy control inputs (#1716). [Feasibility](native_cpu_audit/results/job-17683/report.md) and [production qualification](native_cpu_audit/results/job-17692/report.md). |
| `cxr_prep_1690.py`, `cxr_prep_1690.sbatch` | Batched CPU CXR preparation timing and reuse census for the fixed Cu and layered MoS₂/Si cases (#1690). [Results](native_cpu_audit/results/job-17619/report.md). |
| `transport_attribution.py` under `native_cpu_audit/` | Warm fixed-count CPU/CUDA/ROCm transport and physics ablation matrix (#1693). |
| `shard_routes_1961.py`, `shard_routes_1961.sbatch` under `native_cpu_audit/` | One-case history shards on serial, spawned-process and thread routes at equal worker counts: cold/warm wall, transport/join split, row bytes, peak RSS/PSS and spectrum digests (#1961). |
| `cxr_representation_944_945.py`, `cxr_representation_944_945.sbatch` | Fixed-line population and intrinsic shape convergence (#944/#945/#1230): exact direct-sum references, uniform and saved-axis yield, centroid, 100 eV masses, per-peak height/FWHM and windowed L1/L∞. Capture and replay on remote CUDA/ROCm; offline reference computation on remote CPU. Engineering evidence, no independent validation verdict. |
| `characteristic_chunk_kernel_1455.py` | Fused per-chunk characteristic kernel (#1455 option B) against the grouped chain (A) on fixed-seed W/Si layered (with and without flux weights) and C slab segment sets: B vs A and B vs the NumPy twin at rtol 1e-12, bitwise rerun, chunk counts and warm wall per arm; `launches` counts kernels per arm from an Nsight sqlite export. Wrapper `characteristic_chunk_kernel_1455.sbatch`. Remote GPU only; engineering evidence, no physics-validation claim. |
| `characteristic_device_memory_1455.py` | Device-memory high-water for the #1455 acceptance item "no device-memory regression". Runs one `cleo_test` profile case (HOPG 300 keV, 85 and 5 deg by default; resolved like `pyrite run`, as the #1432 GPU-host probe) for three arms, one process each: legacy (grouped chain, chunk 615), grouped (automatic chunk) and the default (fused from 64k rows). Records CuPy pool used/total and device used at phase and per-block boundaries, NVML used memory, wall and output digests; prints a one-line JSON summary. Wrapper `characteristic_device_memory_1455.sbatch`. Remote GPU only; engineering evidence, no physics-validation claim. |
| `characteristic_band_1692.py` | Characteristic primary-band (adaptive monitor) attribution: `adaptive` runs adaptive fixtures end to end with every characteristic call timed and band/spectrum classified, production vs the `direct` row-band candidate with spectra/stop parity, and captures the largest band call; `frozen` replays it warm (spectrum, band, direct, synchronized-stage arms) with pool high-water, reruns, per-primary candidate differences and refusals; `window`/`counts` give launches, copies and syncs per arm under nsys or rocprofv3. Wrapper `characteristic_band_1692.sbatch`. `qualify` checks weighted per-primary reduction and covariance on captured rows. `cascade` checks covariance on seeded Si shell transport. CPU supports production-only runs. Engineering evidence, no physics-validation claim. |
| `cherenkov_joint_692.py` | Run `pixi run --locked python -m checks.cherenkov_joint_692` for warm coherent field timings and allocation peaks. Use `--plane` remotely for six paired silica histories at two finite distances, `--band` for paired reciprocal yields, `--faces` for energy through both faces or `--guided` for lossless guided energy. Use `--disk` remotely to compare finite radii against a film extending through the radial absorber. Use `--disk-band` for fixed physical dimensions across 1.5–2.5 eV and `--disk-threshold` to bracket the bulk threshold. Use `--disk-radius-band` to compare three radii across the band near threshold. Use `--disk-radius-fine N_BETA` to refine radius 3 at one speed. Use `--offset-disk` for a straight off-axis crossing and `--disk-energy` for the lossless closed-surface energy. Use `--paired-disk` for both observables on a fixed physical mesh over the band. Use `--half-offset-disk` for the crossing at the inner annulus radius. Repeat at radius 3L with `--wide-offset-disk` or select a threshold speed with `--offset-threshold N_BETA`. |
| `cherenkov_rectangle_692.py` | Run `pixi run --locked python -m checks.cherenkov_rectangle_692` remotely. Compare the same two rectangular apertures on a dispersive silica film and disks of radius 2 and 4 µm. Use one prescribed 230 keV axial crossing. The signed flux can include evanescent interference. Run `--refine` remotely to compare 128 and 160 cells/µm over 65 energies. Replay locally with `--compare LOG` using the complete log from `1402f1adee38`. Add `--refinement LOG` for the run from `f82ee5bea401`. The replay checks all repeated samples. Run `--sommerfeld` remotely for direct angular and window quadrature on the six transported paths and a straight control. Add `--direct slurm-25642.out` to the native replay for paired differences and sampling errors. Include `--refinement slurm-25629.out` for the 128 and 160 cells/µm extrapolation against the straight outgoing film. Add `--native LOG` for job 25622 to compare transported and straight paths on identical propagating grids. Ratios are signed percentages relative to the second named quantity at 1 and 2 µm. Changes in disk/film ratios are in percentage points. Use `--bent PRIMARY` for the lossless 2 µm disk, one transported history (1–6) or axial control (0) per task. Record both hemisphere energies before selecting a window. Add `--disks LOG0 ... LOG6` to the four-log replay for job 25644. Use `--constant-disk PRIMARY` (1–6) for paired joint and disk spectra at constant index 1.46 with a per-passage continuum energy bound. Replay job 25654 locally with `--constant-logs slurm-25654_[1-6].out`. The `hemispheres` report compares downstream and upstream photons and energies separately, then tests total energy with and without guided modes in the film. For job 25660, add `--endpoint 1.45` or `--endpoint 1.47` to both production of the logs and replay. Pass tasks 1–6 or 7–12 in numerical order. For the fixed-index bent-path study use `--wide-passage TASK` (0–27), then `--wide-logs slurm-25672_*.out`. For the matched production study run `--production-passage TASK` (0–3 at 175 keV, 4–7 at 230 keV, seeds 11–14 in each group). Each task checks live and saved rows and both downstream distances before comparing 33-node spectra and 17-node controls. |
| `cherenkov_readout_692.py` | Run `pixi run --locked python -m checks.cherenkov_readout_692 slurm-25285.out [slurm-25302.out [slurm-25326.out]]` on the original pinned logs. Compare synthetic isolated-pulse detector readings at each plane. For native silica histories use `--plane slurm-25622.out` alone. For the half-wavelength study use `--half-offset-disk` with its single log or `--wide-offset-disk` for radius 3L. For a threshold log repeat its `--offset-threshold N_BETA` argument. For the finer mesh use `--offset-threshold 1 slurm-25552_1.out slurm-25562.out` once all 17 samples are present. Add `--film-energy` for the matched lossless film total. |
| `independent_pipeline_probe.py` | One GPU scorer fed by two transport producers against two independent one-producer, one-scorer pipeline processes (#1631), under process and thread handoff, with the unmodified `gpu_pipeline` loop: payload and spectrum digests by seed, throughput in both arm orders, host and device memory, GPU utilization, the pairs again under enforced Slurm shard allocations and a bounded device-allocation failure in one of them. Wrapper `independent_pipeline_probe.sbatch`. Remote GPU only; engineering evidence, no physics-validation claim. |
| `node_support_window_1191.py` | Paired full-node/support-window qualification on trusted #1142/#1143 transport pickles: alternating warm calls, spectral margins and line/background; remote GPU only, no independent physics verdict. |
| `cxr_selection_profile_1200.py` | Phase profile of measured CXR reflection selection (#1200) on trusted #642 transport pickles: shell enumeration, prologue, tables, block kernels, reductions, far tail and transfer per reflections-per-call arm, round-robin after a warm-up, with selected-set and spectrum parity against the first arm; no accuracy verdict. |
| `cxr_fp64_reuse.py` | Pair frozen-trajectory CXR selection with each reuse trial, record shell and selected-set digests, and check candidate dispatch in separate synchronized phase measurements. |
| `cxr_layer_escape_reuse.py` | Pair frozen-trajectory line scores for MoS₂/Si, a grooved HOPG slab and a plain slab. Record bypassed slab lookups, exact table builds and spectrum parity. |
| `cxr_tab_grid_1201.py` | Uniform 1 eV versus edge-geometric CXR line-table mesh (#1201) on trusted #642 transport pickles: production selection per arm, round-robin after warm-ups; `n_tab`, wall time, device pool high-water, selected-set digest and spectrum differences against the uniform arm; no accuracy verdict. |
| `defaults_spectral_gate_642.py` | Remote-only fixed-band transport/spectral sensitivity pilot (#1142/#1143): preserved trajectories, node refinement, bin-mean replay, MoS₂-on-Si layered scene, exact-MC mosaic node ladder, automatic line-grid policy arms (sinc-Nyquist, measured bandwidth, resonance-local; native and matched-band support against a node reference, per-observable margins), intrinsic continuum arms (refined vs unrefined geometric ln-E steps against a refined reference: yield, centroid, log-band shape, floor, per-edge window masses/jump incl. unrefined substrate edges, tip, dominant-line/background vs direct evaluation), reflection-family ladder (n_families, HOPG (00l) orders; band shape vs the largest set, full-support yield over every radiator incl. film-only production-axis omission), terminal ledger and shape metrics; no accuracy/default verdict. |
| `inelastic_cutoff_flights_1208.py` | Remote-only HOPG diagnostic for #1208: flight statistics (path, rows, hard-inelastic and elastic rates, closing events) and dominant-line yield/centroid/peak/FWHM per inelastic-cutoff arm, scored on the same trajectories with production flights and with flights merged through hard inelastic collisions, plus per-event deflection-angle rates; `--straggling` and `--aed none` arms. `inelastic_cutoff_flights_1208_results.json` records jobs 13729/13737/13741 per run (metrics, flight and deflection statistics, raw-record SHA-256); no default or physics verdict. |
| `elsepa_statistical/` | Study-only CPU/CUDA node-mixture samplers and paired #821 CUDA benchmark arms (#895); see its README. No production default change. |
| `cherenkov_geant4/` | Geant4 11.4.2 `G4Cerenkov` reference for bulk Cherenkov yield (#587) and a slowing electron in fused silica (#692): minimal Geant4 app, `compare.py`, sbatch and pinned `reference/` outputs. Needs a Geant4 build; independent reference, does not sign off the `frank-tamm-homogeneous-dielectric` or `cherenkov-track-integration` claims. |
| `equal_precision/` | Equal-precision PyRITE versus Geant4/PENRED comparator pilots, analyses and sbatch scripts (#510 and follow-ups); `manifest.json` freezes the scenes. Needs Geant4 and lab GPU; engineering evidence, no physics-validation claim. |
| `egsnrc_campaign.py`, `egsnrc-smoke.sbatch` in `equal_precision/` | #1661 offline NIST A/B smoke, verified receipts and a review-only #1666 comparison proposal. See [EGSnrc workflow](equal_precision/README.md#nist-workflow-smoke). |
| `generate_convergence_table.py` (under `geant4_performance/`) | #1041 fresh free-atom and muffin-tin ELSEPA energy refinements with retained source/build/decks/raw panels; no numerical gate. |
| `prepare_convergence_resources.py` (under `geant4_performance/`) | #1041 pilot-summary count/resource forecasts; retains every frozen row, no numerical or submission gate. |
| `summarize_convergence_pilot.py` (under `geant4_performance/`) | #1041 PyRITE CUDA pilot records to planner summaries; settings derived from each record; under v1.1 also discordant-primary counts for audited pairs; no numerical gate. |
| `benchmark_spectral_covariance.py` (under `geant4_performance/`) | #1665 CPU benchmark of dense batched, sparse, and diagonal-plus-batch fine covariance collection. |
| `audit_primary_pairing.py` (under `geant4_performance/`) | #1041 per-primary pairing audit from bench records: layout replay invariance, alignment and seed separation; admits paired variances only. |
| `amend_convergence_design.py` (under `geant4_performance/`) | #1041 owner amendment v1.1 of the frozen convergence design (eps 5%, ELSEPA to #1426, audited pairing, zero-discordance exact-agreement rule, CPU/mixed-precision parity rows), derived from v1 by hash; `--check` refuses drift. |
| `pruned_scene.py` (under `cleo/precision-timing/`) | #1041 time to 2% RSE for any CLEO Figure 2 scene on the escaping BremsLib yield, with pruning optional; timing only. |
| `absorbing_plan.py`, `absorbing_accuracy.py` (under `geant4_performance/`) | #1601 absorbing-cone run sizing from pilot records and held-out accuracy-reference evaluation; no physics-validation claim. |
| `geant4_spectral.py`, `spectral_tally.py`, `spectral_smoke.sbatch` (under `geant4_performance/`) | #1663 Geant4 adapter for #1660 forward spectral requests A–D: bounded streaming `g4bench --workload` tallies, runtime/physics audit, optional raw-row oracle, shard merge; no numerical gate. |
| `compare_forward_spectra.py` (under `geant4_performance/`) | #1666 pilot overlay for the W 300 keV and Si 1 MeV forward escape spectra. |
| `review_forward_profiles.py` (under `geant4_performance/`) | #1666 [six-scene profile index](geant4_performance/README.md#review-the-six-scene-d-profiles), per-repeat spectra and residuals. |
| `figure_2.py` (under `cleo/`) | Editable CLEO time-to-2%-RSE figure using 32-thread Geant4 SS and RTX 5080 PyRITE with escape pruning. Open with `pixi run --locked marimo edit checks/cleo/figure_2.py`. |
| `benchmark_pilot.py`, `spectral-campaign.sbatch` in `geant4_performance/` | Deterministic legacy CPU/CUDA/Geant4 smoke plans and verified retry receipts (#1661). The spectral wrapper runs frozen #1665 shards with staged runtimes and retains accounting inputs and checksums. See the benchmark README. |
| `fixed_w_brem/` | #1039 prescribed tungsten electron states, deterministic source integration, a native Geant4 angle sampler and attenuation probe, and a paired estimator audit on PyRITE tracks. |
| `geant4_performance/` | Matched-bounds Geant4 single-scattering versus PyRITE CUDA benchmark (#821 and follow-ups). The #1041 `accuracy_reference.py` / `accuracy-reference.sbatch` CPU shards provide accuracy-only references, excluded from timing ratios. `convergence_manifest.py` freezes numerical design rows, scales, hashes and budgets without running histories. Statistical qualification remains separate from numerical convergence; no physics-validation claim. |
| `mixed_elastic/` | Paired equivalence of `transport_mode="mixed"` against detailed ELSEPA on the #821 anchors (#894): planning pilot, frozen `protocol.json`, resumable held-out runner and #838 analysis, plus Geant4 WentzelVI and Goudsmit-Saunderson arms. Remote GPU and Geant4; results on the [equivalence page](../docs/validation/beam-transport/mixed-elastic-equivalence.md). |
| `photon_cuda/` | `benchmark.py` CUDA scaling, full-queue parity and performance, profiling and tuning workloads and pinned RTX 5080 JSON records for the photon first-flight, production and charged re-entry stages (#341). Remote GPU only; cited by the photon re-entry validation page. |
| `rocm/` | Vendor-neutral GPU backend evaluation (#888): `evaluate.sbatch` (build, CuPy smoke, hardware suite, warm-transport bench), `cupy_smoke.py`, `bench_table.py`, runner scripts and `env.sh`. Remote AMD/NVIDIA GPU only; no physics-validation claim. |
| `reference/` | Pinned external reference data (NIST ESTAR stopping/range tables in `reference/estar/`) consumed by checks; not runnable. |
| `*.sbatch` (top level) | Remote SLURM wrappers for the same-stem or named check: `continuum_grid_convergence.sbatch` (#278), `line_cost_286.sbatch` (#286); `detector_cone_203_amd.sbatch` (`detector_cone_variance_reduction.py`), `detector_cone_policy.sbatch` (`detector_cone_policy.py`, #203); `detector_cone_unbiasedness.sbatch` (`detector_cone_unbiasedness.py`, #203); `detector_cone_brute.sbatch` (`detector_cone_variance_reduction.py` baseline + `brute`, #203); `detector_cone_fom_379.sbatch` (`detector_cone_fom_379.py`, #379); `detector_cone_acceptance_379.sbatch` (`detector_cone_acceptance_379.py`, #379); `transport_core_parity_1618.sbatch` (`transport_core_parity_1618.py`, #1618); `cxr_launch825.sbatch` (`cxr_reduction_benchmark.py`, #825); `launch_retune_875.sbatch` (`launch_retune_875.py`); `fp64_pipe_916.sbatch`, `fp64_pipe_916_identity.sbatch`, `fp64_pipe_916_ab.sbatch` (`fp64_pipe_916.py`, #916; `_ab` compares a base checkout's digests and #907 kernel time with this one's); `streamed_completion_864.sbatch`, `streamed_split_872.sbatch`, `streamed_scoring_profile.sbatch`, `streamed_line_grid_1001.sbatch`, `streamed_line_grid_spill_1141.sbatch` (`streamed_scoring_memory.py`, #864/#872/#611/#1001/#1141); `streamed_block_sizing.sbatch`, `streamed_block_sizing_ncu.sbatch` (`streamed_block_sizing.py`, #907); `adaptive_block_size_1252.sbatch` (`adaptive_block_size_1252.py`, #1252); `fourier_reduction_phases_1296.sbatch` (`fourier_reduction_phases_1296.py`, #1296); `fourier_driver_1481.sbatch` (`fourier_driver_1481.py` capture, base/candidate replay under `nsys`, planning threshold, #1481); `gpu_fast_math_1463.sbatch` (`gpu_fast_math_1463.py` arms plus nsys shares and an Nsight Compute pass, #1463); `fourier_mode_cap_1320.sbatch` (`fourier_mode_cap_1320.py` `capture`+`replay`, #1320); `fourier_spread_1297.sbatch` (`fourier_reduction_phases_1296.py` `spread`/`margins`/`capture` plus device tests for the warp-gather ES spreader, #1297); `streamed_adaptive_ab_1281.sbatch` (`streamed_adaptive_ab_1281.py`, #1281); `reference_pins_1302.sbatch` (`reference_pins_1302.py`, #1302); `characteristic_chunk_kernel_1455.sbatch` (`characteristic_chunk_kernel_1455.py` fused kernel vs grouped chain and Nsight launches per chunk, #1455); `characteristic_device_memory_1455.sbatch` (`characteristic_device_memory_1455.py` device-memory high-water per characteristic arm on `cleo_test`, #1455); `characteristic_cpu_attribution_1691.sbatch` (`characteristic_cpu_attribution_1691.py` freeze, frozen attribution, concurrent workers and complete cases on exclusive qlmc-queen, #1691); `characteristic_band_1692.sbatch` (`characteristic_band_1692.py` adaptive, frozen and nsys/rocprofv3 window passes per fixture, #1692); `characteristic_scoring_1005.sbatch` (`characteristic_scoring_1005.py` characteristic setup/scoring split on the #872 harness, `characteristic_nsys_1005.py` launches/copies per NVTX range, #1005); `stream_trim_862.sbatch` (same harness, base-versus-new production wall and bitwise `compare` of the line-scoring trims, #862); `stream_overlap_862.sbatch` (`streamed_scoring_memory.py` production wall, phase split and `gpu-busy` GPU idle per NVTX phase, #862), `stream_overlap_brem_862.sbatch` (same harness, brem-only `STREAM_CXR=none` serial vs overlap production wall at large blocks on a 16 GiB device; `CASES` selects cases, CXR on or off and rep count, #862), `stream_overlap_gil_862.sbatch` (same harness, Nsight GIL tracing and Python sampling of serial vs overlapped streaming, #862); `stream_score_cost_862.sbatch` (same harness, `STREAM_CPROFILE` host cost of serial streamed scoring by function, #862); `tutorial_capture_cuda.sbatch` (regenerates one CUDA tutorial capture, #776). Submit from a synced checkout root; engineering evidence. |
| `pyrite_issue610_overlap_benchmark.py` | Trajectory-capture policy and write-overlap benchmark on a CUDA host (#610); results and reproduction commands live in `docs/repo-design/storage/trajectory-artifacts.md`. Engineering evidence, no physics-validation claim. |
| `slow_test_audit/` | Linux per-test/process-tree RSS sampling, duration summaries and axial eigensolve profiling for the remote CPU test audit (#646). See its README for environment isolation and reproduction; no physics-validation claim. |
| `cxr_aperture_411.py` | Compare direct, cone-targeted and full-sphere sampled band yield versus angular acceptance (#411). Run `pixi run --locked python -m checks.cxr_aperture_411`. Add `--support` for conditional vacuum disk bounds or `--weak-direct` to select and test a low-yield cone. Use `--tolerance` for bandwise support bounds at both angles. |
| `cxr_batch_411.py` | Paired CPU scoring FOM for batched escaped CXR draws vs direct band integration (#411). Run `pixi run --locked python -m checks.cxr_batch_411`. |
| `cxr_boundary_contract_411.py` | Discrete escaped boundary-source bookkeeping (#411): validates supplied joint surface cells and resamples them with conserved weight per primary; the entry point runs a synthetic identity. Research only; no PXR/CBS source or physics-validation claim. |
| `cxr_crossings_2078.py` | Test a positive Wigner representation for one combined h-BN line and compare aperture smoothing. Run `pixi run --locked python -m checks.cxr_crossings_2078`. Add `--tails` for displaced-image sensitivity, `--propagation` for matched disk counts, or `--direction` for pointwise sightline sensitivity. |
| `cxr_interface_411.py` | Refract one captured h-BN flight through the slab faces and add the leading finite-distance wave correction (#411). Run `pixi run --locked python -m checks.cxr_interface_411`. Add `--ensemble` for first-order changes in five bands over 32 primaries. |
| `cxr_medium_2185.py` | Compare the homogeneous PXR field with nonresonant optical, mixed and static lattice terms (#2185). Run `OPENBLAS_NUM_THREADS=1 pixi run --locked python -m checks.cxr_medium_2185` for h-BN. Add `--standard` for one central ray per standard material and energy or `--timing` for two warm h-BN lines. |
| `cxr_detector_2080.py` | Compare conditional and ordinary hits for a synthetic escaped source through the #411 carbon plate. Run `pixi run --locked python -m checks.cxr_detector_2080`. No physical CXR yields. |
| `cxr_flight_sampling_411.py` | Compare one weighted direction and energy draw per unsplit h-BN flight with combined escaped CXR quadrature (#411). Use `--resonance` for joint flight and direction sampling with exact line integrals. Research only. |
| `cxr_intrinsic_feedback_2079.py` | Length scales, number locality and energy budget of intrinsic PXR/CBS against collision and radiative stopping in the 921 nm h-BN benchmark (#2079). Run `pixi run --locked python -m checks.cxr_intrinsic_feedback_2079`. Research only. |
| `cxr_filter_first_collision_411.py` | Downstream carbon-plate first-interaction diagnostic (#411): finite-cylinder and detector-disk geometry with EPDL2025 channel rates, printed for a geometry-only axis probe. Research only; no photon transport, detector yield or physics-validation claim. |
| `dask_execution_smoke.py` | Fixed-seed local/Dask/native-SLURM CPU and isolated CUDA smoke (#681): numerical parity, shared artifacts, coordinator checkpoint recovery and resume. See the distributed-execution guide for site setup; engineering evidence, with no separate physics-validation claim. |
| `checkpoint_sweep_memory.py` | Campaign-shaped retained versus disk-backed sweep storage benchmark (#612), using synthetic spectra, fresh processes/directories, phase timing, peak RSS, and I/O counters. Run `pixi run python checks/checkpoint_sweep_memory.py`; no physics-validation claim. |
| `plotly_browser_bench_622.py` | Plotly spectrum-trace SVG versus WebGL render and zoom latency in Firefox and Chrome (#622): synthetic line + continuum spectra through the production trace builder, 1k-100k points per trace, 4 or 12 traces, headless with GPU WebGL (renderer string recorded). `plotly_browser_bench_622_results.json` records the measured matrix behind `_WEBGL_MIN_POINTS`. Run `pixi run python checks/plotly_browser_bench_622.py`; no physics-validation claim. |
| `plotly_map_pilot_622.py` | Browser gate for the Plotly analysis Map cell selection (#622): writes a synthetic azimuth x tilt checkpoint (no transport), launches the analysis app headless and drives click, precision, pan, gated-cell, quantity/theme persistence, energy/thickness invalidation, keyboard and zoom steps in Firefox and Chrome. `plotly_map_pilot_622_results.json` records 8x8 and 25x25 runs. Run `pixi run python checks/plotly_map_pilot_622.py --grid 8`; UI evidence, no physics-validation claim. |
| `adaptive_tail_attribution_1254.py` | Eight single-primary replays on the original #1252 CPU capture checkout; requires exact saved-score agreement, records segment energy/depth/direction and dominant CXR lines. `adaptive_tail_attribution_1254_results.json` records simulation revision and diagnostic SHA-256. Validation: `adaptive-sample-size-stopping`. |
| `adaptive_decision_cadence_1253.py` | Decision-point stopping (#1253): replay saved #1252 primary scores at five chunkings (records must be identical), against a dense `decision_growth = 0.01` grid (converged overshoot <= 0.1 relative) and beside the v2 block-rule stops; `adaptive_decision_cadence_1253_results.json`. RTX 5080 wall/VRAM/count arms against the B=3000 block rule (run with `adaptive_block_size_1252.py`): `adaptive_decision_cadence_1253_gpu_results.json`. Validation: `adaptive-sample-size-stopping`. |
| `adaptive_tail_1254.py` | CXR variance-contributor guard (#1254): hash and characterise saved #1252 primary scores, replay old/new policies at six block sizes; `adaptive_tail_1254_results.json` records finite-capture RSE comparisons and exhausted prefixes. Validation: `adaptive-sample-size-stopping`. |
| `adaptive_block_size_1252.py` | Adaptive-sampling block size (#1252): one `cleo_sub` profile case per process at a chosen transport-chunk floor through the production serial CUDA path; synchronized per-block simulate/measure, join and spectrum splits, CUDA-event kernel time, pool and whole-card VRAM peaks by phase, host peak RSS, realized electrons and stop reason; saves per-electron stopping values and replays the stopping rule for other block sizes (`replay`). Wrapper `adaptive_block_size_1252.sbatch`. Summary of the RTX 5080 matrix and CPU stopping replays: `adaptive_block_size_1252_results.json`. Engineering evidence, no physics-validation claim. |
| `brem_band_profile_1567.py` | Matched BremsLib band-scoring phase profiles for a production case. |
| `brem_band_stages_1567.py` | Fenced stage times, NVTX capture and skippable-cell census of CUDA FP32 BremsLib band scoring. |
| `brem_band_absorption_1589.py` | Kernel-faithful exact-zero transmission census, per-edge omitted yield, and exact absorption-rejection A/B for CUDA FP32 BremsLib band scoring. |
| `reflection_share_batch_1576.py` | Paired FP64 reflection selection and continuum correction comparison on frozen thick and thin trajectories. |
| `reflection_split_selection.py` | Paired family-row budgets and continuum setup reuse on frozen FP64 h-BN tracks. |
| `score_qualification_1567_1568.py` | Paired frozen-input BremsLib batch and additive escape-pruning comparisons with numerical and timing diagnostics. |
| `escape_pruning_profile_1568.py` | Runs the paired pruning sweep on one retained production trajectory and its native grid. |
| `absorption_pruning_production_1568.py` | Scores one production case with and without the public `absorption_pruning` record, joined and live-streamed, with continuum and absorption-edge band errors. |
| `absorption_pruning_budget_1570.py` | Compares observed BremsLib pruning omissions with exact certificates (threshold and per-piece depth times the dropped unattenuated source) per node, band, integral and peak, with certification cost. |
| `absorption_pruning_certificate_1939.py` | Matched analog/pruned/device-certified continuum screen: eight counterbalanced rounds, inline certificate/readback cost, independent FP64 and exact-depth audits, input/table/source hashes, full spectra, and refusal records. Custom `--fixture` loaders support identical frozen CUDA/ROCm inputs. Engineering evidence; #1938 qualification remains separate. |
| `absorption_pruning_factorial_1939.py`, `absorption_pruning_factorial_1939.sbatch` | Four-arm warm screen of public final scoring pruning and experimental continuum setup reuse on frozen trajectories. Includes the all-FP64 control, route diagnostics and a priced continuum certificate. |
| `absorption_pruning_intervals_1939.py` | Offline sensitivity of matched full-score statistics to omission and precision effects. Withholds analog spectra until after the stopping decisions. |
| `absorption_pruning_layout_1939.py` | Reconstructs the fitted photon boundaries from the frozen W work census. Counts retained pieces, supported pairs and nodes requiring direct scoring under the fast-grid rules. |
| `absorption_pruning_requests_1939.py` | Selects a photon layout on a frozen W transport, then times complete adaptive requests with unchanged primary monitors and charged fallback. |
| `absorption_pruning_adaptive_1939.py` | Replays the W layout selection, paired input and stopping records, checked output and conditional FP64 interval. Counts capped requests separately. |
| `absorption_pruning_families_1939.py` | Checks unpruned band yields for the same original primaries. Reports nominal covariance and separate fixed-prefix omission limits, or checks all six bands at 512 primaries. |
| `absorption_pruning_reference_1939.py` | Validates the sealed independent tungsten FP64 reference inventory, re-integrates spectra and checks simultaneous precision and tail diagnostics. |
| `cxr_absorption_rejection_1569.py` | Profiles batched incoherent CXR stages on one frozen trajectory and counts the line pairs and rows an exact transmission test could reject before amplitudes. |
| `fp64_launch_geometry_1575.py` | FP64 fused BremsLib launch-geometry sweep (#1575): block size, row tile, blocks per photon node or band node chunks on one frozen trajectory, with matched current-reducer and portable timings, numerical differences and same-route replay. |
| `continuum_device_memory_1577.py` | FP64 continuum allocation high-water, table staging, dispatch, and untraced time on frozen trajectories. |
| `gpu_phases_1623.py` | GPU phase instrumentation on one frozen FP64 BremsLib trajectory (#1623): `plain` production timings and digests runnable under an uninstrumented checkout (disabled-path overhead), `enabled` alternating off/NVTX/event arms with bitwise equality and per-phase GPU and CPU-submit times, `capture` a warmed `cudaProfilerStart/Stop` window with a launched-kernel assertion. |
| `brem_mixed_precision.py` | Guarded mixed-precision fused BremsLib variants on one frozen trajectory (#1616/#1625; FP32 DDCS arms removed in #1635): FP32 attenuation with depth admission, incident-energy reciprocals (a no-op since #1633 made them part of the reciprocal production route) and a specialized FP64 control, each as alternating uninstrumented pairs against the original FP64 scorer with pointwise `rtol=1e-5`, zero-support equality and same-route replay; `--phase profile` is the #1625 matrix. |
| `brem_rocm_aot_1724.py` | Opt-in ROCm 7.14.1/gfx1151 precompilation. Builds a reciprocal FP64 code object or bundles the HIPRTC objects observed across production workloads. The `checks/brem_rocm_aot_1724.sbatch` matrix compares cold JIT, warm JIT, precompiled and incompatible arms. Pass `bundle` as the fourth job argument for the multi-variant matrix. For CUDA, use `runtime-nvidia - OUT bundle cuda` as the job arguments from the pinned deployment. Append `no-cxr` to use the continuum-only tungsten workload. |
| `fp32_escape_intrinsics_1634.py` | Exhaustive device check of the FP32 escape primitives behind `fp32-escape-depth-admission` (#1634): every binary32 depth in [0, 32] through `expf` and the kernel's `expm1f`/series ratio, compiled like the production kernel on CUDA or HIP, with maximum relative errors in units of u against the 8u allowance. |
| `brem_variant_profile_1625.py` | One #1625 precision variant per process on the frozen W trajectory: reference numerics and bitwise replay outside the window, then `phases` (NVTX plus event per-phase GPU/CPU-submit ms, launch counts, kernel resources) or `capture` (warmed `cudaProfilerStart/Stop` window asserting the arm's own scoring kernel launched). Attribution only; speedups come from `brem_mixed_precision.py`. |
| `no_cxr_scoring_1587.py` | Warm no-CXR scoring baselines (#1587): one `cxr_source="none"` transport per workload (Au, Cu, alpha-quartz, thick W), with the `_no_cxr` adapter and zero CXR output asserted; times continuum spectrum and band, and characteristic lines on the case line grid, on the continuum grid and as a band, in repeated back-to-back pairs with FP64 fused dispatch counters, allocator snapshots and replay identity. |
| `characteristic_fixtures.py` | Shared characteristic-scoring fixtures (#1691 CPU, #1692 GPU band), imported by those checks: Au, W, Cu, alpha-quartz, MoS2 thick slabs and a W-on-Si stack lowered with `cxr_source="none"`; `freeze` writes one transport's scoring rows to `rows.npz` + `meta.json` (revision, SHA-256), `load_rows` verifies them, and `production_calls` scores them through the runner emission adapter as spectrum, continuum-grid spectrum or per-primary band, with EEDL or Bote-Salvat ionization and optional synthetic shell weights (cost proxy only). Library module, not run directly. |
| `characteristic_cpu_attribution_1691.py` | CPU characteristic scoring attribution (#1691) on the shared fixtures: `freeze` rows; `frozen` times production adapter calls per variant (EEDL/Bote-Salvat, synthetic shell weights, spectrum/band) in alternating warm pairs, then intrusively records `tracemalloc` transient peaks, the clip/escape/prepare/accumulate split, per-stage accumulator time from a bitwise-checked replica of the grouped NumPy chain, and chunk-size and fewer-temporaries candidates against the production chunk with agreement; `complete` times `mc_characteristic_spectrum` inside cold and warm `run_case`; `summary` sums concurrent workers into node rows/s. Wrapper `characteristic_cpu_attribution_1691.sbatch` (exclusive qlmc-queen). Measurement record, no physics claim. |
| `reflection_selection_subsample_1281.py` | Reflection selection on an electron prefix (#1281): one profile case (default `cleo_sub_1281`) at a fixed population, transported once; each budget arm selects on that electron prefix with synchronized reference-selection and production-pass time, per-radiator cutoff, reflection count, tail and selected-set digest; `table` compares arms against the full-population arm. Wrapper `reflection_selection_subsample_1281.sbatch`. Set-stability evidence for `reflection-yield-tolerance-selector`; no accuracy verdict. |
| `line_roulette_selection_1295.py` | Line roulette under automatic reflection selection (#1295): one profile case (default `cleo_sub_1281`) at a fixed population; at the selected set's production pass it times the analog pass, a mass-only screen of the selected set and the pass on one roulette arm's kept rows, saves per-primary exact line masses and rows, and predicts each `keep_fraction:floor` arm's yield variance, production cost and figure-of-merit gain (`predict`, `table`), with the #1339 moment diagnostics (RSE, VOV gate, SHIFT, tail slope, FOM) of the analog and rouletted per-history scores and a `verdict` at a 1.5× free-screen optimal bound; `PROBE_MASS_ONLY=1` skips the timed passes for hours-long production cases. Wrapper `line_roulette_selection_1295.sbatch`. Results in `line_roulette_selection_1295_results.json` (RTX 5080). On 500 nm films (mos2/ws2, 30 keV–30 MeV, 15°, N=8192) no arm gains and the optimal-probability bound is ≤1.02×. On 1 mm thick targets viewed at 45° at 1 and 5 MeV, the free-screen bound reaches 2.9× and 12×, and the timed 1 MeV arm gains 2.3–2.5× at N=256; follow-up in #1439. Engineering evidence; no physics-validation claim. |
| `reference_pins_1302.py` | Formerly pinned family versus automatic selection (#1302): one profile case (default `cleo_sub_1302`) of an unpinned crystal at a fixed population; at the production automatic selection, also evaluates the same in-band yield (and lattice-share net yield) on the formerly pinned family alone and records its share of the kept selected total, with cutoff, count, tail and set digest. Production pass skipped by default. Wrapper `reference_pins_1302.sbatch`. Evidence for `reflection-yield-tolerance-selector`; no accuracy verdict. |
| `streamed_adaptive_ab_1281.py` | Streamed versus retained adaptive scoring (#1281/#1280): one `cleo_sub` profile case per process at a chosen `max_histories`, route `retained` (`PYRITE_STREAMED_ADAPTIVE=off`), `auto` (production), `streamed` (production route forced, `PROBE_STREAM_BLOCK_MIB` blocks) `measure` (`auto` on the #1280 measure-only streamed route, the #1397 same-revision arm) or `streamed-measure` (`streamed` with that route and the #1461 pair memo off, the #1461 same-revision arm; `PROBE_FRESH_GRID=1` clears the line-grid speed cache first; `PROBE_EXPLICIT_GRID=1` drops the profile's `line_grid_policy`; `PROFILE=issue1461_hopg_perf1` runs the embedded #1397 `cleo_sub_perf1` hopg stand-in without a user catalog, `PROFILE=issue1461_hopg_spread` the same case with a 0.1 % RMS energy spread); host peak RSS, per-pass walls, CuPy pool and whole-card peaks, synchronized transport/spectrum/streamed walls, route taken, realized pair, reflection-selection record and every output array; `compare` reports realized-pair/selection/grid-record equality and per-array max relative difference. Wrapper `streamed_adaptive_ab_1281.sbatch`. Engineering evidence; no physics-validation claim. |
| `streamed_block_sizing.py` | Streamed-block sizing (#907): one arm per process; continuation population, per-launch CUDA-event kernel time, host peak RSS, driver/pool VRAM peaks and spectra for joined, streamed and transport-only arms; optional synchronized scoring/transport split timers (`PROBE_SPLIT=1`) and cProfile (`PROBE_PROFILE=1`). Needs a CUDA device; engineering evidence, no physics-validation claim. |
| `fourier_driver_1481.py` | Device Fourier bin-mean driver host cost (#1481): `capture` runs one profile case (default `cleo_sub`) at a fixed population and saves every `CAPTURE_EVERY`-th `cuda_fourier_bin_mean_reduce` flush; `replay` reruns them on the checkout under an NVTX range per call (wall, outputs as FP64 hex; run under `nsys` for copies, syncs and launches), `plan` times host vs device cutoff planning on line prefixes, `compare` tests base vs candidate bitwise equality against each side's repeat spread (atomic accumulation). Wrapper `fourier_driver_1481.sbatch` (base and candidate checkouts). Remote GPU only; engineering evidence, no physics-validation claim. |
| `fourier_device_1541.py` | Device ES NUFFT replay (#1541–#1543): retry control, smooth type-1/type-2 FFT meshes, bounded single-stream factor reuse, and fused factor generation against the production reducers. Synchronized phase timings, direct complex sums, sampled exact means and paired spectra. Engineering evidence. |
| `fourier_host_1540.py` | Host ES mesh and deconvolution factor A/B (#1540, #1543): separate baseline, type-1 FFT-friendly mesh, in-place cosine workspace and combined arms; synthetic direct sums and frozen flush replays, phase timings and sampled exact bin means. Measurement only; no production default change or ledger claim. |
| `fourier_mode_cap_1320.py` | Device Fourier bin-mean mode-count census (#1320): `capture` runs one profile case (default `thick_hiE_1295_45deg`) at a fixed population, records each `cuda_fourier_bin_mean_reduce` flush's broad split, Fourier width range, period and per-line mode counts, and saves flushes over 2^22 modes (reduced by near/far so the run finishes; `CENSUS_ONLY=0` runs the production route on every flush); `replay` compares saved flushes on the production route against near/far (wall, pool peak, max abs/peak, total). Wrapper `fourier_mode_cap_1320.sbatch`. Engineering evidence, no physics-validation claim. |
| `gpu_fast_math_1463.py` | Device fast-math compile options for the direct Fourier `rectangles` kernel (#1463): replays `fourier_reduction_phases_1296.py capture` flushes through strict, production, `--use_fast_math`, `-ftz`, `--prec-div=false`, `--prec-sqrt=false`, `--fmad=true` and hand-placed `__sincosf` arms (hipRTC spellings on ROCm), recording CUDA-event kernel time, run-to-run determinism, coefficient error against FP64 strict and a host long-double sum, and the line spectrum change. Wrapper `gpu_fast_math_1463.sbatch` also refreshes nsys device-time shares on the #1432 GPU-host case and runs a short Nsight Compute pass. Engineering evidence, no physics-validation claim. |
| [`ferrite_gpu`](ferrite_gpu/README.md), `score_case.py`, `fourier_recurrence.py` | CUDA formation and coherent-field fusion (#1864), and direct Fourier phase recurrence (#1870). Pinned paired timings and spectrum comparisons. |
| `fourier_reduction_phases_1296.py` | Device Fourier bin-mean line reduction (#1296): `capture` runs one profile case at a fixed population through the production serial path, times every `cuda_fourier_bin_mean_reduce` call against the spectrum phase and saves a few full flushes; `bench` replays them through a CUDA-event phase-timed copy (prologue/broad, planning, NUFFT modulation, ES spread, FFT, direct rectangles, fold, envelope) at NUFFT `eps` 1e-12/1e-9/1e-6 and with an FP32-kernel ES spreader, recording wall and error against the production `eps=1e-12` flush; `variants` replays them for candidate fixes (grid-sorted and non-atomic diagnostic spreading, FP32 `sincosf` direct rectangles, a fused envelope kernel, NUFFT thresholds). `margins` compares v6 and v5 spectra on one transport per #1143 scene on the #1143 margins. #1297 adds `sm`/`sm2` spreader arms (exact-pair gather, shared-memory subproblems, privatized grids, balanced warp gather, per-rectangle spread profile), `spread` (production `spread="gather"` vs `"atomic"` walls and errors) and `MARGIN_REF=v6`; RTX 5080 summary: `fourier_spread_1297_results.json`. `selection` (#1326) runs automatic reflection selection through the band-mass reference pass and the bin-mean route it replaced on one transport per profile case (selected sets, cutoffs, shell yields, spectra; `SELECT_ONLY=1` stops after selection). Wrapper `fourier_reduction_phases_1296.sbatch`. RTX 5080 summary (phase split, arms, end-to-end capture, margins, v6 prologue split): `fourier_reduction_phases_1296_results.json`. Engineering evidence, no physics-validation claim. |
| `population_support_fourier_1572.py` | Population-local support for Fourier and segmented-Fourier CXR bin-mean reductions (#1572): `capture` runs one profile case (default `cleo_sub`) at a fixed population, times every bin-mean flush at the `reduce_supported_bins` seam and saves flushes with their exact edges, method and Fourier axis; `census` (host) runs `plan_prefix` per tolerance and compares full and prefix Fourier periods and mode-count proxies; `bench` (GPU) times certification, full-axis and prefix reductions and compares spectra, omitted tail bins and feature heights/positions. Engineering evidence, no physics-validation claim. |
| `gpu_feeding_probe.py`, `gpu_feeding_probe.sbatch` | CPU-fed GPU scheduling (#1694). `ranges` (#1962) compares joined, ordered and eager CPU ranges with resident and streamed GPU transport on 30 keV HOPG, separating warm latency and deadlines. `baseline` (#1959) adds whole-case resident CUDA, streamed CUDA, joined CPU transport and public case feeding to a matched single-case and sweep comparison. `baseline-physical-cores` compares the whole-case and public six-producer controls with private 8-, 12- and 16-producer arms. The historical job 21997 used serial 5,000-history CUDA blocks, FP64 transport, FP32 scoring and seeds 272–283 for its `12 × 40k` timing run. |
| `thread_pipeline_integration.py`, `thread_pipeline_prepare.py`, `thread_pipeline_native.py` | Private thread-fed pipeline qualification (#1602): compare fixed-seed payloads and spectra with the process runner, verify coordinator table preparation, and exercise simultaneous Numba launches. Engineering evidence. |
| `trajectory_movement.py`, `trajectory_movement.sbatch` | Production trajectory column, pipe and device movement census (#1688). Engineering evidence. |
| `streamed_scoring_memory.py` | Joined versus live streamed spectrum scoring (#611): one arm per process, host peak RSS, CuPy pool reserved/used peaks, synchronized phase timing, segment bytes moved, and spectrum agreement via `compare`. `STREAM_GRID` (`policy` or `measured`) and mode `grid-pass` measure resolved line grids and the streamed grid pass (#1001). `STREAM_NVTX=1` and `gpu-busy REPORT.sqlite` give per-phase GPU-busy time from Nsight; `STREAM_PHASES=0` records unsynchronized production wall and `STREAM_CPROFILE` writes cProfile stats; `STREAM_CXR=none` runs brem-only (`cxr_source="none"`) and BLOCK `mem:<MiB>` sizes blocks with the #868 memory sizer (#862). Run on the GPU box in a bounded allocation; engineering evidence, no physics-validation claim. |
| `line_roulette_spectral_gate_879.py` | Bounded remote-CUDA fixed-population CXR line roulette diagnostic (#879): freeze the four-family domain and full line grid, capture per-primary spectra, and compare conditional full-bin/band errors with actual batched subset timings. Separate the continuum log grid and global-FP64 route; preserve original IDs/normalization and charge pilot cost once. Compare the production mass screen with `--pilot-target mass` or `feature-share-v1` (basal families, bands and bins). Per-bin FOM uses measured stage times and estimated variances. CPU mode `--replay-observables CAPTURE` folds a verified capture through fixed peak windows and native Timepix bands. Outputs stay in ignored scratch; no population-convergence or physics-validation claim. |
| `line_roulette_independent_879.py` | Frozen seed-0 predictor applied unchanged to independent seeds (#879): does it retain unseen rare line-dominant histories? Reduced per-primary masses stay in ignored scratch; no timing, deployment or physics-validation claim. |
| `orientation_roulette_1535.py` | Fixed-grid CPU pilot (#1535). For HOPG at `--energy-keV 30` or `300`, use `--route mc` or `mc-sampled` for fixed reflections, `fiber` or `fiber-mc` for quadrature roll, or `roll`, `roll-mc` or `joint` for history roll. The `-mc` suffix adds deterministic tilt, while `joint` samples tilt. Use `5000` with `control` for h-BN. Supply `--sha` and `--out`. For fiber routes, `--families` replays basal and nonbasal lines on the same retained transport after timing, with full-domain screening and continuum. The family sum plus the separately recorded diffracted bremsstrahlung reconstructs the line spectrum. Use `--lines` to separate 002, 004, 100, 101 and 102 with symmetry partners intact. Records four paired arms, band moments and projected equal-precision costs. |
| `orientation_importance_1535.py` | Run `pixi run --locked python -m checks.orientation_importance_1535 --energy-keV 30 --out panel.json` (or 300 keV). Reuse the joint HOPG pilot with splitting. Compare uniform draws to a positive mixture fitted on seed 2 and evaluated on seed 1, sharing a single roll and mosaic shift across each parent’s copies. |
| `orientation_observables_1535.py` | Run `pixi run --locked python -m checks.orientation_observables_1535 PILOT.json ...` on saved #1535 spectra. Windows in eV include the lower bound and exclude the upper. Seeds 1–16 informed the window selection. For online timing use the same module with `--benchmark 30`, `300` or `5000` and `--sha SHA --out FILE` instead of pilot files. Each arm stops when all seed standard errors meet common targets or reaches `--cap` (128 by default). HOPG joint uses 2% of analog means on seeds 81–88 for band, window, family and reflection moments and charge. The h-BN control uses band yield SE of 1e-8 only. For offline confirmation run the module with `--stopping-targets STOP.json FIXED.json ...`. Use a saved benchmark at the same energy and disjoint fixed pilots from `orientation_roulette_1535.py` with 128 histories, joint HOPG (`--lines`) or h-BN control. Add `--holdout-seeds H` to `--benchmark` to keep measuring all arms through the cap plus H extra seeds. Repeated looks do not establish coverage. |
| `orientation_widths_1535.py` | Run `pixi run --locked python -m checks.orientation_widths_1535 STOP.json` on one saved joint HOPG stopping benchmark. Add `--trace split --seed 273` to locate the leading primary in each basal second central moment. Use `--paired FILE ...` for disjoint repeats at one energy and revision, either fixed `--lines` pilots or benchmarks with all arms at the cap. For timed benchmarks with holdouts use `--paired --include-continuation` to include every seed after early stopping through the end of the holdout. |
| `line_roulette_fom_879.py`, `line_roulette_fom_879.sbatch` | Per-bin RSE of the resolved line spectrum at equal wall time against analog (#879), on one frozen grid, with roulette electron counts fitted from timed calibration runs and one `run_case` per seed and arm in rotated order. Remote CUDA only; measurements stay in ignored scratch. No physics-validation claim. |
| `line_roulette_blocks_879.py` | One large roulette run against one analog run at fitted equal wall time (#879), both streamed on one frozen grid; each block's line spectrum is saved, and per-bin RSE comes from batch means over blocks. Run through `line_roulette_fom_879.sbatch` with `CHECK=checks/line_roulette_blocks_879.py` (SLURM 4098, CUDA) or on the CPU partition with `--core per-electron` (SLURM 4111). Measurements stay in ignored scratch. Its same-primary agreement results are cited as remote evidence in the `line-scoring-roulette` ledger row; the automated record maps no ledger id. |
| `line_roulette_mass_jitter_879.py` | Repeats the #879 line-mass pass, line spectrum and raw `bincount` on identical input to count distinct bit patterns. Remote CUDA only; engineering evidence, no physics-validation claim. |
| `line_roulette_screen_1534.py` | Resumable #1295 MoS₂ screen at 1 MeV, 15° tilt and 45° aperture. Reuses a verified selection and whole-block audits on replay. Reports analog and weighted mass tails only. No spectral reduction or performance verdict. |
| `line_roulette_stopping_1534.py` | CPU replay of adaptive analog and roulette stopping on the same resampled whole-primary masses. Reports error against the finite-population mean, missed maxima and scored VOV failures separately for converged and capped trials. No transport, selection or spectral qualification. |
| `line_roulette_tail_879.py`, `line_roulette_tail_879.sbatch` | Yield RSE, ESS and largest share against N for one seed (#879), from whole-electron blocks with per-primary line mass only and no spectrum. Remote CUDA only; no physics-validation claim. |
| `roulette879_analysis.py` | Numerical helper for the #879 conditional spectral errors, positive probabilities and pilot-frozen predictor; imported by the gate and focused tests. Post-hoc ranking is a reference heuristic, not an optimized cost/error bound. No physics-validation claim. |
| `line_roulette_gate_879.sbatch`, `line_roulette_spectral_gate_879.sbatch` | Remote wrappers for the #879 restricted-grid control and full-production CXR line gate respectively. Submit only from a pinned synced checkout in a bounded allocation; engineering evidence, with generated measurements under ignored scratch. |
| `checkpoint_selective_memory.py` | Synthetic full versus selected HDF5 record reads (#612), with matched warm file caches, fresh reader processes, wall time, and peak host RSS. Run `pixi run python checks/checkpoint_selective_memory.py`; no simulation or physics-validation claim. |
| `optical_stack_cuda.py` | Real CUDA parity of the O(N) many-layer TR stack solve on complex amplitudes and responses, plus warm CPU/CUDA throughput and device memory against the dense solve (`optical-stack-fast-solver`). |
| `optical_transition_cuda.py` | Real CUDA parity of optical-band TR/CTR: per-history power and complex bunch field before squaring (fused kernel and CuPy array route) and the optical scorer's self/pair/per-electron yields for importance-weighted sampled and Gaussian laws, on a Johnson–Christy/Rakić Au multilayer. Stage a clean tree with `pyrite remote sync`, run in a bounded GPU allocation, collect JSON evidence. No CPU fallback. |
| `castellano_slit_dr.py` | Coherent slit diffraction radiation against Castellano et al., PRE 63, 056501 (2001), Fig. 8 (#616). Finite PEC slit-screen source; y-polarized Fresnel lens image scanned over the unpublished detector distance and aperture. Focal-plane detection is excluded; near-field geometries fit only when those parameters are fitted. The κ ≤ k source truncation of the paper's ref. [13] changes the ratios by < 1 %. It also runs an image-plane relay model (Leissner et al. topology) with the pupil from PRE's acceptance and one free screen-referred detector radius, and asserts that the infinite-detector limit equals the focal-plane result. With the relay geometry from Leissner's thesis (PITHA 99/4), it evaluates three equal-étendue horn readings with no fitted parameter. Only the disc reading fits (rms 0.015–0.086, against ≥ 0.19 for the others), so the agreement is model-conditional. Screening record; no ledger claim. Runs in about 10 s. |
| `assembly_traversal.py` | CPU photon histories on solid and drilled plates. Compare direct traversal, projected grid and BVH using fixed crossings and shuffled aperture histories in chunks of 13 and 37. Add `--device` to compare the same solid plates with analytic CPU and device box histories and aperture tallies. Use `--irregular` for boxes with nonuniform positions and sizes (layout seed 19). Use `--planar` for a slotted box and imported ring with NumPy or `--device` array flights and host collisions. Use `--mixed` with `--planar` for an aluminum plate and silicon ring. Use `--alloy` instead for a synthetic slotted plate (Si 0.02, Al 0.03 atoms/Å³) and aluminum ring. Use `--plate Cu|Ge|GaAs|GeSe|Au|Pb` for a catalog plate and aluminum ring with full vacancy cascades. Use `--stack light-stack` (Si, GaAs, Cu at 30 keV) or `--stack heavy-stack` (GaAs, Au, Pb at 100 keV) for three staggered plates behind an Al ring. Add `--resident` to `--planar --device` to compare resident photon waves with final host ledger assembly (100 keV for Au, Pb and heavy-stack, 30 keV otherwise, 1 keV cutoffs). The final resident stack row reports `warm_threshold_photons`. Starting at that measured size, all five resident times beat every batched CPU time at each size through 4096 on this device. Fewer than two consecutive qualifying sizes at the end gives `null`. This excludes setup and does not change dispatch. For separate hosts use `--planar --stack STACK --isolated-seed N` with `--device` only for the resident arm. Launch a fresh process per seed and stack. Only the first row (4096) includes cold timing from backend selection through host replay, excluding module startup. Scalar parity is untimed. Pass both six-row lists in emitted order to `_paired_sweep(cpu, gpu)` for the matched warm threshold and projected number of 4096-photon queues to recover setup cost. A tie does not qualify. For dispatch studies add `--recurring` to both isolated arms with persistent caches. Each timed call prepares geometry from the frozen mesh, regenerates sources and runs through host replay after two untimed calls. This mode reports no cold time or amortization requirement. Add `--irregular` to both isolated arms to vary plate spacing, thickness and slot width and widen the beam. For larger cases call `planar_queue(xp, download, n, 3, element=stack, seed=seed, isolated=True, resident=True, recurring=True, irregular=irregular)`. |
| `photon_first_flight_cuda.py` | Real-CUDA first-flight parity and bounded end-to-end timing for analytic stacks and oriented boxes (#341). Run in a bounded remote GPU allocation; no CPU fallback or separate physics-validation verdict. |
| `optical_response_cuda.py` | Real CUDA complex128 upload and planar optical TR parity for the pinned CC0 Au response; unsupported-band/component refusal. Stage with `pyrite remote sync`, run in a bounded GPU allocation, and collect JSON evidence. No CPU fallback. |
| `channeling_overflow.py` | Experimental full-depth planar momentum instrument (#522): nonwrapped differential gain, unresolved probability, in-band gain shift and closure-gated conditional angle samples. Fixed-energy research diagnostic; no production handoff or derived escape boundary. |
| `axial_escape_accounting.py` | Bounded deterministic Si TDS plane-wave comparison: a position-diagonal sink cannot identify outgoing Fourier-window escape for different incident momenta (#548). Research only; no physical escape model or validation verdict. |
| `axial_matching_study.py` | Research study of an energy-defined retained projector and return-flux loss, with Gamma-point and Bloch-grid TDS rates (#548). No dechanneling prediction or physical validation verdict. |
| `axial_fiber_andersen.py` | Compares merged `axial_fiber_source.py` runs with Andersen et al. (1982) Si data: Fig. 8 line energies, Table 2 2p→1s widths (Eq. 35 finite-thickness Lorentzian fit) and Fig. 11 absolute 2p→1s yield vs tilt (#992). Research only. |
| `axial_fiber_angular_map.py` | Off-axis Stokes map of the Si fibred axial source on a (θγ, φ) grid via `fiber_angular_source`; chunks merge to a count-weighted mean with chunk-spread SEM; per-angle line peak, cos 2φ/cos 4φ contrasts and polarization degrees (#992). Research only. |
| `axial_fiber_source.py` | Si on-axis two-time photon source of the fibred absorbing axial model (continuum TDS strings plus electronic kicks) in mergeable incident chunks for `pyrite remote`/SLURM arrays, with optional tilted incidence and a whole-window (`reference`, P = R) arm; `merge` compares detector-smeared peaks with Watson & Koehler (1982) and `paired` gives chunk-paired yield changes between arms (#992). Research only; not a validated material source. |
| `axial_source_performance.py` | Profiles the admitted A/B fibre source without production hooks, measures numerical/worker scaling, and compares incident-normalized bound-block weight with the grid MCWF model (#1154). Research measurements; no admission or claim changes. |
| `axial_source_performance.sbatch` | Bounded qlmc-queen CPU profile/scaling matrix for `axial_source_performance.py`; submit from an isolated synced checkout with `runs/` created. |
| `axial_outgoing_convergence.py` | Paired convergence study of the absorbing fibre unraveling: retained/bound weight, exposure and return-flux deficit per numerical arm with shared seeds (#882). Research only; no physical escape fraction. |
| `axial_depth_calibration.py` | Compiles a Si axial depth budget per band from merged `axial_fiber_source.py` arms and `axial_fiber_fates.py` samples (#993), with interval components, audit numbers and a batch-doubling normality check (`cr-axial-depth-calibration`). |
| `axial_depth_calibration_993.sbatch`, `axial_depth_calibration_993.sh` | Remote CPU SLURM array wrapper running `axial_fiber_source.py` or `axial_fiber_fates.py` chunks, and the reduce script that merges each case's arms and fates and compiles the budget with `axial_depth_calibration.py` (#993). Submit from a synced `~/pyrite-993` checkout; engineering evidence. |
| `axial_fiber_fates.py` | Unit-weight terminal fates (incident, fate, depth) of the Si fibre model from the #883 physical outgoing instrument, in mergeable chunks, for axial depth budgets (#993). Research only (`cr-axial-zone-handoff-physical`). |
| `channeling_submev_axial_screen.py` | Static sub-MeV axial channeling-radiation screen (#585) for Si, diamond and W low-index axes at 30 keV–1 MeV: band structure, candidate bound→bound forward lines with dipole strengths, entry populations and kinematic/optical flags. Screening record, not a support verdict; no ledger claim. |
| `channeling_submev_w001_entry.py` | Focused W ⟨001⟩ entrance-projector audit (#585): static incident plane-wave and 2D Gaussian-divergence overlaps onto the 1s band, the grouped 2p doublet, other bound, unbound and outside-basis components, with quadrature and cutoff deltas. JSON only; no occupation evolution, yield or support verdict. |
| `channeling_submev_w001_kinematics.py` | Finite-β audit of the sub-MeV W ⟨001⟩ 2p→1s line (#585): the spin-free Klein–Gordon −U²/(2E) term dropped from the transverse Hamiltonian, and the exact forward energy/p_z conservation root against the first-order Doppler line, at k = 0 and two basis cutoffs. JSON only; no spin, dielectric or support verdict. |
| `axial_outgoing_maps.py` | Research builder of material TDS jump maps (retained, represented-outgoing and unresolved effects) for the absorbing jump instrument (#623). Research diagnostic only; production handoff remains proposed. |
| `axial_mcwf_cuda.py` | Bounded remote-GPU benchmark of matched CPU/CUDA axial MCWF runs, recording cold and warm timing, setup, transfer and memory evidence; `--workload` adds heavier supercell cases, comparing CPU/CUDA throughput per electron-step when `--cpu-max-electrons` caps the CPU run. It is performance evidence for the CUDA backend, not a separate physics-validation verdict. |
| `axial_energy_mcwf_cuda.py` | Bounded remote-GPU batching benchmark of energy-resolved axial MCWF (#627): CPU reference (capped electrons) versus a CUDA admission `chunk_size` scan over monoenergetic and Gaussian-quadrature beams, with warm timing, per-electron-step throughput, CuPy pool footprint and statistical result summaries. Performance evidence only; no physics-validation verdict. |
| `axial_mcwf_precision_cuda.py` | Remote-GPU paired complex64 versus complex128 axial MCWF ensembles (same Philox streams; jump kernels float64) with a predeclared tolerance against Monte Carlo standard error, jump-sequence agreement and timing. Research measurement only; production axial MCWF stays complex128. |
| `axial_split_step_precision_cuda.py` | Remote-GPU complex64 versus complex128 tolerance and throughput of the deterministic axial no-jump split step (norm/jump-clock error, infidelity, density L1 versus depth). Research measurement only; production axial MCWF stays complex128. |
| `axial_mcwf_return_flux.py` | MCWF study of return-flux deficit under an energy-cut handoff, including TDS and electronic jumps (#548); optional `--loss-coupling` records cut/clearance and cross-cut loss histograms (#623). Research only; no native launch model or physical validation verdict. |
| `channeling_material_survey.py` | Catalog-wide thermal, shell-oscillator, plane-incidence and static-profile availability inventory (#525). JSON report only; no physics-validation verdict or ledger evidence record. |
| `channeling_submev_screen.py` | Static sub-MeV planar screen (#585): Si/diamond low-index bound bands over the half zone, bound→bound vacuum forward line ranges with velocity-form dipoles, aligned-entry bound populations, and harmonic/k-sampling refinement. JSON only; no support verdict or ledger evidence record. |
| `channeling_submev_width.py` | Si and diamond (111) bound 1→0 scattering widths and forward dispersive phase matches with optical uncertainty probes (#585). Compare grids and bonding charge. |
| `channeling_submev_slab.py` | Finite-film response for a prescribed transverse current and a separate straight-charge transition radiation calculation in 500 keV diamond(111) (#585). |
| `channeling_submev_current.py` | Depth-dependent transverse current versus frozen entry in diamond(111) at 500 keV (#585). |
| `channeling_submev_zone.py` | Boundary-split Bloch quadrature for diamond(111) 500 keV entry and frozen film response (#585). |
| `channeling_submev_match.py` | Match the collisionless transition current across both diamond film faces and average over incident tilt (#585). |
| `channeling_submev_joint.py` | Resolve joint thermal kicks and partition their covariance (`--partition`) in the matched diamond film (#585). |
| `channeling_submev_amplitudes.py` | Compare complex free-carbon and scalar amplitudes at equal differential cross section in diamond(111) (#585). |
| `channeling_submev_tail.py` | Compare diamond thermal transfer windows (`--windows`) against full-angle carbon panels and weight the forward photon response (`--power` uniform, `--local` density dependent, #585). |
| `channeling_submev_scattering.py` | Test common thermal scattering on both electron histories of a matched p mode (#585). |
| `trajectory_viewer_benchmark.py` | Tracks-only Plotly/PyVista loading, construction, camera screenshot, filtering and memory probe on identical saved captures. Replication diagnoses resource scaling, not transport physics; no ledger records. |
| `physics_adapter_overhead.py` | Bounded default-physics CPU phase benchmark across matched source revisions; separate startup/warm timings, source keys, output hashes and RSS. No transport-validity claim; see [overhead evidence](../docs/repo-design/compute/physics-adapter-overhead.md). |
| `cxr_reduction_benchmark.py` | Remote-GPU CUDA CXR reducer launch benchmark (#200): captures one production batch, then times the unchanged reducers with hashes, RSS and device details. Performance evidence only; no physics-validation verdict or ledger records. |
| `transport_kernel_variants.py` | Remote-GPU exact CUDA transport kernel: #827 specialized variants against the monolithic kernel. Registers, occupancy, compile times and warm timing on the #821 anchors, with every arm hashed bitwise. Performance evidence only; no ledger records. |
| `transport_kernel_builds.py` | Remote-GPU exact CUDA transport kernel compile options (#796): register caps, launch bounds and `__ldg` read-only loads through the raw-module path. SASS load/spill counts and bitwise-matched warm timing. Performance evidence only; no ledger records. |
| `unit_conversion_overhead.py` | Scalar and NumPy-array unit-normalization microbenchmark with numeric and Pint inputs. Timing evidence only; no physics-validation verdict or ledger records. |
| `cxr_reduction_benchmark.py` | Captures one production CXR batch on a remote GPU, then times CUDA reduction launch configurations on it with matched outputs (#200); see [launch benchmarks](../docs/repo-design/compute/cxr-launch-benchmarks.md). Performance evidence only; no physics-validation verdict or ledger records. |
| `full_track_bremslib/` | Pinned Geant4 TestEm5 and exact PyRITE CPU full-track comparison for W and Si at 300 keV, including cutoff sweep, raw outputs, and unresolved W transport mismatch (#182); production-stack primary T/R vs Geant4 DPWA single scattering (#183, #317). |
| `mev_full_track/` | Geant4 11.4.2 TestEm5 (`empenelope`, primary only) against PyRITE production transport for W 100 µm and Si 1 mm at 3–100 MeV. Includes the experimental 300 MeV and 1 GeV cohort (#440), a fixed-track bulk suppression fold and a separate paired CXR pilot. Heavy full-track runs use the lab box. |
| `finite_foil.py` in `mev_full_track/` | Compares soft forward scattering, interface radiation and their interference on nested elastic foil paths (#440). |
| `flight_coherence.py` in `mev_full_track/` | Compares independent-flight and per-electron coherent CXR on identical 1 GeV Si paths at three photon grid spacings. |
| `model_audit.py` in `mev_full_track/` | Measures the 100 MeV handoff, matched stopping and SLAC E146 gold spectral ratios before and after response folding (#440, #2065). |
| `patch_brem_model.py` in `mev_full_track/` | Switches the primary electron to a native Geant4 bulk bremsstrahlung model above 100 MeV for the #440 controls. |
| `paired.py` (under `faddegon_pb/`) | Compare tagged Pb cylinder runs with and without upstream air (#1042). Diagnostic only. |
| `pilot.py` (under `faddegon_pb/`) | Coupled PyRITE electron and photon pilot for a measured 15.18 MeV Pb spectrum at 4° (#1042). |
| `production.py` (under `faddegon_pb/`) | Batch spectra at 3.5°, 4°, and 4.5° from the production BremsLib estimator for the Faddegon Pb geometry approximation (#1042). |
| `compare.py` (under `local_dose/`) | Silicon depth scores and storage parity against the [Geant4 benchmark](../docs/validation/beam-transport/electron-local-dose.md#geant4-silicon-benchmark). Cross-code comparison is diagnostic. |
| `photon_full_track/filter_feedback.py` | #2063 named W filter. Capture matched ancestry counts in the production PyRITE aperture and patched Geant4 TestEm5 with `run_filter_feedback.sbatch`. [Protocol](photon_full_track/README.md#named-filter-feedback). |
| `photon_full_track/filter_replay.py` | Replay the [named-filter comparison](photon_full_track/README.md#named-filter-feedback) from compact PyRITE and Geant4 history blocks. |
| `photon_full_track/` | Thick stopping W/Si targets at 0.3–10 MeV: Geant4 photon-only transport against weighted PyRITE aperture spectra. Compact independent-history blocks pin the historical 98/100 Auger-off result and the complete-cascade 100/100 corrected matrix that anchors the claim. `alloy_fluorescence.py` anchors GaAs secondary fluorescence against Geant4 Livermore; `annihilation_escape.py` covers 511 keV escape (#341). |
| `brem_primary_band_benchmark.py` | Captures bounded #821 transport populations and replays matched per-primary bremsstrahlung band scoring, precision variants and long-history accumulation stress (#938). Remote GPU; all outputs must be gitignored. Performance/parity evidence only; no physics-validation claim or ledger records. |
| `brem_source_comparison.py` | EEDL and BremsLib bremsstrahlung `chi`, hard cross section, and radiative moment against the pinned Seltzer–Berger tables for every catalogue element, 1 keV–30 MeV; gates BremsLib, reports the EEDL interpolation defect (#174). |
| `sb85_eta_small_kappa_fit.py` | Refits the small-`k/T` scale and power of the packaged Seltzer–Berger (1985) electron–electron η table so that it meets both Table 4's `η̄` and the SB86 `k/T = 0.05` total; prints per-element fits, the stored Z-averaged values and both residuals (#439, #1359). |
| `srd164_inner_shell_comparison.py` | EEDL inner-shell ionization cross sections against NIST SRD 164 (Bote–Salvat) to 100 MeV for the shell-rate closure oscillators; reports the PENELOPE `rho` and outer-shell scale `N(E)` with either source. Report only; no gate, ledger evidence in the `penelope-shell-rate-closure` notes (#439). |
| `coherent_flat_omission.py` | Paired spectrum timing of the coherent Flat-term omission on one immutable transport realization; thin anchors run locally, thick/GPU cases through `pyrite remote` (#362). |
| `coherent_physical_population_remote.py` | Charge-weighted CUDA float64 limits, same-trajectory 30/60 keV grid ladders, and reduced short-bunch smoke; persists transport across scheduler slices. |
| `coherent_window_excluded_dispersion.py` | Per-row window-excluded production power against the dispersive window certificate on one transport; `--case anchor` on CPU, `--case thick` (1 mm) on `pyrite remote`. |
| `coherent_transverse_coherence.py` | Tests whether a single coherent transverse-direction draw is representative of the observable spectrum. |
| `transition_radiation_omission.py` | Exact planar-stack transition radiation of every boundary crossing, bounded over the detector acceptance, against the production bremsstrahlung density for tens-of-keV and MeV scenes; per-band omission bias against `target_rse / 3` (#102). Small CPU runs. |
| `xray_cherenkov_588.py` | [Be and Si near-edge study](../docs/research/physics/xray-cherenkov.md) (#588). Fold a single finite-stack field through the mirror, filter and detector. Compare all Fig. 11 readings and export CSV, JSON and a plot. |
| `xray_cherenkov_knulst.py` | [Knulst 2001 Si scans](../docs/validation/radiation-physics/xray-cherenkov-knulst-2001.md) (#2222). Run `pixi run --locked python -m checks.xray_cherenkov_knulst --download --refine` for both detector views, fixed and fitted comparisons, edge sensitivity, CSV, JSON and SVG. |
| `transverse_recoil_527.py` | Transverse-recoil PXR prototype and detector-resolution observability table against Shi 2024 Fig. 2 (#527). |
| `shi_2024_matrix_elements_1103.py` | Independent per-reflection Shi 2024 PXR/CB matrix elements (SI Eqs. S12–S17) against production `A_PXR`/`A_CBS`: classical-limit calibration, Shi Fig. 2 predicted from Shi's inputs, and the CL-is-PXR-only attribution (#1103). |
| `quantum_cb_elements_1134.py` | Production exact second-order PXR/CB elements (`_quantum_line_factors`) against independent momentum-vector elements and their ħ → 0 classical identity; sizes the line-yield change for Si (Shi Fig. 2 geometry) and HOPG/hBN (Huang 2023) against ±10 % B and f′ sensitivity (#1134). |
| `digitize_shi_2024_fig2_1103.py` | Regenerates `tests/data/recoil/shi-2024-fig2.json` from the publisher PDF's Fig. 2 vector paths (rasterize + skeletonize); needs the PDF and `pixi run -e viz` (#1103). |
| `shaped_electron_1102.py` | Shaped-electron (two-component momentum superposition) CXR interference against its mixture: final-state trace, phase, offset and registration scans, two-beam Bloch check of Shi 2024 Fig. 5 (#1102); research reference, no gate. |
| `strain_ensemble_1058.py` | Stage-0 strain/acoustic levers (#1058): forward planar CBS tilt lever with arcsine tilt envelope and `J_m` sideband second-moment check, PXR tilt lever from `photon_energies`, extinction/absorption ratios, and planar CR line yields from `channeling_spectrum` versus entrance tilt, arcsine tilt ensembles and isotropic-strain line shifts (Si(110) 16.92 MeV, diamond(110) 9 MeV, 1 µm). Evidence in `docs/validation/check-records/strain-ensemble-1058.json`; [research note](../docs/research/physics/strain-acoustic-modulation-1058.md). Since #1340 it runs on `pyrite.experimental.materials` (no `CRYSTALS` patch) and anchors `strain-quasi-static-ensemble`. Research reference, no gate. |
| `strained_superlattice_1342.py` | Planar CR of kinked Ge_xSi_{1-x}/Si superlattices at 56 MeV against Ashrafi et al. 1991 (#1342): channel directions, levels and Fig. 5 populations; coarse Fig. 6 rocking curve; scattering-free full model against layer thickness; ten 2 × 500 Å periods with TDS, electronic and alloy scattering. Evidence in `docs/validation/check-records/strained-superlattice-1342.json`; [derivation](../docs/validation/channeling/cr-planar-strained-superlattice.md). Research reference, no gate. |
| `planar_exit_out_of_plane.py` | Gridnev (1987) Si planar spot visibility: local contrast of the out-of-plane-resolved `θ_y = 0` exit cut and of the `θ_y`-integrated marginal for configured E/L/σ, grid, `η` and dz arms, with optional NPZ curves, a uniform-electronic-density (LDA) control (#1109), and a coherent zero-kernel control, incidence tilt, Gaussian beam mixtures and `θ_y`-window averaging (#1117); report only, no gate. |
| `collision_statistics_refinement.py` | Measures collision-statistics changes under transport substep refinement. |
| `cross_reflection_coherence.py` | Bounds the coherent-spectrum effect of omitted cross-reflection terms. |
| `fiber_nonbasal_cxr_1480.py`, `fiber_nonbasal_cxr_1480.sbatch` | Non-basal CXR of fiber-textured HOPG/h-BN (#1480): fiber-family structure factors, azimuthal line kinematics against production recoil, single-flight and frozen-transport arms (basal only, fixed orientation, uniform azimuth samples, sector quadrature), and `campaign` (#1483): the lowered `CxrReflections(fiber=...)` Scene's campaign line seam and spectrum phase against the Q arm on one campaign transport, and `stream` (#1490): the same Scene's retained or streamed spectrum with per-block scoring time and peak RSS. The wrapper runs one `frozen`, `campaign` or `stream` arm set or one `fiber_paired_1480.py` invocation as an FP64 CPU job on qlmc-queen. |
| `nonbasal_single_flight_1486.py` | Fixed-orientation HOPG/h-BN non-basal CXR areas against independent mass-shell and two-ordering matrix elements (#1486). |
| `fiber_paired_1480.py` | Paired frozen-transport CXR plus BremsLib continuum for HOPG (#1480): basal-only against full-fiber lines with the matched lattice-share subtraction on one photon axis; `--ladder` instead runs the opt-in `FiberCXRModel` over nested reciprocal cutoffs (disjoint reciprocal-magnitude bands scored once, per-cutoff matched continuum, smallest rung cross-checked against `score_fiber_case`). Research diagnostic; see `docs/research/physics/fiber-paired-1480.md`. |
| `fiber_selector_1484.py` | Full-fiber reflection selector replay (#1484): one transport of a frozen #1480 ladder scene (fingerprint-checked), `score_fiber_case(..., line_yield_tolerance=...)` against fixed opt-in cutoffs on the same transport and photon axis; optional electron-prefix selection. Run by `fiber_nonbasal_cxr_1480.sbatch OUT selector ...`. |
| `fiber_history_replay.py` | Fixed-grid history-roll parity across retained scoring, live streaming, and HDF5 replay (#1527). |
| `fiber_history_automatic_bench.py` | End-to-end benchmark for history-sampled HOPG with automatic CXR grids, adaptive counts, and optional spectral guards (#1549). |
| `fiber_seed_qualification.py` | Compare independent benchmark seeds on common physical energy bands and report between-seed scatter (#1549). |
| `fiber_joint_mosaic.py` | Frozen-transport comparison of joint roll and sampled mosaic tilt against mosaic quadrature (#1527). |
| `fiber_randomized_rolls.py` | Fixed-history comparison of randomized roll estimators on one frozen transport and photon grid (#1527). |
| `pyrite_adaptive_tail_capture.py` | Captures per-primary adaptive stopping scores and replays variance-of-variance policies on the finite prefix. |
| `test_fiber_history_native.py` | Geometry and normalization prerequisites for native per-history roll scoring. |
| `test_fiber_randomized_rolls.py` | NumPy tests for randomized roll estimators and assignments. |
| `fiber_thermal_1480.py` | CBS continuum-subtraction shell weights on the full fiber domain with the per-reflection tensor B (#1480); optional pointwise subtraction densities. Research diagnostic, no emitted spectrum. |
| `fiber_domain_structure_1485.py`, `fiber_domain_structure_1485.sbatch` | Crystallite structure of fiber CXR (#1485): Hendricks–Teller stacking-fault interference function (Warren rods at `p = 1`, Bernal limit), rods scored through a one-layer cell, mosaic quadrature and per-history tilts composed with the roll, and coherent-mode crystallite cells (`L_a`, `L_c`) as separate emitters, all against the Bernal fiber arm on one frozen transport. The wrapper runs one invocation as an FP64 CPU job on any qlmc `cpu` node. Research prototype; see `docs/research/physics/fiber-domain-structure-1485.md`. |
| `abtem_channeling_oracle.py` | abTEM frozen-phonon multislice of oriented Si (beam `[1 −1 n]` in the (110) planes; Einstein displacements), projected on PyRITE Bloch states. Compares `P_n(z)` with the TDS-only density solver and gates on `--tolerance`. Runs on CPU or GPU (`--device gpu`, CuPy) (#504; `oracle` group). |
| `dans_diffraction_oracle.py` | Pinned external lattice, reciprocal-geometry, and structure-factor comparison. |
| `andersen1983_interband.py` | Andersen et al. (1983) 4 MeV Ni {111}/{100} thermal interband rates `W_{0n'}` (Fig. 12), interband 1-0 linewidths (Fig. 9) and line energies (Fig. 8) against the planar TDS kernel through `DensityMatrixSolver.rate_matrix` (`cr-lindblad-jump-operators`), with Andersen's vibration amplitudes injected for Ni (#522). Record in `docs/validation/check-records/andersen1983_interband.json`. Diagnostic. |
| `kephart_occupation.py` | Kephart et al. (1989) Si occupation lengths from the density solver, through the forward-detector observable with bound-weighted y-spreading. Sweeps cutoff, band, Bloch grid and depth step (remote). `--critical-angle-multiples` and `--gap-fractions` add exploratory boundaries with explicit spectral metadata; see [boundary investigation](../docs/research/physics/dechanneling-boundary.md) (#522). `--refit` re-fits the stored runs in `docs/validation/check-records/kephart_occupation_runs/` at the declared 300 eV cutoff and gates on `--tolerance` and `--outlier` (#504). |
| `density_propagate_benchmark.py` | Planar `DensityMatrixSolver.propagate` wall time versus plane-wave band on the Si(110) 16.92 MeV Kephart configuration, split into jump, propagator, loss and reprojection phases (#1125). Results in [density-matrix benchmarks](../docs/repo-design/compute/density-matrix-benchmarks.md). Performance evidence; no physics-validation claim. |
| `transition_radiation_cpu_benchmark.py` | Warmed CPU timings and peak RSS for the fused Numba and chunked NumPy TR history sums with identical resampled bilayer crossings (#1881). |
| `planar_fiber_study.py` | Planar carrier-fibred reference on the Kephart configurations (#1056): paired absorbing (300 eV) and `P = R` arms, per-trajectory band populations with the exact out-of-plane detector weight, sampled handoff angles, occupation lengths and the return deficit (`cr-planar-fiber-unraveling`). Remote CPU; evidence in `docs/validation/check-records/planar_fiber_runs/`. Diagnostic. |
| `planar_fiber_budget.py` | Planar paired-arm source budgets (#1056): runs the #993 arms (control, `P = R`, box, cut, window/step, kick harmonics, all-on) through `planar_fiber_study.py` and calibrates the forward-detector line source with `calibrate_axial_depth` unchanged (`cr-axial-depth-calibration`). Remote CPU (demo case local). Diagnostic. |
| `planar_fiber_spectrum.py` | Planar on-axis two-time source (`cr-planar-fiber-regression`) against the production secular line model (`channeling_spectrum`; `cr-line-shape`): per line window yield, centroid and width at several thicknesses, plus a paired half-depth-step arm (#1056). Remote CPU. Diagnostic. |
| `planar_line_anchors.py` | Planar line anchors (#1057): absolute line yields, FWHM and centroids from `channeling_spectrum` (TDS + electronic, 300 eV margin, stated divergence, energy spread, detector cone, self-absorption) against Genz et al. (1996) diamond (110)/(111) 5.2/9.0 MeV, Kephart et al. (1989) Si 16.92 MeV yield fits, Azadegan et al. (2006) diamond 42.5 µm widths and Klein et al. (1985) diamond 23 µm widths. In-plane angular diffusion by depth bins with `kernel`, `none` and `amorphous` RMS-angle models (`cr-line-shape`, `cr-yield-assembly`). Remote CPU; evidence in `docs/validation/check-records/planar_line_anchors/`. Diagnostic. |
| `channeling_handoff.py` | Planar channeling handoff (#506) at the production grid (Si(110), 5 MeV, `H = 16`, 16 cells, 20 um): total-variation distance of the `E_perp` free-flux marginal per 5 um chunk from the whole-depth marginal (the separable-sampling assumption, gated on `--tolerance`), overflow share and mean free handoff angle in units of `psi_c`. About 10 s on CPU. |
| `planar_zone_row_cbs.py` | Native PXR/CBS on planar zone rows against the in-cut free→free block (#1055): per plane incidence, the production native line kernel on zone rows only (own reciprocal row vs other rows, chunk SE), the production `spec_channeling` and the `final_states="tracked"` free→free arm on the same censored paths; band integrals and ratios to a JSON record. About 3 min wall per 200 electrons at the production grid (Si(110), 17 MeV, 20 µm); full matrices run remotely. Evidence for `cr-planar-free-free-block` and the #1055 ownership decision. |
| `channeling_detector_components.py` | Baseline of what a planar channeling case puts into physical detectors (#1148): one profile case (default `channeling_demo`) with the zone on and off, scored at the forward direction and at Bragg-mirror directions (plus ±1/γ peak probes) of off-own-row reflections; band integrals of `spec`, `spec_characteristic`, `brem`, `spec_channeling` and the diffracted-brem part `spec_dbr` of `spec` (#1166), with the on-run split into zone rows and native rows. Uses `line_quadrature="bin-mean"` unless `--node-sampling`. Optional `--detector-solid-angle-sr 2.05e-4 --detector-distance-mm 5000 --polar-deg 30 37.5 45` integrates a source-facing square in the first Bragg plane, producing photons/electron; converge `--detector-order` (default 3). Report only; exit 1 on nonfinite or non-additive splits. About 4 min for 8 electrons and two reflections on a laptop CPU. |
| `channeling_zone_pxr_modulation.py` | Measured omission of channeled-state PXR on planar zone rows (#1148): first-order kinematic PXR between the zone's tracked transverse states over the live depth-averaged density, in a finite-slab Laue photon mode that includes the diffracted free wave (DCR), against the plane-wave reference in the same model; band-integrated ratios at the #1148 JUNGFRAU squares (`--order`, `--centre`), per reflection with Bragg-pole offsets. `--production [--electrons N]` (#1166) also scores the production zone-row source against that reference (native zone band × the model's estimate/native ratio), per reflection and with the native rows outside the zone added. Report only; exit 1 on nonfinite totals. Order 1, all 10 centres: about 30 min on a laptop CPU; order 3: 0.5–2 h per centre. |
| `channeling_gaas_systematic_row.py` | Measured anchor for zone shell flux weights (#1178): GaAs (400) systematic row at 400 keV, 300 K, wedge 0–303 nm; wedge-averaged `P F_c + (1 − P)` shell yields against tilt `k_x/g400`, compared with the four digitized Nüchter & Sigle (1995) Fig. 6 ratios (one free scale each, χ² against the error bars), plus Gaussian tilt-spread arms and an optional basis/cells/dz ladder. `--diagnostics` adds the #1363 convergence disk, elastic [001] comparison and nonlocal dipole estimate. Report only; exit 1 on nonfinite χ². |
| `channeling_gaas_detector_on_off.py` | Unmocked production runner against the same Nüchter & Sigle (1995) GaAs K/L ratios (#1198): transport with and without the planar zone at 400 keV, `spec_characteristic` at 155°, wedge average over Gauss–Legendre thicknesses; the on/off K/L shape against tilt `k_x/g400` is compared with the measured points (one free scale per ratio), with the flat channeling-off shape as the null. Runs unadmitted (`accept-inaccurate`). Report only; exit 1 on nonfinite yields. |
| `channeling_zone_angular_spread.py` | Measured second-order bound on the angular spread that planar zone rows omit (#1148): depth-averaged retained angle moments of the zone solve (normal from the plane-wave diagonal, in-plane from the out-of-plane `eta` transform), then `spec`, `spec_characteristic` and `brem` on zone rows rescored with `v_hat` tilted by ±rms and ±2 rms about each axis, at the forward, Bragg-mirror and ±1/γ probes (or the detector-components square arms). Reports shifts relative to zone and all-row yields and a quadratic-response ratio. Report only; exit 1 on nonfinite shifts. |
| `planar_zone_row_cbs_1055.sbatch` | Remote CPU SLURM wrapper for the Si/diamond incidence matrix in `planar_zone_row_cbs.py` (#1055). |
| `quantum_decoherence_budget.py` | Research (#501): cell-averaged transverse decoherence rate `Γ(Δx)` of the #504 jump operators for Si(110), diamond(110), MoS₂(001) and HOPG(001) at 30 keV–30 MeV (MoS₂ and HOPG TDS only, printed as bounds; their electronic rates are unsupported, #541/#536; the HOPG row assumes 300 K, #540), against CR and PXR/CBS formation lengths; reports hBN and WSe₂ (001) as not computable and fails if a cell's data appear or vanish. Gates `Γ(0) = 0`, TDS saturation and `1/v²` scaling. About 20 s. |
| `channeling_modulated_emission.py` | Research prototype (#501): channeling-modulated local incoherent emission factor `F(z)` and depth-averaged yield `Y(L)` for aligned/tilted plane waves and d-periodic shaped combs in Si(110) at 0.3/3/17 MeV, from the density solver. Gates the plane-wave and converter limits. About 1.5 min on CPU. |
| `detector_solid_angle_check.py` | Separate square-chip quadrature, centroid and half-height checks, Zhai Eq. (14) aperture width and the Eagle XO acceptance and response operator. |
| `zhai_hbn_energy_trend.py` | Remote-only S5b h-BN sensitivity diagnostic: Friedel pairing, escape, basal reflections, Debye–Waller factors, bin quadrature, and detector response stages. Reports model factors; approximate paper peaks are not regression targets. |
| `elsepa_line_sensitivity.py` | PXR/CBS line, bremsstrahlung, characteristic and endpoint response of Si, HOPG and MoS2 cases to the default ELSEPA elastic model against the previous Mott model, unpaired over seeds (GPU; remote only). |
| `elsepa_interpolation_moments.py` | Deterministic first/second-moment bounds for candidate energy-node mixtures over every pinned electron/positron ELSEPA table and production solid crossover (#895). Requires installed release tables; missing or mismatched manifests fail closed. Reports bounds without an adoption verdict. |
| `elsepa_grid_convergence_1426.py` | Deterministic ELSEPA energy-grid convergence (#1426): sampler-interpolated `sigma_el`, `sigma_1`, `sigma_2` and Wasserstein-1 angular distance from the production native grid and nested L1/L2 refinements against fresh L3 ELSEPA nodes for Si free-atom, Si muffin-tin and W free-atom; for both the linear quantile mix (production until #1426) and the adopted geometric (`ln Q` in `ln E`) mix. Needs the #1041 raw evidence archive; fails closed on key/digest mismatch. `--release-sweep` runs a skip-one (twice-native-spacing) test of both mixes on every pinned electron/positron table. `elsepa_grid_convergence_1426_results.json` and `elsepa_grid_convergence_1426_release_results.json` (qlmc job 22211) record the runs. No verdict is gated. |
| `elsepa_interp_pair_1426.py` | Paired transport response to the ELSEPA energy-interpolation law (#1426): seed-level mean and SE of per-primary differences between the production linear quantile mix, the geometric study arm and the fresh-L3 reference on the #1041 six-scene family, from saved `pyrite_bench.py` scores; audits bitwise alternate-layout replay of electron scores (cone photon scores are layout-keyed and excluded). Committed reduction of qlmc job 22214: `elsepa_interp_pair_1426_results.json`. No verdict is gated. |
| `energy_loss_straggling_observables.py` | Paired-seed phase, terminal-fraction, stopped-range, bremsstrahlung, and coherent-line response to Urban straggling. |
| `energy_step_convergence_matrix.py` | Measures energy-controlled transport convergence across the maintained refinement matrix. |
| `feranchuk_check_script.py` | Legacy Feranchuk–Spence LiF absolute-flux anchor. |
| `feranchuk_vs_zhai_check.py` | Analytic-versus-transport comparison through the maintained Zhai anchor pipeline. |
| `kinematic_validity_check.py` | Kinematic-approximation audit; its validity parameters are supporting diagnostics, not separate ledger claims. |
| `longitudinal_coherence_regimes.py` | Regime tables for the #629 research note: PINEM Talbot lengths, quantum versus classical harmonic-bunching caps, the ordinary-beam pair factor, and recoil-exact Si/diamond(110) CR lines. Exits 0 when the internal limits hold; under a second on CPU. |
| `characteristic_chunk_kernel_1455.py` | Remote GPU (CuPy float32); about 10 minutes at the default 2M segments, plus one Nsight pass. No transport is generated. |
| `characteristic_device_memory_1455.py` | Remote GPU; one full adaptive profile case per arm, about 1-10 min each (three arms per tilt). |
| `characteristic_band_1692.py` | Remote GPU; `adaptive` one cold plus 2x2 warm complete adaptive runs per fixture (minutes each), `frozen` seconds to minutes per capture. |
| `cherenkov_joint_692.py` | Local CPU seconds plus cold JIT. Remote CPU minutes with `--plane` or `--band` or tens of minutes with `--faces` or `--guided`. Reserve 14 GiB and up to two CPU hours for `--disk`, `--disk-band` or `--disk-threshold` with one BLAS thread. For `--disk-radius-band` or each `--disk-radius-fine` speed allow 19 GiB and two CPU hours with one thread. For `--offset-disk` or `--disk-energy` allow 18 GiB and four CPU hours with one thread. For `--paired-disk` or `--half-offset-disk` request 20 GiB and four CPU hours with one thread. For `--wide-offset-disk` or each `--offset-threshold` speed reserve 20 GiB and six CPU hours with one thread. |
| `cherenkov_rectangle_692.py` | Remote CPU. Allow two hours and 20 GiB with one BLAS thread per run. The base and `--refine` studies use 252 and 390 Maxwell solves respectively. For `--sommerfeld` allow 30 minutes and 10 GiB with one BLAS thread. For `--bent` or `--constant-disk` reserve 30 minutes and 6 GiB per task. For `--wide-passage` and `--production-passage` allow 35 minutes, one CPU and 6 GiB per task with one BLAS thread. |
| `cherenkov_readout_692.py` | Local CPU seconds. Optional film integration uses 128 polar nodes. |
| `node_support_window_1191.py` | Remote GPU; reference-grid replays can take minutes per capped call. Three warm repeats plus first calls per arm; no transport is generated. |
| `line_window_backend_agreement.py` | CUDA versus CPU line-route agreement on a production window plan, float32 and FP64, on one pickled transport (#101). |
| `mosaic_mc_check.py` | Perfect-crystal limit, quadrature convergence, broadening, and yield checks. |
| `multilayer_check.py` | First-slice stack transport and front/back escape checks. |
| `multilayer_slice3_check.py` | Per-layer crystalline-radiation and incoherent-sum checks. |
| `multilayer_validation_check.py` | Closed-form stack attenuation and depth-range scaling anchors. |
| `pair_production_geant4/` | Pair-conversion e⁻/e⁺ energy share and polar angles from `sample_pair` against Geant4 11.4.2 TestEm5 (`empenelope`, `emstandard_opt0`, `emstandard_opt4`) for C and Pb at 2 and 5 MeV, from committed binned references (#275). |
| `pair_conversion_yield.py` | Expected pair conversions per primary for Si and MoS2 slabs at 3–5 MeV under coupled BremsLib transport: hard photons above 2mₑc², their expected first-interaction pair probability, and pairs per primary (#275); sizing evidence only, emits no records. |
| `pixel_reconstruction_oracle.py` | Nearest-tile pixel angular reconstruction against direct per-pixel evaluation from one transport, across angular shapes and representative pixels (#23); decision evidence only, no ledger claim, emits no records. |
| `recoil_in_crystal_527.py` | In-crystal survival of the exact vacuum line-recoil shift against Huang 2023 SI Table S4 harmonic defects, with mean-inner-potential and refraction corrections sized (#527). Exits 0 when the gate holds. |
| `radiation_error_estimator_calibration.py` | Compares endpoint estimators with a midpoint rescore on frozen flights. The original warning thresholds have a separate historical calibration. |
| `inner_shell_experiment_comparison.py` | EEDL and tabulated Bote–Salvat against cited thin-film K and Pb/Th L-subshell measurements; descriptive overvoltage-band report, no agreement gate (`bote-salvat-ionization-backend`). |
| `shell_ionization_comparison.py` | Pinned Bote–Salvat `xion.f` transcription, local EEDL shell interpolation, and characteristic-production ratios for the 24 catalogue elements. |
| `brem_angular_comparison.py` | BremsLib angular shape (enclosed-flux angles) against the Schiff formula, Koch–Motz 2BS, at 5–30 MeV, gated for catalogue elements with Z ≥ 3; H reported. |
| `shell_soft_hard_transport_observables.py` | Opt-in shell soft/hard inelastic transport against continuous stopping on Si/SiO2/MoS2 at 5/20/100 keV: stopping closure along trajectories, straggling, transmission, backscatter, range, `W_c` convergence, energy conservation, event contract. |
| `shell_secondary_transport_observables.py` | Secondary transport (#94) on Si/MoS2 slabs at 20/100 keV: threshold convergence of energy backscatter/transmission, depth dose, characteristic and bremsstrahlung yields; energy balance, event contract per track, and the generation-1 launch spectrum against the free-electron Moller DCS. |
| `straggling_defaults/` | Remote-only current-model collision-straggling sensitivity pilot (#642): pinned shell/continuous on/off arms, raw per-primary energy/terminal scores, independent seeds, warm timing, separate step/cutoff probes and existing hardware anchors. No production default or accuracy qualification. |
| `segment_escape_split_ladder.py` | Split-segment ladder (k = 1, 8, 32 collinear pieces) for HOPG C K, bremsstrahlung and PXR/CBS yields: characteristic and bremsstrahlung escape must be invariant; the transparent-escape control isolates the line routes' midpoint escape bias (GPU; remote only). |
| `soft_deflection_line_sensitivity.py` | Paired line-spectrum response of a Si shell-mode transport to emulated soft inelastic direction wander (per row) and extra angular diffusion (per vertex), against seed-to-seed Monte Carlo error (GPU; remote only). |
| `soft_inelastic_deflection.py` | Soft and hard inelastic angular transport rates of the closed shell model against the elastic Mott transport rate, and per-row soft deflection, on Si/SiO2/MoS2 at 5–100 keV. |
| `pxr_optimization.py` | Bounded fixed-window PXR/CBS optimizer comparison and independent finalist checks (#682). Study diagnostic; no independent physics-validation verdict. Run on the lab worker. |
| `continuum_grid_convergence.py` | Continuum photon-grid candidates on fixed tracks (#278): intrinsic yield, centroid and detected counts against a reference grid. Study diagnostic; no independent physics-validation verdict. |
| `line_grid_candidates_286.py` | Fixed-track bin-mean line-grid coarsening study with two finer references, shared band edges, warm timing, cell-mass observables and fixed detector channels (#286). Submit `line_grid_candidates_286.sbatch` from a synced checkout; study evidence, no independent physics-validation verdict. |
| `line_setup_support_286.py` | Remote CUDA root-equivalence probe for the guarded shared table bound (#286); `line-tabulation-nan-ceiling` evidence. |
| `line_policy_286.py` | Same-track production uniform/adaptive policy pilot (#286): resolver/cache costs, refusals, audited scoring, common-band controls and refined references. Submit `line_policy_286.sbatch`; remote CUDA, measurement only, no adoption or ledger claim. |
| `cxr_bin_mean_profile_1003.py` | Capture and replay MeV bin-mean flushes through the reducer arms, with and without the midpoint series: time per flush, deviation from `auto`, repeat determinism, stage split (#1003). Submit `cxr_bin_mean_profile_1003.sbatch` (capture and profile), `cxr_bin_mean_replay_1003.sbatch` (replay and `ncu`) or `cxr_bin_mean_wall_1003.sbatch` (warm wall per primary and spectra, base commit against this checkout). Measurement only; no independent physics-validation verdict. |
| `line_sparse_near_286.py` | Tiled and sorted sparse-near prototype of the bin-mean reduction (#286), kept as a #1003 comparison arm. Measurement only; no independent physics-validation verdict. |
| `line_cost_286.py` | Per-flush attribution of the incoherent line phase: counts, reducer path, tree-build and kernel time (#286). Measurement only; no independent physics-validation verdict. |
| `detector_cone_variance_reduction.py` | Detector-cone variance-reduction baseline, bounded brute-force analog campaign (`brute`) and comparison; engineering evidence, no separate physics-validation verdict. |
| `detector_cone_unbiasedness.py` | #203 unbiasedness gate: analog and split per-electron transports on identical seeds, per-history full CXR line mass, bremsstrahlung band and characteristic yield (production scorers; characteristic per history by exact row slicing with a population-sum check), pooled, paired and seed-level comparison. Submit `detector_cone_unbiasedness.sbatch` (AMD; 1 and 2 MeV h-BN by default); measurement only, no physics-validation verdict. |
| `detector_cone_policy.py` | #203 cone half-angle scan ($k/\gamma$, analog arm $k=0$; optional energy gate and angle-scaled roulette) on 5 MeV h-BN: per-primary line mass, copy launch records, minimum $\gamma\theta$ per primary, fixed physical-bin sums and counterbalanced arm timings. Submit `detector_cone_policy.sbatch` (AMD); measurement only, no physics-validation verdict. |
| `detector_cone_acceptance_379.py` | #379 end-to-end acceptance through the production `run_case` path with the public `cone_split` case key: `adaptive` runs one split case to a target line RSE and records realized N, stop reason, `statistics_limited`, monitor statistics, split provenance and projects FOM gain from a historical reference CV² and a same-monitor analog timing arm. Use `--analog-adaptive` for measured time to the same target on both arms. `fixed` compares integrated line, brem and characteristic yields and reports paired 90% ratio intervals against the ±5% equivalence margin. `--save-spectra` keeps each arm's native grid and spectra alongside the JSON. Submit `detector_cone_acceptance_379.sbatch` (CPU; site flags at submit); measurement only, no physics-validation verdict. |
| `detector_cone_fom_379.py` | #379 monitor FOM campaign through the public `ConeSplitting` option: analog and split arms of the production adaptive monitor, measure-only at fixed N, warmed and order-alternated per seed; records mean, RSE, largest share, ESS, VOV, #1339 tail slope/SHIFT/FOM and copy counts per observable (`brem` screen, `cxr` line mass). Submit `detector_cone_fom_379.sbatch` (CPU; site flags at submit); measurement only, no physics-validation verdict. |
| `detector_cone_grid_1851.py` | Compare matched CUDA monitor arms by geometry and photon band. Reports paired seed intervals, tail diagnostics and sample budgets for #1851. |
| `detector_cone_pilot_1851.py` | #1851 h-BN CUDA pilot at 5, 15 and 29.999 MeV. Each task times one adaptive observable and saves per-primary scores for the grid analysis. |
| `detector_cone_stage3_1533.py` | Audit #1533 Stage 3 GPU receipts. Pass the campaign directory containing `stage3/` and `analog-tail/`. Reports FOM from summed warmed wall and seed or chunk means, pairs split settings on shared seeds, and estimates analog cone-entry rarity from the split weight strata. The observed FOM is descriptive when the analog tail is unresolved. |
| `detector_cone_conditional_1533.py` | #1533 forced elastic events in 30 MeV, 0.1 mm h-BN. Independently integrate the analog ELSEPA cone-entry probability from the upper-tail law and compare split weights and brem with weighted uniform-cap directions. Both arms score unsplit continuations on the production continuum grid. The preset states and diagnostic target weight isolate the conditional sampler and continuations. Whole-history agreement and FOM require separate production runs. |
| `detector_cone_screen_2117.py` | #2117 shared-primary screen for #1533. Compare proposals, ladder survivors and row counts per root against separate CUDA transports at fixed cone geometry. Require exact agreement. The historical receipts constrain totals and maxima only. No scoring or precision claim. |
| `hard_brem_suffix_1902.py` | #1902 post-ELSEPA replay screen. CUDA FP64 29.999 MeV h-BN at 15° or 90°, four independent continuations per eligible outgoing state, 5–20 MeV band. Saves per-family scores and state arrays with a variance and timing report. |
| `detector_escape_gate_1902.py` | #1902 analog, incumbent cone, and detector-facing half-slab gate on the 15° hard-brem monitor. Saves root-level yield, costs, and copy counters. |
| `hard_brem_admission_2087.py` | #2087 replay of the CUDA k=8 cone screens. Verify the selected tier’s sealed inputs and results, recompute all four whole-family statistics and readback debits at both looks, and identify every failed gate. Tier B also checks the Slurm budget including overhead. |
| `hard_brem_math_2087.py` | #2087 CUDA FP64 development benchmark. Compare reproducible and fast math on the same four archived seed prefixes. Require identical whole-family scores and work counts before reporting a paired speedup. |
| `weighted_descendant_cost_1571.py` | #1571 cost of folding detector-cone weight strata. `capture` freezes a split transport. `replay` times production stratum folding, shared host line reduction, a unit-weight merged population, and primaries alone. The report records call counts, selected reflections, spectral differences for the weighted arms, and allocator observations. |
| `weighted_mosaic_1638.py` | #1638 adaptive HOPG with automatic reflection selection. Compare retained and streamed production and native copy weighting. Require matching realized tilts, ordered copy parents and weights, split counts, axes, selected sets and monitor records. Check native activation and peak-relative spectral residuals against retained production. |
| `transport_core_parity_1618.py` | #1618 CPU lockstep versus per-electron transport parity on one production case: each `(core, seed)` task replays the exact transport call `run_case` builds with the core pinned, and records transport moments, outcome counts, hard-event tallies, path heading into cones about the detector direction and optionally the production bremsstrahlung scorer on a thinned brem grid and characteristic line area; `summary` gives per-electron/lockstep ratios with seed-bootstrap 90 % intervals and the ±5 % TOST. Submit `transport_core_parity_1618.sbatch` (CPU, qlmc-queen); measurement only, verdict recorded in ledger `gpu-transport-core`. |
| `launch_retune_875.py` | Launch-shape and compile-option retune of the exact CUDA kernel: warm transport and CUDA-event kernel time per arm, with bitwise identity against the same-precision `t128` arm (#875). Measurement only; no independent physics-validation verdict. |
| `fp64_pipe_916.py` | Hot FP64 sources of the exact CUDA kernel (#916): `run` wraps the #907 `streamed_block_sizing.py` scene with every transport variant rebuilt with `--generate-line-info` for Nsight Compute source counters; `identity`/`scene-identity` hash the line-info build against the `cupyx.jit` kernel (#831 anchor / #907 scene); `pipe` times a DFMA chain against active lanes per warp; `lines` ranks an `ncu --page source` export by FP64 instructions, divergence and stall samples per generated-source line and device function. Wrapper `fp64_pipe_916.sbatch`. Measurement only; no independent physics-validation verdict. |
| `sinc_bin_integration.py` | Bin-mean line quadrature on one transport: yield against an exact node reference, and CPU/CuPy/fused-CUDA agreement (remote only at 300 keV). |
| `substep_invariance.py` | Measures emitted-radiation invariance under numerical transport substepping. |
| `fp32_speed_of_light/` | Timing-only FP32 and mixed-precision rewrites of the exact CUDA transport kernel's generated source, run through the #821 benchmark harness on the lab GPU (#831). `run.sbatch` runs the variants, `analyze.py` gives speedups and the observable deviation preview. Not a production option; no physics-validation claim. Results: "Mixed precision" in `docs/repo-design/compute/gpu-transport-rawkernel.md`. |
| `transport_core_goldens.py` | Checks the original five CPU transport paths against pre-collapse Mott goldens. |
| `xraylib_cascade_oracle.py` | Pinned xraylib Kissel full-cascade comparison of EADL vacancy propagation and K/L/M line cross sections for Si, Cu and Au from shared photoionization primaries; gates vacancy enhancement and K-alpha/Au L3 lines (#91). |
| `relaxation_references.py` | K/L/M photons per vacancy in Si, Cu and Au, independent Auger and M-shell comparisons, and measured metal L ratios. See [sources and reproduction](../docs/validation/radiation-physics/characteristic-radiation.md#cascade-and-measured-line-comparisons) for the input directory and optional `--bote-salvat` control (#196). |
| `feranchuk_analysis.ipynb`, `feranchuk_analysis.md` | Legacy paired notebook retained for historical Feranchuk analysis; it emits no records. Keep output-free. |

The #203 AMD wrappers use `gpu-rocm` on `qlmc-ace` with a 20 GiB
host-memory request, within the node's 21,000 MiB Slurm allocation limit.

Run commands are documented in each check. Heavy Monte Carlo or GPU work must
use `pyrite remote`; do not launch it locally from this directory.

Run `trajectory_paraview_probe.py` with `pvpython` to evaluate saved trajectories.
See the [raw repeated results](trajectory_viewer_results.json) and
[trajectory scenes](../docs/repo-design/storage/trajectory-scenes.md) for the viewer decision.

To diagnose an earlier physical-population run with updated code, pass
`--transport-record OLD.json --out NEW.json` to
`coherent_physical_population_remote.py`. The adjacent `OLD.transport.pkl`
must be a trusted artifact from that run. Replay checks the original code/table
provenance, inputs, segment fingerprint, population and axis against the JSON
record. Current tables must match the original digest. It records hashes of both
source files, preserves their contents, and evaluates the saved trajectories
without generating a new transport. Start with an unused output stem. Each
resumed slice requires the same source argument and matching provenance in
the local record and transport snapshot. Run through the remote GPU workflow.

## Absorption-pruning qualification

Run paired retained-trajectory comparisons on an allocated GPU. Use the same
pinned catalog, tables, backend, and precision for each arm. This command
uses the NVIDIA allocation with FP64 scoring and production BremsLib dispatch.

```bash
PYRITE_MC_BACKEND=cuda PYRITE_FP64=1 pixi run --as-is -e nvidia python \
  checks/escape_pruning_profile_1568.py bremslib tungsten 1000 10000000 \
  result.json --photon-block 512
```

The check freezes the realized trajectory, native photon grid, selected
reflection domain, and component normalization. It warms each arm and
alternates timed native and pruned evaluations. The JSON records the
threshold, output differences on the native grid and in physical energy bands,
retained work, and FP64 dispatch. Device and allocator figures are snapshots.
This scope covers final additive scoring. Resolve adaptive stopping, reflection
selection, grid certification, and roulette screens with unpruned scoring.

`--adaptive POLICY` transports with adaptive stopping first and freezes the
realized population. `POLICY` holds `Precision` keyword arguments as JSON text
or a JSON file, for example
`'{"target_rse": 0.05, "observables": ["cxr", "brem"], "brem_target_rse": 0.02, "brem_max_histories": 128}'`.
An omitted `max_histories` defaults to `--primaries`. The stopping monitors
finish before the pruning scope opens, so they score unpruned. The record
stores the adaptive statistics and realized line and continuum populations.
A case whose stopping selects streamed transport is refused, because the
replay needs retained trajectories. The same policy argument is accepted by
`detector_cone_variance_reduction.build(..., adaptive=POLICY)`, which builds
the #1566 selection and #1567 band cases.
`brem_band_profile_1567.py` already replays a monitor batch from an adaptive
profile.

The experimental BremsLib screen uses the minimum attenuation coefficient in
each layer over all photon nodes in the block. The characteristic screen
uses the same construction over line energies. Nonnegative paths and the
[affine-piece escape model](../docs/validation/radiation-physics/segment-escape-average.md)
make the smaller endpoint optical depth a lower bound throughout each piece.
The incoherent CXR screen uses its piece-averaged Beer–Lambert intensity at
the line resonance and retains the existing sinc-squared line shape. Its
transmission test divides out the geometry-piece fraction conceptually, so
small pieces alone cannot trigger rejection.

For positive additive contributions whose transmission is bounded by a
threshold $\epsilon$, the omitted yield is at most $\epsilon$ times their
omitted **unattenuated** source yield. This is a conditional absolute bound
for that source measure. Relative spectral error also depends on the escaped
signal, including the strength of individual features.
Coherent, temporal, and flight-grouped fields require their own treatment.

On the paired runs, FP64 thick tungsten BremsLib gained 1.75–2.03× in warm
scoring. Thin HOPG slowed on both GPUs, and FP32 tungsten had opposite timing
results on CUDA and ROCm. The CUDA multilayer comparison dropped 56% of the
row–photon work but lost time with more blocks below the fused dispatch
threshold. These results support qualifying individual routes and workload
sizes. [Run settings and paired results](../docs/validation/check-records/absorption-pruning-1568.json)

## Thick-target line roulette profiles

The [#1295 fixture catalog](fixtures/line_roulette_1295/) preserves the
`thick_hiE_1295_45deg` and `thick_hiE_1295_135deg` profiles and their ideal
Timepix3 apertures. Both profiles use the bundled `example` beam, a 1 mm
MoS₂ or MoSe₂ target at 15° tilt, and 1, 5, and 30 MeV incident energies.
The 1 and 5 MeV MoS₂ cases at 45° are the #1439 qualification scenes.

For `line_roulette_selection_1295.py` or `fourier_mode_cap_1320.py`, set
these variables from the synced repository root on the compute host.

```bash
export PYRITE_USER_CATALOG="$PWD/checks/fixtures/line_roulette_1295"
export PROFILE=thick_hiE_1295_45deg
```

Set `PYRITE_CATALOG` separately to the pinned base catalog for the run.
Pass the desired history count to `run` or `capture`; the probe overrides
the profile's adaptive counts for fixed-population measurements.

For the #1534 population check, use the same catalog variables on a pinned
FP64 CUDA deployment. Run each seed offset in a separate private directory.

```bash
PYRITE_MC_BACKEND=cuda PYRITE_FP64=1 pixi run --as-is -e nvidia python \
  checks/line_roulette_screen_1534.py scratch/roulette1295/offset-5 5
```

After interruption, repeat the command on the same deployment. Transport runs
again. The check accepts cached selection and block audits only for matching
inputs, trajectories and axis. Grid extensions start separate passes. Restart
files use trusted local pickle state. Never load them from another source.
Use the final archive only after `screen.json` reports `complete` and the
archive matches `population_sha256`. The production block restart refusal
still applies.

To compare seed 5 against a uniform kinematic ceiling, use a separate
catalog and output directory. In a copy of the fixture, change only
`bandwidth` to `"kinematic-ceiling"` and `resolution` to
`"sinc-oversampled"` in `profiles/thick_hiE_1295_45deg.toml`. Keep
`quadrature = "bin-mean"`. Point `PYRITE_USER_CATALOG` at that copy.
The following budget fits the 8,372,917 coordinates measured for this
seed on the RTX 5080. Allow 32 GiB host memory and disk space for grid
evidence.

```bash
PYRITE_MC_BACKEND=cuda PYRITE_FP64=1 PYRITE_ENERGY_GRID_MAX_POINTS=8372917 \
  pixi run --as-is -e nvidia python checks/line_roulette_screen_1534.py \
  scratch/roulette1295/ceiling-offset-4 4
```

For this comparison the check spills grid evidence to disk and stops if
the uniform axis exceeds the budget. It computes diffracted bremsstrahlung
depth weights in up to four whole-electron batches per transport block,
each normalized by the full incident count. The line screen still uses
128 histories per block. Compare the selection record and prefix before
comparing masses across grids. The ceiling run cannot certify the
measured bandwidth or provide a paired timing.

For the current runner's #1439 A/B, run the #1295 wrapper on the GPU node
with `PROBE_MODE=production ARM=0.25:0.1` and the same profile and catalog
variables. Submit each independent seed separately. The wrapper takes
`OUT_DIR "mos2:1000:15 mos2:5000:15" HISTORIES SEED [CASE_TIMEOUT_S]`.
Each pair uses the same seed and fixed history counts, warms both arms on
16 histories per arm, and alternates timed arm order by seed offset.
Set `PROBE_WARMUP_HISTORIES` to override the warm-up count.
The discarded warm-up uses the next seed offset by default. Set
`PROBE_WARMUP_OFFSET` to choose a different fixed warm-up when its
measured bandwidth fails the truncation check. The measured case
retains the requested seed, grid policy and tolerances.

The JSON records synchronized whole-case and selected-production times,
including the roulette screen, plus selection digests, continuum share
agreement, mass diagnostics and in-axis yield, centroid, peak and FWHM.
It reports q50 and q95 absolute bin differences relative to the analog
peak for both the returned spectrum and CXR alone. The whole-profile FOM
uses the estimated analog variance and the additional conditional roulette
variance. It requires positive finite times and RSEs, converged selections,
matching transport segment counts, reflection sets, prefixes, grids,
continuum shares, continuum, characteristic lines and diffracted
bremsstrahlung (DBR). The selected CXR and DBR components must sum
to the returned spectrum in each arm.
Check the per-arm grid audits and heavy-tail guards separately.

Each completed arm updates the JSON and NPZ outside its timed interval.
The JSON includes the archive digest. The NPZ stores the primary masses,
rows, probabilities and draws from the roulette arm. To compare independent
pairs on predefined common bin edges in eV, run these on the CPU with
distinct output stems.

```bash
probe=checks/line_roulette_selection_1295.py
pixi run --locked python "$probe" replicates edges.npy combined pair-2 pair-3
pixi run --locked python "$probe" replicates-cxr edges.npy cxr pair-2 pair-3
```

Both reports include the complete wall cost. The second measures CXR
before adding DBR, so a common DBR peak cannot mask a missed CXR line.
It requires separate components. Older combined-only archives still
support `replicates`. Keep device, precision, code, profiling mode and
resolved case settings fixed across seeds. A two-pair variance estimate
has only one degree of freedom.

`equal_wall_se_ratio` compares roulette to analog **within each bin**
before taking the 5th, 50th and 95th percentiles. A ratio below one
means less estimated noise at equal wall time. The supported bins start
at 0.1% of the analog peak. The weak bins span $[10^{-6},10^{-2})$ of
the peak. Each summary counts bins with zero or unavailable SE in either
arm as `undefined` and excludes them from the quantiles. A null quantile
list means no ratios could be estimated. With zero sample variance in
either arm, `equal_wall_fom` is also unavailable (NaN for bins, null
for native observables). The paired differences and their SE remain
available.

For each native observable, `ratio_ci90` gives the paired 90% Fieller
interval for the ratio of means (roulette over analog). A null interval
means the ratio has no finite bounds. An unavailable observable, such as
width without two half-height crossings, has no summary.
`unbounded_ratio_bins_90` counts bins whose analog mean lies within one
90% t interval half-width of zero. The supported and weak masks overlap.
These intervals describe individual observables. Inspect the tail guards
before interpreting them.

Set `PROBE_PROFILE_PRODUCTION=1` on CUDA for a diagnostic pair. The record
adds CUDA-event times and call and line counts for the mass screen and
bin reducers. Fourier and near/far entries can be nested within a
segmented reduction and should not be added to its total. The JSON ranks a sweep
over pilot sizes and probability settings under a free-screen, row-linear
cost model. To time a candidate, set `PROBE_PILOT_HISTORIES` along with
`ARM`. The default pilot is 128 histories.

## Scheduled evidence coverage inventory

The original #344 inventory at `4907ef84b` mapped 52 producers to 54
distinct claims. All 52 have timings for the stated modes or samples.
Some cover a pilot, one shard or an offline reduction. They cannot
predict the cost of the full ensemble. The registry at `e9a02bb70`
maps 99 producers to 105 claims. It also lists tools with no claim.

The mapping in `pyrite.validation.check_records` identifies associations.
It does **not** certify a producer's exit code as a pass/fail gate.
Profile unmeasured transports, solvers and ensembles on the lab host
before adding them to a bounded schedule. Never launch the entire
inventory locally.

`Diagnostic` means the entry point prints/reduces results without establishing
a complete threshold verdict; exit 0 must not be promoted to scientific pass.
`Review` means internal guards exist but full claim gating needs inspection.
`Gate` means the producer has an explicit failure exit/exception; its required
mode, inputs and claim coverage still need review before scheduling. In
particular, multi-mode scripts must run their comparison/check mode, not just
capture or reduction. No row here promotes a physics claim.

The default CPU schedule includes `brem_angular_comparison.py` and
`transition_radiation_omission.py` (resolved in #1064 and #1065), plus
`longitudinal_coherence_regimes.py` (local smoke passed, covering two claims),
`shell_ionization_comparison.py` (remote gate passed in 51.69 s), and the
optional `dans_diffraction_oracle.py` / `xraylib_cascade_oracle.py` gates
(remote passes in 3.20 / 1.46 s). The full-default
`channeling_modulated_emission.py` gate also passed remotely in 21.58 s, and the
explicit-only multilayer analytic and slice-3 gates in 10.21 / 36.71 s, the
channeling handoff gate in 9.25 s and the mosaic gate in 12.95 s. The
shell-secondary transport gate runs its full five-seed ensemble (18 min 26 s);
`--quick` is a smoke mode whose 40/12-electron ensembles cannot meet the 1%
threshold-convergence gate, so it is not a recipe.
The [face-integration examples](../docs/physics/detectors/detector-solid-angle.md#behavior)
use a single track ensemble. The independent numerical bounds on its shifts
and widths qualify a fixed-track regression. Physical calibration still
requires independent line data, so this comparison remains manual.
The source table comparison and quantum decoherence budget are explicit-only
recipes; both pass since #1068 and #1071 (job 10927 below). CUDA
parity has its separate lab cron. Remaining ensembles require explicit remote
recipes. The refresh driver accepts only exact invocations in its `CPU_RECIPES`
registry, and validates every path before creating artifacts or starting any
producer, including direct `refresh()` calls and explicit `--check` selections.
The original three defaults, both oracle gates and channeling-emission gate
use no arguments; the shell
comparison and explicit-only source comparison use `--download` to obtain their
pinned references. Manifest command rows record exact arguments and elapsed
wall seconds. The refresh checks each JSONL file against the selected
producer, its claim list, the source revision and the process exit.
Missing, duplicate, unexpected or malformed records fail the refresh.
The manifest preserves errors and timings, and the preview includes only
validated files alongside historical records. A failed refresh cannot publish.
The ledger index and all listed parts must be present before producers run;
remote sync includes the tracked ledger and historical records under
`docs/validation/` alongside the check scripts and test fixtures.
Missing index/parts are rejected before execution rather than losing timing
metadata after an expensive probe.
`--all-mapped` is refused while any mapped entry lacks a reviewed recipe;
run diagnostic tools directly when investigating them. The raw
`pyrite-dev validation-records` collector still interprets process exit codes;
its callers must review the exact mode rather than treating mapping as proof
of a scientific gate. Full evidence coverage requires threshold adapters or
reviewed verdicts for the diagnostic rows, not merely rerunning their entry points.

| Producer (`checks/`) | Runtime / route | Prerequisites | Verdict contract |
| --- | --- | --- | --- |
| `filter_feedback.py` | Remote CPU, minutes for setup and seconds to minutes per shard | W tables and Geant4 11.4.2 TestEm5 with the #2048 filtered patches | Captures history blocks, boundary probes and veto controls. A single shard cannot qualify the measurement. |
| `filter_replay.py` | Local CPU, seconds | Committed `photon_full_track/named-filter-results/` | Requires the frozen geometry, veto controls, exposure, filter coverage, positive signal and cross-code agreement. |
| `assembly_traversal.py` | Remote CPU or GPU with `--device`, separate processes with two warmups and five timed batches per arm | Bundled aluminum (optional silicon ring, synthetic Si/Al or catalog Cu, Ge, GaAs, GeSe, Au or Pb plate), 256 histories (planar also 1024, resident adds 4096 and 16384, resident stacks use 256, 512, 768, 1024, 2048 and 4096), seed 2111 or supplied isolated seed | Exact history comparison, energy closure, aperture tally and timing JSON |
| `mev_full_track/finite_foil.py` | Slurm CPU for ensembles, local analytic filters | ELSEPA 2020 and Fortran compiler | Reports photon band integrals and paired errors |
| `mev_full_track/flight_coherence.py` | Bounded FP64 CPU pilot or CUDA scoring replay | ELSEPA 2020 and Fortran compiler | Reports peak and integrated-window ratios as JSON |
| `mev_full_track/model_audit.py` | Local CPU reduction | FP64, foil, TestEm5 and NIST records, E146 vector figures, SBETHE compiler and pinned radiation tables | Reports comparisons without changing gates |
| `mev_full_track/patch_brem_model.py` | Source patch | Geant4 11.4.2 TestEm5 | Selects the upper electron bremsstrahlung model while retaining Penelope transport |
| `cxr_launch_2008/` (`replay.py`) | Remote CUDA, about 1 min for four passes on RTX 5080 | Pinned `runtime-nvidia` deployment, bundled catalog and tables, Nsight Systems | Bitwise parity gate and engineering measurements |
| `_fourier_probe.py` | Import only; CUDA accessed when called | Shared by the Fourier probes | No separate result |
| `fourier_device_1541.py` | Remote CUDA or ROCm | One fresh process per arm in the corresponding Pixi GPU environment; optional `--capture flush-*.npz` (one path per flag). Run the `compare` arm on the shared output directory. | Direct complex modes and paired spectra; sampled memory is reported separately from retained factor bytes. |
| `fourier_host_1540.py` | Remote CPU for large captures; synthetic smoke is local | Pixi CPU environment, optional `flush-*.npz` from #1481/#1320/#1296; one fresh process per arm | Diagnostic: factor and mode oracles, paired spectral differences and phase/RSS timings; no adoption claim |
| `cxr_aperture_411.py` | Local CPU, tens of seconds | Bundled h-BN data, seeds 421–452, plus 453–484 for `--weak-direct`, only 453–484 for `--tolerance` | Angular vacuum scoring FOM, inner and outer cap integrals or held-out angular contrast with paired uncertainty. No exit positions or scattered yield inferred. |
| `cxr_batch_411.py` | Local CPU, tens of seconds | Bundled h-BN data, seeds 421–452 | Checks per-draw weights and band sums, reports conditional variance and scoring FOM. No physical event claim. |
| `cxr_boundary_contract_411.py` | Local CPU, under 1 s | None (synthetic cells) | Assertion gate on the synthetic weight identity only; no ledger claim |
| `cxr_crossings_2078.py` | Local CPU FP64, tens of seconds to a few minutes plus cold JIT | Bundled h-BN, seed 411 and seeds 421–452 with `--tails` | Fourier inequality violation and two disk refinements or displaced-image, angular averaging and local direction tests. Research only, no ledger claim. |
| `cxr_interface_411.py` | Local CPU FP64, about 45 s with four processes, 30 s with `--ensemble` | Bundled h-BN, first flight of seed 411, (002) at 850.6 eV, or seeds 453–484 with `--ensemble` | Medium-field, internal-wave, transmission and back-face changes at two points and three disks, with straight-ray closure. Research only, no ledger claim. |
| `cxr_medium_2185.py` | Local CPU FP64, about 4 s per comparison with one BLAS thread | Catalog crystals and atomic factors, no trajectories | Conditional interference in ppm, with lattice results withheld for strong mixing. See [derivation](../docs/validation/radiation-physics/cxr-nonresonant-multiwave.md) and `tests/checks/test_cxr_medium_2185.py`. |
| `cxr_detector_2080.py` | Local CPU FP64, seconds | Pinned EPDL and EADL, seeds 2080–2085 | Matched synthetic hit comparison and cost diagnostic. Regression anchors in `tests/checks/test_cxr_detector_2080.py`. |
| `cxr_flight_sampling_411.py` | Local CPU, tens of seconds | Bundled h-BN data, seed 411 | Fixed-grid expectation closure, conditional yield SD, angular refinement and timing. No physical event claim. |
| `cxr_intrinsic_feedback_2079.py` | Local CPU FP64, about 1 min | Bundled h-BN data, seeds 421–428, released BremsLib, SBETHE and EPDL tables | Measurement record (no gate); identities pinned in `tests/checks/test_cxr_intrinsic_feedback_2079.py` |
| `cxr_filter_first_collision_411.py` | Local CPU, about 1 s | Fetched EPDL table (`pyrite tables fetch epdl`) | Diagnostic; no ledger claim |
| `characteristic_chunk_kernel_1455.py` | Remote GPU (CuPy float32), about 10 min at 2M synthetic segments | Packaged EEDL/EADL tables; pixi `nvidia` or `amd` environment, selected by `checks/rocm/env.sh` | Exit 1 when B vs A or B vs the NumPy twin exceeds rtol 1e-12 or a B rerun differs; engineering gate, no ledger claim |
| `characteristic_device_memory_1455.py` | Remote GPU, three full profile-case runs per tilt (about 1-10 min each) | Isolated checkout with `CODE_SHA` and `.xdg-config/pyrite` holding the `cleo_test` profile; pixi `nvidia` or `amd` environment, selected by `checks/rocm/env.sh` | Exit 1 when a case raises (an OOM is recorded, not masked); compare peaks across arms; engineering evidence, no ledger claim |
| `characteristic_band_1692.py` | Remote GPU, complete adaptive fixture runs (minutes each) plus warm frozen replays | Packaged tables; pixi `nvidia` or `amd` environment via `checks/rocm/env.sh`; outputs under a gitignored or off-repo path | Report only; exits nonzero only on harness errors. Candidate parity is reported, not gated; no ledger claim |
| `cherenkov_joint_692.py` | Local seconds or remote minutes | Default environment with tests, bundled silica, 230 keV, seed 29 | `--plane` uses seed 11 and 1 µm silica. Compare per-primary spectra, means and standard errors at 1 and 2 µm with nested energy grids and separate angular, clock and pixel refinements. Other modes report CPU replay timings, paired band yields, both propagating energies or guided TE/TM energies per history with extinction set to zero. Separate `--disk` study uses a centered straight crossing at β = 0.8, 2 eV and n = 1.46. Compare annular flux over mesh, absorber width, radius and distance. `--disk-band` integrates signed spectra on nested 5, 9 and 17 point grids at the same index and speed. `--disk-threshold` compares the radius-2 disk with the extended film at three speeds near threshold. `--disk-radius-band` uses those speeds at radii 2.5, 3 and 4 reference wavelengths, 128 cells per wavelength and 33 energies. Compare signed spectra and nested 9, 17 and 33 point integrals. `--disk-radius-fine` takes 0.98, 1.00 or 1.02 and repeats radius 3 at 256 cells per wavelength with 17, 33 and 65 point integrals. `--offset-disk` displaces the 2 eV crossing by a quarter wavelength and reports each azimuthal contribution through order eight, with translated film and joint controls. `--disk-energy` compares the lossless radius-2 disk at offsets 0 and 0.25 over 1.5–2.5 eV against the infinite film. Lengths use the 2 eV wavelength. Compare the sum of both caps and wall with volume work. `--paired-disk` records the two annular yields and the closed energy from each off-axis solve. Compare 32, 64 and 96 cells per reference wavelength on nine shared energies, 9 versus 17 nodes at 32 and 64 cells, and two absorber widths at 32 cells. `--half-offset-disk` compares 64 and 96 cells on 17 energies at offset 0.5, retaining orders through ten and testing both absorber widths at 32 cells on nine energies. `--wide-offset-disk` changes only the disk radius to 3 and moves the energy wall with the rim. `--offset-threshold` repeats this geometry at nβ = 0.98, 1.00 or 1.02. No production verdict. |
| `cherenkov_rectangle_692.py` | Remote CPU | Bundled silica, 1 µm depth, 1.5–3 eV, 175 and 230 keV, planes 1 and 2 µm downstream | Compare paired spectra, nested integrals and synthetic pulse projections. Vary mesh, absorber and Fourier sampling independently. The Sommerfeld study separates Fourier sampling from mode truncation on identical paths, with extra controls on primary 4. The bent and production comparisons qualify accepted yields for the stated fixed-index windows only. Report downstream hemisphere differences separately. |
| `cherenkov_readout_692.py` | Local seconds | Job 25622 at `fad8670afa44` or job 25285 and optional complete supplements 25302 then 25326 at `8d095372838d`, or the half-wavelength run at `0301018a1bdf` (2L) or `828602ef7e97` (3L), or a 3L threshold run at `832371bc3b13` (optional 25562 supplement for 25552_1) | For native spectra check all six controls and nested per-primary yields before projecting the separate 1.5–3 eV responses. For disks recheck modal work, band sums and matching grids. Report photons, closed energy and separate ramp and triangular detector projections. Compare film faces plus guided modes against the closed disk on each matching grid. Diagnostic only. |
| `independent_pipeline_probe.py` | Remote GPU; measured per sbatch mode: `full` 8-9 min, `shards` 10 min, `audit` 6 min, `preflight` 7 min, `isolation` 13 min | Pinned deployment on a Radeon with Slurm shard memory enforcement; pixi `amd` environment, selected by `checks/rocm/env.sh` | Exit 1 on a digest mismatch, or in `bench` on an undelivered case or a transport left outstanding; engineering evidence, no ledger claim |
| `code_duplication.py` | Local CPU, seconds; pure AST, no PyRITE import | Git checkout (reads `git ls-files`) | Report-only; exits 0 with any findings, 2 (skip) without a git checkout; no ledger claim |
| `gpu_fast_math_1463.py` | Remote GPU, about 1 h with capture and profile steps | Isolated checkout with `CODE_SHA` and `.xdg-config/pyrite` holding the `cleo_test` profile; `-e nvidia` or `amd`; captured `flush-*.npz` | Report-only; arm errors against FP64 strict and long double, determinism flags; no ledger claim |
| `ferrite_gpu` (`score_case.py`, `fourier_recurrence.py`) | Remote CUDA, bounded Slurm allocations | Pinned `runtime-nvidia` deployment. Fourier production replays optionally use saved #1572 flushes. | Engineering parity and timing reports. |
| `population_support_fourier_1572.py` | `census` local seconds; `capture`+`bench` remote GPU, minutes per case | Pinned deployment with the user catalog profile; `bench` needs `capture` flushes | Diagnostic: timing and spectral comparison only; no ledger claim |
| `free_threaded_lanes.py`, `free_threaded_lanes.sbatch`, `_lane_trace.py` | One CUDA 13 GPU, six CPUs, 32 GiB host memory (seven live two-lane slots), 80 min Slurm limit | Pinned `py314t` installation, verified tables and Nsight Systems. Fixed seed 0, 30 keV HOPG, 40,000 histories in blocks of 5,000 with CXR on and off. | Engineering comparison only. See `~/runs/2013/$SLURM_JOB_ID/` for paired times, component parity, host overlap, trace metrics and SQLite exports. |
| `gpu_feeding_probe.py`, `gpu_feeding_probe.sbatch` | Pinned CUDA/ROCm allocation with 24 GiB host memory and five CPUs. For `baseline`, allocate one RTX 5080, 12 or more usable CPUs and 32 GiB host memory on King. For `baseline-physical-cores`, request 24 logical CPUs and the same GPU and memory. | Locked runtime, bundled catalog and verified cross sections. Pass `ENV_FILE BACKEND PIXI_ENV ranges` for #1962 or `ENV_FILE cuda runtime-nvidia baseline` for #1959. Use `baseline-physical-cores` in place of `baseline` for the topology comparison. | `~/runs/1962/$SLURM_JOB_ID/` includes warm single-case timings, refusals, spectra, memory and deadline drain. `~/runs/1959/$SLURM_JOB_ID/` includes fresh-process first use, rotated warm timing, host and sampled device memory, refusals, dispatch routes, and per-seed grids, spectra and digests. The baseline covers `12 × 40k`, `24 × 20k`, single 40k and CXR-off controls. The physical-core screen covers both CXR-on sweeps, pins one producer to one logical CPU on each selected core, reserves a separate core for the coordinator and records affinities, overlapping producers and refusals. Device telemetry is device-wide. Apply the frozen spectral margins before interpreting cross-route timings as matched precision. |
| `thread_pipeline_integration.py`, `thread_pipeline_prepare.py`, `thread_pipeline_native.py` | Remote ROCm for integrated scoring, capped host memory and Slurm timeout | Pinned checkout and tables, explicit reproducible per-electron mode, thread-safe Numba layer and one GPU | Engineering gates only. See [thread-fed pipeline qualification](../docs/repo-design/compute/thread-fed-gpu-pipeline.md#remote-qualification-protocol-and-gono-go). |
| `trajectory_movement.py`, `trajectory_movement.sbatch` | Bounded CPU smoke or pinned GPU allocation | Explicit fixture, lock, catalog and precision | Separate repeated timing and intrusive byte capture. |
| `cpu_algorithms/` (`compare.py`, `explore.py`) | Offline viewer under 1 s. Linux CPU, seconds for small cases and minutes for quickstart, 8 GiB cap | Locked FP64, bundled catalog, one or four pinned CPU workers | Engineering diagnostic. Check scientific digests, decision records and bin errors. |
| `gpu_algorithms/` (`workloads.py`, `compare.py`, `explore.py`) | Seconds for small cases, minutes for FP64 quickstart | Pinned remote CUDA or ROCm worker, explicit precision and bundled catalog | Check exact standard results and stopping inputs, plus fast line and continuum errors. The offline reader only needs Python. |
| `native_cpu_audit.py` | Remote CPU; explicit 15 min / 8 GiB allocation, 180 s per arm | Clean synced checkout, pinned tables, explicit CPU/thread/cache settings; see `native_cpu_audit/README.md` | Diagnostic; repeated array hashes and photon ledger closure; no independent validation claim |
| `cxr_mask_1716.py` | Remote CPU, four logical CPUs and 12 GiB. | Pinned source, locked FP64 CPU runtime, bundled catalog and scientific tables. | Matched timings, peak RSS, occupancy and bitwise parity. |
| `cxr_prep_1690.py` | Remote CPU, four logical CPUs and 12 GiB. Wrapper caps setup at 90 s, each arm at 9 min, and the job at 35 min. | Pinned source, locked CPU runtime, bundled catalog and scientific tables. | Measurement with complete-case array hashes. |
| `transport_attribution.py` under `native_cpu_audit/` | Remote CPU/CUDA/ROCm, one 20 GiB allocation per probe (45 min default; CPU Si/W need hours) | Pinned deployment and locked runtime | Fixed-count complete-case timing, output digests and transport diagnostics (#1693) |
| `shard_routes_1961.py` under `native_cpu_audit/` | Remote CPU (Queen), one 16-logical-CPU 20,000 MiB allocation. `MATRIX=routes` is 15 fresh-process arms (8 min at 16,384 histories). `MATRIX=changes` is 4 arms per deployment | Pinned deployment and locked CPU runtime | Matched timings, peak RSS/PSS and spectrum digests; no physics claim |
| `adaptive_tail_attribution_1254.py` | Eight CPU primary histories on original capture checkout | Original #1252 catalog/workspace and capture arrays; use lab environment | Exact saved-score agreement, diagnostic attribution only; no general population claim |
| `adaptive_decision_cadence_1253.py` | Bounded CPU replay, about 10 min for the 12 #1252 captures; no transport | #1252 `.values.npz` and adjacent JSON metadata; `adaptive_tail_1254_results.json` | Chunk-independent records; converged overshoot vs the dense grid <= 0.11; capture exhaustion is inconclusive beyond the saved prefix |
| `cleo/figure_2.py` | Local read-only analysis and plotting | [Geant4 and PyRITE warm timings at 2% RSE](cleo/precision-timing/) | Vertical log-scale timing chart and PDF/PNG export |
| `geant4_performance/benchmark_pilot.py` | Remote, 1–2 CPU threads, at most 1 GPU, 4–8 GiB RAM and 10 min per shard; one concurrent shard per array | Pinned code/catalog/tables, offline runtime and exact device class | Startup and evidence-collection smoke |
| `equal_precision/egsnrc_campaign.py` | One CPU thread, 4 GiB, 10 minutes for both W checks | Pinned EGSnrc build, compiler log and prior seed reservations | Native audit and archive readback, 200 primaries per workload |
| `geant4_performance/review_forward_profiles.py` | Local CPU readback, no transport | Pinned six-scene profiling archive | Reassemble 36 independent profiles and retain 18 failures |
| `fixed_w_brem/` | Local FP64 quadrature and lab CPU sampling and estimator replay | Released W BremsLib, ELSEPA and SBETHE tables and Geant4 11.4.2/EMLOW 8.8 | Absolute cross sections, sampler CDFs, cone integrals, fixed-ray survival and paired per-primary moments |
| `geant4_performance/accuracy_reference.py` | Remote CPU: at most 1M primaries, 8 threads, 4 GiB and 30 min per shard; at most four concurrent | Frozen v3 plan, checksum-verified Geant4 runtime and complete shard evidence | Accuracy-only reference; never a timing ratio or numerical-convergence verdict |
| `cleo/precision-timing/pruned_scene.py` | Remote GPU; unmeasured, stages predicted over `--budget-s` are skipped | Installed BremsLib tables, `geant4_performance/scenes.json` | Timing records only; no cross-engine or numerical-convergence verdict |
| `geant4_performance/absorbing_plan.py` | Local CPU/I/O only; no transport | #1601 pilot records from both engines | Run and repeat counts only; no gate or submission |
| `geant4_performance/absorbing_accuracy.py` | Local CPU/I/O only; no transport | Held-out #1601 sample records and the absorbing plan | Accuracy reference per scene; never a timing ratio or physics verdict |
| `geant4_performance/spectral_tally.py` | Imported by `geant4_spectral.py`; local CPU/I/O | g4bench tally files; NumPy | Tally parsing, merge refusal and raw-row oracle; no verdict |
| `geant4_performance/geant4_spectral.py` | `--raw-audit` and smoke: local or remote CPU, small N; reference/timing shards: remote CPU (qlmc-queen `cpu-dedicated`) | Release+MT g4bench with Geant4 11.4.2 data, #1660 forward manifest | Tally integrity, effective-physics audit and timing intervals; never a cross-engine verdict |
| `faddegon_pb/paired.py` | Local CPU, seconds | Tagged pair archive or two complete arrays of 128 shards | JSON counts, paired yield and angle changes with MC errors, optional NPZ archive |
| `faddegon_pb/pilot.py` | Remote CPU or CUDA pilot | SBETHE, ELSEPA, BremsLib and photon interaction tables | Per-primary photon counts and run inputs in NPZ |
| `faddegon_pb/production.py` | Remote CPU batch spectra | SBETHE, ELSEPA and BremsLib tables | Per-batch spectral densities, integrated yields and seeds in NPZ |
| `local_dose/compare.py` | Remote CPU or CUDA, minutes | Silicon tables and optional Geant4 per-event text file | Depth means and standard errors, warm timings and traced peaks. Fails on storage or charge mismatch. |
| `geant4_performance/compare_forward_spectra.py` | Bounded CPU capture and replay, or plot from saved records | Installed PyRITE tables and Geant4 11.4.2 Release+MT g4bench with the 2BS generator, or matching archived Geant4 shards | PNG and CSV of absolute pilot spectra with primary-level standard errors; no verdict |
| `geant4_performance/convergence_manifest.py` | Local CPU/I/O only; streams four retained planning archives when freezing; `--check` reads only committed JSON | Frozen v3 plan, scenes and archive inventory; original archives required only for reconstruction | Design integrity only; no transport, submission, measured convergence or headline |
| `geant4_performance/replay_cone.py` | `--audit-only`: bounded local I/O; actual scoring: remote when heavy, no transport | Complete whole-primary capture, matching scorer sources/BremsLib tables for replay; explicit capture/score byte ceilings | Accuracy-only paired scorer scores/differences; never a numerical gate or timing ratio |
| `geant4_performance/prepare_convergence_tables.py` | Local read-only table inspection; no generator/transport | Installed native ELSEPA tables and six-scene specification | Pins exact nested requests and source/payload identities; all generated evidence remains pending |
| `geant4_performance/generate_convergence_table.py` | Remote CPU; unmeasured, bounded by allocation and 120 s per panel | Exact frozen free-atom or muffin-tin request, pinned installed baseline, Fortran toolchain; new isolated output directory | Retained independently evaluated table; no convergence, angular-mesh or timing qualification |
| `geant4_performance/prepare_convergence_resources.py` | Local CPU/I/O only; no transport or submission | Frozen convergence design and checksum-verified pilot-summary inputs | Confirmation count/shard/memory/cost forecasts only; no seed-map audit or gate |
| `geant4_performance/summarize_convergence_pilot.py` | Local CPU/I/O only; no transport | Frozen design and pilot-seed bench JSON/NPZ records with sampled VRAM telemetry | Pilot-summary rows for `available` controls; paired only with a cited pairing audit; no gate |
| `geant4_performance/benchmark_spectral_covariance.py` | Local single-thread CPU, 8,192 × 256 synthetic scores at two occupancies | Fixed seed and NumPy/SciPy | Repeated covariance collection times and temporary allocation peaks |
| `geant4_performance/audit_primary_pairing.py` | Local CPU/I/O only; no transport | Bench JSON/NPZ records, including reruns at a second block/launch layout and a second nominal seed | Pairing admissibility for audited cells only; no convergence verdict |
| `geant4_performance/amend_convergence_design.py` | Local CPU/I/O only; `--check` reads committed JSON | Committed v1 design (must reproduce) | Design integrity only; no transport, submission or headline |
| `adaptive_tail_1254.py` | Bounded CPU replay; no transport, workload scales with capture size | #1252 `.values.npz` and adjacent JSON metadata | Finite-reference RSE ratio >= 0.5 and 30 MeV stop ratio <= 10; capture exhaustion is inconclusive beyond the saved prefix |
| `abtem_channeling_oracle.py` | King GPU, 2 h 42 min | Pinned abTEM overlay and 16 FP64 Si captures (job 26055) | Gate only with explicit `compare --tolerance` and complete inputs |
| `axial_depth_calibration.py` | Queen CPU, 2.98 s | Seven merged Si arms and two fate files, final checkpoint of the case B pilot (job 28183) | Diagnostic. Time excludes input generation. Report each component and the simultaneous bound. |
| `axial_fiber_andersen.py` | Queen CPU, 1.02 s | 18 archived merges and the Andersen Si data, job 28182 | Diagnostic. Compare line energies, fitted widths and tilt-dependent areas separately. |
| `axial_fiber_angular_map.py` | Remote CPU, 267 / 248 / 693 s summed over source chunks | 20 matched chunks per arm at the archived settings, jobs 5405–5407 | Diagnostic. Track intensity and polarization by direction. The dipole approximation excludes the fourfold term. |
| `axial_fiber_fates.py` | Queen CPU, 70.84 s | 1,000 control incidents in the case B pilot (job 28183). See the cut and window below. | Diagnostic. Merge control fates and extract the all-on events before compiling the budget. |
| `axial_fiber_source.py` | Remote CPU, 3,970 / 15,455 s summed over source chunks | 4,000 Si incidents in each main arm, jobs 4284/4285 | Diagnostic. Compare matched thickness, kick and return-flux arms before interpreting Watson peak shifts. |
| `axial_source_performance.py` | Remote CPU/GPU; workload dependent | Synced clean checkout; qlmc-queen CPU or CUDA allocation; explicit case, numerical settings, count, chunks and repeats | Diagnostic |
| `axial_outgoing_convergence.py` | Remote CPU, longest task 465.54 s across 368 tasks in array 3050 | Matched incident sets, fixed window, absorbing and full reference arms | Diagnostic. Repeat each window before interpreting a return deficit. |
| `axial_outgoing_maps.py` | Dense example 34 s, 0.5 GB RSS. Remote array 3158 reached 1,469 s per task. | Use the stated matching rule, basis, kick model and window | Diagnostic. Compare retained, outgoing and unresolved weights. Numerical closure alone cannot establish a physical escape rate. |
| `brem_angular_comparison.py` | CPU analytic/table, 23.67 s (job 28089) | Packaged physics/catalog data and pinned BremsLib tables | Gate |
| `brem_source_comparison.py` | Remote CPU table; 16.08 s (one warm sample) | Packaged physics/catalog data; source and shell comparisons additionally need pinned reference/released tables | Gate (explicit mode where applicable) |
| `channeling_handoff.py` | Remote CPU; 9.25 s (one sample) | Pinned tables/catalog and case inputs; convergence grids/ensembles may be expensive | Gate (explicit mode where applicable) |
| `planar_zone_row_cbs.py` | Remote CPU transport/solver; ~3 min wall per 200 electrons locally | Pinned tables/catalog; production channeling grid | Measurement record (no gate) |
| `channeling_detector_components.py` | Local or remote CPU transport + spectra; ~4 min for 8 electrons, 2 reflections | Pinned tables/catalog (SBETHE); profile case inputs | Measurement record (no gate) |
| `channeling_zone_pxr_modulation.py` | Local or remote CPU; order 3 is 0.5–2 h per centre, <1 GiB | Pinned tables/catalog; `channeling_demo` profile | Measurement record (no gate) |
| `channeling_gaas_systematic_row.py` | Local CPU; ~35 s per arm (57 tilts at 16 cells, 113 at 32), ~6 min with `--ladder`, allow another ~5 min for `--diagnostics` | Pinned tables/catalog; GaAs thermal and conduction-band rows | Measurement record (no gate) |
| `channeling_gaas_detector_on_off.py` | Local CPU; ~4 min for the default 15 tilts × 4 thicknesses with 2 workers, ~6 min at `--step 0.0625`; about 3 GB per worker | Pinned tables/catalog; GaAs thermal and conduction-band rows | Measurement record (no gate) |
| `channeling_zone_angular_spread.py` | Local or remote CPU transport + spectra; 9 rescorings per probe | Pinned tables/catalog; `channeling_demo` profile | Measurement record (no gate) |
| `channeling_modulated_emission.py` | Remote CPU; 21.58 s (one sample) | Packaged physics/catalog data; source and shell comparisons additionally need pinned reference/released tables | Gate (explicit mode where applicable) |
| `channeling_overflow.py` | Remote CPU solver; 27.45 s (one sample, defaults) | Writable `--out` path | Diagnostic: exit 1 reports an unclosed material tail (defaults: T = 32/64 unresolved 0.033/0.0096), which the anchored claim disclaims |
| `channeling_submev_width.py` | Local CPU, ~13 s single thread | Bundled profiles and checks/fixtures/submev | JSON diagnostic only, no spectral admission |
| `channeling_submev_slab.py` | Local CPU, single thread | Diamond optical fixture and planar-width.json, run as a module | JSON diagnostic only, no absolute channeling yield |
| `channeling_submev_current.py` | Local CPU, single thread | Diamond optical fixture and bundled scattering inputs, run as a module | JSON relative response only |
| `channeling_submev_zone.py` | Local CPU, single thread | Diamond optical fixture and bundled planar potential, run as a module | JSON collisionless entry and relative film response |
| `channeling_submev_match.py` | Local CPU, single thread | Diamond optical fixture and bundled planar potential, run as a module | JSON all-band relative mode powers and interference |
| `channeling_submev_joint.py` | Local CPU, single thread | Diamond optical fixture and bundled planar TDS, run as a module | Diagnostic JSON with matched fixed and diffusing in-plane momentum, power and trace loss |
| `channeling_submev_amplitudes.py` | Single CPU thread, remote for `--transfer-windows` | Vendored ELSEPA, Fortran compiler and diamond profile, run as a module | Diagnostic JSON with matched powers and finite forward depths |
| `channeling_submev_tail.py` | Local CPU, single thread | Vendored ELSEPA, Fortran compiler and diamond profile, run as a module | Diagnostic JSON with single-scattering depths, matched window powers, transport moments or uniform and local first-order power changes |
| `channeling_submev_scattering.py` | Local CPU, single thread | Diamond optical fixture and bundled planar TDS, run as a module | JSON fixed-direction power, electron trace and cutoff sensitivity. Add `--boundary` for padded screens and free phase errors or `--recoil` for the matched forward comparison. Use `--kick` for depth-dependent single-kick power |
| `coherent_flat_omission.py` | Queen CPU, 14.84, 5.76, 6.83 s | `--phase-policy --physical-electrons 120` | Review. Internal omission and fallback checks |
| `coherent_physical_population_remote.py` | King CUDA, 117 s (30 keV replay), 1,406 s (60 keV), 1,022 s (smoke) | NVIDIA FP64, bundled HOPG and one output stem per mode and energy. Set `PYRITE_MC_CXR_CHUNK=1` on the RTX 5080. | Review. The ladders test grid convergence. The short bunch checks execution only. |
| `coherent_transverse_coherence.py` | Queen CPU, 35.13 s | `--quick` | Diagnostic |
| `coherent_window_excluded_dispersion.py` | Queen CPU, 51.19, 25.16, 23.49 s | `--case anchor --out PATH` with fresh transport each time | Review. Requires a bound comparison on every excluded side |
| `collision_statistics_refinement.py` | Queen CPU, 17.62 s | `--quick` | Diagnostic |
| `cross_reflection_coherence.py` | Queen CPU, 17.38 / 8.16 s | `--quick`, then `--electrons 200` with the same JIT cache | Diagnostic. Checks additivity and signal, reports interference bounds |
| `fiber_nonbasal_cxr_1480.py` | Local CPU; `structure`/`kinematics` seconds, `single-flight` minutes, `frozen`/`campaign` minutes at 10^2 electrons; `stream` (default 400 electrons, 32 rolls) longer, and streamed blocks rebuild each roll's coupling tables, so pass `--electrons ~100` locally | Catalog and transport tables; larger `frozen` populations belong on qlmc | Diagnostic |
| `nonbasal_single_flight_1486.py` | Local CPU, seconds | Packaged catalog and atomic factors | Gate (relative family yield error ≤ 5e−4) |
| `orientation_roulette_1535.py` | Remote CPU only, 68 runs per default invocation, two extra spectrum passes per run with `--families` or five with `--lines` | Bundled catalog, warm-up seed 0 and seeds 1–16 | JSON spectra, paired differences, time and variance. Whole-profile roulette errors per incident primary and squared errors against predicted variance are separate from finite-band metrics. Pilot only. |
| `orientation_importance_1535.py` | CPU smoke, two transports of 16 primaries each and nine mass screens per transport. Larger populations on the cluster. | Bundled catalog and fixed 10 eV grid | JSON draws, native and eight cell masses per parent, proposal and conditional variances of mean whole-profile CXR mass. No timing or production verdict. |
| `orientation_observables_1535.py` | Local offline analysis or remote CPU benchmark including replay and charge processing | Pilot JSON files or fresh seeds from 145 after warm-up (128 histories, minimum 16 HOPG or 64 h-BN seeds) | JSON lines with paired window yields, centroids, RMS widths and full-band Eagle XO BN charge per input normalization. Projected gains exclude postprocessing. Windows can mix families. Confirmation needs at least three blocks of 16 HOPG or 64 h-BN seeds. Compare the first crossing through two blocks with requiring both blocks and their union to pass. Report later losses and drift (holdout mean minus stopped mean, divided by the frozen target SE). All seeds after block two form the offline holdout. In timed mode with `--holdout-seeds`, only seeds after the cap form the holdout. The continuation stores later rows, the first loss, drift and separate cap and full costs. Widths are means of run widths. No production verdict. |
| `orientation_widths_1535.py` | Offline analysis, optional CPU replay of one seed with exact bin integrals per primary | Joint HOPG stopping JSON and matching catalog for replay | JSON mean and pooled RMS widths in eV, delete-one-seed jackknife errors and moment shares. Paired mode reports differences from analog for yield, first and second moments about fixed energies, mean run widths and pooled widths. Descriptive only, leaves stopping decisions intact. |
| `fiber_paired_1480.py` | Local CPU seconds at 10 electrons; qlmc-queen CPU via `fiber_nonbasal_cxr_1480.sbatch paired` for ladders (cost grows with reflections × rolls × segments) | Frozen transport artifact, verified BremsLib and lattice-share kernel | Diagnostic |
| `fiber_selector_1484.py` | qlmc-queen CPU FP64 by default via `fiber_nonbasal_cxr_1480.sbatch selector` (GPU optional, see the sbatch header): 600-electron scene at cap 40, selection 21-32 min and each fixed 32 1/A rung 41-47 min (jobs 16166/16167); local CPU only at ~16 electrons and 4 rolls | Fresh transport (seed 1480), verified BremsLib and lattice-share kernel | Diagnostic |
| `fiber_history_replay.py` | Transport plus retained, streamed, and replay scoring | Catalog and transport tables; large populations on qlmc | Research parity check |
| `fiber_history_automatic_bench.py` | One transport and scoring arm per process | Catalog and transport tables; large populations on qlmc | Engineering benchmark |
| `fiber_seed_qualification.py` | Integrates saved spectra on common bands | Completed benchmark JSON and NumPy outputs | Offline analysis without transport |
| `fiber_joint_mosaic.py` | Frozen transport plus multiple orientation scoring arms | Catalog and transport tables; large populations on qlmc | Research comparison |
| `fiber_randomized_rolls.py` | Frozen transport plus repeated estimator arms | Common fixed axis and transport tables; large populations on qlmc | Research comparison |
| `pyrite_adaptive_tail_capture.py` | Stopping transport only; cost scales with the capture population | Catalog profile and transport tables; production populations on qlmc | Finite-prefix diagnostic |
| `test_fiber_history_native.py` | Local CPU; small array checks | NumPy and pytest | Research regression |
| `test_fiber_randomized_rolls.py` | Local CPU; small array checks | NumPy and pytest | Research regression |
| `fiber_thermal_1480.py` | Local CPU; seconds | Catalog, #535 thermal data, lattice-share kernel | Diagnostic |
| `fiber_domain_structure_1485.py` | Local CPU; `profile` seconds, `single-flight` minutes, `frozen` under a minute at 16 electrons; qlmc CPU via `fiber_domain_structure_1485.sbatch` for 300+ electrons (rod nodes about 8× Bernal rows, mosaic `nodes**2`) | Catalog, #535 thermal data, transport tables | Diagnostic |
| `dans_diffraction_oracle.py` | Remote CPU oracle; 3.20 s (one sample) | Optional Dans_Diffraction installation; packaged crystal definitions | Gate (explicit mode where applicable) |
| `cxr_selection_profile_1200.py` | Remote GPU or CPU; one warm-up plus one selection per arm and pass (Si ~0.5 min, layered ~3 min per GPU selection) | Pinned catalog/tables; trusted private trajectory pickle | Measurement record (no gate) |
| `cxr_fp64_reuse.py` | Remote GPU; one frozen transport, warm-ups and seven alternating selection pairs per candidate by default | Pinned catalog and transport tables; `thick-w` or `thin-hopg`; separate FP32 and FP64 processes | JSON timing samples, selection digests, phase diagnostics and dispatch counts |
| `cxr_layer_escape_reuse.py` | Remote GPU; four histories, three pairs and three scores per sample by default | Pinned catalog and transport tables; `mos2-si`, `groove` or `slab` | JSON paired timings and separate route diagnostics |
| `brem_band_profile_1567.py` | Remote GPU; workload-dependent | Configured case and tables | Measurement record (no gate) |
| `brem_band_stages_1567.py` | Remote CUDA GPU; workload-dependent | Frozen-batch fixture | Measurement record (no gate) |
| `brem_band_absorption_1589.py` | Remote CUDA GPU; workload-dependent | Frozen-batch fixture | Measurement record (no gate) |
| `reflection_share_batch_1576.py` | Remote GPU, three warm pairs per workload | Pinned catalog and transport tables | Measurement record (no gate) |
| `reflection_split_selection.py` | CPU FP64, bounded paired selector replay | Bundled catalog and transport tables | Measurement record (no gate) |
| `score_qualification_1567_1568.py` | Workload-dependent; use remote for GPU sweeps | Frozen-input fixture | Measurement record (no gate) |
| `escape_pruning_profile_1568.py` | Remote GPU for thick targets; one transport plus warm paired scores | Pinned catalog/tables | Measurement record (no gate) |
| `absorption_pruning_production_1568.py` | Remote GPU for thick targets; one joined transport, warm paired spectra, two streamed transports | Pinned catalog/tables | Measurement record (no gate) |
| `absorption_pruning_budget_1570.py` | Remote GPU for thick targets; one transport, analog plus three scores per threshold | Pinned catalog/tables | Measurement record (no gate) |
| `absorption_pruning_certificate_1939.py` | Remote CUDA/ROCm; one retained transport, three warmups, at least 24 timed scores, four reference scores | Pinned catalog/tables; optional frozen-artifact fixture | JSON/NPZ; numerical failure exits nonzero; timing/refusal disposition is recorded without a reliable-precision claim |
| `absorption_pruning_factorial_1939.py`, `absorption_pruning_factorial_1939.sbatch` | Remote CUDA and ROCm, one frozen transport per fixture, eight four-arm repeats plus diagnostics and certificate | Pinned deployment and table inventory | Engineering screen |
| `absorption_pruning_intervals_1939.py` | CPU, seconds | Run `pixi run --locked python -m checks.absorption_pruning_intervals_1939 ARCHIVE SCALES` with the #1939 request directory (24106) and 23870 scales.json. Add `--single-fp64` for the three-arm screen (24108 or 24109) and optionally `--terms DIR` for the matching retained-input and dropped-score audit | JSON enclosure misses, ambiguous gates and disagreements. Diagnostic only. |
| `absorption_pruning_layout_1939.py` | CPU, seconds | `pixi run --locked python -m checks.absorption_pruning_layout_1939 POPULATION` verifies the pinned `population.npz` from QLMC job 26084. Append the original device archive paths to compare all compaction counts. Add `--fast-grid` to apply the sampling rules to their unpruned auto spectra. | Reproduces the eleven frozen cuts. Reports work for 512-node, 256-node and fitted slices. Optional node counts assume archived sample values. Timing requires separate device trials. |
| `absorption_pruning_requests_1939.py` | Remote GPU, 38 calibration scores and 54 adaptive requests per device | On a pinned QLMC deployment, run `python -m checks.absorption_pruning_requests_1939 ARCHIVE FROZEN` in the locked GPU runtime. Use an empty job directory with the deployment exports in `pinned.env` and job 22271's `w-1mev-large.pkl`. | Hashed spectra, phase times, monitor, launch and fallback records. The driver loads the GPU launcher before transport and records its one-time cost and live pool bytes in `import.json`. |
| `absorption_pruning_adaptive_1939.py` | CPU, seconds | `pixi run --locked python -m checks.absorption_pruning_adaptive_1939 ARCHIVE` uses the original device archive. Add `--repeat REPEAT` to audit a second archive against that calibration, including the submitted placement and stream offsets. | JSON layout decision and per-request numerical and timing checks. No inference about coverage or time to reliable precision. |
| `absorption_pruning_families_1939.py` | CPU, seconds | `pixi run --locked python -m checks.absorption_pruning_families_1939 ARCHIVE REPEAT FAMILIES` uses the original calibration, one matched repeat and its family diagnostic. Add `--masks MASKS` for a changed auto rescore. For a full-population archive use `--fixed-budget-scales SCALES` with the job 23870 scales. | Unpruned covariance and conditional omission limits on the retained prefix, or one-look widths, tail checks and variance ratios at a fixed 512 primaries. No coverage test. |
| `absorption_pruning_reference_1939.py` | CPU readback of 12,288 spectra per device | `pixi run --locked python -m checks.absorption_pruning_reference_1939 ARCHIVE BACKEND` with the independent-v1 root and cuda or rocm | JSON reference diagnostics. Requires all blocks. Nonzero exit on inconclusive precision or invalid evidence. |
| `cxr_absorption_rejection_1569.py` | Remote GPU for thick targets; one transport, warm paired and stage-timed scores, one census pass | Pinned catalog/tables | Measurement record (no gate) |
| `orientation_draws_1899.py` | CPU smoke at tens of primaries; ladders on qlmc GPUs | Catalog and transport tables; at least two live seeds per summary | Measurement record (no gate) |
| `beam_entry_rqmc_1898.py` | CPU smoke; larger ensembles and GPU comparisons remote | Catalog with Si transport and scoring tables; independent IID reference spectra | Measurement record (no gate) |
| `fp64_launch_geometry_1575.py` | Remote GPU; one transport plus about 100 warm arms of paired scores | Pinned catalog/tables | Measurement record (no gate) |
| `continuum_device_memory_1577.py` | Remote GPU; one frozen transport plus workload-dependent scoring | Pinned catalog and frozen BremsLib trajectory | Engineering measurement and numerical comparison |
| `gpu_phases_1623.py` | Remote CUDA GPU; one transport plus tens of warm scores per process | Pinned catalog/tables | Measurement record (no gate) |
| `brem_mixed_precision.py` | Remote CUDA GPU; one transport plus 2×reps+2 warm scores per arm | Pinned catalog/tables | Measurement record (no gate) |
| `fp32_escape_intrinsics_1634.py` | Remote GPU (CUDA or ROCm); one kernel sweep over ~1.1e9 arguments, seconds | None | Gate: `within_allowance` |
| `brem_variant_profile_1625.py` | Remote CUDA GPU; one transport plus warmup+reps+3 scores, under nsys/ncu replay cost | Pinned catalog/tables | Measurement record (no gate) |
| `brem_rocm_aot_1724.py` | Remote gfx1151 with pinned ROCm 7.14.1 or a CUDA GPU. Three matched case replays, seven warmed scores per process, and one incompatible-artifact control. | Pinned catalog and `runtime-amd-gfx1151` (packed) or `runtime-nvidia` (locked). Set `PYRITE_BREM_ROCM_AOT` for the single object or `PYRITE_GPU_KERNEL_BUNDLE` for the captured variant bundle. | Checks production dispatch, binary coverage, ordinary JIT fallback, and FP64 agreement at `rtol=2e-12`. |
| `no_cxr_scoring_1587.py` | Remote GPU; one transport plus five scoring stages × (1 warm + 2 × repeats) calls per workload | Pinned catalog/tables | Measurement record (no gate) |
| `characteristic_fixtures.py` | Imported helper; one transport per `freeze` (1 MeV thick target, ~14k rows per history) | Pinned catalog/tables | None (fixture definitions) |
| `characteristic_cpu_attribution_1691.py` | Remote CPU (exclusive qlmc-queen); six fixture transports, about 10 min of warm scoring per fixture, concurrent 1-16 worker headlines, two `run_case` per fixture | Pinned catalog/tables | Measurement record (no gate) |
| `reflection_selection_subsample_1281.py` | Remote GPU; one transport plus one selection per budget arm (MoS₂ full-population arms take minutes per 10k histories) | Pinned catalog/tables; shipped profile under `XDG_CONFIG_HOME` | Measurement record (no gate) |
| `line_roulette_selection_1295.py` | Remote GPU; one transport, one prefix selection and three passes over the selected set (MoS₂ 30 keV analog pass ≈28 ms/history) | Pinned catalog/tables; shipped profile under `XDG_CONFIG_HOME` | Measurement record (no gate) |
| `line_roulette_screen_1534.py` | Remote FP64 CUDA, N=2048 in 16 blocks, minutes per block plus prefix selection | Pinned #1295 fixture, private scratch directory and seed offset | `screen.json` and completed `population.npz` for stopping replay |
| `line_roulette_stopping_1534.py` | Remote CPU for repeated trials, default 512 pairs of up to 8192 samples | NPY vector or completed NPZ with one `mass` or `primary_mass` per primary, including rejected histories. Set `--pilot`, `--keep` and `--floor` for the desired policy. | JSON on stdout, empirical calibration only |
| `reference_pins_1302.py` | Remote GPU; one transport plus one automatic selection per case | Pinned catalog/tables; shipped profile under `XDG_CONFIG_HOME` | Measurement record (no gate) |
| `streamed_adaptive_ab_1281.py` | Remote GPU; one adaptive case per arm, up to hours at `max_histories = 20M` | Pinned catalog/tables; shipped profile under `XDG_CONFIG_HOME` | Measurement record (no gate) |
| `cxr_tab_grid_1201.py` | Remote GPU or CPU; two warm-ups plus two selections per pass (Si ~1 min, layered ~5 min per GPU pass) | Pinned catalog/tables; trusted private trajectory pickle | Measurement record (no gate) |
| `detector_cone_acceptance_379.py` | Remote CPU (per-electron core); `adaptive` 5 MeV h-BN 1 mm to line RSE 0.1 ≈ 10⁴ primaries plus full spectrum (hours); `fixed` two arms × seeds × N full runs | Pinned catalog/tables | Measurement record (no gate) |
| `detector_cone_fom_379.py` | Remote CPU (per-electron core); two arms × seeds × N primaries (5 MeV h-BN 1 mm ≈ 0.04 s per primary per arm) | Pinned catalog/tables | Measurement record (no gate) |
| `detector_cone_grid_1851.py` | Local CPU, seconds | Array directories with JSON timings and primary-family NPY files | JSON lines per matched comparison |
| `detector_cone_pilot_1851.py` | Remote CUDA FP64, serial array. CONE_STAGE=pilot (12 tasks × 4 seeds), fresh (48 tasks) or auto (96 tasks, analog/fixed 8/#1533) | Pinned runtime-nvidia, CODE_SHA, ROOT output directory, SLURM_ARRAY_JOB_ID and SLURM_ARRAY_TASK_ID (zero-based), PYRITE_MC_BACKEND=cuda PYRITE_FP64=1 PYRITE_MC_TRANSPORT_PRECISION=fp64 PYRITE_BREM_FP64_FUSED=fp64 | Arm JSON and family NPY files |
| `detector_cone_stage3_1533.py` | Local CPU, seconds | Archived Stage 3 JSON and chunked analog JSONL | Descriptive audit JSON |
| `detector_cone_conditional_1533.py` | Remote CUDA FP64. Use `PYRITE_MC_BACKEND=cuda PYRITE_FP64=1 PYRITE_BREM_FP64_FUSED=fp64 pixi run --locked -e runtime-nvidia python checks/detector_cone_conditional_1533.py OUTPUT --draws 256 --repeats 12` in a pinned deployment. | Verified catalog and tables | Per-state JSON with converged entry quadrature, paired 90% ratio intervals, brem ESS, max share and VOV |
| `detector_cone_screen_2117.py` | Remote CUDA FP64, four paired 32-root seeds and one 2048-root stress case, plus replays | Pinned runtime-nvidia and catalog, PYRITE_MC_BACKEND=cuda PYRITE_FP64=1 | JSONL with per-root counts and transport wall times |
| `hard_brem_suffix_1902.py` | RTX 5080, one analog block and four replay launches per block | Pinned catalog and CUDA FP64 | Engineering screen (no gate) |
| `detector_escape_gate_1902.py` | RTX 5080, three timed fixed-primary arms after warm-up | Pinned catalog and CUDA FP64 | Engineering screen (no gate) |
| `hard_brem_admission_2087.py` | Local CPU, seconds, no transport | `pixi run --locked python checks/hard_brem_admission_2087.py ARCHIVE` for tier A (25757). Add `--tier B` for 28076. Use the parent of the three task directories, with `sacct.txt` for tier B. | JSON admission result with per-band errors, tail gates and through-write cost. Missing or corrupt evidence aborts replay. |
| `hard_brem_math_2087.py` | Remote RTX 5080, 4 seeds × 2 modes × 4,096 roots plus warm-up and profile. The optional diagnostics use four variants per seed. | On a pinned CUDA FP64 deployment use `pixi run --as-is -e runtime-nvidia python checks/hard_brem_math_2087.py OUTPUT --scorer ARCHIVE/tier-a/score_root_spectra.py`. Add `--diagnostics` for the compound band kernel’s `--use_fast_math` flag and blocks of 1,024 and 2,048 roots. Omit `--scorer` for local replay. | Warm through-write comparisons, per-band timings, dispatch counters and a separate device profile. Fixed work only. |
| `weighted_descendant_cost_1571.py` | Remote CPU capture and CPU or GPU replay of four arms × (1 warm + reps) spectrum phases | Pinned catalog/tables and a trusted private capture pickle | Measurement record (no gate) |
| `weighted_mosaic_1638.py` | Remote CPU or GPU, four adaptive runs of up to 20,000 primaries per seed | Pinned catalog and tables, FP64. Run `pixi run --locked python -m checks.weighted_mosaic_1638 --energy-keV 30 --seed 163800 --out REPORT.json` once per seed and backend at 30 or 300 keV. | JSON measurement. Route mismatches fail. Statistics-limited runs remain in the report. |
| `transport_core_parity_1618.py` | Remote CPU; seeds × 2 cores transport-only tasks (2 MeV h-BN 1 mm, 1536 primaries: 4 s lockstep, 9 s per-electron, ≤2.2 GB); `--brem-stride 60` adds ~50 s and `--characteristic` ~10 s single-threaded, ~4.5 GB peak | Pinned catalog/tables | Measurement record (no gate) |
| `cxr_representation_944_945.py` | Remote GPU capture/replay or CPU reference; workload-dependent, exact references cost lines × edges | Saved #944 flush captures or pinned catalog/tables; bounded GPU allocation | Measurement record (no gate); report reference refinement and shape errors |
| `defaults_spectral_gate_642.py` | Remote GPU only; unmeasured bounded 64-primary pilot per arm | Pinned catalog/tables; trusted private trajectory pickle; 0.5–10 keV band, four scoring calls per grid; enforce batch time/memory limits | Diagnostic, not an accuracy gate |
| `inelastic_cutoff_flights_1208.py` | Remote GPU; one transport plus two scoring passes per arm and seed (minutes at 8192 histories) | Pinned catalog/tables | Diagnostic, not an accuracy gate |
| `density_propagate_benchmark.py` | CPU solver; ~10 s for the default bands at 4 BLAS threads; `--backend cuda` needs a CUDA host (#1125) | Packaged physics/catalog data; CuPy for `--backend cuda` | Measurement record (no gate) |
| `transition_radiation_cpu_benchmark.py` | Local CPU; 4,096 histories × 1, 8, or 32 crossings, 192 pairs; a few minutes for the NumPy arm | Bilayer test fixture and a fixed RNG seed | Measurement record (no gate) |
| `detector_solid_angle_check.py` | Remote CPU, 37.39 / 11.94 / 10.78 s with separate chip quadrature (job 26220) | Pinned tables/catalog and Eagle XO QE table | Integration, centroid, half-height span, analytic aperture width and CCD response gates below |
| `elsepa_line_sensitivity.py` | King CUDA, 35.40 s | `--quick` restricted to Si and HOPG. MoS₂ needs the sulfur table. | Diagnostic |
| `elsepa_interpolation_moments.py` | Remote CPU; 29.3 s in the 2026-11-02 audit | Both pinned ELSEPA releases installed; one process, no transport | Diagnostic |
| `elsepa_grid_convergence_1426.py` | Local CPU; 15 s, one process, no transport | Installed production Si/W ELSEPA tables; #1041 raw evidence archive (`~/dev/pyrite-benches/issue-1041.tar.gz`, `SHA256SUMS.all`) | Diagnostic |
| `elsepa_interp_pair_1426.py` | Local CPU reduction, seconds; the paired scores come from a remote CUDA job (hours) | Per-primary `.npz` scores of the #1426 paired job | Diagnostic |
| `elsepa_statistical/` | Remote CUDA only for transport benchmarks; workload dependent | #821 tables/catalog; bounded GPU allocation, matched warmups and at least three seeds | Diagnostic |
| `energy_loss_straggling_observables.py` | Queen CPU, 15.30 s | `--quick` | Diagnostic |
| `energy_step_convergence_matrix.py` | Queen CPU, 45.24 / 2.59 / 2.12 s | `--quick` (A and B), then `--quick --part c` and `--quick --part d` | Diagnostic. Grazing control unavailable on this grid |
| `feranchuk_check_script.py` | Queen CPU, 5.00 s | LiF (200) at 3.89 keV and Eq. (22) inputs | Diagnostic. Reports a correction factor |
| `feranchuk_vs_zhai_check.py` | Queen CPU, 19.92 + 6.57 s | Fresh Zhai model at 16/16 histories, then `--ne 16 --ne-brem 16` using that cache | Diagnostic. Distinct reflection sets and validity ranges |
| `andersen1983_interband.py` | Local CPU; about 2 min | Packaged physics data plus Andersen's transcribed Ni vibration amplitudes (temporary thermal table) | Diagnostic |
| `w_transport_tails` | Remote CPU transport and capped offline reduction | Frozen W geometry, Geant4 11.4.2 and released PyRITE transport tables | Diagnostic |
| `kephart_occupation.py` | Remote CPU solver, 3–9.5 h per production group (array 15397) | Six cases and the detector observable below | Forward solve is diagnostic. `--check-production` gates the six calibrated cases. `--refit` gates legacy data only. |
| `planar_fiber_study.py` | Remote CPU, 346 s summed for the absorbing arm | [Array 10928](../docs/validation/check-records/planar_fiber_runs/README.md), `si110_17`, 2,000 incidents per arm, 300 eV margin | Diagnostic. Pair the return deficit and occupations with the full-window reference. |
| `planar_fiber_budget.py` | Remote CPU, 94,568 s summed over seven arms | [Archived budget](../docs/validation/check-records/planar_fiber_runs/budget/report-si110_54.json), 40 matched chunks of 100 incidents per arm | Diagnostic. Keep the joint source budget separate from each component. |
| `planar_fiber_spectrum.py` | Remote CPU, 2,794 s summed for the control | [Archived demo](../docs/validation/check-records/planar_fiber_runs/spectrum/report-demo_17.json), 4,000 incidents, three thicknesses | Diagnostic. Compare the two-time and secular spectra at matching thicknesses. |
| `planar_line_anchors.py` | Remote CPU solver; ~1-10 min per case on a loaded laptop | Packaged physics/catalog data; transcribed sources in `tests/data/channeling/` | Diagnostic |
| `kinematic_validity_check.py` | Queen CPU, 9.37 s | Default presets | Diagnostic warnings |
| `line_setup_support_286.py` | King CUDA, 3.17 s | NVIDIA, bundled scattering factors and an explicit `--output` path | Review. Assert identical arrays on both grids and check the case and finite-root counts below. |
| `line_window_backend_agreement.py` | King, 26.41 s transport + 42.35 / 24.78 / 26.05 s CPU64 / CUDA32 / CUDA64 | Frozen HOPG reflections, 30 keV, eight histories, 10 µm (job 28185) | Gate on relative integrated line yield. Review shapes separately. |
| `longitudinal_coherence_regimes.py` | CPU analytic/table, 8.86 s (job 28089) | Packaged physics/catalog data | Gate |
| `mosaic_mc_check.py` | Remote CPU; 12.95 s (one sample) | Pinned tables/catalog and case inputs; convergence grids/ensembles may be expensive | Gate (explicit mode where applicable) |
| `multilayer_check.py` | Queen CPU, 27.48 s | Default 30 keV MoSe₂/SiO₂, uncoupled scoring, both exit faces and live substrate comparison | Gate on matched attenuation, front/back yields and backscatter. Ordinary slab interpolation is diagnostic |
| `multilayer_slice3_check.py` | Remote CPU transport; 36.71 s (one sample) | Pinned tables/catalog and case inputs; convergence grids/ensembles may be expensive | Gate (explicit mode where applicable) |
| `multilayer_validation_check.py` | Remote CPU transport; 10.21 s (one sample) | Pinned tables/catalog and case inputs; convergence grids/ensembles may be expensive | Gate (explicit mode where applicable) |
| `optical_response_cuda.py` | King CUDA, 4.22 s | NVIDIA, pinned Au response | Gate. Exact upload, all six refusals and planar transition radiation. |
| `optical_stack_cuda.py` | King CUDA, 13.02 s | NVIDIA and a clean revision stamp | Gate on CPU/CUDA complex amplitudes and responses. Timings are diagnostic. |
| `optical_transition_cuda.py` | King CUDA, 4.44 s | NVIDIA, pinned multilayer optical responses | Gate on per-history fields and yields for both faces and bunch laws. |
| `quantum_decoherence_budget.py` | Remote CPU; 1.51 s (one sample) | Packaged physics/catalog data; source and shell comparisons additionally need pinned reference/released tables | Gate (explicit mode where applicable) |
| `radiation_error_estimator_calibration.py` | Queen CPU, 79.36 s | Six slabs of 2,000 histories each, seed 7 | Diagnostic. Compares entrance and midpoint spectra on identical flights |
| `recoil_in_crystal_527.py` | CPU, 21.78 / 5.83 / 2.14 s (job 25722) | `tests/data/recoil/huang-2023-table-s4.json` and catalog | Gate on the measured defect and ≤0.6 eV per correction and in sum for all 13 rows at both detector azimuths. See below. |
| `sb85_eta_small_kappa_fit.py` | Queen CPU, 6.54 s | Default fit | Diagnostic |
| `segment_escape_split_ladder.py` | King CUDA, 136.99 s | `--quick`, frozen Mott and ELSEPA, k = 1, 8, 32 | Diagnostic |
| `shell_ionization_comparison.py` | Remote CPU table; 51.69 s (one warm sample) | Packaged physics/catalog data; source and shell comparisons additionally need pinned reference/released tables | Gate (explicit mode where applicable) |
| `shell_secondary_transport_observables.py` | Remote CPU ensemble; 18 min 26 s, 1.7 GB RSS (one sample, full) | Pinned tables/catalog and case inputs; convergence grids/ensembles may be expensive | Gate (explicit mode where applicable) |
| `shell_soft_hard_transport_observables.py` | Queen CPU, 34.54 s | `--quick` | Diagnostic |
| `sinc_bin_integration.py` | King, 5.93 s transport + 13.00 s CPU64. CUDA32 stopped after 12.03 s. | Frozen HOPG reflections, 300 keV, eight histories, 1 µm (jobs 28185/28186) | Review. Default CUDA bin means contained negative bins at both precisions. Keep the pair control separate. |
| `soft_deflection_line_sensitivity.py` | King CUDA, 51.80 s | `--quick`, Si with Mott tables and 50 eV shell cutoff | Diagnostic |
| `soft_inelastic_deflection.py` | Queen CPU, 10.07 s | `--output PATH` with the screened Rutherford fallback when SRD 64 is absent | Diagnostic |
| `substep_invariance.py` | Queen CPU, 28.95 s | `--quick` | Diagnostic |
| `transition_radiation_omission.py` | Remote CPU transport, 52.15 s (job 28089) | Pinned tables/catalog and case inputs | Gate |
| `xray_cherenkov_588.py` | Local CPU, 92 s and 340 MiB peak RSS with `--refine` | Fig. 11 digitization and pinned CXRO/EPDL97 tables (`--download` once) | Diagnostic only, no calibration gate |
| `xray_cherenkov_knulst.py` | Local CPU, 15 s and 196 MiB peak RSS with `--download --refine` | Article Figs. 2b and 4, thesis Fig. 4.6, hash-pinned DABAX Henke and CXRO Si (`--download` once), native Chantler factors | Research diagnostic only, no absolute calibration gate |
| `transport_core_goldens.py` | Remote CPU, 20.65 s capture and 2.39 s warm check (job 26601) | Reviewed pre-collapse goldens and the matching user-supplied carbon SRD 64 table | Exact comparison in `check` only. The historical set fails on current code. |
| `transverse_recoil_527.py` | Queen CPU, 18.99 s | 64 histories | Review. Only the classical reference and 5 MeV heights have thresholds |
| `shi_2024_matrix_elements_1103.py` | CPU analytic/table; ~10 s | Packaged physics/catalog data and `tests/data/recoil/shi-2024-fig2.json` | Gate (exit 1 on attribution or classical-limit failure) |
| `quantum_cb_elements_1134.py` | CPU analytic/table; ~20 s | Packaged physics/catalog data and `tests/data/recoil/huang-2023-table-s4.json` | Gate (exit 1 on closed-form, classical-limit or size failure) |
| `digitize_shi_2024_fig2_1103.py` | CPU raster; ~2–5 min | Publisher PDF (not redistributed); pymupdf, scikit-image | Diagnostic |
| `shaped_electron_1102.py` | CPU analytic/table; ~25–45 s | Packaged physics only (no catalog tables) | Diagnostic |
| `strain_ensemble_1058.py` | CPU solver; analytic parts ~5 s (`--skip-planar`), planar cases a few minutes each | Packaged physics/catalog data | Diagnostic |
| `strained_superlattice_1342.py` | CPU, 12 single-thread workers: ~1 min for `--part all`; `levels` and `rocking` take seconds | Packaged physics data | Diagnostic |
| `planar_exit_out_of_plane.py` | `pyrite remote` GPU (CuPy) or CPU; 128 cells ≈ 1.5–3 min per arm on RTX 5080, 32 cells ≈ 80 s local CPU (4 workers, ~370 MB) | Packaged physics only (no catalog tables) | Diagnostic |
| `xraylib_cascade_oracle.py` | Remote CPU oracle; 1.46 s (one sample) | Optional xraylib installation; packaged EADL cascade data | Gate (explicit mode where applicable) |
| `relaxation_references.py` | Local CPU, 1.8 s and 265 MiB peak RSS (one sample with both ionization models) | Pinned external PenRed and POLEN files, installed EEDL and EADL, optional Bote–Salvat | Report only, no agreement gate |
| `plotly_browser_bench_622.py` | Local; about 10 min for the default matrix in two browsers | `browser` dependency group (`selenium`), `geckodriver` and Chrome/Chromium on PATH; a GPU for representative WebGL | Measurement record (no gate) |
| `plotly_map_pilot_622.py` | Local; about 4 min per browser at 25 x 25 (marimo app + headless Firefox/Chrome) | `browser` dependency group (`selenium`), `geckodriver` and Chrome/Chromium on PATH; no catalog tables | UI gate record; per-step pass/fail, no physics verdict |

### Candidate comparisons outside the scheduled CPU recipes

Queen job 28130 used CPU FP64, reproducible math and one thread per
process at `42c8cc654`. The table reports elapsed seconds for the named
modes, including process startup. Three numbers indicate successive
processes with the same JIT cache. Other timings are single samples.
Several low-level transports used their uncoupled fallback. Those timings
do not qualify the coupled model. The cross-reflection and energy-step
checks stopped on invalid inputs. The endpoint calibration exited zero
but left the scored energy unchanged and included a dark line comparison.
Discard all three results.

Queen job 28141 at `935f3d0c4` repeated the corrected comparisons with
the same precision, math and thread settings. All 186 pinned inputs
verified. Each script had a fresh cache for its first invocation. The
times above include startup and up to five concurrent single-threaded
processes. These are sizing measurements for the stated inputs only.

King job 28142 used CUDA FP64 and the archived C and Si Mott tables
at the same revision. The three `--quick` comparisons below used seeds
1 and 2, 300 histories per seed, four families, 30° tilt and uncoupled
radiation. Each process had its own Numba and PyRITE caches. The two
seeds are insufficient to calibrate statistical acceptance limits.

- **Split ladder.** For 100 keV HOPG at 20,000 Å, split each frozen
  flight into 1, 8 and 32 collinear pieces after clipping. Compare each
  seed to its own unsplit control under both elastic models. Require
  finite, positive C K and continuum totals. The maximum deviations of
  their mean ratios from unity were 2.3e-16 and 3.2e-9 respectively.
  Track the line yields with and without attenuation separately. The
  transparent second peak moved by up to 5.1%, so a line difference
  cannot be attributed to escape alone.
- **Soft deflection.** For Si at 30 and 100 keV, 1,000 and 10,000 Å,
  use a common line axis and peak windows from the unperturbed mean.
  Compare each per-row and per-vertex perturbation at 1× and 4× with
  its own baseline. Report paired changes and standard errors for total
  yield, peak areas, centroids and RMS widths. These are perturbations
  of the same Mott histories, not independent scattering models.
- **Elastic sensitivity.** At both energies, 1,000 and 20,000 Å,
  compare independent Mott and ELSEPA samples on a common axis. Check
  line, characteristic, continuum and endpoint statistics separately.
  The Si and HOPG line totals changed by −1.78% to +1.02%. A zero
  baseline or standard error leaves the relative change or z score
  undefined. Do not count those rows as agreement. Job 28142 set
  `MATERIALS=("silicon", "hopg")` before calling `main()`. It gives
  no result for MoS₂.

- **Collision statistics and substeps.** Job 28130 used 250 histories
  per seed and four seeds for `collision_statistics_refinement.py --quick`.
  Pair each step limit with 5e-4 by seed. Compare counts, path lengths,
  retained energy, transit time and terminal fractions with their paired
  standard errors. The two paths can separate after a collision.
  For `substep_invariance.py --quick`, hold the physical flights fixed
  (40 histories, seed 7) and compare each reduction's L1 and peak errors
  with its own 2e-4 result. Check grouped against ungrouped lines on
  the same rows to detect spurious emission from splitting.
- **Energy loss and deflection.** For Urban straggling, pair the on and
  off settings by seed (7, 101 and 2024 in the pilot). Compare range,
  the clock contribution to phase at 1 keV, terminal fractions,
  continuum and the coherent line at zero bunch offsets. Estimate
  uncertainties across independent seeds. For the shell comparison,
  at each material and energy compare energy closure, hard counts and
  terminal statistics across cutoffs, continuous stopping with and
  without straggling, and the 50 eV control with soft straggling off.
  The pilot used seeds 11 and 23. For the angular audit verify
  the integrated close-collision cross section against `shell_gos`,
  then report soft and hard angular rates relative to the named elastic
  model. A screened Rutherford run cannot qualify a Mott comparison.
- **Transverse coherence.** Separate Fresnel phase, seed dependence of
  the single-direction peak and convergence of the face integral. The
  quick run uses 80 electrons, four seeds and side counts 1, 3 and 5
  against 7. For a full comparison use 300, eight seeds and side counts
  through 9 against 11. Compare relative L1 and seed-averaged coherent
  enhancement by spot size. A single speckle cannot set a tolerance.
- **Kinematic warnings and the SB85 fit.** At 119° inspect photon
  diffraction, electron perturbations over both elastic and absorption
  lengths, electron extinction and recoil separately for each preset.
  Do not pool the warnings into a pass. For the small-`k/T` fit compare
  the refitted scale and power with all 18 stored rows. Review the
  Table 4 mean residual at every energy and the constraint at `k/T = 0.05` from
  2 MeV up. At lower energies hold the power at one.
- **Planar overflow.** For transfer orders 32 and 64 retain the
  outside flux, unresolved weight and in-band gain shift at full depth.
  Each order must close before interpreting a conditional angular
  distribution. Neither default order closed.
  Never normalize away the missing probability.

- **Cross-reflection coherence.** Compare the four basal intensities
  (±002, ±004) with the joint calculation. Require live forward harmonics
  and maximum absolute error below 1e-10 of peak in FP64. With
  `--electrons 200` the two 30 keV cases used 200 histories each and the
  100 keV case used five. The largest residual was 1.26e-16 of peak.
  Both invocations emitted an invalid-divide warning on 30 keV HOPG.
  All scored arrays passed the finite checks. Additivity alone gives
  no acceptance bound on the omitted interference.
- **Energy steps and radiation estimators.** Keep physical flights fixed
  when changing the radiation quadrature. Compare the energy ladders
  against the finest reference separately from the exit statistics.
  For pure splitting, the largest relative L1 difference at 119° was
  1.43e-13. All three grazing spectra were dark, so they give no
  convergence result. For the estimator, compare positive, finite
  entrance and midpoint yields using `E_repr_keV` for each flight.
  Require a response on lossy slabs. Recalibration of the historical
  warning thresholds needs a separate review.
- **Multilayer geometry.** For each face compare an explicit 50 nm
  MoSe₂ film with the slab using the same attenuation coefficients.
  Maximum relative bin error must be below 1e-9 (observed 4.1e-16).
  The ordinary slab uses interpolated attenuation and differed by up
  to 1.35e-6. Adding 0.5 mm of SiO₂ to the fixed tracks must preserve
  both front yields to 1e-9 and reduce both back ratios below 0.9999.
  In a separate live run require increases in backscatter, line yield
  and bremsstrahlung. This does not bound the interpolation error.
- **Feranchuk comparisons.** Record the raw LiF (200) flux against
  510 photons/s before applying any factor. The required multiplier
  was 0.0171. For HOPG compare the 29 nm and 1 mm targets separately.
  The analytic (002) line and the full fiber window include different
  reflections. The bulk slab is outside the thin-film approximation.
  Neither comparison supplies a numerical agreement gate.

- **Coherent omission.** With `--phase-policy --physical-electrons 120`
  compare the paired full and masked spectra. Require finite values and
  positive integrated yields. In each bin the absolute change must be at
  most `1e-4 * floor + 100 * eps * max(abs(full))`. A rejected optimization
  must reproduce the full result exactly. The internal comparison checks
  the last pair. Before scheduling, check every timed pair and its floor
  and pin the physical ensemble. Speed alone cannot establish the bound.
- **Excluded dispersion.** Give each `--case anchor` run a new output path
  without a sibling `.transport.pkl`. Require `state=done`, the requested
  case, grid, reflection set and every expected excluded side. The current
  10–30,000 eV anchor had four active upper sides (002 through 008) and
  four dark partners. Require finite, positive reference areas and bounds,
  nonempty side samples and `0 <= measured_eV <= bound_eV` on each side.
  All three fresh passes gave the same four ratios, at most 0.412. An
  empty side inventory would make that comparison meaningless.
- **Line roots and optical parity.** On King, job 28184 at `547bf7016`
  ran each script in a separate NVIDIA process, with all 186 inputs
  verified. For `line_setup_support_286.py`, require a complete set of 48
  distinct combinations of material, Henke switch, dtype, starting range
  and gradient. The bounded and original arrays must agree exactly,
  including NaN locations. Here 24 cases reduced the grid and 36 had
  finite roots, covering HOPG and MoS₂ at both precisions.

  For the optical checks use FP64 and require finite, nonzero reference
  peaks. The 513-node Au upload was exact and all six unsupported requests
  failed as expected. Compare the planar response with `rtol=1e-10` and
  `atol=1e-12 * peak`. At 20, 300 and 2,000 layers the largest absolute
  amplitude or response difference divided by its reference peak was
  6.95e-13 (limit 1e-10). For 257 histories and 97 energies check both
  faces, array and fused fields and powers, and self, pair and total
  yields for the weighted and Gaussian bunches. All 24 comparisons
  passed at `rtol=1e-9` and `atol=1e-11 * peak`.
- **Line windows and bin means.** Use one trusted `transport` payload per
  case. Run `evaluate` once each for CPU FP64, CUDA mixed and CUDA FP64
  in separate processes with reproducible math. Check backend, dtype,
  payload SHA-256, segment fingerprint where recorded and grid equality.
  The two King pilots at `547bf7016` used HOPG, eight seed-0 primaries,
  5° tilt, 95° azimuth, 38 frozen reflections and `PYRITE_MC_CXR_CHUNK=8`.
  Neither replaces the 200-history, 1 mm comparisons.

  At 30 keV, `--thickness 100000` (Å), job 28185 scored 1,659 segments
  on 131,279 windowed nodes. Both CUDA yields passed `compare --rtol 1e-3`
  against CPU FP64. The largest relative yield difference was 1.83e-6,
  while the largest reported relative bin difference was 0.00302.
  The yield gate does not bound individual bins.

  At 300 keV, `--thickness 10000` (Å), require both node and bin-mean
  rows for the 3 eV, 0.375 eV, reference and two-sample windowed grids.
  Check `yield --rtol 1e-3` against each backend's own finite-band node
  reference, then `agree --rtol 1e-5` against CPU FP64. Both gates apply
  to bin-mean yields. Job 28185 stopped at the first CUDA mixed bin-mean
  comparison. Job 28186 replayed the same 27 segments. On the 0.375 eV
  grid, 2,155 mixed and 2,186 FP64 bins were negative. The integrated
  negative mass was below 4.30e-9 of the CPU yield. The default Fourier
  and segmented reductions fail the nonnegative-density requirement.
  Keep those results separate from `evaluate --bin-reduction pairs`,
  which uses dense host and near/far device sums for the bin means.
  Job 28187 at `e9a02bb70` matched the segment fingerprint, all four
  grids and 38 reflections from 28185. The pair control passed both
  gates. Relative bin-mean yield errors stayed below 4.56e-6 against
  each backend's own reference and 1.34e-7 against CPU FP64. Transport
  took 25.56 s. CPU FP64, CUDA mixed and CUDA FP64 evaluations took
  18.99, 9.02 and 5.26 s. This leaves the default failure open.
- **Physical bunch population.** On CUDA FP64, run
  `coherent_physical_population_remote.py --mode ladder --energy KEV --out PATH`
  separately at 30 and 60 keV. Verify the aligned 2, 3 and 7 sample limits for
  12 physical electrons, the signed two-electron cosine and warning
  [controls](../docs/validation/radiation-physics/coherent-physical-bunch-population.md#sampling-diagnostics),
  and refusal of a single sample or nonfinite power. Job 28142 stopped
  after 12.36 s on the obsolete pre-#462 negative-pair expectation.
  Require `state=done`, active coherent windows, increasing node counts
  and positive finite reference yield, centroid and FWHM. Use the full
  band for yield and centroid, the most prominent line for FWHM. Both
  automatic and finer grids must agree within `1e-3` relative on each
  quantity. Exit 75 means more rungs remain.

  On King at `288d81900`, job 28176 passed the signed controls but
  exhausted device memory on the first grid. With `PYRITE_MC_CXR_CHUNK=1`,
  job 28177 replayed all 9,377 saved segments at 30 keV. Job 28180 ran
  60 keV from scratch (17,360 segments). The 40-history, 1 pC, 100 fs
  ladders passed all six comparisons each, with maximum relative errors
  of 5.41e-6 and 5.19e-7 against 5,856,256 and 28,244,970 uniform nodes.
  These are grid checks on fixed tracks. Job 28179 also completed the
  200-history, 1 as smoke run at 60 keV, which has no convergence verdict.
- **Transverse recoil.** The 64-history invocation checks classical peak
  positions within 2 eV and 5 MeV heights within 15% of the reference.
  Part 2 reports the recoil response without an acceptance interval.
  A scheduled recoil verdict would need an independent comparison for
  that response as well.

- **Detector response.** Run `PYRITE_MC_BACKEND=cpu PYRITE_MATH=reproducible pixi run --as-is -e py314 python checks/detector_solid_angle_check.py`.
  Use the same 300 seed-7 tracks at 25 keV with uncoupled radiative scoring
  for all HOPG scores. Check the central ray and both 5×5 spectra (20 mm
  at 30 mm and 14 mm at 400 mm) on the 1 eV grid from 700 to 1199 eV.
  Set their solid angles to 0.066 and 0.00095 sr respectively.
  The reference reconstructs the chip midpoints and normalizes their
  [projected-area weights](../docs/validation/detectors/planar-face-solid-angle.md)
  to the specified solid angle. It shares the tracks and single-ray
  scorer with the integrated spectrum.

  Each bin must agree within δ = 1e-9 times the reference peak. A bin
  more than 1.5δ from half maximum cannot cross it, since the bin can
  move by δ and the threshold by δ/2. The outermost definite and possible
  half-height bins bound the intrinsic span. For reference centroid C,
  trapezoid weights w and reference area A, the centroid error is bounded
  by `δ Σ w |E − C| / (A − δ Σ w)`. Add the two centroid error bounds
  for a shift relative to the central ray. These bounds test integration
  and reporting. Physical shift and width calibration still requires
  independent line data for both apertures. The
  [Zhai Figure 3b fixture](../docs/validation/literature-ref/external-bremsstrahlung-comparison.md)
  contains a detector-broadened spectrum at 0.066 sr. It cannot supply
  the intrinsic central, wide and small profiles needed for that comparison.
  The four experimental workbooks in the
  [DR-NTU deposit, v1.1](https://doi.org/10.21979/N9/WZAMZ0) vary beam
  energy (Figures 1c–d) or sample thickness (Figures 3a–b). Neither the
  measurements nor the theory tables give profiles for both chips.
  [Zhai SI](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-025-66063-6/MediaObjects/41467_2025_66063_MOESM1_ESM.pdf)
  reports a 16.6° aperture and 9.5°/40° sample orientation for the 1 mm
  HOPG measurement. This diagnostic uses zero tilt with 36.87° and 2.005°
  apertures. The scalar EDS width cannot recover the missing angular intensities.

  [The synthetic operator test](../tests/checks/test_detector_solid_angle_check.py)
  isolates geometry with equal-area Gaussian rays of standard deviation 5 eV.
  For each face midpoint `(x, y)` at distance `D`, let `r² = D² + x² + y²`,
  `z = (D cos θ − x sin θ) / r`, `θ = 119°` and weight `w = D / r³`.
  The ray center in eV is `p = 1000 (1 − 0.3 cos θ) / (1 − 0.3 z)`.
  The weighted mean of `p` gives the center. Adding 25 eV² to the weighted
  variance of `p` gives the total variance. The nearest grid edge is more
  than 18 standard deviations from any center. Sampling at 1 eV and FP64
  rounding leave ample margin for the 1e-9 eV moment check. Direct evaluation
  of the mixture at integer energies gives outer spans of 10, 129 and 12 eV
  with 1, 5 and 1 intervals, respectively. This tests angular integration
  independently of the single-ray physics. It cannot qualify the HOPG recipe.
  The [independent full-support calculation](../docs/validation/detectors/detector-line-broadening.md#fixed-track-detector-regression)
  starts from the same 300 histories and material tables. It evaluates the
  transition currents and every sinc² kernel directly. Job 28087 matched
  all 50 full-support rays by direction to within 4.0e-13 of peak. Including
  the automatic tail allowance gives a 0.01 eV gate on each signed shift
  from +2.401699270 eV (wide) and +0.060666574 eV (small). Require the
  spans and interval counts below exactly. Transport accuracy, angular
  convergence and physical calibration each need separate evidence.

  Job 26220 at `f6bd9809fb8d` produced three identical reports and a
  matching snapshot run. The wide and small chips shifted the centroid
  by +2.401699 and +0.060666 eV relative to the central ray. Replaying
  the 50 saved single-ray spectra gave numerical error bounds of
  2.47e-6 and 3.32e-6 eV on these shifts. The outer half-height spans
  were unambiguous at 7 eV (central), 140 eV (wide) and 11 eV (small).
  The central, wide and small profiles have 2, 6 and 1 intervals at or
  above half maximum. The wide profile extends
  from 888 to 1028 eV overall. The interval containing the peak runs
  from 891 to 950 eV. The 140 eV span includes the gaps. The analytic
  111.904 eV aperture term alone cannot bound this span. These values
  describe this seed and grid only.

  Compare the analytic widths with [Zhai Eq. (14)](../docs/validation/detectors/detector-line-broadening.md)
  at both spans and check the zero-span and zero-speed limits. Compare
  [Eagle XO](../docs/validation/detectors/detector-eaglexo.md) geometry and
  unit spectral-angular input through both coatings against the 27.6 mm
  square at 400 mm and the packaged QE ordinates. The deterministic
  comparisons use 1e-12 relative tolerance for floating-point roundoff.
  This does not verify digitization against the manufacturer’s datasheet.
- **Huang recoil.** Run `pixi run --as-is -e py314 python checks/recoil_in_crystal_527.py`
  with the [Table S4 fixture and correction budget](../docs/validation/radiation-physics/line-recoil-in-crystal.md).
  At the pinned detector azimuth of 0°, the mean measured defect must agree
  with the straight exact root within two combined standard uncertainties
  and exclude zero by more than ten. For each row at 0° and 180°, bound the
  absolute change in `2 E2 − E4` from the mean inner potential, photon
  refraction and entrance bend, and their summed change, by 0.6 eV.
  The single-azimuth Bloch shift remains illustrative. Job 25722 on
  `6c714245c6c5` produced three identical reports in fresh CPU processes
  (peak 240,268 KiB per process). The largest individual and summed changes
  were 0.584004 and 0.581385 eV at 14.5 keV in graphite, azimuth 180°.
- **Axial Si emission.** For the [source and angular comparisons](../docs/research/physics/axial-material-source-992.md),
  retain the seed, matched incident ranges, thickness and photon grid
  within each comparison. The archived times above sum the chunk timers
  and exclude setup and merging. For angular maps use the 7.5 Å step,
  θγ ≤ 2 and 16 azimuths. For the Andersen replay write each of the 18
  `andersen_1982.arms` entries' `merged` objects from the
  [archive](../docs/validation/check-records/axial-source/fiber-source-992-remote.json)
  to its own file. Pass the files to `axial_fiber_andersen.py` in record
  order and check against the corresponding `comparison` objects. Queen
  job 28182 reproduced all 34 resolved energies within 0.0044 eV of the
  rounded values and the same eight unresolved entries. Use the 300 eV
  smearing for peak positions and the unsmeared Eq. (35) fit for widths.
  Widths remain 14–24% below measurement. Exclude the blended 0.15°
  area from the single-line comparison.
- **Axial escape and depth.** At each fixed window and cut compare
  absorbing and full (`P=R`) exposures on paired incidents. The
  [return deficit](../docs/research/physics/axial-escape-instrument.md)
  at 3 µm rose from 1.37 ± 0.20% to 2.51 ± 0.22% as the window grew
  from 6 to 8. Keep this convergence test separate from closure.
  To reproduce [the depth budget](../docs/research/physics/axial-depth-calibration-993.md)
  use seven arms of 200 × 100 incidents per case, matched control and
  all-on fate records and all three checkpoints. The archived final
  95% upper bounds for A, B and C were 3.97%, 9.71% and 49.0%.

  For timing only, Queen job 28183 at `288d81900` used ten 100-incident
  chunks per arm and only the 3,000 Å checkpoint of case B. The old
  93.59 eV target fell below the current 94.09 eV floor in job 28182.
  Recomputing the one- and two-span cuts from the current potential
  extrema gave 94.09 and 179.89 eV. Keep the 10 eV matching window.
  The pilot took 957 s with five concurrent processes, including 0.13 s
  to merge control fates and 0.09 s to extract the all-on events. Its
  99.8% upper bound cannot qualify the full budget.
- **Si frozen phonons.** Use the [Si oracle budget](../docs/validation/channeling/cr-density-matrix-split-operator-abtem.md)
  of 0.004 absolute for bands 0–3. Job 25535 on `0cb4164c2436` took
  165–170 minutes per configuration on the lab CPU partition. Save each
  configuration separately so a timeout costs at most one capture. Set
  `PYRITE_SOURCE_REVISION` to the pinned deployment SHA for both steps.
  Run `pixi run --as-is -e py314 python checks/abtem_channeling_oracle.py run --independent-atom --axis-index 11 --sampling 0.0125 --seed 504 --configs "$i" "$((i+1))" --out "cfg-$i.npz"`
  for each index 0–15 with the remaining Si(110) defaults, then
  `pixi run --as-is -e py314 python checks/abtem_channeling_oracle.py compare cfg-{0..15}.npz --require-configs 16 --bands 4 --dz 25 --tolerance 0.004 --out si.json`
  in Bash. Check the report for the pinned geometry, four separate bands
  and depths through 10,000 Å. The strict mode requires each index once,
  matching revisions and finite populations on the full configured grid.
  Require `bonding_charge: false` for this recipe. The flag selects
  independent atoms for both the Bloch projection and the solver, matching
  abTEM's Lobato potential. Earlier captures without indices or an explicit
  potential are diagnostic only. Repeat the capture because stored
  populations cannot be projected onto a different basis.
  Check for `precision: float64` in each capture. The earlier float32
  runs drift differently on CPU and GPU. Job 26055 at `c1e473247a36`
  used `--device gpu` with the default float64 precision. The maximum
  absolute differences were 0.00248 for configurations 0–7 and 0.00283
  for 0–15. See
  [reruns and precision](../docs/validation/channeling/cr-density-matrix-split-operator-abtem.md#reruns-and-precision).
  The full GPU job took 2 h 42 min (601–608 s per capture on the RTX 5080).
  This remains a manual comparison. The `nvidia` environment lacks abTEM,
  so GPU runs need a pinned overlay.
- **Kephart occupation lengths.** The [channeling ledger](../docs/validation/ledger-channeling.md)
  distinguishes the 300 eV replay from the current 4.125 ψ_c cutoff. Job
  22262 on `51a94de61` took 8.35, 4.00 and 4.01 s for the four stored files
  with `--refit` and `--tolerance 0.20`. Si(100) at 54.5 MeV gave 1.351 times
  the reference. The historical 40% exception applies only to that replay.
  For the current cutoff run `checks/kephart_occupation.py --margins --critical-angle-multiples 4.125 --orders 64 --cells 32 --dz 15.625 --out current.json`
  on the lab CPU partition. Require exactly one result for each of the six
  cases and a finite `detector_ratio.bound` within 20% of unity in every case.
  The forward command writes results even when that comparison fails.
  Set `PYRITE_SOURCE_REVISION` to the full pinned SHA before the solve,
  then run `pixi run --as-is -e py314 python checks/kephart_occupation.py --check-production current.json --out verdict.json`.
  Separate group files can be supplied together. The comparison records
  the source and replay revisions separately. To reproduce the archived
  array 15397 verdict, substitute
  `docs/validation/check-records/planar_fiber_runs/dm-a-scan/run-*-a4.125.json`
  for `current.json`. This tests the stored calibration only.
- **CPU transport goldens.** The [original capture notes](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/commit/baee7308f129638ed5352851a0087ae22612b2ba)
  identify `.golden66/` from pre-collapse revision `74f3bf39`. Verify the
  build, CPU and provenance of the input directory. Use the same
  [carbon SRD 64 table](../docs/physics/beam-transport/elastic-scattering.md#installing-the-mott-tables)
  as the capture via `mott.tables_dir` or `PYRITE_MOTT_TABLES_DIR`.
  The seed-66 matrix uses 300 electrons at 30 keV, Mott scattering and
  uncoupled radiative scoring. The current default, ELSEPA, bypasses the
  energy lookup table even when enabled. It cannot test the two LUT kernels.
  Run
  `pixi run --as-is -e py314 python checks/transport_core_goldens.py check --dir DIR`
  on a working copy. The command writes timings there. Require all 20
  combinations of five kernels, two energy models and straggling on/off,
  with the same array and counter keys. Compare array shapes, dtypes
  and element bytes in logical order, including signed zeros and NaN
  payloads. Compare counter types and values after JSON conversion.
  Neither `capture` nor `bench` supplies a comparison verdict.

  Queen job 26286 rebuilt the inputs from `74f3bf39f144` in 8.53 s.
  The original untracked files were unavailable. The post-collapse
  `0dfe63222104` capture took 10.94 s and its warm check took 3.03 s.
  All 20 array archives and all 20 counter files matched byte for byte.
  An independent comparison confirmed 480 arrays and 140 counters.
  The later `a69a3199ef8d` run used ELSEPA and failed all 20 comparisons.
  Each of the eight LUT requests duplicated its direct counterpart.

  Job 26601 repeated the comparison with Mott pinned at `cc6a9a3ea532`.
  Both jobs used the same Ryzen 9 9950X3D, one Numba thread, Python 3.14.11,
  NumPy 2.5.5 and Numba 0.68.1. Each LUT request now produced distinct
  arrays. Only the two frozen, direct per-electron cases matched exactly.
  The two direct per-electron midpoint cases added
  [`event_kind`](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/commit/3699a36d1fcd5382ce52d8586faa9c2a9ead68ab)
  with all shared fields unchanged. The four per-electron LUT cases
  differed on shared arrays after the
  [log-energy grid change](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/commit/ef2cb65f0e3e5116c24cc31c5cc0294311f7b720).
  In all 12 lockstep cases the electron IDs first differed at row 257,
  consistent with the [256-electron block size](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/commit/03915f5cdfd4334b0414285027d13c225d25f14b).
  Keep the historical comparison outside the scheduled recipes. A
  current regression check needs an independently reviewed reference
  with matching model, grid, random streams and row layout.

### First bounded table-recipe measurements

Job 10901, revision `80218ed8a`, 2026-11-10: one warm-reference sample per
recipe after job 10900 downloaded prerequisites. CPU backend, AMD Ryzen 9
9950X3D, two allocated CPUs, BLAS/OpenMP set to one thread, 8 GiB memory limit.
The two-recipe harness took 68.14 s wall and peaked at 1,739,092 KiB RSS;
per-recipe peak memory was not measured. These are admission measurements,
not an optimization comparison or timing guarantee. Both commands include
process startup and pinned-reference lookup/download handling.

| Exact producer invocation | Wall seconds | Exit / mapped claim verdict | Scheduling decision |
| --- | ---: | --- | --- |
| `checks/brem_source_comparison.py --download` | 16.08 | 1 / `brem-source-comparison`: fail | Explicit-only; 61 existing gate violations (46 H, 15 Li), no tolerance change. |
| `checks/shell_ionization_comparison.py --download` | 51.69 | 0 / `eedl-shell-ionization-comparison`: pass | Admit to bounded CPU defaults. |

Source prerequisites are pinned Seltzer–Berger reference data and released
BremsLib tables; shell prerequisites are pinned Bote–Salvat parameters and
packaged EEDL data. The remote manifest, exact arguments, logs, records and
ledger preview remain under `evidence/validation-344-profile/10901/` in the
dedicated profiling checkout; they were not promoted into tracked claim
records. Job 10900 evaluated both gates but could not render its preview
because that checkout lacked the ledger documentation. Current sync includes
the tracked inputs. The driver checks that prerequisite before
starting a producer.

### Optional oracle recipe measurements

Job 10902, revision `6f8833d69`, 2026-11-10: one default-mode sample per
oracle, without an explicit warm-up, after `pixi install --locked`.
That provisioning matches the existing scheduled workflow; no dependency or
workflow change was required. Python 3.14.6, Dans-Diffraction 3.4.0, xraylib
4.3.0, NumPy 2.5.4 and SciPy 1.18.1 ran on the same CPU/backend/resource limits
as the table sample above. The harness took 4.78 s wall and peaked at
251,964 KiB RSS; per-oracle peak memory and timing spread were not measured.
These single samples establish bounded admission, not performance guarantees.

| Exact producer invocation | Wall seconds | Exit / mapped claim verdict | Scheduling decision |
| --- | ---: | --- | --- |
| `checks/dans_diffraction_oracle.py` | 3.20 | 0 / `dans-diffraction-oracle`: pass | Admit; locked `oracle` group provisions Dans-Diffraction. |
| `checks/xraylib_cascade_oracle.py` | 1.46 | 0 / `characteristic-radiation`: pass | Admit; locked `oracle` group provisions xraylib. |

Both optional dependencies return exit 2 when unavailable; the refresh records
`skip`, never `pass`. Local use can provision them with `pixi run`.
The crystallography recipe evaluates its fixed material/reflection/energy set
with existing finite/tolerance gates. The cascade recipe preserves the existing
10% vacancy and 5% line bounds and fails if any prescribed case produces no
gated reference comparisons, closing the former empty-reference false pass.
No physical threshold or model was changed. Results, versions, logs, records,
manifest and preview remain under `evidence/validation-344-profile/10902/`
in the dedicated profiling checkout; claim records were not promoted.

### Full recipe refresh

Job 28089 on 2026-12-30 ran all 14 recipes at `384a15f3af94` on one CPU
thread. All 186 table and dataset pins verified. With `PYRITE_MATH=fast`
in the parent, the collector selected reproducible math. The seven defaults
took 146 s in total. The full preview took 1,022 s, including 744 s for
shell-secondary transport. All 14 passed. This sample measures one run
including process startup, with no separate warm-up.

The 18 records cover **16 distinct claims**. Both multilayer checks cover
`multilayer-stack` and `self-absorption`. Rebuilding the summary from the
records and historical evidence reproduced the preview byte for byte.
The manifest, logs and records remain unpublished under
`~/runs/344-validation/ci-28089/preview/` on the lab host.

Job 10927, revision `d659e9133` (after #1071), 2026-11-11, ran
`refresh_validation_evidence.py` with the seven defaults plus every
explicit-only recipe on one CPU node (4 threads), including the ledger
preflight. All 14 producers passed with 18 records. The harness took
21 min 37 s and peaked at 1.7 GB RSS. Records are unreviewed and were not
published.

| Exact producer invocation | Wall seconds | Verdict |
| --- | ---: | --- |
| `checks/brem_angular_comparison.py` | 10.9 | pass |
| `checks/transition_radiation_omission.py` | 67.5 | pass |
| `checks/longitudinal_coherence_regimes.py` | 5.3 | pass |
| `checks/shell_ionization_comparison.py` | 34.1 | pass |
| `checks/dans_diffraction_oracle.py` | 2.5 | pass |
| `checks/xraylib_cascade_oracle.py` | 2.9 | pass |
| `checks/channeling_modulated_emission.py` | 17.6 | pass |
| `checks/brem_source_comparison.py` | 17.3 | pass |
| `checks/quantum_decoherence_budget.py` | 14.1 | pass |
| `checks/multilayer_validation_check.py` | 3.2 | pass |
| `checks/multilayer_slice3_check.py` | 6.3 | pass |
| `checks/channeling_handoff.py` | 4.8 | pass |
| `checks/mosaic_mc_check.py` | 12.0 | pass |
| `checks/shell_secondary_transport_observables.py` | 1096.7 | pass |

### Quantum and channeling-emission gate measurements

Job 10903, revision `cb496c867`, 2026-11-10, ran each exact default invocation
once, without an explicit warm-up. Same CPU/backend/resource limits as above;
Python 3.14.6, NumPy 2.5.4 and SciPy 1.18.1 were provisioned with the existing
locked groups. Separate manifests and time reports preserve each result.

| Exact producer invocation | Producer wall seconds | Harness peak RSS [KiB] | Verdict / scheduling decision |
| --- | ---: | ---: | --- |
| `checks/quantum_decoherence_budget.py` | 1.51 | 280,368 | Fail / explicit-only: its old not-computable table rejects newly available MoS2 channeling data; material coverage needs review (resolved by #1071; passes in job 10927). |
| `checks/channeling_modulated_emission.py` | 21.58 | 266,128 | Pass / admit to CPU defaults; the conditional lossless-comb gate was exercised at 17 MeV. |

The quantum sample retained Si(110)/diamond(110) at all four prescribed
energies and audited all four HOPG/vdW entries. No rate bound was relaxed or
material assertion removed. Nonfinite rates and limit statistics now fail
rather than evade comparisons. Diagnostic channeling-radiation formation
lengths can remain unavailable when fewer than two bound states exist.
After the #1071 coverage review (MoS₂(001) TDS-only), lab job 10922 at
`8d5f02f7c` ran the same no-argument invocation: pass, 20.13 s, 372,656 KiB.

The emission sample retained all defaults: Si(110), 0.3/3/17 MeV, 16 cells,
maximum order 16, 2 micrometres, and all prescribed entry states/tilts. No
quick mode was substituted. The lossless-comb comparison ran at 17 MeV;
0.3 and 3 MeV had entry losses above its existing applicability condition.
Its existing entry/quadrature bounds are unchanged;
nonfinite overlaps, entry fluxes and yields now fail. If no prescribed energy
exercises the conditional comb gate, exit 2 records incomplete coverage rather
than a pass. The single admission measurements do not establish timing spread
or performance guarantees. Evidence remains under
`evidence/validation-344-profile/10903/`, with separate producer subdirectories
and peak-memory reports; no claim records were promoted.
