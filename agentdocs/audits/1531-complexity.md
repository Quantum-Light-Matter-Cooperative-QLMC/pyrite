# Issue #1531 — implementation and metric-accounting audit

## Provenance and limits

Input reports: `pyrite-complexity-before-1531.json` (`c860e9c4b`), the intermediate presentation report (`a0f3ce5a5`), and `full.json`, `execution.json`, `checkpoints.json`, and `ranking.md` from `pyrite-1531-audit.tar.gz` (`7826f067a`). All reports use Python 3.13.18, Radon 6.0.1 and Complexipy 9.0.0. The final report's full per-routine CC and cognitive arrays are exactly equal to the intermediate presentation report; only the displayed hotspot lists differ within those metric objects (different `--top` settings). All three final reports have identical HEAD and tool versions and no parse or cognitive failures. HEAD alone is not proof of a clean tree; the archive does not contain `git status` output or test/verify logs. This audit uses complete exported routine records, inspected reporter code/tests, and the supplied local churn data. Full Pixi verification and actual analyzer fixture execution still require confirmation.

## Results

| Metric | Before | After |
|---|---:|---:|
| Radon routines | 9828 | 9863 |
| CC >20 | 134 | 127 |
| Cognitive records | 9415 | 9458 |
| Cognitive >15 | 466 | 457 |
| Cognitive >20 | 266 | 257 |
| Cognitive >30 | 105 | 96 |
| Cognitive >50 | 17 | 15 |
| Cognitive >100 | 4 | 4 |
| Unmatched Radon | 413 | 405 |

All seven removed CC hotspots are the intended targets; comparing complete `(path, name)` CC inventories finds no new or worsened CC >20 routine. Aggregate cognitive scores for the eleven edited modules: 1604 → 1484 (−120). No scientific kernels were changed in this slice. The score sums are descriptive and not scope-equivalent complexity budgets.

## Complete changed-routine inventory (including new helpers)

### `execution/slurm.py`

Module cognitive sum: 174 → 153.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `SlurmArrayExecutor::_execute_staged` | 64 / 25 | 17 / 13 |
| `SlurmArrayExecutor::_collect_attempt` | new | 6 / 5 |
| `_StagedCollection::__init__` | new | 0 / 1 |
| `_StagedCollection::in_flight` | new | 0 / 1 |
| `_StagedCollection::complete` | new | 0 / 1 |
| `_StagedCollection::pending_units` | new | 0 / 3 |
| `_StagedCollection::problems` | new | 0 / 2 |
| `_StagedCollection::_validated_reference` | new | 4 / 5 |
| `_StagedCollection::deliver` | new | 10 / 8 |
| `_StagedCollection::record_report` | new | 3 / 3 |
| `_StagedCollection::recover` | new | 3 / 3 |

### `execution/dask.py`

Module cognitive sum: 171 → 169.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `_validate_worker_gpu` | new | 9 / 7 |
| `_partition_worker_records` | new | 12 / 8 |
| `_publish_worker_case` | new | 3 / 5 |
| `_worker_run_unit` | 40 / 27 | 14 / 14 |

### `montecarlo/trajectory_export.py`

Module cognitive sum: 82 → 66.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `_ExportPlan::n_cells` | new | 0 / 1 |
| `_cell_schema` | new | 10 / 8 |
| `_build_plan` | new | 14 / 15 |
| `_SegmentBlocks::__init__` | new | 0 / 1 |
| `_SegmentBlocks::_rows` | new | 0 / 1 |
| `_SegmentBlocks::points` | new | 4 / 4 |
| `_SegmentBlocks::_vacuum_values` | new | 5 / 5 |
| `_SegmentBlocks::cell_block` | new | 14 / 11 |
| `_appended_layout` | new | 1 / 3 |
| `_attr` | new | 0 / 1 |
| `_xml_header` | new | 1 / 3 |
| `_emit` | new | 0 / 2 |
| `_cell_ranges` | new | 1 / 2 |
| `_write_appended` | new | 1 / 6 |
| `_write_vtp` | new | 1 / 2 |
| `export_segments_vtp` | 72 / 37 | 4 / 6 |

### `materials/_beam_detector_parse.py`

Module cognitive sum: 381 → 371.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `_parse_filter_dimensions` | new | 12 / 8 |
| `_parse_filter_pose` | new | 14 / 8 |
| `_parse_filter_rows` | 47 / 25 | 11 / 11 |

### `remote/pull.py`

Module cognitive sum: 136 → 123.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `_pull_identity` | new | 5 / 5 |
| `_download_pull` | new | 5 / 6 |
| `_install_pull` | new | 12 / 7 |
| `pull` | 45 / 25 | 10 / 10 |

### `remote/transport.py`

Module cognitive sum: 241 → 217.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `_external_catalog_entries` | new | 11 / 16 |
| `_sync_entries` | 42 / 22 | 7 / 8 |

### `remote/viewer.py`

Module cognitive sum: 137 → 122.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `_LiveStatus::__init__` | new | 0 / 1 |
| `_LiveStatus::poll` | new | 10 / 10 |
| `_LiveStatus::should_restart` | new | 3 / 5 |
| `_live_status` | 39 / 19 | 11 / 7 |

### `cli/commands/config_preset.py`

Module cognitive sum: 66 → 60.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `_list_presets` | new | 4 / 7 |
| `_show_preset` | new | 6 / 6 |
| `build` | 35 / 3 | 19 / 3 |

### `_cxr_vocabulary.py`

Module cognitive sum: 76 → 65.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `_catalog_token` | new | 9 / 7 |
| `translate_catalog_text` | 34 / 16 | 14 / 9 |

### `plots/mpl/interactive.py`

Module cognitive sum: 55 → 55.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `_add_browser_traces` | new | 7 / 4 |
| `browse_plotly` | 20 / 22 | 13 / 19 |

### `plots/mpl/sweeps.py`

Module cognitive sum: 85 → 83.

| Routine | Before cognitive / CC | After cognitive / CC |
|---|---:|---:|
| `_facet_values` | new | 3 / 4 |
| `_draw_facet` | new | 2 / 4 |
| `facet_metric` | 18 / 19 | 11 / 13 |

## Previously decomposed owners

- Checkpoints: `rebrem_checkpoints` 1/1 and `recxr_checkpoints` 5/1 delegate shared discovery, deadlines and progress to `_recompute_checkpoints` (32/22); dataset-specific prepare and recompute callbacks remain separate. Retain that shared boundary. `dataset_context` (39/33) and `_recompute_checkpoints` are existing debt, not newly resolved by #1531. A separate follow-up may examine progress lifecycle or identity context; no metric-only split here.
- Dask: `DaskExecutor.execute` 9/11 delegates submission/completion and `_collect_results` (46/15). The latter has a nested delivery closure and retry loop, preserving cancellation and recovering published artifacts after worker failure. Keep as known residual debt; consider a separate shared artifact-delivery ownership change only with focused lifecycle/retry tests, rather than expanding the already tested #1531 slice. The worker itself was refactored.

## Matching audit

- All 9458 cognitive records match distinct Radon records. Zero normalized qualified-name disagreements after `::` → `.` and removing the Radon repeated-name suffix. This check is independent of the matcher’s leaf-only comparison.
- All 405 unmatched Radon records have lexical names nested within a matched enclosing range (305 distinct enclosing records, 202 files). 372 have CC ≤5. Two exceed CC20: `make_cpu_transport_core.body` (284, enclosing cognitive 901/CC1) and `_.penetration_tab` in `apps/trace_app.py` (35, enclosing cognitive 58/CC1). They retain their existing CC coverage; a missing independent cognitive score is not zero.
- 8163 cognitive start lines equal the matched definition line; 1295 precede it, consistent with decorator spans. 178 of 194 repeated-name (`#N`) Radon records are directly matched; the other 16 are nested. This does not establish correctness for every future source form.
- `routines_in_source` walks AST `FunctionDef` and `AsyncFunctionDef`, records by line and column, and suffixes repeated dotted names in source order. `_matching_routine` checks inclusive range and matching leaf, chooses earliest unique definition line. It does not require complete lexical-name agreement or reserve a candidate across analyzer records. Current observed data show no collisions. `tests/dev/test_cognitive_complexity.py` covers decorated property getter/setter and sync/async outer/inner. Run actual pinned tools locally; before any gate, extend fixtures for nested classes, decorated async methods, conditional repeated definitions, repeated enclosing function names, and malformed/overlapping analyzer ranges. Decide stable identity and fail-closed behavior before ratcheting.
- 34 cognitive >30 records have matched CC ≤20; 63 matched CC >20 records have cognitive ≤30; two further CC >20 routines have no separate cognitive record. The measures are complementary and do not substitute for one another.

## Prioritization by subsystem

| Subsystem | Cognitive records | Cognitive >30 | Highest cognitive |
|---|---:|---:|---:|
| execution | 168 | 3 | 46 |
| checkpoints | 237 | 4 | 39 |
| remote | 345 | 1 | 33 |
| cli | 659 | 2 | 32 |
| materials | 391 | 4 | 39 |
| plots | 232 | 1 | 31 |
| console | 181 | 3 | 36 |
| devtools | 223 | 4 | 34 |
| campaign | 518 | 2 | 35 |
| runs | 108 | 1 | 31 |
| montecarlo/runner | 782 | 4 | 42 |
| montecarlo/transport | 781 | 11 | 901 |
| montecarlo/spectrum | 1124 | 21 | 78 |
| montecarlo/channeling | 828 | 12 | 127 |

The global top 15 is dominated by scientific implementation, while filtering to the named orchestration/presentation owners identifies 25 records over 30 among 3062 records. Filtering therefore materially changes the actionable queue. The leading candidates are Dask `_collect_results`, checkpoint `dataset_context`, materials `_save_material_locked`, console `mode_summary` and `_CSV::convert`. Scope filtering in this audit is a prioritization choice, not a new exemption or gate.

## Churn and rollout decision

The final local report includes churn over 300 scoped commits and 663 files (well below the requested `--top 10000` cap). The execution and checkpoints subsystem scans contain 168 and 237 cognitive records respectively, each exactly equal, including order and all row fields, to the corresponding full-scan subset. Independently rerunning the supplied ranking renderer against the three JSON reports reproduces `ranking.md` byte-for-byte.

There are 25 candidates above cognitive 30 within the selected orchestration/presentation owners. The weighted and raw top ten overlap in six routines. Dask result collection stays first in both rankings; dashboard mode summary rises from fourth to second, and checkpoint orchestration, remote sync, table fetching and heatmap rendering enter the weighted top ten. The two detector parsers tie on score and file churn; their order is lexical, not a substantive priority difference.

The local data therefore establish that both subsystem filtering and churn weighting materially affect the candidate queue. Use the raw cognitive score and file churn together with ownership and substantive change review, not as a gate. File churn is not routine churn; recent refactors and moves can inflate it. A 300-commit window is a count of scoped commits, not a fixed duration, and the archive does not independently establish history depth.

| Weighted rank | Raw rank | Cognitive | CC | File churn | Weight | Routine |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 | 46 | 15 | 496 | 412.2 | `execution/dask.py::DaskExecutor::_collect_results` |
| 2 | 4 | 36 | 29 | 536 | 326.6 | `console/dashboard/render.py::mode_summary` |
| 3 | 8 | 34 | 22 | 415 | 295.9 | `materials/_beam_detector_parse.py::_parse_physical_detector` |
| 4 | 9 | 34 | 19 | 415 | 295.9 | `materials/_beam_detector_parse.py::_parse_profile_detector` |
| 5 | 10 | 33 | 16 | 458 | 291.9 | `devtools/dev_cli.py::cmd_repo_map` |
| 6 | 16 | 32 | 22 | 308 | 264.8 | `checkpoints/recompute.py::_recompute_checkpoints` |
| 7 | 13 | 33 | 37 | 236 | 260.5 | `remote/transport.py::_sync_code_locked` |
| 8 | 17 | 32 | 20 | 117 | 220.6 | `cli/commands/tables.py::fetch_command` |
| 9 | 6 | 35 | 36 | 65 | 212.3 | `campaign/config.py::material_sweep` |
| 10 | 24 | 31 | 39 | 108 | 210.2 | `plots/mpl/sweeps.py::_value_heatmap` |

**Recommendation: retain cognitive report-only.** Do not add a mandatory >30 gate now. It would affect 96 current records with unequal scope and include nested scientific kernels and notebook cells. The extra 34 above-threshold low-CC matches justify an advisory review, not a blind gate. First establish qualified identities, collision and omission diagnostics, nested-scope accounting and fixture coverage, then consider an opt-in nonblocking PR advisory. Any hard gate is a separate reviewed issue; keep the existing CC ratchet and numerical exceptions unchanged.

## Final qualification checklist

- [x] Compare measured before/after values including helpers; no new/worsened CC hotspots.
- [x] Audit observed cross-tool matching and document unequal scope.
- [x] Review previously decomposed checkpoint and Dask ownership.
- [x] Evaluate subsystem-filtered priority from full inventory.
- [x] Verify scoped scans equal the filtered report and measure churn ranking on the final branch (`7826f067a`; top-ten overlap 6/10).
- [ ] Run existing actual-analyzer fixture tests and full `pixi run --locked verify` on the final checkout; confirm affected behavioral tests passed.
- [x] Record final report HEAD (`7826f067a`) and confirm all per-routine scores equal the prior presentation report.
- [ ] Confirm clean checkout and review baseline/CLI reference diffs. Close #1531 only after acceptance evidence is complete. No cognitive gate or baseline mutation is included in this audit.
