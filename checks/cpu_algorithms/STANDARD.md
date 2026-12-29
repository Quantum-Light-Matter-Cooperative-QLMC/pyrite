# Standard production

Five CPU changes avoid work in ordinary runs, including runs with fast math enabled. They leave the requested outputs, stopping rules, random streams and math settings intact. The [additional final scoring shortcuts](FAST.md#production-dispatch) require `math="fast"`.

[Overview](README.md) · [Production checks](data/production-checks.csv) · [Original trials](data/standard-production.csv) · [Reproduction](README.md#reproduction)

## What runs by default

| Path | Work avoided | Boundary |
|---|---|---|
| [Adaptive transport](#stop-adaptive-work-at-the-first-possible-decision) | End the first retained CPU block at the first possible stop or independent brem freeze, up to the usual floor. | Per-electron runs without pilots, explicit block limits, split cones or cascades. Streaming and subsequent blocks keep their schedules. |
| [Continuum monitor](#skip-zero-weight-energy-intervals-in-the-cpu-continuum-monitor) | Skip zero-weight edges of an ordered BremsLib band. | NumPy/Numba FP64 only. Keep both interpolation nodes, interior zeros and the original accumulation order. |
| [Crystal tables](#static-potential-storage) | Store the complex static potential once per reflection. | NumPy gathers read broadcast views. Public material tables, Ferrite and device rows remain dense. |
| [Photon navigation](#photon-navigation) | Compute rates once per ordered material and reuse identical energies in repetitive batches. | Reuse ends with each call. Every region, element and draw retains its identity. |
| [Planar MCWF](#quantum-channeling) | Gather the active propagator once for both half-steps. | Only guaranteed-zero trailing slots are omitted. Full state dimensions are used for norms, jumps and reporting. |

## Production measurements

These [paired checks](data/production-checks.csv) use [the production revision](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/tree/c5ff48664090f76450cd654c9a316fef7516c077) on the [same FP64 host](README.md#measurement-notes) as the audit. The digest column records the common result of each pair. It excludes operational metadata. The speedups apply to the measured scopes. Only the two quickstart rows time a full adaptive HOPG run.

| Scope | Earlier work, ms | Production, ms | Ratio | Faster pairs |
|---|---:|---:|---:|---:|
| [HOPG quickstart, 1 thread](data/production-checks.csv#L2 "quickstart_one") | 35,730 (35,384–36,042) | 32,780 (32,049–34,300) | 1.09× | 4/4 |
| [HOPG quickstart, 4 threads](data/production-checks.csv#L3 "quickstart_four") | 13,638 (13,440–13,860) | 12,445 (12,245–12,838) | 1.10× | 4/4 |
| [Flight, 1 layer, continuum](data/production-checks.csv#L4 "photons_1_continuous") | 2.15 (2.03–2.48) | 2.13 (2.03–2.46) | 1.01× | 28/60 |
| [Flight, 1 layer, 4 lines](data/production-checks.csv#L5 "photons_1_lines") | 1.90 (1.83–2.00) | 0.99 (0.96–1.20) | 1.91× | 60/60 |
| [Flight, 2 layers, continuum](data/production-checks.csv#L6 "photons_2_continuous") | 4.10 (3.99–4.24) | 4.10 (4.00–4.29) | 1.00× | 23/60 |
| [Flight, 2 layers, 4 lines](data/production-checks.csv#L7 "photons_2_lines") | 3.76 (3.67–3.93) | 1.84 (1.76–1.95) | 2.04× | 60/60 |
| [Flight, 12 layers, continuum](data/production-checks.csv#L8 "photons_12_continuous") | 20.31 (19.75–21.44) | 6.70 (6.45–7.30) | 3.03× | 60/60 |
| [Flight, 12 layers, 4 lines](data/production-checks.csv#L9 "photons_12_lines") | 17.69 (17.31–18.35) | 4.05 (3.61–4.55) | 4.37× | 60/60 |
| [Planar MCWF, 17 states, 256 electrons](data/production-checks.csv#L10 "quantum_8_256_7") | 46.72 (46.38–47.10) | 36.31 (36.06–37.82) | 1.29× | 12/12 |
| [Planar MCWF, 33 states, 256 electrons](data/production-checks.csv#L11 "quantum_16_256_7") | 100.91 (100.03–110.98) | 51.77 (51.01–55.39) | 1.95× | 12/12 |
| [Planar MCWF, 33 states with stopping](data/production-checks.csv#L12 "quantum_16_256_913") | 104.87 (104.07–108.14) | 58.55 (57.82–59.28) | 1.79× | 12/12 |
| [Planar MCWF, 17 states, 16 electrons](data/production-checks.csv#L13 "quantum_8_16_9") | 5.72 (5.59–5.84) | 5.16 (5.07–5.32) | 1.11× | 12/12 |
| [Planar MCWF, full 17-state basis](data/production-checks.csv#L14 "quantum_8_256_7_full") | 60.69 (60.04–62.20) | 59.00 (58.81–59.29) | 1.03× | 12/12 |
| [Static U, Si case](data/production-checks.csv#L15 "factors_s_case") | 184.94 (182.79–186.51) | 183.10 (183.03–184.00) | 1.01× | 3/4 |
| [Static U, MoS₂ case](data/production-checks.csv#L16 "factors_m_case") | 682.72 (681.51–683.67) | 682.72 (681.83–686.21) | 1.00× | 2/4 |
| [Static U, MoS₂ shell of 718 reflections](data/production-checks.csv#L17 "factors_ma_10.0") | 3,480 (3,473–3,497) | 3,420 (3,402–3,442) | 1.02× | 4/4 |

**Reading the results.** Times are medians with the observed range in parentheses. Each comparison warmed both arms twice, alternated the timed order and checked the outputs outside the timer. The [quickstart commands](README.md#reproduction) restore the old first block and band span in the baseline. Final scoring and compact static tables are held fixed. All four outputs matched the [archived digest](data/quickstart.json), including selection and stopping statistics after excluding wall-clock fields.

**Targeted checks.** For the other rows a local probe substituted the corresponding function from [the pre-change revision](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/tree/f98c90ce370e96fde18c329a4800a417f6b2b90b) in the baseline. The measurements below the quickstart cover different operations and should be read independently.

- **Flights** used `scene_first_interactions` on 8,192 rays with seed 331. Each layer was 2,000 Å thick, alternating Si and C. Energies were uniform from 1 to 20 keV or drawn from 1,740, 1,840, 6,400 and 8,048 eV. The same directions and uniforms were supplied in both arms. A single continuum layer has little work to share.
- **Planar propagation** timed `MCWFSolver.run` on a prepared Si(110) solver at 17 MeV, four Bloch blocks, 5,000 Å in 50 Å steps, 1 mrad divergence and a 5 eV margin. The stopping test used 1 eV/Å. The full-basis control raised the margin to retain all 17 states.
- **Crystal storage** used the [Si, MoS₂ and automatic MoS₂ fixtures](README.md#measurement-notes). The last row scores one shell on 7,729 existing segments. For 718 × 8,090 entries the four tables needed **185,875,840 → 92,949,408 bytes**. All values, including signed zeros and out-of-range markers, matched byte for byte. The saving covers retained array storage. Build buffers and peak process RSS are separate.

The control timings show where little changes. Extra launches can cost time when convergence comes late. Compact storage targets memory, and the timing ranges on small crystal cases can overlap.

## Original audit priorities

The following comparisons measured prototypes on `2952bed1f`. The scalar-only objective, partial selection tables, broader caches and factored susceptibility remain experiments. Their results illustrate where a specialized request or different memory budget could help.

| Priority | Change and scope | Evidence | Limit |
|---|---|---|---|
| 1 | End the first retained CPU block at the earliest eligible stop. Trim zero-weight edges of ordered monitor bands. | Full HOPG quickstart, [1 thread](data/standard-production.csv#L46 "standard_case_one") 40.41 → 35.79 s, [4 threads](data/standard-production.csv#L45 "standard_case_four") 14.19 → 12.87 s | Keep the decision sequence and threshold tests. No change to final scoring. |
| 2 | Return only the requested scalar and its contributing nodes for a fixed-window yield. | [Dense HOPG](data/standard-production.csv#L23 "objective_hp") 8.52 → 0.79 s, [optimization demo](data/standard-production.csv#L21 "objective_demo") 1.44× | Dedicated scalar request. A caller awaiting an ordinary result still needs all its fields. |
| 3 | Skip untouched incident-energy and angle entries in a cold selection table. Reuse attenuation on repeated shells. | [Cold HOPG](data/standard-production.csv#L64 "standard_shares_ha_cold") 516 → 353 ms. [Warm HOPG, 512 histories](data/standard-production.csv#L62 "standard_reuse_ha_512") 329 → 266 ms | Separate comparisons. Keep the original forward sum, decisions and final tables. |
| 4 | Factor both susceptibility and potential. | Largest MoS₂ call 1.23 GB → 0.67 MB of array payload | Only the static potential is compact in production. One full replay verified the prototype. |
| 5 | Reuse matching diffraction and formation fields, exact photon coefficients or the active quantum subspace. | [Repeat geometry](data/standard-production.csv#L17 "fields_same") 1.60× per batch, [planar MCWF](data/standard-production.csv#L36 "quantum_16_256_7") 2.11× per prepared solve | Gate on reuse and memory. These benefits apply to specific workloads. |

## Full runs with unchanged scoring

The [standard benchmark](standard.py) restores the earlier full first block and band span for its baseline. Its trial observes the production planner and ordered band reducer. Both arms use the same table layout. The [case benchmark](compare.py) times the entire HOPG quickstart. The following table retains the original prototype measurements.

| Run | Current, s | Standard trial, s | Ratio | Faster pairs |
|---|---:|---:|---:|---:|
| [Full case, 1 thread](data/standard-production.csv#L46 "standard_case_one") | 40.41 (36.83–41.87) | 35.79 (32.45–38.86) | 1.13× | 4/4 |
| [Full case, 4 threads](data/standard-production.csv#L45 "standard_case_four") | 14.19 (13.34–15.32) | 12.87 (12.57–13.40) | 1.10× | 4/4 |
| [Transport, monitors and grid, 1 thread](data/standard-production.csv#L60 "standard_quick_first") | 5.59 | 2.13 | 2.63× | 4/4 |

The whole-case savings are 11.4% and 9.3% on this host. All four full outputs share the same scientific digest after excluding operational metadata. Each kept 127,018 segments, 218,127 line nodes, 2,772 continuum nodes, eight reflections, and the two converged populations of 1,821 and 267. Neither configuration issued a warning. The monitor weights in this case only removed the last of 2,772 nodes. Most of the avoidable work was in the first block.

**How far to shrink the blocks.** Limiting the first block to 267 cut simulated histories including replays from 3,869 to 2,845. Ending [every later block on the next decision](data/standard-production.csv#L59 "standard_quick_each") reduced that to 1,821 but launched 21 blocks instead of four. Transport and grid preparation slowed from 2.12 to 2.32 s. Bounds of [256 histories](data/standard-production.csv#L57 "standard_quick_256") and [512 histories](data/standard-production.csv#L58 "standard_quick_512") took 2.27 → 2.24 and 2.31 → 2.22 s against the first-only policy. Small gains on one case favor leaving later blocks alone. The [320-history control](data/standard-production.csv#L44 "standard_cap") took 1.73 → 1.39 s against the original planner. Lines hit the cap in both arms.

### Controls in both math modes

Five adaptive silicon setups exercised the same two structural changes in each mode. Every pair matched its mode’s baseline, including non-clock stopping data. Times below are warm medians of four whole-case pairs in milliseconds.

| 300 keV Si | Reproducible | Current fast arithmetic | Observed outcome |
|---|---:|---:|---|
| Continuum, ordinary | [135 → 100](data/standard-production.csv#L56 "standard_ordinary_reproducible") | [130 → 96](data/standard-production.csv#L55 "standard_ordinary_fast") | 134 retained |
| Band between grid nodes | [134 → 99](data/standard-production.csv#L54 "standard_narrow_reproducible") | [125 → 92](data/standard-production.csv#L53 "standard_narrow_fast") | 134 retained |
| Lines only | [163 → 113](data/standard-production.csv#L52 "standard_line_reproducible") | [161 → 111](data/standard-production.csv#L51 "standard_line_fast") | 134 retained |
| Independent line and continuum | [281 → 233](data/standard-production.csv#L48 "standard_joint_reproducible") | [262 → 213](data/standard-production.csv#L47 "standard_joint_fast") | 512 / 134, line cap reached |
| Tight continuum precision | [270 → 247](data/standard-production.csv#L50 "standard_limit_reproducible") | [226 → 213](data/standard-production.csv#L49 "standard_limit_fast") | Both arms hit 512 |

The boundary checks covered 12 scheduling inputs, including stricter independent and memory limits, an explicit block size, a streamed sink, a replay, a pilot, device-sized planning and fixed sampling. Only the two eligible requests changed. Sixteen tests on Si and MoS₂ kept the original band digest with full, empty, disjoint, singleton, original and unordered weights. The device check exercised sizing logic on the CPU.

## Avoid scoring unrequested outputs

### A fixed-window objective can stop after the contributing nodes

[Trial evaluation](../../src/pyrite/optimization/study.py#L389) runs the ordinary sweep. [FixedWindowYield](../../src/pyrite/optimization/scoring.py#L80) then reads the line spectrum in a window. For this specific objective a full result costs extra transport-independent work.

The prototype retained transport, electron counts, grid resolution, the original line support plan, tail deposition and convolution, and both nodes bracketing each integration boundary. It restricted the direct line sums to those nodes. It omitted the independent characteristic and full continuum products. Diffracted bremsstrahlung (DBR) belongs to `spec`, so it retained every reflection whose fine window covered a contributing node. MoS₂ retained 4 of 10, Si 4 of 20. Rebuilding an axis from the requested endpoints would move interpolation knots and potentially change selection, normalization or tails.

| Input | Objective in eV | Nodes used / available | Warm case + objective, ms | Ratio |
|---|---:|---:|---:|---:|
| [HOPG, resolved](data/standard-production.csv#L23 "objective_hp") | 1,001.1–1,103.7 | 1,275 / 90,413 | 8,523 → 788 | 10.82× |
| [HOPG, coarse](data/standard-production.csv#L22 "objective_h") | 1,001.1–1,103.7 | 4 / 400 | 831 → 352 | 2.36× |
| [MoS₂](data/standard-production.csv#L24 "objective_m") | 3,000.3–4,500.2 | 33 / 400 | 2,900 → 1,056 | 2.75× |
| [Si](data/standard-production.csv#L25 "objective_s") | 3,500.5–5,000.5 | 34 / 400 | 844 → 382 | 2.21× |
| [Repository optimization scene](data/standard-production.csv#L21 "objective_demo") | 820–900 | 41 / 126 | 50.8 → 35.3 | 1.44× |

All five returned identical objective values, grids at the selected nodes and contributing line samples. The resolved HOPG reduction visited 20,334,968 of 993,373,574 planned line–node pairs. The demo already disables the independent bremsstrahlung source. These times cover a single in-process case and its objective, excluding study scheduling, Optuna and checkpoint I/O. Production savings depend on those costs.

**Implementation boundary.** Start with an explicit scalar request for fixed sampling, fixed reflections and supported incoherent node quadrature. Keep full validation, model/source coverage, large-phase handling and refusal behavior. A trial requesting a normal result, checkpoint, arbitrary callback or additional observable needs all its dependencies. The exploratory implementation deliberately uses an internal array that is valid only on the requested interval. This does not by itself check the [full-axis finite-density condition](../../src/pyrite/optimization/scoring.py#L80). Give the production route a dedicated return type and cache identity. Re-evaluate finalists on the full route. For automatic reflection selection retain the original in-band pilot and all shell shares. A later generalization could compute the union of windows and linear response weights required by several objectives in one pass.

### Stop adaptive work at the first possible decision

The usual [host chunk floor](../../src/pyrite/montecarlo/runner/stream_sizing.py#L150) is 1,024 primaries. The [driver](../../src/pyrite/montecarlo/runner/block_transport.py#L539) measures a whole chunk. On an interior stop it discards the chunk and simulates its kept prefix again. This preserves the fixed-count result. It can perform substantially more work than the reported number of histories.

The [stability rule](../../src/pyrite/montecarlo/runner/adaptive.py#L480) needs at least `k + 1` decision points. With a minimum of 100, growth of 0.1 and three checks the first eligible point is 134. The [planner](../../src/pyrite/montecarlo/runner/stream_sizing.py#L161) also accounts for the effective history floor and the mandatory maximum. It limits **only the first block**. The monitor still visits and evaluates every decision on the original grid.

| Si 300 keV, shared stopping | Cap | Simulated, counting repeated histories | Kept | Warm case, ms |
|---|---:|---:|---:|---:|
| [Brem 5%](data/standard-production.csv#L35 "prefix_778") | 1,536 | 1,024 + 134 → 134 | 134 | 619 → 428 |
| [Brem 5%, second seed](data/standard-production.csv#L32 "prefix_274") | 512 | 512 + 134 → 134 | 134 | 508 → 399 |
| [CXR 10%](data/standard-production.csv#L34 "prefix_708") | 512 | 512 + 134 → 134 | 134 | 675 → 460 |
| [Brem 0.01%, cap reached](data/standard-production.csv#L33 "prefix_431") | 512 | 512 → 134 + 378 | 512 | 1,065 → 1,018 |

Scientific digests and all non-clock stopping fields matched, including the failure to meet the last target. The last timing ranges overlap substantially. When convergence comes late, the extra launch can cost time. The planner leaves pilots alone because their projections insert data-dependent decision points. [Schedule controls](../../tests/montecarlo/runner/test_stream_sizing.py) check streamed, explicit, accelerator, cascade and split routes.

#### How the independent monitor changes the workload

The [independent monitor](../../src/pyrite/montecarlo/runner/independent.py#L12) freezes bremsstrahlung first if it passes its own criteria while the CXR population can keep growing. The ordinary CPU chunk floor can overshoot that decision, even when the two populations have the same maximum. The existing experimental cap uses the brem **maximum**, 20,000 here. The first possible stability decision is much earlier.

The [first scheduling test](data/standard-production.csv#L20 "independent_full_transport") used the policy’s actual decision sequence of 200, 220, 242, 267, …, calculated before seeing the outcomes. It ended only the first chunk at 267. If the criterion fails there, continue normally. Stopping at 267 was decided by the existing tests. This avoids hardcoding counts or changing any tolerances.

| [Full quickstart](data/standard-production.csv#L20 "independent_full_transport") | Baseline | First chunk at earliest brem decision |
|---|---:|---:|
| Simulated intervals, half-open | 0–1,024, 0–267, 267–1,291, 1,291–2,315, 1,291–1,821 | 0–267, 267–1,291, 1,291–2,315, 1,291–1,821 |
| Histories including replays | 3,869 | 2,845 |
| Retained CXR / brem | 1,821 / 267 | 1,821 / 267 |
| Transport, monitoring and grid preparation, median | 5.45 s | 2.11 s |

The 2.58× improvement in this stage comes from avoiding a large block while the expensive continuum monitor is still active. The digest included every retained segment column, the two axes, observation direction, both population sizes and the complete non-clock stopping record. It matched in every pair. In a [320-history control](data/standard-production.csv#L19 "independent_cap_transport"), work fell from 587 simulated histories to 320, with a smaller timing change of 1.78 → 1.58 s. The final CXR overshoot on the full case still occurs. The later scheduling tests above measured that tradeoff.

The planner uses the independent brem policy when one exists. The earliest possible count depends on that policy. [Regression tests](../../tests/montecarlo/transport/test_independent_stopping.py) cover unequal caps, a missed early stop, the retained electron order and later passes over a realized energy range.

### Skip zero-weight energy intervals in the CPU continuum monitor

[CPU band scoring](../../src/pyrite/montecarlo/spectrum/_brem_cpu_fused.py#L170) visits kinematically allowed energies and multiplies by integration weights. The [ordered range](../../src/pyrite/montecarlo/spectrum/_brem_cpu_fused.py#L337) now starts and ends at the first and last **nonzero weight**, including any interpolating nodes outside the band. An empty span skips row staging. Original indices preserve attenuation, dielectric suppression and row cutoffs. Some [GPU paths](../../src/pyrite/montecarlo/spectrum/_brem_primary_bands.py#L57) already restrict the work.

- [Si, 1–20 keV](data/standard-production.csv#L7 "band_s_1000_20000") needed 20 of 299 energies, taking 1,181,591 potential cell evaluations down to 79,060. The brem-only measurement went from 111 to 39.4 ms. Every history matched.
- [Si, 6,000.25–6,900.5 eV](data/standard-production.csv#L10 "band_s_6000.25_6900.5") needed two interpolation nodes with **no interior node**. Time fell from 105 to 30.2 ms. [Full-band control](data/standard-production.csv#L8 "band_s_1000_299000") showed no gain. Skip the trimming branch for dense weights.
- [MoS₂](data/standard-production.csv#L6 "band_m_1000_20000") fell from 386 to 162 ms. [HOPG](data/standard-production.csv#L5 "band_h_1000_20000") fell from 111 to 98.6 ms, consistent with a larger active fraction.
- In **whole adaptive cases**, the corresponding gains were much smaller. [1–20 keV](data/standard-production.csv#L2 "adaptive_274") went from 492 to 476 ms with overlapping samples. [The between-node case](data/standard-production.csv#L4 "adaptive_885") went from 445 to 345 ms. [Joint CXR and brem](data/standard-production.csv#L3 "adaptive_666") went from 905 to 845 ms. All non-clock stopping records and scientific outputs matched.

[Band tests](../../tests/montecarlo/brem/test_brem_cpu_fused.py) check empty and disjoint support, interpolation between nodes, cutoffs, multiple layers and short final blocks. Unordered grids, nonfinite weights, full-spectrum scoring and the native accumulator keep their original bounds. The savings overlap with those from measuring fewer histories.

## Skip unused work in reflection selection

A [selection pilot](../../src/pyrite/montecarlo/runner/lattice_share.py#L539) evaluates the uncorrected background, then asks how much continuum each shell removes. The exact options below keep production’s forward, row-ordered sum. They do not move weights across that sum. Both experiments compared **the full scientific digest including all shell metrics**.

### Build only the table entries the pilot can read

The cold-cache prototype recorded both adjacent incident energies and angles reached by every covered segment during the background pass. It corrected only those pairs, retaining all reduced-energy knots, the same profile, clamp, storage cast and subtraction. It left integration and final corrected tables intact. The temporary angular table is zero-filled outside the used entries and valid only for this replay. It never enters the shared cache. An untimed comparison also checked each gathered value against the full table.

| Complete CPU case | Current → trial, ms | Pilot entries needed per element per shell |
|---|---:|---:|
| [HOPG, four shells, cold](data/standard-production.csv#L64 "standard_shares_ha_cold") | 516 → 353 | 33,786 of 4,193,226 (0.81%) |
| [HOPG, warm](data/standard-production.csv#L65 "standard_shares_ha_warm") | 213 → 217 | Reused the original cached tables |
| [MoS₂, three shells, cold](data/standard-production.csv#L66 "standard_shares_ma_cold") | 1,416 → 1,053 | 8,496 of 4,193,226 (0.20%) |

Cold means only the correction and profile caches were reset before every call. The MoS₂ diagnostic used 32 histories, seed 513, capped at 6 Å⁻¹. It remained nonconverged in both arms. For HOPG the test used 256 histories, seed 282, 5,594 rows and 126 energies. The extra address calculation lost all five warm pairs by a small margin. In production check for a cache hit **before** building an index. For repeated similar scenes, measure the cost of missing a future warm hit. Avoid storing a partial table under an ordinary table key.

### Reuse expensive values without regrouping shell sums

The second experiment used warm correction caches and unmodified tables. It saved transmission and dielectric suppression as two separate doubles per active row and photon energy during background scoring. Each later shell used those factors in the original multiplication order. The bound was 32 MiB including the copied inputs used to check equality. The lifetime was one selection.

| Complete CPU case | Current → trial, ms | Extra buffer | Faster pairs |
|---|---:|---:|---:|
| [HOPG, 256, 30°](data/standard-production.csv#L61 "standard_reuse_ha_256") | 214 → 194 | 10.93 MiB | 5/5 |
| [HOPG, 512, 20°](data/standard-production.csv#L62 "standard_reuse_ha_512") | 329 → 266 | 19.63 MiB | 4/5 |
| [MoS₂, 32, limited](data/standard-production.csv#L63 "standard_reuse_ma_32") | 726 → 809 | 3.39 MiB | 2/5 |

Restrict initial use to substantial repeated shell work on the short-grid CPU kernel. Keep ordinary scoring for small or changing scenes. Both experiments assume one covered, retained radiator block with unchanged row order, angle and grid. Validate table coverage, material composition, layer geometry, plasma scale, zero-share shortcuts and fallback records. Keep original paths for angular integration, multiple parts, split copies and unsupported tables. The fixture scripts assert their assumptions and are unsuitable as general dispatch code.

### Static potential storage

In the 128-history fixed-grid MoS₂ run, transport was cheap. A separate profile attributed 122.33 of 123.64 seconds to 12 line-shell evaluations. Of that work, the window reducer took 53.87 s, coupling-table construction 15.35 s, and gathering couplings and attenuation 13.19 s. All 12 continuum-share evaluations together took 0.60 s. **The sparse continuum idea above addresses a different workload.** The five uninstrumented warm calls ranged from 114 to 481 s under varying host load. There is no precise full-case speed estimate for this workload.

The [coupling construction](../../src/pyrite/materials/crystal.py#L647) separates the energy-independent structure and potential from the element-dependent dispersive curves. [Batched storage](../../src/pyrite/montecarlo/spectrum/cxr/_line_tables.py#L25) now keeps one real and imaginary potential value per reflection on NumPy. A zero-stride energy axis preserves shape, signed zeros and the original interpolation operations. Both susceptibility matrices remain dense. [Tests](../../tests/montecarlo/spectrum/test_line_table_batching.py) compare against packed rows, including multiple batches and energies outside dispersion coverage.

The more extensive factorization prototype retained the original reflection constants, energy-dependent scale, and real and imaginary dispersion vectors per element. At an accepted pair it evaluated susceptibility at the two **original interpolation endpoints**, then used the original blend. It retained element order, the emission convention `conj(χ(−hkl))`, clipping, U and the original attenuation calculation. This is a storage-for-arithmetic trade. Do not factor by `|g|` alone or merge opposite reflections. Phases, bonding corrections and anomalous dispersion can differ.

| Evidence | Result |
|---|---|
| [One 718-reflection shell, same 7,729 segments](data/standard-production.csv#L15 "factors_ma_10.0") | 185,875,840 → 375,296 bytes of stored factors. 2,682,375 queried pairs. Every gathered value checked. Shell scoring median 3,586 → 3,219 ms, 1.11×. |
| Complete selector, single replay | 20,698 reflections, 8,090 tabulation energies, 74,947,820 gathered pairs. Largest call 1,234,339,840 → 666,896 bytes. Same complete scientific digest, cutoff 24 Å⁻¹ and convergence decision. |
| [Si control](data/standard-production.csv#L16 "factors_s_case") and [MoS₂ control](data/standard-production.csv#L14 "factors_m_case") | Only small timing changes for 50 and 22 reflections. |

These byte counts are array payloads for the four tables or their replacement. They exclude temporaries, unrelated live rows and allocator overhead. In particular, the 5.36 GB of dense tables built across 12 calls is cumulative. Peak process RSS cannot be compared fairly across the long baseline process and the isolated replay. The full replay verifies outputs only.

The storage change leaves public material functions, build batches, device admission and the selection summation order unchanged. Further compression of χ would trade storage against more arithmetic at every gather. Its value depends on the number of queried pairs per reflection.

## Reuse in other workloads

### Photon navigation

[CPU interval navigation](../../src/pyrite/montecarlo/transport/photon_navigation.py#L687) computes rates once per **ordered composition and density tuple** within a flight. For at least 128 energies, the [lookup](../../src/pyrite/montecarlo/transport/photon_navigation.py#L399) checks 64 values first. At most 32 distinct values trigger a full check. Only batches with at most half as many unique energies as photons use the inverse map. [Tests](../../tests/montecarlo/transport/test_photon_navigation.py) cover neighboring floats, different densities, element order, vacuum and packed device offsets.

The prototype used 8,192 synthetic photons, alternating Si/C layers and fixed random draws. Distances, escape flags as represented by the layer result, selected regions, channels and other returned values had identical digests. The [12-region continuum](data/standard-production.csv#L26 "photons_12_continuous") fell from 87.3 to 36.6 ms. With [four distinct line energies](data/standard-production.csv#L27 "photons_12_lines"), it fell from 83.1 to 31.5 ms. The [single-region continuum](data/standard-production.csv#L28 "photons_1_continuous") had no clear gain. These are first-interaction timings. Charged-particle feedback and the rest of a cascade can dominate whole-run cost.

### Quantum channeling

[Planar MCWF propagation](../../src/pyrite/montecarlo/channeling/mcwf.py#L97) gathers a matrix per live trajectory once and reuses it for both half-steps. The [parent solver](../../src/pyrite/montecarlo/channeling/density.py#L350) explicitly zeros all entries outside the active subspace. The view ends at the last active slot across all blocks and refreshes when the basis changes. It keeps gaps in slot order, full midpoint states for jump decisions, thresholds and RNG ordering.

On Si(110) at 17 MeV with four blocks and 256 electrons, the initial basis needed at most 7 of 33 coordinates per block. A gather thus used 49 entries per live trajectory instead of two gathers of 1,089. The original [33-state trial](data/standard-production.csv#L36 "quantum_16_256_7") fell from 416 to 197 ms. [With stopping and basis updates](data/standard-production.csv#L37 "quantum_16_256_913") it fell from 461 to 270 ms. [17 states](data/standard-production.csv#L39 "quantum_8_256_7") gave 184 → 129 ms and [16 trajectories](data/standard-production.csv#L38 "quantum_8_16_9") gave 22.4 → 20.3 ms. Prepared-solver runs include entry sampling and final densities. All returned fields were bitwise equal, including jump counts, loss depths and owners. [Regression tests](../../tests/montecarlo/quantum/test_channeling_mcwf.py) compare with dense steps through gaps, empty blocks and multiple reprojections.

### Reuse diffraction solutions across independent seeds

The [DBR](../../src/pyrite/montecarlo/spectrum/diffracted_brem.py#L552) and [Kossel](../../src/pyrite/montecarlo/spectrum/diffracted_characteristic.py#L150) fields depend on the slab, direction, couplings and fine grid. Independent histories change the source depth histograms that multiply those fields. Prototype retained only those deterministic arrays within a batch of three 64-history MoS₂ cases, with exact keys and a 64 MiB array-and-key budget. It kept all fresh transports, source histograms, final dot products and deposition.

At [fixed geometry](data/standard-production.csv#L17 "fields_same"), 26 of 39 calls were reused and batch time fell from 1,467 to 916 ms, including cache construction. Arrays occupied 43.56 MB. At [three different tilts](data/standard-production.csv#L18 "fields_vary"), no calls were reused and time was essentially unchanged, 1,533 → 1,526 ms. All scientific digests matched. Prefer this for repeated seeds or identical optical configurations. Include response model, backend, precision and support flags in any longer-lived key. Do not pay the memory cost across a changing-geometry sweep.

### Coherent formation factors

In the [eager CPU path](../../src/pyrite/montecarlo/spectrum/cxr/_batched_finalize.py#L257), a reflection can need both all-electron and electron-grouped powers. Their [formation profiles](../../src/pyrite/montecarlo/spectrum/cxr/_formation.py#L322) can be identical even when phase arithmetic, electron order and group chunk sizes differ. Preserve the two phase calculations, both field reductions and the physical-population blend.

A one-entry cache missed every request at 128 and 512 histories. A bounded cache for one reflection at a time matched the stable electron permutation and energy slices. It compared the actual grid, dispersion and all formation inputs before reuse. [128 histories](data/standard-production.csv#L67 "tiles_coherent_128") took 131 → 108 ms. [512 histories](data/standard-production.csv#L68 "tiles_coherent_512") took 430 → 340 ms and reused 3,249,600 complex formation values across 32 group requests with a 13.0 MB buffer. Both cases used a 64-electron physical bunch and produced identical scientific digests. Larger products fall back beyond the 16 MiB buffer cap. Check sliced energy omission, cutoffs, stacks, state ordering and dtype. GPU streaming already has different code.

The underlying coherent fixtures issued a divide warning in both routes. The 16-history default-charge control also reported unresolved coherent power with 240 negative estimates among 400 bins. The audit retained those values and warnings. No accuracy claim relies on that small control.

### Where the gain was small or already available

**Do not prioritize the root shortcut yet.** Early numerator rejection and bracket reuse skipped about half the [HOPG pairs](data/standard-production.csv#L40 "roots_h") before the [in-medium iteration](../../src/pyrite/montecarlo/spectrum/cxr/_kernels.py#L713) and preserved digests. Whole-case median ratios ranged from 0.86× to 1.10× across four noisy comparisons. Changing packing and loop structure costs time. Reconsider only if rejection can happen before materializing the segment–reflection arrays and can be shown to help a representative full run.

**Use existing orchestration first.** [simulate_trajectories](../../src/pyrite/campaign/trajectories.py#L30) and [score_spectra](../../src/pyrite/scoring.py#L93) already support compatible transport reuse. [Directional scoring](../../src/pyrite/montecarlo/runner/directions.py#L27) already shares one transport and resolves a joint observation grid. A direction-only consumer can avoid the extra scalar evaluation through [run_case_directions](../../src/pyrite/montecarlo/runner/case_driver.py#L209) where eligible. A remaining candidate is reusing [unattenuated characteristic depth yields](../../src/pyrite/montecarlo/spectrum/diffracted_characteristic.py#L71) across directions on the same rows, composition and cutoffs. Measure that before adding a cache. Detector response and directional escape still vary.

## Scope of the evidence

These CPU checks cover the fixtures and execution modes stated above. Generalizing the remaining prototypes requires independent checks of memory limits, invalidation, fallback, mixed coverage and restart behavior. See [qualification for further changes](README.md#qualification-for-further-changes).
