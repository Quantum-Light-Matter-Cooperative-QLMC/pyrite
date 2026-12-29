# Fast math

**`math="fast"` now enables eligible CPU FP64 final scoring in normal runs.** Use `KernelTuning(math="fast")` in Python. The default is `reproducible`. Read the [runtime criteria and limitations](../../docs/repo-design/compute/cpu-fast-math.md#final-cpu-spectra) before using weak lines or narrow bands. The [audit runner](compare.py) provides matched comparisons and additional experimental variants.

[Overview](README.md) · [Production timings](data/fast-production.csv) · [Original timings](data/fast-math.csv) · [Coarse signals](#coarse-spectra-and-the-14-result) · [Dense grids](#dense-line-grids) · [Continuum](#continuum-sampling) · [Reproduction](README.md#reproduction)

The original experiments used PyRITE `2952bed1f`. References to the earlier fast mode below mean FMA contraction without the final scoring shortcuts. **Active** means the reference exceeds 10⁻⁶ of its peak. **Strong** means above 10⁻³. These are reporting thresholds. Bin errors are relative to the corresponding reference value. Integral changes use trapezoids on the stated axis. Relative L1 is the sum of absolute differences divided by the sum of absolute reference values at the nodes. It is unweighted and differs from an integral on graded axes.

## Production dispatch

The [runner](../../src/pyrite/montecarlo/runner/absorption_pruning.py) permits each shortcut only during its corresponding unpruned final evaluation. The approximation leaves transport, selection, adaptive monitors and band integration alone. The earlier single-pass selector stress test explains why this boundary matters. The [fast model marker](../../src/pyrite/_math_mode.py) now separates fast checkpoints from the earlier kernel generation.

| Eligible final score | Production method | Important exceptions |
|---|---|---|
| [Coarse lines](../../src/pyrite/montecarlo/spectrum/cxr/_fast_lines.py) | Guarded 100 radian wings and a short sinc² polynomial | Keep off-grid unresolved lines and near phase repeats on direct support. Decline a batch if the potential wing contribution is large compared with the central samples. |
| [Dense lines](../../src/pyrite/montecarlo/spectrum/cxr/_fast_dense.py) | 12-point Chebyshev blocks on smooth intervals | Keep hard window boundaries and sum short fragments directly. Retain the original scorer for unsuitable rows. |
| [Covered continuum](../../src/pyrite/montecarlo/spectrum/_brem_cpu_fast.py) | Sample every eighth node with edge, cutoff and peak checks | Keep the full axis in the result. Unordered grids, band weights and native or uncovered paths retain their original implementations. |

The line methods require automatic node support and a single nonnegative target. Explicit support, grouped formation, coherent sums and polarization outputs keep their current calculations. If the line selection pass itself supplies the final spectrum, it retains the original scoring for that pass.

## Production measurements

The full CPU FP64 quickstart on [1353d5a64](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/tree/1353d5a648d7f4cca68d7f41c84124722a0ca779) used seed 1 and the same [standard changes](STANDARD.md#production-measurements) throughout. **Previous fast** keeps FMA contraction and disables only the new final scorers. **Reproducible** compares the two production modes directly. Each row gives the median and range of four alternating pairs after two warm-ups per arm. Timings include transport, selection, monitoring, scoring and assembly. They exclude JIT warm-up and output comparisons.

| Full HOPG quickstart | Baseline, s | Production fast, s | Speedup | Faster pairs |
|---|---:|---:|---:|---:|
| [Previous fast, 1 thread](data/fast-production.csv#L2 "fast_quickstart_one") | 28.99 (26.78–35.52) | 5.50 (5.27–5.71) | 5.27× | 4/4 |
| [Previous fast, 4 threads](data/fast-production.csv#L3 "fast_quickstart_four") | 10.87 (10.40–11.70) | 3.98 (3.59–4.08) | 2.73× | 4/4 |
| [Reproducible, 1 thread](data/fast-production.csv#L4 "modes_quickstart_one") | 39.18 (36.26–42.48) | 5.80 (5.36–7.03) | 6.76× | 4/4 |
| [Reproducible, 4 threads](data/fast-production.csv#L5 "modes_quickstart_four") | 15.18 (14.23–15.93) | 4.53 (4.20–5.08) | 3.35× | 4/4 |

The [raw samples](data/fast-production.csv) include separate scientific digests for each arm. On each thread count, both comparisons produced the same fast digest. The reproducible digest matched the [standard checks](data/production-checks.csv). The one-thread and four-thread fast results use different reduction orders. Compare times within a row. Host load varied across runs.

Each run converged at 1,821 line and 267 continuum histories with eight reflections and 127,018 segments. The dense scorer handled 478,193 of 486,316 line rows. The continuum kernel sampled 358 energies in addition to the per-row cutoff corrections. All 218,127 line nodes and 2,772 continuum nodes remained in the result. The [runner](compare.py) collected work counts in the first warm-up and checked that every timed run reproduced its digest.

Replaying the [original audit code](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/tree/56718b624/checks/cpu_algorithms/fast) with production shortcuts disabled reproduced both archived `incremental_full` trial digests in [quickstart.json](data/quickstart.json). Comparing that prototype directly with the production scorer, only the line spectrum differed. Its maximum absolute difference was 5.58 × 10⁻¹⁶ of peak or less on both thread counts. Production adds the remaining rows in a separate reduction. Both continuum arrays matched exactly.

Compared with the earlier fast and reproducible baselines, only `spec`, `brem` and `brem_wide` changed. Against reproducible mode, the largest active-bin changes were 0.000256% for lines and 0.3051% for the wide continuum. The sum of lines, characteristic emission and continuum on the line grid changed by at most 0.0694% in active bins and 0.000356% in strong bins. Its integrated yield changed by −0.326 ppm. The main peak stayed at the same energy and no negative bins appeared. For coarse grids see the [24-case comparison](#what-changed-across-seeds).

## Fast scoring on its own

The first two historical comparisons used the original CPU scheduler in both arms. The last two include the standard first-block and band changes in both arms, as the [current runner](compare.py) does. The baseline used the earlier fast mode. The trial adds 12-point blocks with a short sine polynomial for dense line spectra and samples the continuum less often, correcting cutoffs and refining peaks. Each row is four alternating pairs on the full, uncapped HOPG quickstart.

| Planner in both arms | Earlier fast, s | Prototype, s | Ratio | Faster pairs |
|---|---:|---:|---:|---:|
| [Original, 1 thread](data/fast-math.csv#L9 "fast_only_one") | 34.65 (33.57–36.34) | 10.09 (9.55–10.54) | 3.43× | 4/4 |
| [Original, 4 threads](data/fast-math.csv#L8 "fast_only_four") | 11.45 (11.35–11.59) | 5.06 (4.70–5.48) | 2.26× | 4/4 |
| [Standard changes already active, 1 thread](data/fast-math.csv#L31 "incremental_full_one") | 27.29 | 5.32 | 5.13× | 4/4 |
| [Standard changes already active, 4 threads](data/fast-math.csv#L30 "incremental_full_four") | 11.59 | 3.97 | 2.92× | 4/4 |

The reference and trial digests in each row matched the corresponding earlier run for that worker layout. **Use only within-row ratios.** CPU load varied between experiments. The same 218,127 line and 2,772 continuum nodes were returned. Sampling and reflection records stayed identical to those of the fast-mode baseline. The line spectrum and the two continuum arrays changed.

### Which fast options to keep

| Application | Options in the audit | Why keep them |
|---|---|---|
| Coarse lines | `coarse="direct"`, `"guarded"`, `"plain"`, `"short"` | Polynomial with current support, guarded 100 rad, plain 100 rad and 25 rad. The last two trade weak-bin accuracy for additional speed. |
| Dense lines | `order="tight"`, `"medium_poly"`, `"low_poly"`, `"wide"` | 24, 12 or 8 samples, or wider 12-point blocks. Start with 12 and 100 rad. The 24-point choice also changes rounding. |
| Covered continuum | `continuum="original"`, `"focus8"`, `"focus16"`, `"knots_focus16"` | Keep the original continuum or try coarser steps with direct checks near cutoffs and peaks. Disable this approximation when continuum error dominates the intended measurement. |
| Other numerical changes | [Further experiments](#other-fast-math-candidates) | Transposed shell or detector reductions, diffraction stepping, FFT blur and cheaper dielectric suppression all change arithmetic. Some remain unsuitable for use near decisions or exact zeros. |

These labels belong to the [audit](fast/scoring.py). Its default trial uses the normal runtime, equivalent to `guarded` on coarse grids, `medium_poly` on dense grids and `focus8` on the continuum. Other variants remain available through the audit command.

Twenty-two route checks exercised all four coarse choices with fixed HOPG, Si and MoS₂, reproducible cases, explicit support, ordinary single-pass selection and the constructed selection boundary. They matched the earlier output of each eligible choice and the current output on every bypass. Ten additional checks exercised the guarded route with both sets of changes loaded. A one-pass selector already owns the output spectrum, so the prototype keeps that whole calculation on the original path. Where selection is followed by a separate final score, the fast arithmetic runs only on that score.

The [cross-mode replay](data/quickstart.json) ran both scopes on the full reproducible quickstart. The fast methods recorded zero calls and the output matched the current reproducible digest. With fast math enabled, the largest active-bin changes versus reproducible math were 0.000256% for lines, 0.3051% for the wide continuum and 0.0694% for the summed spectrum. The selector and both stopping records matched in all three runs.

## What you can try now

To compare both modes on the full quickstart, run the [paired commands](README.md#reproduction) with `fast --case quickstart --vs-reproducible`. To isolate the gain over the earlier FMA scorer, omit `--vs-reproducible`.

### Historical explicit-support control

Before integration the original audit compared these two settings on a single [Case](../../src/pyrite/montecarlo/case.py). Today the first setting permits guarded fast scoring, so the following pair has a different interpretation.

```python
from dataclasses import replace

control = replace(case, math="fast", node_support_cutoff="auto")
trial = replace(control, node_support_cutoff=100.0)
```

On the original revision, the trial gave the same scientific digest as the unguarded 100-radian candidate on all four coarse fixtures. Median full-case times for earlier fast → fast with explicit support were [155 → 128 ms for HOPG](data/fast-math.csv#L72 "optin_existing_h_100"), [168 → 134 ms for Si](data/fast-math.csv#L78 "optin_existing_s_100"), [635 → 563 ms for MoS₂](data/fast-math.csv#L76 "optin_existing_m_100") and [187 → 178 ms for HOPG with measured selection](data/fast-math.csv#L74 "optin_existing_ha_100").

An explicit positive [node support cutoff](../../src/pyrite/montecarlo/spectrum/cxr/_setup.py#L504) enables analytic tails for **all** supported rows, even under reproducible math. It also [affects reference-grid selection](../../src/pyrite/montecarlo/runner/reflection_cutoff.py#L577) in some automatic bandwidth cases. Explicit 25 radians produced different digests from changing only unresolved rows in every tested case. Leave automatic support in place for the guarded shortcut.

## Coarse spectra and the 1.4% result

**Keep the faster wing treatment in the opt-in evaluation.** In the [original HOPG case](data/fast-math.csv#L92 "optin_h_100"), the worst active bin at 6,904.8 eV decreased by 1.413%. Its reference intensity was 4.95 × 10⁻⁶ of the peak, so the change there was about 7 × 10⁻⁸ of the peak. Five of 266 active bins exceeded 1% relative error. The largest change above 0.1% of peak was 0.0120%. The integrated change was −2.20 ppm. The largest active-bin difference dropped to 0.662% after an illustrative Gaussian blur of 130 eV FWHM and to 0.000339% when including the original continuum without blur. Each comparison uses its own reference peak and mask. A background-subtracted measurement can still see the full wing error.

The [error table](data/coarse-errors.csv) includes 0 and 130 eV blur, lines and lines plus continuum, and six peak thresholds. Join on `experiment` to compare error with elapsed time or use the [offline viewer](README.md#evidence).

The baseline was the original fast mode. The following table uses full fixed-family runs, one seed per material. Entries are **percent of wall time saved / worst relative change in an active line bin**. The measured savings already include transport, setup, selection when applicable, all scoring and reduction.

| Work done in the prototype | HOPG | Silicon | MoS₂ |
|---|---:|---:|---:|
| Original support, short polynomial | [12.3% / 0.000139%](data/fast-math.csv#L125 "optin_poly_h") | [12.2% / 0.000139%](data/fast-math.csv#L128 "optin_poly_s") | [8.5% / 0.000087%](data/fast-math.csv#L127 "optin_poly_m") |
| 100 rad, original sine and reducer | [17.2% / 1.413%](data/fast-math.csv#L92 "optin_h_100") | [18.5% / 1.128%](data/fast-math.csv#L144 "optin_s_100") | [11.5% / 0.508%](data/fast-math.csv#L96 "optin_m_100") |
| 100 rad, polynomial | [20.3% / 1.413%](data/fast-math.csv#L117 "optin_poly100_h") | [22.0% / 1.128%](data/fast-math.csv#L120 "optin_poly100_s") | [12.1% / 0.508%](data/fast-math.csv#L119 "optin_poly100_m") |
| 100 rad, polynomial and both checks | [17.7% / 0.660%](data/fast-math.csv#L110 "optin_outer_h") | [19.0% / 0.822%](data/fast-math.csv#L113 "optin_outer_s") | [12.4% / 0.437%](data/fast-math.csv#L112 "optin_outer_m") |
| 25 rad, polynomial | [21.1% / 1.420%](data/fast-math.csv#L121 "optin_poly25_h") | [24.2% / 1.124%](data/fast-math.csv#L124 "optin_poly25_s") | [16.5% / 0.571%](data/fast-math.csv#L123 "optin_poly25_m") |

### Three separate choices

1. **Evaluate fewer nodes.** For the automatic incoherent node scorer, [the original planner](../../src/pyrite/montecarlo/spectrum/cxr/_node_window.py#L239) widens unresolved rows to the entire grid when phase step `a ΔE > π/4`. In the coarse [HOPG fixture](data/fast-math.csv#L12 "fast_windows_h") that applies to 82,600 of 85,576 rows. The fast planner also lets those rows use the existing analytic, phase-averaged tail beyond the chosen radius. It preserves 100 radians on resolved rows and retains the direct fallback for broad supports. The 25-radian coarse variant shortens **only** unresolved rows. Throughput and error for six cutoffs from 200 to 6.25 radians are in the [HOPG](data/fast-math.csv#L12 "fast_windows_h"), [silicon](data/fast-math.csv#L24 "fast_windows_s") and [MoS₂](data/fast-math.csv#L18 "fast_windows_m") records.
2. **Fuse the work.** The [short-grid implementation](../../src/pyrite/montecarlo/spectrum/cxr/_fast_lines.py) calculates each radius, sums the near contribution and deposits three moments in one pass. It tabulates reciprocal grid separations once, uses 32 ordered partial sums and reuses the existing tail convolution. The center has zero tail correction. The fast scorer accepts single-target, nonnegative, uniform FP64 inputs in a narrow size range. Unsupported rows take the original code path. In [automatic HOPG](data/fast-math.csv#L118 "optin_poly100_ha"), four rows exceeded the tested phase range. A per-row fallback let the other 21,943 use the shortcut.
3. **Make each remaining sine cheaper.** Reduce `y` modulo π to `d` and approximate `sin(d)/d` by a cubic in `d²` at four Chebyshev roots. Square the product with `d/y` and handle `y = 0` exactly. The largest observed absolute sinc² error was 1.526 × 10⁻⁶ in 545,491 samples. The polynomial constant is slightly below one, so its small-argument limit differs from the explicit zero branch. The [runtime test](../../tests/montecarlo/spectrum/test_fast_lines.py) covers zero, phase folds and large phases. The sample maximum is empirical.

**Isolating the cheaper sine.** With identical loop layout and support in both arms, it saved [10.5% in HOPG](data/fast-math.csv#L148 "optin_sine_h"), [10.4% in Si](data/fast-math.csv#L152 "optin_sine_s") and [7.9% in MoS₂](data/fast-math.csv#L150 "optin_sine_m") on complete direct-support cases. After the 100-radian shortcut those incremental savings fell to 1.8%, 2.3% and 3.7%. Most of the calls had already disappeared. The [isolated scorer](data/fast-math.csv#L106 "optin_micro_s") reached 8.81× on the narrowest tested packed Si variant, compared with 1.32× for its full case.

### When the phase average fails

A uniform grid can revisit nearly the same phase of every oscillation. Averaging sin² to one half then has systematic error. A deliberate stress input uses 1,024 identical lines, spacing 10 eV, phase step π, and a center 40.01 grid steps below the first energy. All samples are close to zeros. Replacing the whole visible tail overestimated this tiny integral by a factor of about 507. A phase check alone caught this exact case but missed a nearby case at π + 0.02 radians per sample, where the error was −27.2%.

The [two checks](../../src/pyrite/montecarlo/spectrum/cxr/_fast_lines.py) keep unresolved rows direct when the center falls outside the grid **or** the phase step is close to a multiple of π. For the latter, let `R` be the candidate half-window in bins and `δ` the distance from `a ΔE` to the nearest multiple of π. This experiment used `δ(R+1) < 0.5`. The polynomial still applies to eligible direct rows. The second stress run reduced those two discrepancies to about 1.51 and 0.22 ppm. This heuristic does not bound the error of all other rows. An in-grid center with small detuning still produced a 0.068% integral error in the stress test. Compare the phase threshold choices for [HOPG](data/fast-math.csv#L80 "optin_guard_h"), [Si](data/fast-math.csv#L88 "optin_guard_s") and [MoS₂](data/fast-math.csv#L84 "optin_guard_m").

**Earlier selector experiments.** These deliberately widened the scope beyond the final-only gate. In [automatic HOPG](data/fast-math.csv#L111 "optin_outer_ha") the two checks saved 4.0% of case time. The worst active bin changed by 1.85%. All eight reflections, the set digest and the 8 Å⁻¹ cutoff matched. The estimated tail fraction changed from 0.0001656227 to 0.0001656242, below the 0.001 threshold on both sides. The [phase check alone](data/fast-math.csv#L130 "optin_protected_ha") lost 6.5% of time on this small case. On a limited MoS₂ selection, [the guarded option](data/fast-math.csv#L146 "optin_shell_guard_ma") saved 12.2% and [the short option](data/fast-math.csv#L147 "optin_shell_short_ma") saved 19.2%. Both selected the same 280 reflections as the control and both hit the 6 Å⁻¹ limit **without convergence**. These are 32-history workload checks, seed 513. Prefer retaining current selection scoring or rechecking marginal decisions before accelerating any pilot that controls which shells enter the result.

### A decision can amplify a small numerical change

I deliberately placed the tolerance at the midpoint between the HOPG control and guarded tail estimates, 0.000165623427. This is a constructed threshold test, chosen after seeing the estimates. It tests the failure mode only. The current selector stopped at eight reflections. The guarded and explicit 100-radian variants continued to ten. They then converged, but integrated line yield changed by about +0.669%, compared with only −2.98 ppm for the guarded run with the usual tolerance. A different reflection set also altered the continuum correction. A numerical change can affect both components through one decision.

A diagnostic replay checked every visited shell’s net tail, line tail and decay comparisons for proximity to a decision boundary. The illustrative trigger was a 0.1% relative margin. It intentionally checks earlier shells because the *final* tail can look comfortably below the threshold after an extra shell. Repeating just the selector with current scoring on the same tracks restored the [full reference digest](data/fast-math.csv#L134 "optin_recheck_stress"). This cost 323 versus 177 ms. The [ordinary run](data/fast-math.csv#L133 "optin_recheck_ordinary") needed no replay and took 166 versus 171 ms. The margin is heuristic. A narrow pilot speedup with an expensive miss favors keeping original selection arithmetic on one-pass automatic axes until there is a reliable bound. Use the faster scorer after selection on paths that already score separately.

The current final-only gate bypassed this single-pass case entirely and preserved the eight-reflection output and the full reference digest. It needed no second pass.

### What changed across seeds

Each row below summarizes eight matched seeds on each of three 400-node cases. All four candidate methods preserved all 24 main peak positions and produced no negative values. Percentages are the largest absolute per-bin relative differences over the 24 cases. The integral column gives the largest absolute relative change in the trapezoidal integral, in parts per million. The last column describes HOPG, Si and MoS₂ separately.

| Candidate | Active bins >10⁻⁶ | Strong bins >10⁻³ | Integral, ppm | Worst weak-bin mean shift in single-run SDs |
|---|---:|---:|---:|---|
| Short polynomial, original support | 0.000181% | 0.000166% | 0.072 | ≤0.000010 for each |
| 100 rad, original sine | 1.443% | 0.115% | 8.43 | 0.352 / 0.120 / 0.043 |
| 100 rad, polynomial and both checks | 1.384% | 0.0976% | 4.10 | 0.247 / 0.058 / 0.039 |
| 25 rad, polynomial | 4.933% | 0.152% | 13.32 | 0.333 / 0.118 / 0.049 |

For the last column, take the absolute mean paired difference at each bin divided by the sample standard deviation of a single reference run at that bin. Use bins whose mean reference lies between 10⁻⁶ and 10⁻³ of its peak and has positive variance. Report the largest ratio per material. The 4.93% outlier occurred at 9,190.5 eV in silicon, seed 375, at 7.97 × 10⁻⁶ of peak. A small mean difference relative to single-run noise can become important when increasing histories or averaging runs. Eight seeds provide a diagnostic. Statistical equivalence remains open.

[Per-seed errors and peak locations](data/seed-errors.csv) include all 24 cases for each method. Replaying the same seeds through production fast and reproducible modes reproduced the guarded 100-radian row to the precision shown. The largest difference from the archived `guard` values of `max_active` was below 5 × 10⁻¹³ as a fraction. Only the line spectrum changed. Use `fast --case silicon --seed 983 --vs-reproducible` in the [paired runner](README.md#reproduction) to reproduce the worst active-bin result.

**Isolated wing timings.** [The automatic policy](../../src/pyrite/montecarlo/spectrum/cxr/_setup.py#L524) keeps under-resolved lines direct. Forcing the existing 100-radian window onto all captured coarse rows made the isolated reducer 2.48–4.42× faster. Total integral shifts stayed below 3 × 10⁻⁶, yet some points above one millionth of peak changed by [1.41% in HOPG](data/fast-math.csv#L183 "wings_h"), [1.14% in Si](data/fast-math.csv#L185 "wings_s") and [0.51% in MoS₂](data/fast-math.csv#L184 "wings_m"). [The seed comparison](#what-changed-across-seeds) measures the tradeoff over 24 cases, adds checks for aliasing, and compares the wing treatment with cheaper direct evaluation. The worst HOPG discrepancy above was in a bin at about five millionths of peak. Use separate criteria for the weak features and the signal to be measured. When shell selection is sensitive, preserve its original arithmetic.

## Dense line grids

On a fine axis, many lines change slowly across neighboring nodes. [The 12-point version](../../src/pyrite/montecarlo/spectrum/cxr/_fast_dense.py) groups eligible smooth intervals into aligned blocks. It evaluates a row at internal Chebyshev points, sums there and reconstructs all output nodes after accumulation. The production setting uses 32-node leaves, a near-field phase span ≤4 radians and a far-block width at most half its minimum distance to the pole. Window boundaries split the blocks. Unsupported rows keep the original reducer. The [dispatcher](../../src/pyrite/montecarlo/spectrum/cxr/_fast_lines.py) sends only unprocessed rows to the original reducer. Each converted row already includes both wings, as in the 24-point calculation in the [earlier experiments](#earlier-high-accuracy-line-experiments).

These [isolated comparisons](data/fast-math.csv#L63 "optin_dense_hp") use the same 43,715 HOPG rows and 90,413-node axis, with the earlier **24-point prototype** in the baseline arm. Each trial has its own baseline near 250 ms. Errors are relative to the original reproducible result. The shorter windows here change **resolved** rows, which makes the cost of relaxing support more visible.

| Trial | Median, ms | Ratio vs 24 points | Max active-bin change | Max strong-bin change |
|---|---:|---:|---:|---:|
| 12 points, 100 rad, original sine | 156 | 1.59× | 0.000322% | 0.000322% |
| 12 points, 100 rad, polynomial | 143 | 1.75× | 0.000880% | 0.000880% |
| 8 points, 100 rad, polynomial | 128 | 1.96× | 0.480% | 0.480% |
| 12 points, twice the phase span and far ratio | 123 | 2.02× | 0.792% | 0.792% |
| 12 points, 50 rad, original sine | 137 | 1.97× | 6.33% | 4.08% |
| 8 points, 25 rad, polynomial, wider far blocks | 100 | 2.55× | 18.22% | 5.65% |
| 8 points, 12.5 rad, polynomial, wider far blocks | 101 | 2.54× | 33.49% | 7.34% |

**Spend the error first on interpolation order.** The eight-point or wider-block choices keep the strong-bin error below 0.8% in this sample. Reducing the resolved window to 50 radians was slower than widening blocks here and changed strong bins by over 4%. The shortest window gave no additional measured gain over 25 radians. All remain in the evidence for applications with different objectives.

[Complete HOPG case](data/fast-math.csv#L172 "optin_tree_medium_poly_hp") with 12 points and the polynomial went from 1,363 to 262 ms versus earlier fast. A [second case at 35°](data/fast-math.csv#L171 "optin_tree_medium_poly_hold"), seed 368 and 256 histories, went from 763 to 200 ms, with a maximum active-bin difference of 0.00232%. These use automatic line grids and fixed families. The [capped quickstart](data/fast-math.csv#L169 "optin_tree_medium_poly_cap") and [uncapped quickstart](data/fast-math.csv#L170 "optin_tree_medium_poly_full") also exercised adaptive scheduling. The uncapped line integral differed from reproducible math by +0.0354 ppm with identical stopping and selection outcomes. These accuracy measurements cover specific runs. The ideal 24-point error analysis below does not apply to the 12-point polynomial method.

### Tighter 24-point option

The [24-point check](compare.py) ran behind exactly the same final-only gate with the original sine evaluation and continuum. The [90,413-node case](data/fast-math.csv#L11 "fast_tight_hp") took 1,823 → 444 ms against earlier fast. The [second tilt and seed](data/fast-math.csv#L10 "fast_tight_hold") took 1,141 → 375 ms. Maximum active-bin differences relative to reproducible math were 6.30 × 10⁻¹⁰ and 8.34 × 10⁻¹⁰ as fractions. Each case kept its main peak and the original grid warning. The measured error is small but nonzero, so this remains a fast-only option.

## Continuum sampling

The [covered CPU BremsLib kernel](../../src/pyrite/montecarlo/spectrum/_brem_cpu_fused.py#L235) already groups photon runs by interpolation interval, skips kinematically impossible energies and reuses angular brackets. It still evaluates suppression, escape and cross sections for almost every allowed combination of segment and photon energy. The [implementation](../../src/pyrite/montecarlo/spectrum/_brem_cpu_fast.py) removes most of those evaluations while retaining the requested grid.

1. Sample every eighth energy and the endpoints. Include both sides and neighboring bins of steep or rapidly changing layer attenuation. The production scorer flags absolute slopes above 5 in log attenuation versus log energy, adjacent slope changes above 1 or log-energy gaps above 0.01. These are heuristics. Known material edges should take priority where available.
2. Accumulate the existing covered FP64 kernel on this smaller axis. Reconstruct photon energy times spectral density linearly in energy, then divide by energy. This factors out the explicit inverse photon energy in the cross section.
3. A row contributes only for `0 < k ≤ T`. In the interval containing its cutoff, subtract the row’s interpolated contribution and evaluate the original expression at the allowed interior samples. Keep all energies above the largest cutoff zero. Fall back on invalid or negative results.
4. Directly rescore any remaining bins within 0.5% of the estimated maximum. This tracks the location of a broad peak. It cannot guarantee recovery of an entirely missed feature.

In the combined run, the approximation is scoped to [final continuum scoring](../../src/pyrite/montecarlo/runner/absorption_pruning.py#L70) with pruning off. Adaptive monitors, shell selection, diffraction, band weights and characteristic scoring keep their current paths. The thinning acts only on a covered kernel. Other contributions, including separate event contributions, retain their original treatment.

| Retained continuum call, stride 8 with peak refinement | Full → selected energies | Time, ms | Ratio | Max active-bin change | Integral, ppm |
|---|---:|---:|---:|---:|---:|
| [HOPG quickstart scene, 128 histories](data/fast-math.csv#L135 "optin_refine_example") | 2,772 → 358 | 428 → 79.3 | 5.40× | 0.312% | +1.92 |
| [MoS₂, 64 histories](data/fast-math.csv#L138 "optin_refine_m") | 2,049 → 330 | 159 → 46.8 | 3.40× | 0.0450% | −18.5 |
| [Si, 64 histories](data/fast-math.csv#L141 "optin_refine_s") | 2,049 → 298 | 22.8 → 11.4 | 1.99× | 0.730% | −12.1 |

These timing rows cover final continuum scoring on retained segments only. The fixtures used the actual quickstart continuum grid with fixed histories and no measured selector, and purpose-built graded MoS₂ and Si grids from 500 eV to the beam energy plus two out-of-range nodes. Every refined run matched the position and height of the broad maximum and preserved the zero mask. The coverage is limited to the measured grids and seed for each material.

**Two examples of why the exceptions matter.** [Bare stride 8](data/fast-math.csv#L45 "optin_continuum_example") crossed an attenuation edge at 288.064 eV, causing a 1,323% local error at 4.1% of peak despite a 95 ppm integral shift. Guarding the edge alone left a 77.5% error at 29,962.5 eV near the endpoint. Correcting each cutoff brought the maximum down to 0.312%. On [MoS₂](data/fast-math.csv#L51 "optin_continuum_m") and [silicon](data/fast-math.csv#L57 "optin_continuum_s"), even with the cutoffs corrected, the coarse interpolation moved the broad maximum by −9.00 and +2.84 eV, respectively. Rechecking 48 and 37 additional energies restored both peaks.

**Keep higher-error options available for exploration.** Using stride 16 with local cubic interpolation of `log(k × density)` against `log(k)` on smooth intervals below the lowest electron cutoff gave [6.88× on the HOPG fixture](data/fast-math.csv#L154 "optin_smooth_example") with a 0.416% maximum relative change. The [MoS₂](data/fast-math.csv#L158 "optin_smooth_m") and [silicon](data/fast-math.csv#L162 "optin_smooth_s") runs still moved the broad maximum without peak refinement. Additional anchors at reduced-energy knots scaled by electron-energy quartiles and peak refinement brought silicon to 0.0555% at 2.08×. On HOPG the extra anchors cost more time and gave no corresponding reduction of the worst bin. Choose the variant by the observable and grid.

## Earlier combined measurements

These rows include standard scheduling gains. The earlier combined prototype ends the first transport chunk at the earliest possible independent continuum stop, evaluates smooth line contributions on short polynomial grids and skips most continuum energies. The final continuum step preserves both sides of sharp attenuation changes and corrects the electron cutoffs. The line and continuum output axes stay unchanged. These timings include transport, selection, monitors, all scoring and assembly of the result.

| Paired whole case | Earlier fast | Prototype | Ratio | Reference and trial |
|---|---:|---:|---:|---|
| [Original quickstart, 1 thread](data/fast-math.csv#L167 "optin_stack_one_all_full") | 27.60 s | 4.61 s | 5.99× | All three changes |
| [Original quickstart, 4 threads](data/fast-math.csv#L166 "optin_stack_four_all_full") | 10.92 s | 3.30 s | 3.31× | All three changes, eight ordered partial sums |
| [Original quickstart, 1 thread](data/fast-math.csv#L170 "optin_tree_medium_poly_full") | 30.50 s | 5.83 s | 5.23× | Scheduling and dense lines only |

All three comparisons favored the prototype in every timed pair. Each row has an independent baseline. The [capped incremental test](data/fast-math.csv#L168 "optin_stack_one_extra_cap") held scheduling and the accelerated line calculation fixed in both arms. Adding just the continuum approximation removed a further 19.1% of wall time, from 3.39 s to 2.74 s. The cap at 320 line histories made that comparison statistics-limited.

**Where the work went.** The first request dropped from 1,024 histories to 267. On this seed, those 267 sufficed for the continuum. The two eligible line-scoring calls covered 486,316 rows. Their planned sinc² evaluations fell from 15.10 billion to 441 million, plus 150 million rational tail samples and interpolation. The final continuum used 358 of 2,772 grid energies for full row sums. The number of physically active row–energy cells directly evaluated fell from 49.41 million to 6.46 million including cutoff corrections. These counts exclude the work of reconstructing spectra and choosing samples. Wall times include it.

**What changed.** The full comparisons kept 127,018 segments, 218,127 line nodes, all 2,772 continuum nodes, both stopping records, the measured shell record and all eight selected reflections. Both sampling populations converged, at 1,821 line and 267 continuum histories. No warnings were recorded. The four-worker reduction added about 25.3 MiB of partial sums. Its scientific digest matched a one-worker replay with the same eight partials. The single-accumulator run has a different summation order.

| Observable, full combined runs versus earlier fast | Max active-bin difference | Relative integral change | Peak |
|---|---:|---:|---|
| Lines, including diffracted bremsstrahlung | 0.000256% | +0.0354 ppm | Main node unchanged |
| Wide continuum | 0.3051% | +1.97 ppm | Same node and height |
| Lines + characteristic emission + continuum on the line axis | 0.0694% | −0.326 ppm | Main node unchanged |

The largest error on **strong bins of the sum** was 0.000356%. For lines alone, the connected half-height width went from 3.73525097 to 3.73525080 eV. One strict local maximum moved from 5,733.267 to 5,733.200 eV, a single node. It was about 10⁻⁶ of peak and exceeded its higher neighbor by less than 2 × 10⁻⁸ of its own height. Counting strict maxima alone hides that shift.

**Decision.** The [standard track](STANDARD.md) qualifies scheduling separately. Fast mode uses the 12-point line calculation for eligible dense spectra. It retains the existing tail cutoff and the recorded weak-feature errors were small. The extra continuum approximation makes sense when the application tolerates the larger error of that component, particularly near absorption edges. A direct continuum fit can be more sensitive than the summed spectrum.

## Other fast-math candidates

These experiments predate the isolated fast scorer. They used private overrides and the reproducible baseline unless noted. Their timing rows are classified by where the change would belong. The production fast scorer covers final line and continuum scoring only. The selector below keeps its original arithmetic.

### Compute the shell selector's scalar directly

[Reflection selection](../../src/pyrite/montecarlo/runner/reflection_cutoff.py#L818) already has separate reference and band-mass paths. In eligible fixed-axis runs, it accumulates the shell spectra for reuse. The opportunity lies in the **continuum correction for each shell**.

[SelectionContinuum](../../src/pyrite/montecarlo/runner/lattice_share.py#L539) scores the uncorrected background once. Then [each shell](../../src/pyrite/montecarlo/runner/lattice_share.py#L593) can build a new corrected table, subtract it from the original and run the same track-length scorer over the same segments and selection energies, finally taking a weighted sum. Already shared setup, cached profiles, lookahead and zero-share logic should be retained where they help.

For fixed tracks and table coordinates, interpolation and the final integration are linear in the **already clamped** table values. If `A` maps a table to a spectrum and `q` integrates it, then `qᵀ A table = (Aᵀ q)ᵀ table`. Accumulate the contribution to the neighboring incident-energy, angle and reduced-photon-energy knots once per layer, direction and block. Keep the kinematic mask, moving top knot, physical unit factors, attenuation, suppression, path weights and primary normalization. Each shell then needs a small dot product.

| CPU case | Baseline → prototype, ms | What changed |
|---|---:|---|
| [HOPG 256, 30°](data/fast-math.csv#L2 "adjoint_ha_256") | 740 → 476 | Reuse weights with existing share tables |
| [HOPG 512, 20°](data/fast-math.csv#L3 "adjoint_ha_512") | 1,222 → 715 | Same method, second seed and tilt |
| [HOPG 256, cold corrections](data/fast-math.csv#L175 "sparse_shares_ha_cold") | 1,700 → 455 | Also construct only touched share entries |
| [HOPG 256, warm corrections](data/fast-math.csv#L176 "sparse_shares_ha_warm") | 200 → 131 | Same sparse method with reuse available |
| [MoS₂ 32, cold corrections](data/fast-math.csv#L177 "sparse_shares_ma_cold") | 1,880 → 829 | Two elements, diagnostic three-shell cap |

The first prototype retained the normal background, including its validation and a check of the projected value. The second prototype also bypassed the pilot-only full-table copy, angular integration and SDCS construction in [the table builder](../../src/pyrite/montecarlo/spectrum/brem_lattice_share.py#L574). It used the same kernel profiles and pointwise clamp, including the storage-dtype conversion before subtraction. It left final emission tables and their full provenance on the production path. “Cold” here means resetting only the lattice correction and profile caches before each timed call. All code was warm.

For HOPG 256, each of four shells saw the same 5,594 segments and 126 selection nodes. The sparse method needed 33,786 of 4,193,226 table entries per shell, about 0.8%. Its saved index and coefficient arrays occupied 300,320 bytes, excluding construction temporaries. In all five comparisons, the selected sets, convergence decisions and spectra matched. Maximum observed relative change in a nonzero shell share was 6.7 × 10⁻¹⁶. The MoS₂ fixture explicitly capped the search at 6 Å⁻¹. Both arms correctly reported nonconvergence. Its timings cover that limited test only.

**Guard the decision.** Rounding changes when the sums are transposed. Near cancellation, a tiny movement in a share can change a net yield, decay test or geometric tail ratio. Require a conservative error bound on the whole decision, with direct recomputation of ambiguous shells. Keep shell ordering, selection records, coverage and warnings intact. Start with one radiator, one block, matching axes, covered CPU FP64 rows and unchanged normalization. Bound storage by touched knots or a measured memory budget. Retain the ordinary path for mixtures with fallback models, angular integration, cone copies, distributed parts or differing table axes until qualified. Never cache trajectory-dependent weights globally.

### Diffracted emission on bin-mean grids

[Slab propagation](../../src/pyrite/montecarlo/spectrum/diffracted_brem.py#L196) and [Kossel scoring](../../src/pyrite/montecarlo/spectrum/diffracted_characteristic.py#L150) sample complex exponential fields at 64 equally spaced depth midpoints. Node scoring already ignores many fine energies that interpolation never reads. Bin means still need the full deposition integral. In the MoS₂ bin-mean profile, `_mode_exp` alone used 437 ms of CPU time.

The prototype retained the fine energy grid, both polarizations and the small-splitting branch. It factored out the common phase from intensities and the transmitted–diffracted cross term. For the difference exponential it used `expm1(z+h) = expm1(z) + (1+expm1(z)) expm1(h)`. The code stepped along the bounded direction and recomputed every eighth value directly. It falls back for unsupported depth sampling, grazing modes, small backward denominators and extreme exponents.

- [192 histories, 30°](data/fast-math.csv#L33 "modes_mp_288") took 3,367 → 2,586 ms, 1.30×. [96 histories, 25°](data/fast-math.csv#L34 "modes_mp_455") took 2,142 → 1,376 ms, 1.56×.
- All 26 slab calls were eligible. Compared independently before timing, the largest field-array difference divided by that array’s peak was 2.48 × 10⁻¹⁵. The largest such difference in either final spectrum was below 2.1 × 10⁻¹⁶. No peak shift or new negative output occurred. These two cases still carry grid-ceiling warnings.
- Timing includes a compiled loop replacing vectorized NumPy operations, so this comparison combines the algorithm and implementation. Qualify thin and thick slabs, strong absorption, backward and grazing transitions, mode degeneracy, zero-coupling and flux limits, destructive interference and weak characteristic features. Compare with native implementations separately.


### Detector response

Detector probes include setup on each timed call or batch.

- **One number per spectrum.** [Eagle integrated charge](../../src/pyrite/detectors/eaglexo_response.py#L400) with energy resolution enabled first blurs the entire spectrum. Apply the transposed Gaussian operator once to the trapezoidal charge weights `E/W` and fold in QE. Preserve the distinction between midpoint widths for redistribution and trapezoid weights for final charge, plus endpoint losses and input sanitization. On a graded 2,048-node grid, [eight dense inputs](data/fast-math.csv#L5 "detector_charge_8") took 432 → 52.6 ms including construction, with maximum relative charge difference 4.45 × 10⁻¹⁶. [A single dense input](data/fast-math.csv#L4 "detector_charge_1") broke even. Skip for one-off sparse inputs or the already cheap default integrating mode. Reuse requires immutable grid, coating, resolution and pixel parameters.
- **A full uniformly blurred spectrum.** [Uniform convolution](../../src/pyrite/detectors/response.py#L232) can use zero-padded FFT convolution with the same finite normalized kernel for wide constant resolution. A synthetic [90,413-node spectrum](data/fast-math.csv#L7 "detector_uniform_90413") with a 1,262-bin kernel radius took 235 → 26.6 ms including both tail probabilities. [400 nodes, radius 6](data/fast-math.csv#L6 "detector_uniform_400") took 0.424 → 0.722 ms. Keep the direct filter for narrow kernels, nonfinite inputs and cases requiring exact zeros. Impulse tests produced roundoff down to −3.05 × 10⁻¹⁹ in nominally empty bins. **Do not feed these values directly into counting code.** A production FFT path needs a support and nonnegativity policy and tail tests. It does not cover a graded grid or varying width.

### A smaller CPU math change

The [dielectric factor](../../src/pyrite/montecarlo/spectrum/_brem_cpu_fused.py#L93) squares `k / hypot(k, scale)`. For positive photon energy and bounded FP64 operands, compute `k² / (k² + scale²)`, retaining the robust path outside a verified range. On retained segments the [Si continuum](data/fast-math.csv#L44 "opacity_s_ratio") went from 27.6 to 22.5 ms, [MoS₂](data/fast-math.csv#L42 "opacity_m_ratio") from 122 to 113 ms, and the [2,772-node example](data/fast-math.csv#L40 "opacity_example_ratio") from 381 to 310 ms. The last used 128 fixed histories and the quickstart scene with selection disabled. Maximum relative output difference was 5.34 × 10⁻¹⁶. This is an FP-order change and calls for a separate qualification of endpoint, overflow and underflow behavior. It must preserve reproducible-mode requirements.

The same experiment tried replacing the exponential functions of optical depth with a small table plus a local polynomial. Despite close function agreement, this added complexity gave no further speedup on these three inputs. Keep the current attenuation code unless another workload justifies it.

## Earlier high-accuracy line experiments

These measurements establish how much arithmetic dense spectra can avoid. The 24-point reducer and its threaded variant both change rounding. The earlier trials that also changed the first transport block measure the two effects together.

### Incoherent node spectra

[The current window plan](../../src/pyrite/montecarlo/spectrum/cxr/_node_window.py#L239) computes local windows plus a far-tail convolution. It also promotes broad windows covering at least a quarter of the grid to full direct evaluation. This uniform policy can cost more on a dense CPU grid. One HOPG profile spent 3.52 s of 3.91 s in the windowed reducer. Just 8,229 of 43,715 rows, 18.8%, consumed 744,008,577 of 993,373,574 planned line–node evaluations, 74.9%. Work counts

The prototype grouped the smooth, full-width rows by powers-of-two strides. For slope `a` and output spacing `ΔE` it chose a stride `s ≤ 2,048` satisfying `a ΔE s ≤ 0.30`. It evaluated the **sum** in each group on that sparse grid with extra samples at both ends and reconstructed the summed density on every requested node by centered 24-point interpolation. Original local windows, tail convolution, sharp or unresolved rows and other components continued through their existing paths. The resolved 512-history case fell to 263,658,706 line–node evaluations, including the extra endpoint samples. This count excludes interpolation itself, which is included in wall time.

| HOPG, 30 keV | Warm case, ms | Ratio | Max difference / peak |
|---|---:|---:|---:|
| [512 histories, 30°](data/fast-math.csv#L36 "multi_hp_287") | 6,795 → 2,954 | 2.30× | 1.14 × 10⁻¹⁴ |
| [256 histories, 35°](data/fast-math.csv#L37 "multi_hp_368") | 4,191 → 1,870 | 2.24× | 1.27 × 10⁻¹⁴ |
| [128 histories, 15°](data/fast-math.csv#L38 "multi_hp_810") | 1,536 → 1,019 | 1.51× | 6.90 × 10⁻¹⁵ |
| [400-node control](data/fast-math.csv#L35 "multi_h_272") | 957 → 997 | 0.96× | 0, fallback |

For the three dense cases, relative L1 error was at most 3.46 × 10⁻¹⁵, the peak node stayed fixed and no new negatives appeared. All other scientific fields matched. The maximum pointwise relative error where the reference exceeded 0.1% of peak was 8.05 × 10⁻¹³. This comparison uses the existing windowed solver as reference. It does not bound every weak peak or resolve pre-existing grid warnings.

**Why the approximation is plausible.** The [triangular Fourier transform](../../src/pyrite/montecarlo/spectrum/cxr/_bin_fourier.py#L6) of an ideal unit-height `(sin x / x)²` line with `x = a(E − E₀)` bounds its derivative of order `m` by `2(2a)^m / ((m+1)(m+2))`, by integrating the absolute spectral moment. For equally spaced interpolation nodes −11 through 12 and target `t` in [0,1], each paired distance product `(r+t)(r+1−t)` is at most `(r+½)²`. The order-24 remainder is bounded in exact arithmetic by

```text
2 (0.60)^24 × product from r = 0 to 11 of (r + ½)²
─────────────────────────────────────────────────  × sum |line weights|
                    25 × 26 × 24!
```

This is about 1.41 × 10⁻¹⁶ times the absolute weight sum. It excludes finite-precision interpolation, grid-coordinate error, the sine implementation, reduction order and the existing tail model. An absolute bound can still be too loose for weak features.

**Next qualification.** Keep a direct fallback for short or nonuniform axes, very large phases, unsupported targets, interference terms and groups with too little work to amortize interpolation. Evaluate shoulder and weak-line windows, integrated yield, peak position and width, negative floors, edge behavior, deterministic parallel reductions and grid diagnostics. Check the unwindowed reference on small inputs. Preserve separate paths for bin means and coherent fields.

### Larger gain from piecewise interpolation

A second prototype applied the same principle to local windows. It evaluated the original sinc² inside each window and the existing rational tail outside, with **no interpolation across a window edge**. Eligible intervals were divided into aligned power-of-two blocks. The implementation used 24 Chebyshev samples for each smooth block, summed all contributions there, transferred parent sums to child blocks, and reconstructed the output at the leaves. Partial blocks under 64 nodes used direct sums. Near blocks were admitted only for a phase span at most 4 radians. Far blocks had width at most half their minimum distance to the tail pole. Unsupported rows continued through the original reducer.

| Workload | Original → new sinc² evaluations | Other tail samples | Warm case, ms | Ratio |
|---|---:|---:|---:|---:|
| [HOPG 512](data/fast-math.csv#L180 "tree_hp_287") | 993.37M → 91.62M | 15.69M | 2,020 → 418 | 4.83× |
| [HOPG 256](data/fast-math.csv#L181 "tree_hp_368") | 513.14M → 48.50M | 8.26M | 1,073 → 273 | 3.93× |
| [Capped quickstart](data/fast-math.csv#L182 "tree_quick_1") | 2,619.57M → 155.11M | 45.90M | 8,127 → 3,807 | 2.13× |

Maximum difference over all three comparisons was 3.04 × 10⁻¹⁴ of the reference peak. Peak positions were unchanged, with no new negatives. All other scientific fields matched. An independent arithmetic check evaluated the same piecewise line model directly with `np.sinc` and `math.fsum` at 196 nodes, including both ends, sampled support edges and the largest discrepancy. The original and prototype were respectively within 1.64 × 10⁻¹⁴ and 8.73 × 10⁻¹⁵ of the sampled reference peak. Maximum relative differences at individual nodes were 1.23 × 10⁻¹⁰ and 4.62 × 10⁻¹¹. This checks arithmetic on this model only.

The tree replaces the tail addition and subtraction for its eligible rows. An implementation must account for each tail once. The benchmark hook changes a private layout flag to suppress the second deposit. Give a production reducer explicit ownership of the already-scored rows. Budget per-thread scratch, bound accumulated interpolation and summation error and rerun at production thread counts. The simpler full-width method is a useful incremental step. These two speedups overlap.

The [bundled quickstart](../../src/pyrite/data/catalog/profiles/quickstart.toml) test lowered the profile through the campaign configuration, retaining its 30 keV, 2 µm HOPG scene, 45° tilt, 180° azimuth, adaptive settings, automatic reflection selection and both automatic axes. Only the 20,000-history maxima were capped at 320. The profile produced 22,436 segments, 216,632 line nodes and 2,772 continuum nodes. Windowed scoring used 6.49 of 10.14 profiled seconds. The [simpler full-width variant](data/fast-math.csv#L174 "quick_multi") gave 9,600 → 6,410 ms, 1.50×. Across both comparisons the selector retained eight reflections and brem converged at 267 histories. **CXR was statistics-limited at 320.** Its relative SE passed, but the variance-of-variance guard failed. The declared cap makes this a workload check only.

#### Full quickstart with the original stopping policy

The [uncapped comparison](data/fast-math.csv#L173 "production_tree") retained the original maximum of 20,000 for each population. Both arms converged at 1,821 CXR and 267 bremsstrahlung histories. Both selected eight reflections with a cutoff of 8 Å⁻¹, scored 127,018 segments and returned 218,127 line nodes plus 2,772 continuum nodes. The CPU case time went from **39.66 s to 11.54 s**, 3.44×, with the prototype faster in each of four pairs. The reduction admitted 425,630 of 486,316 rows. Planned sinc² evaluations dropped from 15,100,827,024 to 892,381,032, with 239,795,666 rational tail samples. This excludes setup and interpolation arithmetic, included in the wall times.

The largest pointwise difference was 4.80 × 10⁻¹⁴ of peak. Relative L1 error was 2.14 × 10⁻¹⁴ and the relative trapezoidal integral difference was 8.89 × 10⁻¹⁶. Both peaks occurred at 848.374 eV with zero negative nodes. Above 0.1% of peak, the maximum pointwise relative difference was 1.53 × 10⁻¹². All other scientific fields matched after removing clock metadata. No warnings were captured.

**Both changes together.** With the first-chunk change and the same piecewise reducer, the [paired full case](data/fast-math.csv#L32 "independent_full_both") took a median 36.90 s (36.00–37.42 s) on the original path and 7.18 s (6.74–7.25 s) on the prototype, 5.14×. Every paired comparison favored the prototype. The reference digest matched the original reference above. The combined output matched the interpolation-only digest exactly, including both stopping records after removing runtime fields. These are fresh paired timings, so use each baseline only with its own prototype.

**Interpolation error for an ideal block.** Let `W` be its physical span and use `n = 24` Chebyshev roots. The maximum absolute nodal product on that interval is `2(W/4)ⁿ`. Multiplying by the derivative bound above and dividing by `n!` gives at most `4(aW/2)ⁿ / ((n+1)(n+2)n!)` per unit-weight near line. With `aW ≤ 4` this is below 1.67 × 10⁻¹⁹. For a tail term `c / xᵖ`, `p = 2, 3, 4`, at nearest distance `d ≥ 2W`, the error relative to `|c|/dᵖ` is at most `2 binom(n+p−1,n) (W/(4d))ⁿ`, below 1.24 × 10⁻¹⁸. These are bounds on individual terms. Sum absolute weighted bounds to handle cancellation. Transferring a polynomial of degree at most 23 to another 24-node grid adds no error in exact arithmetic.

These calculations explain the block-size rules for exactly uniform axes. They do **not** bound roundoff, finite grid tolerance, the implemented sine approximation, FFT error, weak-signal relative error or the difference between PyRITE’s existing tail model and unwindowed physics. Those require independent checks. Keep the original large-phase, unresolved and far-pole paths unless separately justified.

#### Weak features and transfer checks

Feature comparisons used every returned node. They located strict local maxima above one millionth of the reference peak, measured the connected main peak’s width by interpolating both half-height crossings, and integrated consecutive 10 eV windows with interpolated endpoints. The final interval may be shorter. The largest relative window error below includes windows with at least a millionth of the strongest reference window’s yield.

| Input | Nodes | Max absolute difference / peak | Max relative difference over positive nodes | Local maxima checked | Width in eV | Max relative window error |
|---|---:|---:|---:|---:|---:|---:|
| [Full HOPG quickstart, both changes](data/fast-math.csv#L32 "independent_full_both") | 218,127 | 4.80 × 10⁻¹⁴ | 2.48 × 10⁻⁸ | 1,995 | 3.735251 | 1.51 × 10⁻¹⁰ |
| MoS₂, 40 histories | 19,601 | 1.35 × 10⁻¹⁴ | 2.17 × 10⁻¹¹ | 602 | 76.213810 | 4.37 × 10⁻¹² |
| Si, 64 histories | 128,239 | 2.96 × 10⁻¹⁴ | 8.36 × 10⁻⁹ | 2,350 | 1.887706 | 2.41 × 10⁻¹⁰ |

All three comparisons preserved every such maximum at its original node, with the same main-peak width and no new negative values. Local maxima include Monte Carlo fluctuations. The check concerns numerical agreement. It does not identify distinct physical lines. The largest HOPG relative error occurred near 11,808 eV on a value below one millionth of the peak. For nodes above that threshold the maximum relative error was 1.53 × 10⁻⁹.

The two additional controls used fixed families and automatic line grids, at 100 keV and 27° for MoS₂ and 300 keV and 37° for Si. Only the interpolation changed. These are untimed. Both MoS₂ routes warned of an upper bound of 4.94 × 10⁻⁴ on omitted yield above the grid. Both Si routes issued a divide-overflow warning in the [edge-tail bound](../../src/pyrite/montecarlo/spectrum/cxr/_kernels.py#L165), where the reciprocal is evaluated before masking. Returned spectra were finite. Computing reciprocals only where needed could also remove that warning. This was not timed.

#### Four CPU threads

The parallel prototype split the eligible rows into eight fixed, contiguous sets. Each set accumulated its own tree and partial output. Combining these partial sums in a fixed order decoupled summation order from worker count. The current reducer ran with the same four Numba workers. BLAS stayed single-threaded.

On the [90,413-node HOPG case](data/fast-math.csv#L178 "threaded_hp"), the interpolation-only comparison went from 728 to 256 ms, 2.84×. Eight extra sets of partial arrays used 12.08 MB. The original scientific digest matched the original one-thread run. Replaying the parallel prototype with one worker preserved its four-worker digest exactly. Its grouping differs from the earlier serial tree. This matters for reproducibility and memory budgeting.

The [four-thread combined quickstart](data/fast-math.csv#L179 "threaded_quick") took **13.61 → 3.96 s**, 3.43×. Baseline times ranged from 13.46 to 13.75 s. The prototype ranged from 3.86 to 4.32 s. Its eight extra partial arrays for the tree and the output occupied 26.54 MB altogether. Maximum difference was 4.87 × 10⁻¹⁴ of peak. All 1,995 tested maxima, the half-height width, the reflection record and the non-clock stopping record were preserved. The same eight-part implementation replayed on one worker matched the four-worker digest. No warnings were captured.

The original algorithm also benefits from more CPU workers. Compare within a thread count. The production tree uses one or eight ordered partial sums and caps those buffers at 64 MiB.

## Conditions for adoption

- Preserve the [existing math-mode contract](../../docs/repo-design/compute/math-mode.md#the-fast-guarantee). Keep reproducible math and explicit caller policies intact. Restrict the first experiments to the positive, single-target, incoherent CPU FP64 route and covered final continuum path actually measured. Keep the established paths for unsupported grids, signed or polarization outputs, grouped or coherent scores, monitors and selectors whose decisions would be affected.
- For a new default *within* fast mode, give each affected kernel a stated error criterion and tests against reproducible math. Document phase reduction, zero behavior, rounding, positivity, support cutoffs, integrated windows, peak locations and weak-feature error. Confirm Monte Carlo equivalence on independent seeds at the intended exposure. Reassess branch stability, especially whenever the numerical change can alter selected sets or stopping. For the most aggressive options, expose an explicit, recorded numerical choice if one common fast-mode accuracy promise would be misleading.
- Preserve deterministic reduction order on a fixed host and layout. Bump [`MATH_FAST_MODEL`](../../src/pyrite/_math_mode.py#L48) when the output of fast mode changes. Keep checkpoint and dataset identity consistent. Verify restart, resource fallback, coverage records, threaded execution and the software backends that would actually use the change.
- The final verification replayed all four guarded coarse outputs, three continuum results and the combined quickstart. The packed, guarded and dense line variants separately passed 12 bypass comparisons covering reproducible mode, explicit support, signed inputs and multiple targets. These are single-host CPU experiments. Extending these thresholds to other backends or the reproducible default requires separate qualification.
