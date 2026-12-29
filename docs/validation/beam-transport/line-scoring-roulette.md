# Line-scoring roulette

```{admonition} Validation status
:class: note
Ledger claim [`line-scoring-roulette`](../ledger-transport-background.md#line-scoring-roulette). This page derives the estimator; the ledger holds its status and evidence.
```

Opt-in roulette scores the incoherent CXR lines of only some primary histories and reweights them. Transport, the photon grids, characteristic lines and the continuum do not change. The aim is more histories per unit time at MeV, where a few histories carry almost all the line yield.

## Estimator

Let $f_i(E)$ be the incoherent line spectrum of primary $i$ on a fixed grid, conditional on the transported histories, and let the analog estimator be $S(E) = N^{-1}\sum_i f_i(E)$ with $N$ the incident count. A screen pass sums each primary's whole-line mass

```{math}
:label: eq-roulette-mass

m_i = \sum_{\ell \in i} \frac{w_\ell \pi}{a_\ell},
```

over the same surviving lines the spectrum uses, where $w_\ell$ is the line weight and $a_\ell$ the width constant of its $\mathrm{sinc}^2$ profile. It runs no grid reduction. The first $n_p$ primaries are the pilot. They are always scored, and they fix the threshold $s_0$ as the $1-q$ quantile of $\{m_i\}_{i<n_p}$. Every later primary takes

```{math}
:label: eq-roulette-probability

p_i = \begin{cases} 1 & m_i \ge s_0, \\ p_{\min} & 0 < m_i < s_0, \end{cases}
```

and a primary with $m_i = 0$ is skipped. With $B_i \sim \mathrm{Bernoulli}(p_i)$ drawn from a uniform keyed only on the case seed and primary ID, the estimator is

```{math}
:label: eq-roulette-estimator

\hat S(E) = \frac{1}{N}\sum_i \frac{B_i}{p_i} f_i(E).
```

## Unbiasedness and variance

Histories are independent, and $s_0$ depends only on pilot histories, which are scored with $p_i = 1$. So for a later primary $p_i$ is fixed given its own history and the pilot, and $E[B_i/p_i \mid \text{history}, s_0] = 1$. Therefore

```{math}
:label: eq-roulette-unbiased

E[\hat S(E) \mid \text{transport}] = S(E),
```

for every bin and any linear functional of the spectrum. A skipped primary loses nothing: every surviving line has $w_\ell > 0$ and finite $a_\ell$, so $m_i = 0$ means it has no surviving line and $f_i \equiv 0$. This needs the audited per-row route, so flight-grouped substeps are refused: that route reduces whole flights and fills no per-row audit. Among primaries with $m_i > 0$ the screen only sets $p_i$, so a poor screen costs variance and never bias, as long as $p_{\min} > 0$. The proof also needs each $U_i$ independent of the histories. The draw hashes only the seed, a fixed salt and the primary ID, and consumes nothing from the transport streams.

The roulette draws add, conditional on transport,

```{math}
:label: eq-roulette-variance

\mathrm{Var}[\hat S(E) \mid \text{transport}] = \frac{1}{N^2}\sum_i \left(\frac{1}{p_i} - 1\right) f_i(E)^2 .
```

The total variance adds this to the analog population term. One primary stays one sample: $X_i = (B_i/p_i)\, g(f_i)$ for a linear functional $g$, and the sample variance of $X_i$ estimates both terms together.

For integrated yield with $g(f_i) = m_i$, a culled primary has $m_i < s_0$, so its weighted sample is below $s_0/p_{\min}$ and every heavier primary is kept exactly. This bound is what the exact screen adds over a predicted one: a heavy history cannot be assigned the floor.

Resolved spectra are different. Equation {eq}`eq-roulette-variance` is per bin, and a bin fed only by low-mass histories can lose much more than the integrated yield does.

## Why the coherent route is refused

For amplitudes $a_i$ the coherent spectrum squares a sum, and $E[(B_i/p_i)^2] = 1/p_i$ while the off-diagonal factors average to one. So

```{math}
:label: eq-roulette-coherent-bias

E\left|\sum_i \frac{B_i}{p_i} a_i\right|^2 = \left|\sum_i a_i\right|^2 + \sum_i \left(\frac{1}{p_i} - 1\right) |a_i|^2 ,
```

which is biased high. Cases with coherent emission, temporal profiles, channeling, two-beam line scoring or flight-grouped substeps (`max_dE_frac`) are refused when the case is built and again when scoring starts.

## Limiting cases

- $p_{\min} = 1$ gives the analog spectrum, up to floating-point summation order.
- $N \le n_p$ never resolves a threshold and is analog.
- All-zero pilot masses give $s_0 = 0$, so every later primary with positive mass is kept surely.
- With no `line_roulette` record the case payload, its identity and the scoring path are unchanged.

## Block invariance

A draw depends only on the seed and primary ID, and a primary's probability only on its own mass and $s_0$. Blocks hold whole primaries in ascending order, so every pilot mass is known before any later primary is selected, whichever block holds the boundary. Adaptive stopping reads analog masses and then runs the fixed-count case at the realized count.

The selection is reproducible only up to floating-point rounding of the masses. Block layout changes their summation order, and on CUDA the device `bincount` is not bit-stable even on identical input: repeated passes over one population differed by up to $6\times10^{-16}$ relative, while the line spectra stayed bit-identical. `checks/line_roulette_mass_jitter_879.py` measures this; at `684ec7a13` on an RTX 5080 (CuPy, FP64, hopg 30 keV, 40 primaries) raw `bincount` gave 20 distinct results in 20, masses 29 distinct vectors in 30, and spectra 1 in 10. So $s_0$, `line_mass_analog` and the weighted estimate can differ in their last bits between runs. A spectrum can differ only if a later primary's mass lies within that rounding of $s_0$, which moves it between strata. The estimator stays unbiased in that event, since each outcome is a valid fixed threshold, but the two runs are no longer bit-equal.

## Statistics and audits

The screen pass fills the truncation audit, so line mass, out-of-axis bounds and per-primary line-yield statistics stay analog, with no roulette noise and no weights. The adaptive monitor and bandwidth attribution call the scorer without a screen. Analog yield errors alone exclude Eq. {eq}`eq-roulette-variance`.

For the experimental fixed-domain, explicit-grid adaptive route, use a draw-independent upper bound on the conditional roulette variance. Write $M=\sum_i m_i$ and $\mathrm{ESS}=M^2/\sum_i m_i^2$. Because every retention probability is at least $p_{\min}$,

$$
\frac{1}{M^2}\sum_i (1/p_i-1)m_i^2
\leq \frac{1/p_{\min}-1}{\mathrm{ESS}}.
$$

The floor bound above remains a diagnostic, `relative_se_floor_bound`. The pilot-aware monitor instead keeps the first $P$ masses, computes the production quantile $s_0$ when the first later history is folded, and accumulates $S_2=\sum_{i\ge P,\,0<m_i<s_0}m_i^2$ (zero-based history indices). The stopping estimate is

$$
\mathrm{RSE}_{\rm stop}=\sqrt{\mathrm{RSE}_{\rm analog}^2 + (1/p_{\min}-1) S_2/M^2}.
$$

Before the pilot ends, $S_2=0$: production scores every history surely. The monitor folds only the realized decision segments, so its threshold and $S_2$ are independent of transport chunking and discarded speculative rows. Pilot projection uses the same plug-in estimate; an early projection before the roulette pilot completes does not predict later roulette noise, but subsequent decision points recheck the combined RSE. No roulette uniform enters the stopping decision, so conditioning on the realized transport and its count leaves the inverse-probability scoring identity intact. This is the exact conditional variance on the monitor masses, not a sequential coverage guarantee or a per-bin error. Production can round masses differently near $s_0$; both retained and streamed outputs therefore report the production-screen combined RSE and flag `statistics_limited` when it misses the requested target, without rewriting the transport's actual stop reason. VOV, max-share, ESS and stability diagnostics remain analog. The adaptive-only identity marker `adaptive_roulette_model` distinguishes this rule from the previous floor-bound stop. Selected reflection domains, sampled mosaic and full-fiber cases remain refused.

Non-windowed `kinematic-ceiling` automatic grids are also admitted: the monitor uses the policy endpoints and resolution changes the spacing (including node-local refinement), not the span. `_line_keep_window` and `_line_tabulation_grid` depend on these endpoints, and the mass-only pass does not reduce onto bins. The screen records `screen_band_eV` and reconciliation checks it against the monitor band; a missing or differing span marks the result limited. For `resonance-population`, an audit's `ceiling_eV` widens only the upper keep edge, while the lower edge and coupling-table span still follow the resolved axis. A subsequent bandwidth extension can change those again. Merely sharing the ceiling is insufficient to claim the monitor measures the production line domain.

The explicit `reference-band-two-stratum-v2` model separates the two domains. Let $m_i$ be the reference mass measured on the requested ceiling band (with no production truncation audit settings) and $q_i$ the mass measured on the resolved production axis with the production audit settings. The pilot, threshold and retention probability are functions only of $m_i$; a zero $m_i$ is kept with probability one because it need not imply a zero $q_i$. For every production contribution $x_i$, the conditional expectation of $I_i x_i/p_i$ is $x_i$, regardless of reference accuracy. The reference contribution to the stopping RSE is unchanged; the production-domain conditional mass variance is $\sum_i(1/p_i-1)q_i^2$. The extra production screen measures $q_i$ independently of the draws and is the only pass whose analog audit is merged. Weighted strata receive private copies of the production keep-window settings, so they score the same resonance domain as the analog pass. Neither the reference nor the weighted private audits are merged into the truncation audit. The production mass RSE and the reference RSE are checked separately after scoring; a failure flags `statistics_limited`. Reference guards do not certify the final domain's rare-event population or spectral precision. Bandwidth extension uses a fresh screen with the same reference band and counter-addressed draws, not a changed pilot domain. This is an opt-in model (including for fixed N), so the v1 estimator and existing identities remain unchanged. Its extra screen has not yet been qualified for a net time-to-precision gain.

For fixed-count v1 scoring with a measured-bandwidth ceiling, the mass screen and every weighted reduction must use the same ceiling-expanded resonance keep window. Each weighted call gets a private audit containing only the keep-window settings; only the mass-only screen contributes to the analog audit. This applies to both single-domain and partitioned reflection scoring. Historical v1 results made with a ceiling audit before this correction should be recomputed rather than reused as qualification evidence. This does not admit adaptive v1 measured-bandwidth scoring.

The `line_roulette` record reports the analog sum `line_mass_analog` and its
weighted estimate `line_mass_estimate` in photons/sr. Both include tails
outside the axis. The analog plug-in estimate `analog_mass_variance` and
conditional `added_mass_variance` have units of (photons/sr)². Divide the
masses by the incident count `primaries` and the variances by its square
to describe the per-primary mean. With one primary the analog variance is
unknown. A measured reference band has separate `production_*` fields for
the final axis. Older records may contain only the analog relative error.

These variances describe whole profiles. On one 6759-node grid their mass
differed from the in-axis integral by $5\times10^{-4}$ in relative terms.
For an energy bin, a detector response or a band, apply the observable to
each primary before computing its variance. Summing bin variances discards
the correlations from the shared draw.

## Measured reflection selection (experimental)

Fixed-count scoring applies one screen after analog reflection selection.
The roulette pilot must fit inside the prefix that survives the row budget.
Completed cases retain the selection and roulette records through checkpoint
resume and cache reuse. Full artifact replay and whole-electron streamed
replay support automatic selection. Block restart and shard-summed scoring
refuse roulette. Checkpoint reline refuses the combination because the
selected set and continuum share must be rebuilt together. Rerun the full
case to change it. Adaptive stopping remains unavailable for this combination.

## Combined detector-cone splitting (experimental)

`LineRoulette(floor=..., model="split-primary-two-stratum-v3")` together with
`ConeSplitting(...)` admits fixed-count or adaptive retained and live streamed
native CXR on explicit or non-windowed automatic line grids.
For primary $i$, the screen folds the original contribution and every copy
at its transport weight into $m_i$. One counter-addressed draw then selects
all of that primary's rows, with a single inverse-probability factor. The
conditional variance is computed from the squared **complete** weighted
primary mass, not from independently squared copies. The unthinned audit
retains the transport weights; continuum and characteristic scoring do not
use the line-roulette decisions. The model is opt-in and has no measured
FOM qualification yet. Artifact streaming, windowed grids,
reflection selection, analytic mosaic broadening and multilayer routes remain refused.

For fixed counts on an explicit grid, the combined model also accepts
`mosaic_route="mc"` and `mosaic_route="mc-sampled"` with fixed reflections.
The former sums the Gauss–Hermite product rule before selection. The latter
reuses each incident primary’s seeded tilt draws across reflections, copies,
the mass screen and the selected rows. Copy IDs address weight and mass bins
only. Adaptive stopping, automatic grids and durable block restart remain
unqualified for this combination.

`tests/montecarlo/runner/test_split_mosaic_roulette.py` reconstructs basal
and non-basal HOPG lines with explicit miscuts and individual copy weights.
It checks conditional moments over 2,048 roulette seeds at fixed transport
and orientation. This does not measure between-transport variance.

Full-fiber HOPG supports fixed counts and explicit bin-mean grids.
Use the default roulette model without splitting and the split-primary
model with splitting. The screen counts basal rows once per tilt. For
non-basal rows, quadrature uses every sector midpoint at weight
$1/N_{\rm roll}$. With `FiberAverage(cutoff_invang=4, roll_sampling="history")`, one
sector roll per incident primary applies to every non-basal reflection and
copy. Either roll rule accepts deterministic tilt quadrature. Only history
roll accepts `mosaic_route="mc-sampled"` here. All $K$ sampled tilts have
weight $1/K$ and share the primary's roll. The case records the roll RNG
version in `cxr_fiber.roll_rng`. BremsLib lattice subtraction always uses
the full reflection domain, even for discarded histories.

`tests/montecarlo/runner/test_fiber_roulette.py` checks the weighted screen
against separate basal and non-basal calls and reconstructs history spectra
from explicit azimuths, miscuts and copy weights. The 30 keV CPU checks
cover all four arms. At roulette floor one the result must reproduce the
unthinned spectrum on the same transport. At floor one half the tests
check the conditional mass moments over 2,048 draw seeds.

The [joint HOPG example](../../reference/python-scene-recipes.md#check-splitting-and-roulette-together-on-hopg)
uses the public simulation API. In the same test module,
`test_joint_public_identity_and_provenance` checks distinct case identities
for the four arms and identical identities for omitted and disabled policies.
It checks the parent crystallite marker in the resolved physics, the common
incident count in both sampling records and the reflection count in the
continuum correction.

The CPU tests cover all seven HOPG orientation routes. With splitting
and roulette enabled, they check copy renumbering and live block retry.
Split-only scoring can resume from a committed block. Line roulette
refuses durable block restart. Retained and streamed trajectory replay
with roulette exclude splitting because capture omits split copies.
Adaptive stopping, automatic grids, grouped flights and cascades are
outside this fiber combination. These checks alone cannot establish
equal-precision gains or resolved-feature precision.

For `kinematic-ceiling`, the mass screen uses the resolved axis endpoints
and no extra reference pass. For `resonance-population`, the invariant
reference screen folds the weighted primaries and copies on the requested
ceiling band. A separate screen folds them on the resolved axis with its
ceiling keep window and extension ladder. The pilot and decisions use only
the former; zero reference mass is retained surely. `production_*` mass
and RSE fields use the latter, with the same probabilities. Conditional
production variance is computed from each complete weighted production
mass, including all copy cross terms. Only the production audit enters
bandwidth acceptance, and the private weighted scoring audits never enter
it. The grid resolver already collects the unthinned transport's lines and
weighted copy lines; it does not use roulette decisions. Each fallback
extension uses a fresh screen with the same reference band and global IDs.
This preserves decisions across extensions at fixed transport and numerical
realization, not a claim of bitwise parity across different backends.
The extra screen is a cost to include in the time-to-precision benchmark.

For adaptive precision, the existing split-transport monitor first folds the
original and weighted copy masses into one sample per incident primary. The
pilot-aware roulette variance accumulator consumes those folded samples, only
at realized decision points, without consuming any roulette draws. Its CXR
RSE combines transport sample variance and conditional roulette variance;
heavy-tail guards still describe the folded transport samples. Independent
brem stopping remains unchanged. On a measured bandwidth the monitor uses the
requested reference band, and final scoring must pass both the reference and
production mass RSE checks. A failed check sets `statistics_limited` without
rewriting the transport stop reason. This is a whole-profile mass diagnostic,
not a guarantee of resolved spectral precision or sequential coverage. Custom
monitor bands and batch means remain refused.
The existing adaptive roulette model marker is retained because its stopping
formula is unchanged; the split-primary model already identifies the new
composition. No end-to-end performance or coverage qualification is claimed.

Live streaming scores each whole-primary block, including its copy strata,
against the same global normalization and counter-addressed pilot decisions.
A block with no original rows can still contribute weighted copy lines to the
unthinned grid evidence and the final line, continuum and characteristic
spectra. A completely empty block still contributes split provenance. The
scorer rolls back the active primary span, pilot, truncation audit and other
additive state on a failed attempt before the transport driver retries it.
Adaptive streaming uses the measure-only route followed by fixed scoring at
the realized counts (and a grid-evidence pass when needed). This avoids a
provisional line screen sized by an unknown final population. Reference and
production diagnostics remain separate through any bandwidth extension.
The screen still holds scalar arrays sized by the realized primary count;
streaming bounds trajectory storage, not all per-primary diagnostic storage.
Artifact replay and distributed history shards remain outside this admission.
The split-specific measured/local grid speed cache is re-keyed to avoid
reusing evidence collected before the copy-only block fix.

## When the roulette pays

The roulette trades added variance $\sum (1/p_i - 1)\,m_i^2$ for skipped rows. Lowering one history's $p_i$ below 1 improves the figure of merit only when $m_i^2/\sigma_m^2 < r_i/\bar r$, where $\sigma_m^2$ is the analog per-history mass variance and $r_i$ the history's segment rows. So it pays only when a few histories carry most of the mass (#879's MeV cases) and the low-mass histories carry many rows.

Automatic reflection selection on 30 keV TMD scenes is outside that regime (#1295). On the cleo_sub mos2 and ws2 500 nm, 15° cases (RTX 5080, N = 8192, `6b8a64e47`), the selected set's per-history masses have a coefficient of variation of about 0.7. The top 10% of histories hold about 26% of the mass, and rows track mass (correlation about 0.85). Every `keep_fraction` × `floor` arm lowered the production-pass figure of merit, to between 0.07 and 0.68 of analog. Even per-history keep probabilities $p_i \propto m_i/\sqrt{r_i}$, the optimum for variance × cost, with exact masses known for free, gain at most 1.02×. The production `cleo_sub` profile at 300 keV, 1 MeV and 30 MeV (mos2, ws2; same device and N) is further from the regime. A 500 nm film barely deflects a fast electron, so every history carries nearly the same mass: the coefficient of variation falls from 0.49 (ws2 300 keV) to 0.05 (mos2 30 MeV), and the top 10% of histories hold 11–16%. The best arm reaches 0.39 of analog, and the optimal-probability bound is 1.00. #879's motivating case was a 1 mm h-BN target at 5 MeV, where one history in 512 carried 99.75% of the mass; these 500 nm films are the opposite regime at every tested energy. The mass-only screen costs 10–12% of the analog pass on the GPU (42% on CPU). These measurements supported leaving roulette off for thin films. Evidence: `checks/line_roulette_selection_1295.py`, `checks/line_roulette_selection_1295_results.json`.

The first concentrated-mass scene in #1295 was a 1 mm MoS₂ target with a
production `cleo_sub` beam and a 45° aperture on the RTX 5080. Here the
correlation between segment rows and mass was only 0.14–0.19. The
mass-based estimates below motivated the paired timing measurements.

The mass-only mode used below assumes a free screen and time proportional to rows scored, so its gains are upper bounds. Four seeds at N = 1024 were pooled to 4096 histories (code `2f74b0e65`):

- **1 MeV.** The top 10% of histories hold 49% of the mass, and the optimal-probability bound is 2.9×. The best arm (`keep_fraction` 0.25, `floor` 0.1) reaches 1.76–1.78× per N = 1024 seed. Pooled, the analog VOV gate passes.
- **5 MeV.** The top 10% hold 92% of the mass, the bound is 12×, and the best arm reaches 3.1–3.6× per seed. The analog and rouletted VOV gates still fail at 4096 histories. The screen costs about 23 minutes at N = 1024 and the analog pass was not timed, so these figures leave out the screen.
- **30 MeV** (MoS₂ and MoSe₂). The bound is 1.01–1.03×, so the roulette does not pay.

The pooled best-arm gains (1.96× and 4.8×) apply only to N = 4096. The 128-history pilot is always kept: it is 12.5% of N = 1024 but 3.1% of N = 4096.

On the 1 MeV case the analog production pass was timed after #1390 and #1392 made the per-flush reduction cheaper. It took 180 s at N = 16 (285k rows) and 6413 s at N = 256 (5.2M rows), so the time grows faster than the row count: 0.63 ms per row against 1.24 ms. The arm above scored 67.8% of rows in 36% of the analog time, for a measured figure-of-merit gain of 2.3–2.5×. Its kept rows ran at the N = 16 rate of 0.65 ms per row. Part of that gain therefore comes from per-row cost falling with fewer rows scored, not from the variance trade alone; a linear cost model predicts 1.2×. Because per-row cost depends on N, a gain measured at one N does not transfer to another without a timed run.

The earlier scaling and mass studies are recorded under
`thick_target_mass_only`, `thick_target_scaling` and `thick_target_pooled_vov`
in `checks/line_roulette_selection_1295_results.json`.

### Paired production timings at fixed count

The subsequent [paired benchmark](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1534)
on an RTX 5080 used `checks/line_roulette_selection_1295.py production`
at `b5f570c80`, profile `thick_hiE_1295_45deg`, MoS₂ at 1 MeV,
1 mm thickness, 15° tilt and 256 primaries. Both arms were warmed.
The keep fraction was 0.25, floor 0.1 and pilot 128. Selection, prefix,
grid and continuum share agreed within each pair.

| Seed offset | Analog wall (s) | Roulette wall (s) | Production FOM gain including screen | Whole-case FOM gain | Peak-scaled absolute bin error q50 / q95 |
|---|---:|---:|---:|---:|---:|
| 0 | 2942 | 2009 | 1.07× | 1.07× | 7.22e-6 / 0.01495 |
| 1 | 3131 | 2188 | 1.19× | 1.19× | 8.29e-5 / 0.02646 |

Both whole-profile gains fell below 1.5×. Both arms failed the variance
of variance guard on both seeds. The bin errors compare paired spectra
relative to the analog peak. They cannot establish precision in weak bins.
The original 5 MeV measured-grid warm-up failed truncation. The later
5 MeV run below used a separate warm-up that reached the grid ceiling.
In a separate uniform original-history thinning experiment, peak
heights fluctuated by 17–59% despite small integrated-yield differences.
Neither result supports default thinning.

#### Measured-grid MoS₂ at 5 MeV

Jobs 26044 and 26048 at `a62b19ed8a0e` timed the 1 mm MoS₂ target
with 15° tilt, 45° aperture and 256 primaries in FP64. Both ran analog
first, then roulette, on seed 13. Each arm had a discarded warm-up of
eight histories on the RTX 5080 (seed 14) or four on the Radeon 8060S
(seed 19, host HIP 7.1). The pilot used 16 histories, with keep fraction
and floor both 0.25. Both arms used the automatic reducer. Each FOM
gain compares estimated whole-profile mass variance times elapsed time,
analog over roulette. Scoring includes the mass screen. The whole case
also includes transport, selection and continuum scoring.

| Job / device | Scoring (s), analog / roulette | Wall (s), analog / roulette | Scoring / whole-case FOM gain | Peak-scaled bin error q50 / q95, CXR alone |
|---|---:|---:|---:|---:|
| 26044 / RTX 5080 | 7334 / 6781 | 7782 / 7253 | 1.081× / 1.073× | 8.26e-10 / 0.000550 |
| 26048 / Radeon 8060S | 13329 / 10403 | 14344 / 11424 | 1.281× / 1.256× | 8.08e-10 / 0.000550 |

Both arms selected the same 26,276 reflections. The net and line-only
tail fractions were 0.000430 and 0.00765, below their respective
limits of 0.001 and 0.01. The grid had 329,788 nodes from 50 to
966,200 eV. At the ceiling, both arms warned that the upper tail bound
of 0.000253 exceeded 0.0001. This bound does not measure lost yield.
The continuum, characteristic spectrum and diffracted bremsstrahlung
(DBR) matched within each pair. Across devices, the largest CXR
difference in either arm was below 2.7e-9 of the corresponding CUDA
peak. The two devices replayed one draw, so they count as one seed.

The screen reproduced the grid, primary masses and decisions from job
25582. Roulette scored 167 primaries and 3,063,259 of 4,467,927 rows.
Both mass RSEs rounded to 25.03%. Analog and weighted scores gave
$\mathrm{VOV}+1/N$ of 0.217731 and 0.217728, well above 0.01.
Neither device reached 1.5×. These results apply only at this count.

The in-axis CXR yield increased by 0.0195% and the centroid moved from
206.226 to 206.180 keV. The highest CXR bin moved from 19.461 to
18.991 keV, its height decreased by 0.317% and the FWHM increased
from 9.313 to 9.344 keV.
The largest absolute difference, at 8.442 keV, was 10.88% of the
analog CXR peak. At 3.536 keV the bin changed by 57.7% of its own
analog density. In the combined spectrum DBR supplied 81.9% of the
analog peak at 7.871 keV. The combined peak stayed there and the
peak-scaled q50 / q95 fell to 4.53e-10 / 0.000301 on CUDA and
4.43e-10 / 0.000301 on ROCm. These are absolute differences across
bins for one draw. Estimating standard errors across seeds requires
independent pairs.

### Reproducing the thick-target diagnostics

Use the check-owned catalog and a pinned CUDA deployment on an RTX 5080.
Run these commands inside the GPU allocation after preflight and environment
setup. Use the revision recorded for each measurement, with a separate
output directory per revision. For the 1 MeV pairs, use the recovered
fixture profiles. The final argument before the output path is a seed offset.

```bash
export PYRITE_USER_CATALOG="$PWD/checks/fixtures/line_roulette_1295"
export PROFILE=thick_hiE_1295_45deg PYRITE_MC_BACKEND=cuda PROBE_SHA="$CODE_SHA"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
probe=checks/line_roulette_selection_1295.py
mkdir -p scratch/paired
for offset in 0 1; do
    ARM=0.25:0.1 PROBE_WARMUP_HISTORIES=16 PROBE_PILOT_HISTORIES=128 \
        pixi run --as-is -e nvidia python "$probe" production mos2 1000 15 256 \
        "$offset" "scratch/paired/pair-$offset"
done
```

For the 5 MeV CUDA pair, use the same setup with the following
population, seed offset and discarded warm-up. The warm-up does not
change the measured bandwidth policy or reflection tolerances.

```bash
PYRITE_FP64=1 ARM=0.25:0.25 PROBE_PILOT_HISTORIES=16 \
    PROBE_WARMUP_HISTORIES=8 PROBE_WARMUP_OFFSET=3 PROBE_LEFTOVER_REDUCTION=auto \
    pixi run --as-is -e nvidia python "$probe" production mos2 5000 15 256 2 \
    scratch/paired/mos2-5MeV-2
```

To reproduce job 26048 on the Radeon, use the same pinned revision
in an AMD allocation. This comparison used the host runtime. The
[current check environment](../../repo-design/development-workspace.md#pixi-workspace)
uses the locked SDK on this GPU to avoid a shutdown warning.

```bash
export PYRITE_ROCM_USE_HOST=1 PYRITE_FP64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
. checks/rocm/env.sh
pyrite_gpu_sync -q || exit 1
export PYRITE_USER_CATALOG="$PWD/checks/fixtures/line_roulette_1295"
export PROFILE=thick_hiE_1295_45deg PROBE_SHA="$CODE_SHA"
mkdir -p scratch/paired
ARM=0.25:0.25 PROBE_PILOT_HISTORIES=16 PROBE_WARMUP_HISTORIES=4 \
    PROBE_WARMUP_OFFSET=8 PROBE_LEFTOVER_REDUCTION=auto \
    pixi run --as-is -e amd python checks/line_roulette_selection_1295.py \
    production mos2 5000 15 256 2 scratch/paired/mos2-5MeV-rocm-2
```

A separate measurement at `838df5a3b7e5` (job 25494) isolates the
reduction of leftover bins in segmented scoring. In the 1 MeV CUDA
environment above, run the weighted case with the following settings.

```bash
ARM=0.25:0.25 PROBE_PILOT_HISTORIES=2 \
    pixi run --as-is -e nvidia python "$probe" reducers mos2 1000 15 4 14 \
    scratch/paired/reducers
```

Offset 14 deliberately exercises both outcomes at the floor. One primary
had weight four and another was rejected. After warming each route, the
automatic and pairs reducers took 3055 and 317 s respectively, then 328 s
for pairs and 4354 s for automatic in reverse order. Peak-scaled maximum
difference was below 2.0e-11 across 119,437 bins. These ratios compare
reducers on the same four histories. They cannot predict the gain from
roulette.

At `a49f49e56ca4` (jobs 25521, offsets 2 and 3), the production command
above used `PROBE_LEFTOVER_REDUCTION=pairs`, `ARM=0.25:0.25` and a
16-history pilot. Both jobs reached the 13,800 s process limit after
warm-up during the first timed arm, analog first on offset 2 and roulette
first on offset 3. Neither produced a paired FOM.

At the same revision, job 25550 used 16 histories in FP64
(`PYRITE_FP64=1`), with four histories each for the pilot and warm-up.
The requested pairs override ran only on offset 3. Keep the two
measurements separate. Both arms failed the variance of variance guard
on each seed. At this count even $1/N$ exceeds the 0.01 limit.

| Offset | Overrides, analog / roulette | Wall (s), analog / roulette | Production / whole-case FOM | Peak-scaled absolute error q50 / q95 | Weak-bin relative error q95 |
|---|---:|---:|---:|---:|---:|
| 2 | 0 / 0 | 2137 / 1303 | 1.442× / 1.395× | 0.001007 / 0.07715 | 186.1% |
| 3 | 565 / 383 | 1086 / 787 | 1.290× / 1.256× | 0.000128 / 0.04128 | 45.1% |

Weak bins contain at least $10^{-6}$ and less than $10^{-2}$ of the
analog peak density. Their errors use each bin's own analog density as
denominator. The small median error relative to the peak conceals large
errors in these bins. Neither timing predicts a gain at 256 histories.

### Frozen spectrum comparison

The four-family 5 MeV h-BN check at `d902bb5640ab` (job 25301) uses a
separate population from the selected MoS₂ runs. Run in a fresh CUDA
allocation with the bundled catalog.

```bash
PYRITE_MC_BACKEND=cuda PYRITE_FP64=1 pixi run --as-is -e nvidia python \
    checks/line_roulette_spectral_gate_879.py --out scratch/frozen \
    --ne 512 --pilot 16 --seed 0 --core per-electron \
    --pilot-target feature-share-v1 --keep-fraction 0.25 --floor 0.25 \
    --capture-minutes 40
```

Primary 159 carried 99.61% of in-axis yield. Across 256 conditional draws
(seed 879), the q95 worst-bin errors relative to the analog peak were
3.846% for the mass screen and 3.828% for the feature predictor. Both
exceeded the original 1% diagnostic threshold despite integrated
absolute errors below 0.05% at q95. The
[resolved-spectrum test](../../computation/statistical-methods.md#line-scoring-roulette)
in #879 superseded this threshold. In job 4098, the equal-wall
roulette-to-analog standard error ratio passed at the median (0.25)
and failed at q95 (1.78).

For the frozen population, median projected supported-bin FOM ratios
including screening were 0.985 and 0.641 respectively. The projections use separately timed
stages on a single frozen population. The independent runs below use a fixed grid.

### Peak and detector bands on the frozen population

Job 25580 at `60c8f7014fa1` reused the 512 primary spectra, their original
normalization and both saved probability vectors from job 25301. To
replay, verify the capture manifest first. Set `CAPTURE` to the directory
containing `state.json`, `grid_eV.npy`, `per_primary.npy` and both
`*-projected-bin-fom.npz` files.

```bash
(cd "$CAPTURE" && sha256sum --check SHA256SUMS) &&
    pixi run --as-is -e runtime-cpu python checks/line_roulette_spectral_gate_879.py \
        --replay-observables "$CAPTURE" --out scratch/replay
```

The table gives **conditional relative standard errors** from roulette
alone. The peak window includes the contiguous cells at or above half the
analog maximum. Its edges remain fixed across draws. Timepix bands use
expected recorded event mass from CXR alone, without counting noise.
A single response matrix used 50 eV input channels, 25 eV output channels,
4096 trials per input channel and seed 879.

| Observable | Mass screen | Feature predictor |
|---|---:|---:|
| In-axis yield | 1.47e-4 | 1.91e-4 |
| Density at 3368.84 eV | 3.19e-7 | 3.38e-7 |
| Yield from 3352.06 to 3387.53 eV | 4.05e-7 | 4.28e-7 |
| Timepix 0–5 keV | 1.14e-4 | 1.23e-4 |
| Timepix 5–20 keV | 1.95e-4 | 2.88e-4 |
| Timepix 20–100 keV | 2.45e-6 | 1.20e-5 |
| Timepix 100–298.325 keV | 4.05e-6 | 5.39e-6 |

Each primary's band mass enters the variance as a unit. The replay
subtracts the response to small negative numerical residuals from the
response to the positive part. Their integrated magnitude was
$7.90 \times 10^{-13}$ of the net source signal. The aggregate was
positive in every bin. Each summed band matched the response of the
aggregate within $10^{-10}$ relative error.

Both policies kept a minimum probability of 0.25. Their projected FOM
ratios were 0.985 and 0.641 respectively for every row to three decimals,
for each of the four basal families and for the median of 64,941 weak bins.
Costs include screening and any pilot fit, excluding detector postprocessing.
The effective sample size was below 1.013 in every detector band.
Across 256 draws, the q95 of the largest relative error among weak bins
was 1.29% and 1.91% respectively (replay 25305). Small conditional errors
on a broad band give little information about individual weak lines.

### Independent histories on the fixed h-BN grid

Job 25581 at `60c8f7014fa1` used the same 5 MeV, 1 mm h-BN geometry,
four basal families and 167,816 bin-mean nodes from job 25301. Each
FP64 RTX 5080 `run_case` used the per-electron core and 512 primaries for
both lines and continuum. The grid was explicit, so wall time includes
transport and all scoring but excludes grid construction. The mass screen
used a 16-history pilot, keep fraction 0.25 and floor 0.25. Both arms warmed
on seed 100. Seeds 1–8 alternated order, analog first on odd seeds.
Within pairs the grids, continuum share, continuum, characteristic lines
and diffracted bremsstrahlung matched. The comparisons below remove the
common diffracted contribution.

| Metric | Analog | Mass screen |
|---|---:|---:|
| Mean case time in s (range) | 7.22 (5.95–9.57) | 7.91 (6.83–9.56) |
| Mean spectrum time in s including any screen | 4.91 | 5.63 |
| Equal-wall bin RSE q50 / q95 | 0.496 / 0.980 | 0.520 / 1.025 |
| Seeds passing the whole-profile variance of variance guard | 0 of 8 | 0 of 8 |

For the 41,038 bins at or above 0.1% of the analog mean peak, divide the
standard error over seeds by the analog mean in that bin and scale by
the square root of the arm's mean case time relative to analog. The median
per-bin FOM ratio was 0.913. The in-axis yield ratio of variance times
wall time (analog over roulette) was 0.909. Peak height and FWHM gave
0.402 and 0.480 respectively, with the peak at 3653.21 eV in every arm.
The paired mean yield difference was $-8.93 \times 10^{-11}$ photons/sr
per primary (SE $2.38 \times 10^{-10}$). Across 74,364 weak bins, the
absolute difference of means relative to the analog mean reached 3.37%
at q95 and 144% at maximum. With seven variance degrees of freedom and
failed tail guards, these measurements support neither a performance gain
nor a resolved-spectrum precision claim. They do not test automatic
reflection selection.

To compare precision in the same bins, take the ratio of equal-wall
standard errors in each bin before computing quantiles. A ratio below
one favors roulette. All bins in both masks had positive estimated
standard errors in both arms.

| Analog density relative to the peak | Bins with lower roulette error | Median ratio | q95 ratio |
|---|---:|---:|---:|
| At least 0.1% | 1,374 of 41,038 | 1.047 | 1.242 |
| Weak, $[10^{-6},10^{-2})$ | 2,848 of 74,364 | 1.047 | 1.154 |

Keeping the supported bins fixed and omitting each pair in turn gave
median ratios of 1.042–1.056 and q95 ratios of 1.237–1.373. No single
seed accounts for the loss at either quantile.

The eight pairs constrain mean yield more tightly than peak shape.
For each observable, form the ratio of the roulette and analog means.
Invert the paired t test on the eight differences between roulette and
the candidate ratio times analog (seven degrees of freedom). The resulting
90% Fieller intervals are pointwise diagnostics. Rare histories can
invalidate the t approximation.

| Native observable | Ratio of means | 90% interval |
|---|---:|---:|
| In-axis yield | 0.9981 | 0.9821–1.0085 |
| Centroid | 1.0007 | 0.9977–1.0037 |
| Peak height | 0.9952 | 0.9321–1.0604 |
| FWHM | 1.0453 | 0.9332–1.1644 |

On the common grid, the 90% t interval for the analog mean included
zero in 19,546 of 41,038 supported bins and 31,495 of 74,364 weak bins.
Those bins have no bounded ratio interval. The masks overlap, and the
intervals give no simultaneous guarantee across bins.

In 12.9% of the 41,038 supported bins, one seed supplied over 90% of
the analog signal. To check sensitivity, omit each seed pair in turn
and recompute each arm's sample variance and mean wall time from the
remaining seven pairs. In-axis yield FOM ranged from 0.893 to 0.924
and peak-height FOM from 0.180 to 0.842. Each omission still favored
analog. These ranges measure sensitivity to the eight observed seeds.

### Large fixed-grid h-BN pairs

At 65,536 primaries, roulette saved time in all four archived pairs.
Each pair also failed the primary-history tail test. A gain measured
on a spectrum dominated by a few primaries cannot establish precision.

[Job 17931](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1385)
at `beb5676f212f` and
[job 23417](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1900)
at `9d8c18527aef` used a 167,518-node frozen grid, 5 MeV, 1 mm h-BN,
10° tilt and 100° azimuth on an RTX 5080. Both used FP64 transport,
FP32 scoring, 512 continuum primaries and 16 blocks of 4096 line
primaries. The first block was the pilot, with keep fraction 0.05 and
floor 0.02. The 23417 comparison uses only the unsplit fine and
standard roulette arms. Each row compares one seed within one revision.

| Job / seed | Analog / roulette wall (s) | Mass FOM | Analog bin RSE q50 / q95 | Roulette bin RSE q50 / q95 | Peak height change | Analog mass ESS |
|---|---:|---:|---:|---:|---:|---:|
| 17931 / 138501 | 120.96 / 74.91 | 1.615× | 0.405 / 0.765 | 0.319 / 0.602 | −2.13% | 9.07 |
| 17931 / 138502 | 119.90 / 70.10 | 1.710× | 0.859 / 1.000 | 0.657 / 0.764 | −0.70% | 1.34 |
| 23417 / 190001 | 321.70 / 147.94 | 2.175× | 0.744 / 0.927 | 0.504 / 0.629 | −0.58% | 1.81 |
| 23417 / 190002 | 208.63 / 101.48 | 2.056× | 0.461 / 0.896 | 0.322 / 0.625 | +0.93% | 6.48 |

Mass FOM multiplies the analog-to-roulette wall ratio by the squared
ratio of analog to combined whole-profile RSE. Wall includes streamed
transport, screening and scoring on the supplied grid. The bin errors
use the 16 block spectra, bins at or above 0.1% of each analog peak
and the equal-wall scaling above. The pilot block scores every primary,
so these block estimates have different variances. All block sums
reproduced their stored spectra. The width-weighted yield changed by
at most 0.045%, despite peak changes up to 2.13%.
FP32 also limited the width measurement.

The within-bin equal-wall SE ratios (median / q95) were
0.787 / 0.795 and 0.765 / 0.766 for job 17931, and 0.678 / 0.678
and 0.697 / 0.699 for job 23417, in table order. In the second
17931 pair, 652 of 85,891 supported bins still had larger standard
errors with roulette, with a maximum ratio of 14.24. An improvement
at q95 cannot establish precision for individual features.

Omitting the pilot leaves 15 paired block integrals per seed. The
roulette-to-analog yield ratios all lie within 0.05% of one. Using the
paired interval above, conditional on the pilot, gives 0.9964–1.0051
for 138501 and 0.9971–1.0035 for 190002. The intervals for 138502
and 190001 are unbounded. One block supplied 87% and 73% of their
respective analog yields. This comparison uses in-axis integrals of
the saved spectra, with no wall-time scaling.

Replaying both saved mass vectors and every draw from 17931 gave
$\mathrm{VOV}+1/N$ of 0.309 and 0.982 by seed, for both analog and
roulette to three decimals. The limit is 0.01. Job 23417 preserved
the draws and analog mass RSE $r$ but omitted the primary masses.
Even a lower bound suffices to reject both samples. For nonnegative
masses with positive sum $T$ and centered sums $M_k=\sum_i(m_i-\bar m)^k$,
$M_2=\sum_i m_i(m_i-\bar m)\le T\max_i(m_i-\bar m)$. For $M_2>0$,

$$
\mathrm{VOV}+1/N=\frac{M_4}{M_2^2}
\ge \left(\frac{M_2}{T^2}\right)^2
=\left(\frac{N-1}{N}r^2\right)^2 .
$$

The two analog RSEs, 0.744 and 0.393, give lower bounds of 0.306
and 0.0238 using unrounded records. The same records give
$\mathrm{ESS}=N/[1+(N-1)r^2]$. A small lower bound alone cannot
establish that the tail test passed.

### Adaptive stopping on frozen primary masses

The 5 MeV MoS₂ screen in job 25582 at `60c8f7014fa1` used the 1 mm
target, 15° tilt and 45° aperture in FP64. At 256 histories (seed 13),
selection retained 26,276 reflections. The initial axis reached its
966,200 eV ceiling with an upper tail bound of 0.000253 against a budget
of 0.0001. This warning bounds possible truncation error. The screen
took 439 s and retained 167 primaries carrying 68.56% of the segment
rows. The largest primary carried 16.42% of the mass. Analog and combined
mass RSE both rounded to 25.03%. Analog and realized weighted scores
both gave $\mathrm{VOV}+1/N$ of 0.218 against a limit of 0.01.
The run ended before the weighted spectral reduction.

Job 26040 at `a62b19ed8a0e` screened seed 14 on the Radeon 8060S in
FP64. The same 26,276 reflections gave 331,326 nodes, again reaching
966,200 eV with a warning (upper bound 0.000300). The 991 s screen
kept 119 of 256 primaries and 49.43% of the segment rows. Analog and
combined mass RSE both rounded to 27.27%. Analog and realized weighted
VOV plus $1/N$ were 0.44252 and 0.44222. Both failed. The screen
timings on different seeds and devices are separate diagnostics.

To test how often the monitor stops before sampling a rare history,
supply one nonnegative whole-profile mass per primary. Use a raw NPY
vector, a screen NPZ with `mass` or a timed pair NPZ with `primary_mass`.
Include rejected primaries. Each trial draws histories with replacement
from this vector.
Both monitors see the same order. Each uses its own stopping count, with
a 5% RSE target, minimum 100 and cap 8192. Roulette uses a pilot of 16,
keep fraction 0.25 and floor 0.25. The diagnostic checks the monitor's
added variance and combined RSE against the production screen on the
stopped prefix. Only then does it evaluate the weighted error against
the mean of the input vector.

```bash
pixi run --locked python checks/line_roulette_stopping_1534.py population.npz
```

For each saved 17931 vector, use its original roulette policy and
65,536-history cap. To vary only the minimum, repeat with
`--minimum 100`. The resampling seed defaults to 1534.

```bash
pixi run --locked python checks/line_roulette_stopping_1534.py \
  primary-screen-mass.npy --pilot 4096 --keep 0.05 --floor 0.02 \
  --minimum 4096 --maximum 65536
```

Job 26045 at `a62b19ed8a0e` replayed each population 512 times.
Neither monitor converged in any trial. Each estimate used all 65,536
histories and failed the variance-of-variance test on its scored masses.
Changing the minimum from 4096 to 100 on the same draws gave the same
stopping counts and errors. These are capped trials, unlike the
converged groups below.

| Source seed | Largest mass share | Trials missing the maximum | Relative RMSE, analog / roulette | Within 1.96 SE, each arm |
|---|---:|---:|---:|---:|
| 138501 | 22.0% | 187 | 32.80% / 32.81% | 456 |
| 138502 | 86.1% | 174 | 82.03% / 82.03% | 338 |

For 65,536 draws with replacement from 65,536 entries, the probability
of missing the unique maximum is $(1-1/65536)^{65536}$, or 36.8%.
Even at that fixed count, the exact analog RSE under each empirical
distribution is 33.2% and 86.5% respectively, calculated as the
population standard deviation divided by the mean and by $\sqrt{65536}$.

A two-point control isolates the failure mode. Give 511 entries mass 1
and one entry mass 513. The mean is 2. Before seeing the rare entry,
both monitors see constant scores and roulette keeps every primary.
The first possible stop is at 134 histories. The probability of stopping
there with a 50% underestimate and zero estimated error is
$(511/512)^{134}$, or 76.95%. With `--minimum 1024`, the first stop
moves to 1364 and that probability falls to 6.95%.

Job 25586 at `eb1ae7bfdf21` ran 512 paired trials per row with seed
1534. The light control draws 1 or 2 with equal probability. The h-BN
input sums the four family masses for each primary in job 25301. The
table gives analog / roulette results among trials declared converged.
Relative root mean square error (RMSE) uses the input mean as denominator.
The last column counts converged estimates within 1.96 estimated standard
errors of that mean. This interval has no sequential coverage guarantee.

| Input | Minimum | Converged out of 512 | Median histories | Relative RMSE | Within 1.96 SE |
|---|---:|---:|---:|---:|---:|
| Light control | 100 | 512 / 512 | 134 / 321 | 2.71% / 4.75% | 497 / 491 |
| MoS₂, 5 MeV | 100 | 512 / 511 | 6872 / 6872 | 5.03% / 5.01% | 482 / 484 |
| h-BN, 5 MeV | 100 | 1 / 1 | 3203 / 3203 | 99.60% / 99.59% | 0 / 0 |
| h-BN, 5 MeV | 1024 | 1 / 1 | 3222 / 3222 | 99.60% / 99.60% | 0 / 0 |
| Rare control | 100 | 403 / 403 | 134 / 134 | 50% / 50% | 0 / 0 |
| Rare control | 1024 | 37 / 37 | 1364 / 1364 | 50% / 50% | 0 / 0 |

The combined monitor ran longer in 507 light-control pairs. On 11 of
those 512 roulette trials the realized weighted scores exceeded the 0.01
variance-of-variance threshold including $1/N$, even though the analog
guards passed. For MoS₂ the root mean square predicted standard error
was 4.89% of the reference for each converged group. One roulette trial
reached the cap without converging.

Job 26049 at `a62b19ed8a0e` repeated the 5 MeV test on each MoS₂
population. The seed 13 results at 8192 histories reproduced job
25586. For seed 14, neither arm converged in any trial by 8192.
Both arms had 4.84% relative RMSE at the cap, but every scored
sample failed the variance-of-variance test.

With `--maximum 65536`, all 512 trials on each population converged
in both arms. Median stopping counts were 6872 for seed 13 and 12,177
for seed 14. Relative RMSE was 4.83% / 4.82% and 3.92% / 3.93%
respectively. Changing the cap changes how many draws the generator
consumes per trial. The arms are paired within each cap, and the
two caps use different sequences of trials.

For h-BN, one primary carried 99.61% of the input mass. At each minimum
the only converged pair missed it entirely. The other 511 pairs reached
the cap and failed the variance-of-variance test in both arms. Every
converged rare-control pair also missed its largest primary. Increasing
the minimum reduced the frequency of this error on the control but did
not eliminate it. Resampling cannot expose tails absent from the input.
These results leave adaptive precision for selected reflections and
resolved spectra unqualified.

### Whole-profile tails and bandwidth at 1 MeV

Both 2048-primary MoS₂ samples passed the whole-profile tail test. Only
seed 6 passed the measured bandwidth test. The first test asks whether a
few histories dominate the estimated variance. The second bounds the
fraction of yield above the grid. A stable mass estimate can still come
from lines that extend beyond the chosen axis.

Jobs 25607, 25608 and 25616–25618 at `37ded2244ea8` ran
`checks/line_roulette_screen_1534.py` on an RTX 5080 in FP64. The
`thick_hiE_1295_45deg` fixture used a 1 mm target, 15° tilt, 45° aperture,
bin means and resonance-local spacing. Seed offsets 4 and 5 select case
seeds 5 and 6. Each screen processed 16 blocks of 128 histories with a
16-history pilot, keep fraction 0.25 and floor 0.25. The two columns of
paired statistics below give analog / roulette values. The variance of
variance (VOV) uses realized scores. The roulette RSE includes the
conditional variance added by the draws.

| Case seed | Prefix histories | Reflections | Grid stop (eV) | Upper bound | VOV + 1/N | Mass RSE |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 823 | 95,592 | 405,000 | 1.530e-4 | 0.00438 / 0.00410 | 3.14% / 3.20% |
| 6 | 833 | 40,198 | 449,900 | 4.841e-5 | 0.00432 / 0.00345 | 3.19% / 3.38% |

The VOV limit including $1/N$ was 0.01. The upper-edge budget was 1e-4.
Seed 5 exceeded that budget, so the runner refused its explicitly
requested measured bandwidth. The bound does not measure actual loss.
Job 25627 recovered the diagnostic masses from the 16 verified block
audits, checking that each block contributed only to its own primary IDs.
The same procedure reproduced seed 6's accepted mass vector, probabilities
and draws exactly. Seed 5 remains excluded from spectral comparisons.

Jobs 25609 and 25627 applied the 5% stopping test above separately to each
frozen vector. All 512 pairs per seed converged. The median rose from 924
histories for analog to 1119 for roulette on each vector. Relative RMSE
was 4.74% / 4.88% for seed 5 and 4.66% / 4.71% for seed 6. Neither screen
performed weighted spectral reduction, so these observations cannot
establish a wall-time gain or resolved-spectrum precision.

#### Seed 5 on a wider grid

The seed 5 tail result changed little when the grid extended to the
kinematic ceiling. Jobs 25630–25634 and 25636 at `37ded2244ea8` used
the same FP64 setup with `kinematic-ceiling` bandwidth,
`sinc-oversampled` spacing and bin means. The uniform grid had 8,372,917
coordinates from 50 to 966,200 eV. The full selection record matched,
including the 823-history prefix and all 95,592 selected reflections.

Job 25636 saved the last of 16 mass audits before running out of GPU
memory during diffracted bremsstrahlung (DBR) scoring. Job 25717
replayed the selection and all 16 audits. The screen finished after
splitting the DBR depth calculation into up to four batches per block.
Each batch kept whole electrons and used the full 2048-primary
normalization. The kinematic ceiling has no measured-bandwidth audit.

The sum of absolute changes in primary mass was $5.25 \times 10^{-9}$
of the original total mass. All keep probabilities and decisions
matched, with 1212 histories kept. Analog and weighted VOV plus $1/N$
were 0.00438 and 0.00410. At the measured mass variances, a 1.5× FOM
gain would require roulette to take at most 64.4% of analog time,
including the screen. The replay skipped weighted line reduction and
cannot measure that gain.

Job 25718 repeated the 5% stopping test on the completed population.
All 512 pairs converged. Roulette stopped later in 358 pairs. The
median counts were 924 for analog and 1119 for roulette, with relative
RMSE of 4.74% and 4.88%. Each arm fell within 1.96 estimated standard
errors of the empirical mean in 488 trials. Reusing seed 5 tests grid
sensitivity only. The original upper-edge refusal stands, and these
results give no independent evidence of bin or peak accuracy.

### HOPG orientation pilots on CPU

Keep analog scoring for the tested 1 µm HOPG scenes. At 30 and 300 keV,
analog had the lowest projected cost for both line-band yield and Eagle XO
charge across all seven orientation routes. The comparison used analog,
cone splitting, roulette (floor 0.5) and both together. Each arm ran 128
primaries per seed, with seed 0 for warm-up and seeds 1–16 paired across
arms. Projected cost is mean run time times the across-seed sample
variance. It assumes negligible bias and excludes offline detector analysis.

The largest apparent window gain was 1.044× for split-only yield from
4,500 to below 5,350 eV at 300 keV with quadrature roll and deterministic
tilt. Its paired bootstrap 95% interval was 0.914–1.261×. Only two seeds
produced copies. The windows were chosen using the same pilot spectra and
can mix reflection families. These measurements do not establish a gain
at equal precision or qualify individual line widths.

Reproduce the four arms with `checks/orientation_roulette_1535.py` on the
explicit 10 eV grid. Run `pixi run --locked python -m checks.orientation_observables_1535`
on the saved JSON files for window moments and BN-coated Eagle XO charge
from the saved line spectrum. This includes diffracted bremsstrahlung for
the perfect-slab routes without mosaic tilt. The `--families` pilot records
that contribution separately from basal and nonbasal CXR. The charge
integrates the full bin means before exposure
or acquisition noise. [Pilot settings and results](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1535)
include the separate 5 MeV h-BN control, where rare events limit inference.

### Measured stopping on CPU

With joint history roll and tilt, analog reached the common precision
targets fastest in all three 30 keV repeats. At 300 keV every arm reached
the 128-seed cap without meeting the targets for the 002 and 004 RMS
widths. All four arms met the other 29 targets at the cap.

| Arm | 30 keV seconds to target (seeds) | 300 keV seconds to cap |
| --- | ---: | ---: |
| Analog | 23.73–28.08 (16–18) | 94.11–94.98 |
| Split | 36.04–39.96 (16–17) | 94.49–95.77 |
| Roulette | 36.46–46.43 (18–23) | 109.12–112.68 |
| Combined | 53.95–85.32 (16–27) | 110.02–114.45 |

Times include transport, scoring, five reflection replays, charge processing
and stopping checks. Warm-up, calibration and file writing are excluded.
Each independent seed supplies one measurement from 128 primaries.
The width statistic averages the full-band RMS widths of individual runs.
It includes orientation broadening and can differ from the width of the
pooled spectrum.

At 300 keV, the three seeds with the largest squared deviations from each
arm and repeat's mean accounted for 32–63% of the sum of squared deviations
for 002 and 50–61% for 004. Even omitting those three seeds separately for
each width and recomputing the sample standard error on the remaining 125
gave 2.44–3.29 times the 002 target (2.30 eV) and 2.57–3.49 times the 004
target (4.33 eV). This sensitivity check leaves the stopping results
unchanged. The large fluctuations also occurred with analog scoring.

To reproduce the CPU measurements (array 25491, revision `fecb030ba`),
run `python -m checks.orientation_observables_1535 --benchmark 300 --first-seed 145 --cap 128 --sha "$CODE_SHA" --out run.json`
on the remote CPU target. Use first seeds 145, 273 and 401 at each energy
in keV, with a separate output file per run. The benchmark sets each
absolute standard error target to 2% of the analog mean on seeds 81–88
and checks all targets after each seed from 16 onward. Repeated checks
give no coverage guarantee. This outer benchmark leaves the production
adaptive sampling restrictions in place.

For a timed check of what happens after stopping, add
`--holdout-seeds H` with at least two extra seeds. Every arm runs through
the cap and then another H seeds. The reported time and metrics still
end at the first qualifying prefix or the cap. A crossing after the cap
cannot turn a miss into a success. The `continuation` record includes
all later rows and the first prefix length that lost precision after
a crossing. Only the H seeds after the cap enter the holdout mean.
Drift is the holdout mean minus the stopped mean divided by the target
standard error. It is undefined for an arm that missed the cap.

In a longer 300 keV repeat, analog crossed first and then exceeded
the error budget again at prefix lengths 2525–2626. It recovered at
1901.76 s, still ahead of the first split crossing. All arms met all
31 targets at the cap and at 4096 seeds. On the 1024 holdout seeds
alone, every arm missed both width targets.

| Arm | Seeds at first crossing | Active seconds | 002 drift (target units) | 004 drift (target units) |
| --- | ---: | ---: | ---: | ---: |
| Analog | 2509 | 1816.79 | −1.82 | −1.44 |
| Split | 2645 | 1921.62 | −2.26 | −2.25 |
| Roulette | 2654 | 2255.71 | −2.31 | −1.66 |
| Combined | 2672 | 2291.13 | −2.30 | −2.03 |

To reproduce job 25643 (revision `41184886085b`, two CPU threads), run
`python -m checks.orientation_observables_1535 --benchmark 300 --first-seed 3001 --cap 3072 --holdout-seeds 1024 --sha "$CODE_SHA" --out run.json`.
Only seeds 6073–7096 enter the holdout. These times and drifts give
no reason to switch away from analog or relax adaptive restrictions.

The thick control also lacked a reliable gain. In two 192-seed repeats
on 1 mm of h-BN at 5 MeV (array 25587, seeds 1385–1768), no arm reached
the band-yield standard error target of $10^{-8}$ between 64 and 128
seeds. In each arm and repeat one seed supplied 37.8–48.1% of total yield.

### How rare histories affect the basal widths

The benchmark averages the RMS widths of individual 128-primary runs.
To measure the width of the accumulated spectrum, pool the spectra first.
Each run contributes its yield times the sum of its squared width and the
squared distance of its centroid from the pooled centroid. Divide the sum
by the total yield and take the square root. This retains the contribution
of bright runs whose lines lie far from the pooled centroid.

The table uses all seeds through each arm’s own stopping point in array
25491. Each range spans four arms and three repeats. The jackknife
recomputes the pooled width after omitting each seed in turn. The original
thresholds apply only to the mean of the run widths.

| Beam | Reflection | Mean run width (eV) | Pooled width (eV) | Pooled width jackknife SE (eV) |
| --- | --- | ---: | ---: | ---: |
| 30 keV | 002 | 242.9–255.1 | 244.1–256.6 | 2.5–4.1 |
| 30 keV | 004 | 525.0–556.2 | 528.6–561.6 | 6.0–9.7 |
| 300 keV | 002 | 142.2–165.4 | 183.0–202.7 | 12.5–29.5 |
| 300 keV | 004 | 266.0–309.2 | 349.2–442.2 | 37.1–63.7 |

At 30 keV the two widths differed by at most 1.2% within each comparison.
At 300 keV the pooled width exceeded the mean run width by 19–34% for
002 and 26–50% for 004. These descriptive errors cannot establish
sequential coverage or a time advantage.

Two selected 300 keV runs show how a low-energy contribution can dominate
the squared deviations about a run’s centroid. In analog seed 524, primary
92 supplied 14.8% of 004 yield and 84.5% of its second central moment.
Its largest contribution to that moment was in the 560 eV bin. In split
seed 273, copies of primary 40 alone supplied 74.8% of the 004 moment.
The same parents dominated with roulette enabled. These examples identify
individual contributions without estimating their frequency.

Run `pixi run --locked python -m checks.orientation_widths_1535 STOP.json`
on each saved joint benchmark file. For the two replays, add
`--trace analog --seed 524` to the repeat starting at 401 or
`--trace split --seed 273` to the repeat starting at 273. Use `roulette`
and `combined` respectively to check the same seeds with thinning.
The CPU replay checks each reflection’s yield, centroid and RMS width
against the saved values after folding the exact bin integrals by primary.

### Do the basal widths agree at equal counts?

At 300 keV, the first two samples showed a 7–9 eV increase in mean 002
run width with cone splitting. A separate 512-seed comparison found a
smaller difference. The benchmark targets of 2.30 eV for 002 and 4.33 eV
for 004 govern the standard error of each arm’s mean. They cannot test
for bias. Matching expected intensities does not guarantee matching mean
widths of finite runs.

Each entry gives the split estimate minus analog in eV, with one paired
standard error. Each seed supplies 128 incident primaries per arm. For the
pooled widths the jackknife omits the same seed from both spectra before
recomputing the difference.

| Beam, seeds | Line | Mean run width difference | Pooled width difference |
| --- | --- | ---: | ---: |
| 30 keV, 1001–1256 | 002 | +0.27 ± 0.42 | +0.16 ± 0.42 |
| 30 keV, 1001–1256 | 004 | +1.40 ± 1.00 | +1.11 ± 1.03 |
| 300 keV, 145–528 | 002 | +8.78 ± 2.13 | +7.99 ± 5.13 |
| 300 keV, 145–528 | 004 | +13.80 ± 5.04 | +22.66 ± 19.51 |
| 300 keV, 1257–1384 | 002 | +7.48 ± 3.77 | +7.52 ± 4.17 |
| 300 keV, 1257–1384 | 004 | +9.89 ± 7.41 | +13.78 ± 9.79 |
| 300 keV, 2001–2512 | 002 | +2.76 ± 1.76 | +0.76 ± 3.17 |
| 300 keV, 2001–2512 | 004 | +2.80 ± 2.61 | +1.23 ± 4.73 |
| 300 keV, 3001–7096 | 002 | +5.23 ± 1.11 | −1.81 ± 3.69 |
| 300 keV, 3001–7096 | 004 | +7.67 ± 1.63 | +8.81 ± 5.86 |
| 300 keV, 7101–9148 | 002 | +6.79 ± 1.16 | −3.38 ± 11.29 |
| 300 keV, 7101–9148 | 004 | +9.64 ± 2.13 | −12.07 ± 31.22 |

An additive check weights each bin’s intensity by squared distance from
a fixed energy and integrates over the full reflection band. The reference
energies are the frozen window midpoints, 1050 and 2025 eV at 30 keV and
2475 and 4925 eV at 300 keV for 002 and 004 respectively. This second
moment has units of integrated yield times eV². In the first two 300 keV
samples, the three largest squared deviations accounted for 62–93% of
the paired variance for 002 and 93–98% for 004. The corresponding shares
were 54% and 62% for seeds 3001–7096 and 98% and 99% for 7101–9148.
In the 512-seed comparison, split minus analog
002 yield was (7.24 ± 3.62) × 10⁻¹² in the pilot’s yield units.
Three seeds supplied 84% of its paired variance. These sparse tails
leave the cause of the width differences unresolved.

Seed 2270 made the largest contribution to the paired 002 width variance
in that comparison. Analog primary 116 supplied 48.2% of the second
moment about the analog run centroid. The single copy of primary 109
supplied 60.2% about the split run centroid. The 002 width fell from
708.6 to 163.1 eV. Across all 512 seeds, every arm met the other 29
targets. Standard errors for the mean run widths were 4.41–4.56 eV for
002 and 9.78–9.90 eV for 004.

For example, at 300 keV the single copy of primary 69 in seed 1289
supplied 91.0% of the split 002 second moment about its own run centroid.
The width rose from 87.8 to 319.4 eV. In seed 1294, analog primary 26
supplied 87.7% of that run’s 002 moment. The split run retained no copies
and the width fell from 271.9 to 94.5 eV.

Run `pixi run --locked python -m checks.orientation_widths_1535 --paired FILE ...`
separately for each sample. Use all three 300 keV benchmark files from
25491 (all arms reached the cap), or the four 30 keV or two 300 keV
fixed-count `--lines` files from 25587 (revision `b7dabf08c`). The latter
use joint roll and tilt with 64 seeds per file. Add `--trace split --seed 1289`
to the 300 keV files from 25587 to replay the copy. For seeds 2001–2512,
use all four joint 300 keV `--lines` files from 25638 (revision
`cc481b324`, 128 seeds per file) and change the trace seed to 2270.
The first comparisons include the earlier stopping study’s holdouts.
The 512-seed comparison used fresh seeds and a fixed count. None of
these comparisons qualifies adaptive stopping or an equal-precision speedup.

For seeds 3001–7096, run
`pixi run --locked python -m checks.orientation_widths_1535 --paired --include-continuation run.json`
on the output of 25643. This exploratory comparison reuses every seed,
including the holdout. The shift in mean run widths persists. Pooling
changes its sign for 002 and increases the uncertainty for both lines.
As a check on the additive spectrum, the first moment about the same
fixed energies (yield times centroid offset) changed by
$(-2.35 \pm 0.80)\times 10^{-8}$ for 002 and
$(-0.885 \pm 0.325)\times 10^{-8}$ for 004 in yield times eV.
Three seeds supplied 40% and 61% of those paired variances respectively.

The final two rows use a separate fixed sample of 2048 seeds. The mean
run width differences persisted, while both first moment differences
changed sign. At the same fixed energies, split minus analog gave
$(+3.17 \pm 3.79)\times 10^{-8}$ for 002 and
$(+1.17 \pm 1.77)\times 10^{-8}$ for 004 in yield times eV. Seed 7141
alone contributed 98% and 97% of the paired first moment variances.
In its analog run, primary 32 supplied 70.2% of 002 yield and 75.7% of
004 yield. Splitting stopped this primary at the cone event and retained
no copies in the run. The two widths fell from 917.8 to 88.5 eV and
from 1736.1 to 158.1 eV. These tail-sensitive samples establish neither
intensity equivalence nor systematic bias.

To reproduce the fixed comparison, run
`python -m checks.orientation_roulette_1535 --energy-keV 300 --route joint --lines --histories 128 --seeds 256 --first-seed F --sha SHA --out FILE`
on a remote CPU. Job 25732 used revision `9b1a6776cc93`. Give each task
its own file and the full commit hash. Start at 7101 and increase the
first seed by 256 for each of eight tasks. Pass the eight files together
to `checks.orientation_widths_1535 --paired`. Add `--trace analog --seed 7141` or
`--trace split --seed 7141` for the two replays. All 2048 seeds enter
the estimates, including the seed selected for inspection.

## Independent verification of fixed-count orientations (#1535)

Condition on transport, [cone splitting](detector-cone-variance-reduction.md)
and the realized orientations. For incident primary $i$, let $c=0$ denote
its original rows with $W_{i0}=1$ and $c>0$ its copies with transport
weights $W_{ic}$. Let $L_{ic}(t,\phi)$ sum the incoherent line densities
of those rows after roll $\phi$ then lab-frame tilt $t$. The
[fiber average](../radiation-physics/cxr-fiber-intensity-average.md)
gives basal rows unit roll weight and non-basal rows either equal sector
midpoint weights or one uniform sector draw. Call this operation $A_i$.
It is the identity without fiber averaging. Use normalized Gauss–Hermite
weights $q_k$ or
[sampled tilts](../materials/mosaic-mc-sampled.md) with $q_k=1/K$.
The seed and global parent ID fix each draw across copies, batches and
both passes.

$$
F_i = \sum_c W_{ic}\sum_k q_k A_i L_{ic}(t_{ik},\phi),
\qquad
M_i = \sum_c W_{ic}\sum_k q_k A_i
      \sum_{\ell\in(i,c,t_{ik},\phi)} \frac{\pi w_\ell}{a_\ell}.
$$

The transport and orientation weights are dimensionless. $F_i$ and
$w_\ell$ have units photons per eV per sr and $M_i$ photons per sr
since $a_\ell$ is in inverse eV. With identical keep windows and
nonnegative line masses, $M_i=0$ implies $F_i=0$.
Apply {eq}`eq-roulette-probability` to $M_i$ once. For independent
Bernoulli draws conditional on the above data, $B_i/p_i$ has mean one
and variance $1/p_i-1$ on positive masses. Hence for bins $b,d$,

$$
\mathbb{E}_B[\hat S_b]=\frac{1}{N}\sum_i F_{ib},
\qquad
\operatorname{Cov}_B(\hat S_b,\hat S_d)
=\frac{1}{N^2}\sum_{i:M_i>0}(1/p_i-1)F_{ib}F_{id}.
$$

The unnormalized mass variance uses $M_i^2$ without $N^{-2}$.
Squaring after summing preserves cross terms between copies and
orientations. The reference is the unthinned score at the same draws
or quadrature order. Floor one removes roulette variance, zero tilt
recovers the untilted crystal and removing copies leaves ordinary
primary roulette.

**Source comparison at `9a86ff4b8`.** The composition matches.
`_prepared_history_rows` and `mosaic_orientations` look up global
parents while retaining copy IDs for mass bins. `fiber_lines` applies
the same roll weights to the audit and spectrum. `score_split_block`
folds masses onto parents before selection. For a population normalized
by $n_c$ copies, `_score_population` multiplies its selected density by
$W n_c/(N p_i)$, leaving $W/(N p_i)$ per copy. `fiber_emission_tables`
uses the complete fixed reflection set regardless of $B_i$.

**Numerical check.** The split joint fixture in `test_fiber_roulette.py`
at 30 keV, seed 1 and $N=16$ produced seven copies. With starting
azimuth 0.31 rad, $K=3$ and floor $1/2$, independent scalar counter
draws and explicit miscuts reproduced every selection. Maximum absolute
differences divided by the respective peaks were $2.1\times10^{-14}$
or less for primary masses and $5.0\times10^{-14}$ or less for the
spectrum (CPU FP64, exact bin pairs). Enumerating all $2^{14}$ possible
decisions on those scalar scores recovered the predicted bin covariance
to $4\times10^{-16}$ of its peak. The recorded added mass variance
agreed within $5\times10^{-15}$ relative. This verifies conditional
weighting only. The default Fourier reduction has its own numerical
residual. Transport variance, stopping precision and GPU parity remain
outside this check.

## Independent verification

Fresh-context verification at commit `b53e83fb9`, repeated at the fix commit `0ce844613`, scoped to selection and weighting. The per-history spectra are the production scorers and are not rederived here. The derivation in this section was written from the ledger row and the page above before the implementation bodies were read.

### Rederivation

Condition on the transported histories $T$, which fix every $f_i$ and $m_i$. Let $p_i = p_i(T)$ with $p_i \in (0, 1]$ on every primary that is not skipped, and let $B_i = \mathbb{1}[U_i < p_i]$ with $U_i \sim \mathrm{Uniform}[0,1)$.

The proof needs one premise: **the family $\{U_i\}$ is independent of $T$ and mutually independent.** A key of seed and primary ID does not imply this. If $U_i$ were correlated with the transport draws of history $i$, then $E[B_i \mid T] \ne p_i$ and the estimator would be biased even with a correct $p_i$. Given the premise,

$$
E\left[\frac{B_i}{p_i} \,\middle|\, T\right] = 1, \qquad
\mathrm{Var}\left[\frac{B_i}{p_i} \,\middle|\, T\right] = \frac{p_i(1-p_i)}{p_i^2} = \frac{1}{p_i} - 1 ,
$$

so $E[\hat S \mid T] = S$ and $\mathrm{Var}[\hat S \mid T] = N^{-2}\sum_i (1/p_i - 1) f_i^2$, with covariances vanishing by mutual independence. Both match Eqs. {eq}`eq-roulette-unbiased` and {eq}`eq-roulette-variance`.

Conditional on $T$, $p_i$ may depend on anything in $T$ without bias, including later primaries. The pilot restriction is therefore needed for three other things: causal streaming, block invariance, and the unconditional independence of the summands $X_i$ for $i \ge n_p$ given the pilot.

The zero-mass skip assigns $p_i = 0$ and needs $E[(B_i/p_i) f_i \mid T] = f_i$, which holds only if $f_i \equiv 0$. Writing $\mathcal{L}^{\mathrm{screen}}_i$ and $\mathcal{L}^{\mathrm{score}}_i$ for the lines each pass keeps, the requirement is

$$
m_i = 0 \implies \sum_{\ell \in \mathcal{L}^{\mathrm{score}}_i} f_\ell \equiv 0 ,
$$

which holds when $\mathcal{L}^{\mathrm{score}}_i \subseteq \mathcal{L}^{\mathrm{screen}}_i$ and every screen weight is positive. Equality of the sets is not required for unbiasedness, but exact mass is. A nonzero $p_i$ never biases, so the screen may err upward only: a line kept only in the scoring pass, on a primary with no screened line, is the one lethal case.

For the coherent square with independent $B_i$,

$$
E\left[\frac{B_i B_j}{p_i p_j}\right] = 1 \quad (i \ne j), \qquad
E\left[\frac{B_i^2}{p_i^2}\right] = \frac{1}{p_i},
$$

which gives Eq. {eq}`eq-roulette-coherent-bias`.

Block invariance requires three things of the code: $s_0$ read only from the $n_p$ lowest primary IDs, $U_i$ a pure function of seed and ID, and a block's $B_i$ evaluated on masses that do not depend on the screen grid or on which other primaries share the block. A retried block must recompute the same $B_i$ and must not add its screen audit twice.

### Comparison with the implementation

The estimator, draw and threshold in `runner/line_roulette.py` match the rederivation on every route that can reach them. Probes used a 30 keV HOPG film of 1 µm on the CPU backend, with per-primary spectra from the production scorer as the reference. The statistical rows ran at `b53e83fb9`. The fix changed only the refusals and the record's key and docstring, so they were not repeated. The other rows ran at `0ce844613` unless marked.

| Check | Result |
| --- | --- |
| Threshold and $p_i$ recomputed outside the code, $N = 300$, $p_{\min} = 0.25$ (`b53e83fb9`) | Identical |
| Integrated mean over 600 seeds, fixed transport, divided by $S$ (`b53e83fb9`) | $1.00025$, $z = 0.08$ |
| Observed variance over Eq. {eq}`eq-roulette-variance`, integrated (`b53e83fb9`) | $1.04$ |
| Same ratio per bin, 20 largest bins: min, median, max (`b53e83fb9`) | $0.86$, $0.998$, $1.06$ |
| $\mathrm{corr}(U_i, \ln m_i)$, $n = 300$ (`b53e83fb9`) | $0.09$, below the $0.11$ two-sided 5% level |
| $U_i$ against the transport stream keys of the same seed, $n = 4000$ | No equal draw, correlation $0.02$ |
| Screen mass over full-grid audit mass, multilayer stack (`b53e83fb9`) | Relative difference 0 |
| Inverse-probability reconstruction, multilayer stack (`b53e83fb9`) | Relative difference $4 \times 10^{-16}$ |
| Screen mass and $p_{\min} = 1$ spectrum against analog, grooved escape by direct scoring | Relative difference 0 |
| $p_{\min} = 1$ against analog: default, narrow and off-centre axes, non-uniform axis, bin-mean, `sinc_cutoff`, mosaic | Relative difference 0 |
| $p_{\min} = 1$ against analog: `E_cut_lines_keV` of 29.8 and 29.95, secondary cascade (`b53e83fb9`) | Relative difference 0 |
| Same, on a narrow axis with 39 of 40 primaries at zero mass | Relative difference 0 |
| Line-phase OOM injected after the audit merge, rerun on the same phase cache | Spectrum, record and audit line mass unchanged |
| Artifact replay, `max_segments` of 1, 200 and $10^6$, against joined scoring | Same counts and threshold, spectra within $1.5 \times 10^{-15}$ |

The screen window equals the scoring window. The keep-window pad and the tabulation grid read only the first and last grid nodes, so the 2-node grid reproduces them, and no surviving-line mask reads an interior node.

The `id(E_grid)` table key is safe for the screen. `LineScreen` keeps its grid array alive, so the identity cannot be reused, and it holds its own cache separate from the real grid's.

The audit merge does not double count. The joined path builds a new audit on each attempt, the electron-block retry restores a snapshot whose arrays are replaced rather than mutated, live streaming has no audit because it refuses `line_grid_policy`, and artifact replay has no retry.

The device mass jitter cannot affect the skip: a primary with no audited line still sums to exactly zero, and a positive sum stays positive. It only moves masses near $s_0$, and it is independent of $U_i$, so each outcome is a valid threshold.

### Discrepancy

None open at `0ce844613`.

**Resolved: the zero-mass premise failed on the flight-grouped route.** At `b53e83fb9`, a case with `max_dE_frac > 0` took the grouped reduction, which returns before `_accumulate_edge_truncation`. Every primary then read $m_i = 0$ and was skipped, so the $p_{\min} = 1$ spectrum peaked at $0$ against an analog peak of $3.5976 \times 10^{-9}$, with no error.

The current code refuses this at three points. Each was run and raises:

| Input | Refused by |
| --- | --- |
| `Case`, raw `run_case` and raw `run_case_streamed` with `max_dE_frac` | `validate_case` |
| Substepped rows under a case without `max_dE_frac`, joined and through `BlockSpectrumScorer` | The guard in `_mc_spectrum` |
| A written artifact holding substepped rows under such a case, joined and streamed | The guard in `_mc_spectrum` |

The guard is sufficient for the strata. A stratum's rows are a subset of the screened rows, so if the screen is not grouped, no stratum is grouped either.

**Empty-audit routes.** Scoring can produce lines with an empty audit on two routes only, and both now raise. The reduction routes are the audited per-reflection branch and the audited batched branch; their remaining early returns have no surviving line. The two exceptions are the grouped reduction and the two-beam return in `_cxr_for_segments`. A raw two-beam mapping raises in `LineScreen.__init__`, as do raw temporal, coherent and channeling mappings. A raw temporal mapping can raise earlier from its own time-grid cap.

### Block-invariance assertions

Commit `e65acccd8` replaced exact threshold and record equality with exact counts and a relative tolerance of $10^{-12}$ on the mass-derived floats. Injected faults show that this does not materially weaken the check. Each row ran at block sizes 3, 7, 8, 20, 52 and 1000 against an unmodified joined reference:

| Injected fault | Counts | Helper | Spectrum, rtol $10^{-12}$ | Old exact threshold |
| --- | --- | --- | --- | --- |
| None | Pass | Pass | Pass | Pass |
| Threshold from all masses seen so far | Fail | Fail | Fail | Fail |
| Draws keyed on stratum position | Fail | Fail | Fail | Pass |
| One kept and culled swap per block | Fail | Fail | Fail | Pass |
| Threshold scaled by $1 + 10^{-13}$ | Pass | Pass | Pass | Fail |

The only fault the helper now admits changes neither the selection nor the spectrum. The streamed spectrum comparison and the adaptive bitwise spectrum comparison are unchanged, and `primaries_zero_mass` is a new exact check. The tolerance is about 1700 times the quoted jitter, which is looser than needed but harmless, because the spectra are compared separately.

### Other findings

- **Stale record name.** The block-invariance paragraph above still says `line_mass_exact`; the key is now `line_mass_analog`.
- **Jitter evidence has no artifact.** Neither the page, commit `e65acccd8` nor issue #879 records a job or log for the CUDA figures of $6 \times 10^{-16}$ and 20 of 20 distinct sums. The estimator's unbiasedness does not depend on their size.
- **Duck-typed two-beam record.** `validate_case` tests `isinstance(transition, Mapping)`, while `_cxr_for_segments` calls `.get`. A non-mapping object with `.get` passes the refusal. No production path builds such a record.
- **Masses are unnormalized.** `added_mass_variance` carries no $N^{-2}$, unlike Eq. {eq}`eq-roulette-variance`, as the page and docstring now state.

### Not verified

- CUDA execution, including `_fused.line_bracket` and `_queue_unit_lines`, because no device was used.
- Grooved transport end to end. The grooved escape was scored directly on slab rows, because this study preceded coupled radiative transport support on grooved targets (#199).
- MeV behavior and analog agreement, which remain pending for `anchored`.
- Replay of artifacts that hold a subset of histories.
