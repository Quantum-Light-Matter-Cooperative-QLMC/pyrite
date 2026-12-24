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
reflection selection, mosaic, full fiber and multilayer routes remain refused.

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

A thick target viewed at 45° is the first scene in #1295 where the mass is concentrated, and on current code the roulette pays there, at least on paper. The case is a 1 mm MoS₂ target with a production `cleo_sub` beam and a 45° aperture, on the RTX 5080. In this regime rows barely track mass (correlation 0.14–0.19).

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
The 5 MeV measured-grid warm-up failed truncation, leaving that comparison
open. In a separate uniform original-history thinning experiment, peak
heights fluctuated by 17–59% despite small integrated-yield differences.
Neither result supports default thinning.

### Reproducing the thick-target diagnostics

Use the check-owned catalog and a pinned CUDA deployment on an RTX 5080.
Run the following inside the GPU allocation after preflight and environment
setup. Use a separate output directory for each revision. For the table
above, use the original revision and the recovered fixture profiles.
The final argument before the output path is a seed offset.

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

A separate measurement at `838df5a3b7e5` (job 25494) isolates the
reduction of leftover bins in segmented scoring. In the same environment,
run the weighted case with the following settings.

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
exceeded the 1% limit despite integrated absolute errors below 0.05%
at q95. Median projected supported-bin FOM ratios including screening
were 0.985 and 0.641 respectively. The projections use separately timed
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

To test how often the monitor stops before sampling a rare history,
supply a NumPy archive with one nonnegative whole-profile `mass` per
primary. Each trial draws histories with replacement from this vector.
Both monitors see the same order. Each uses its own stopping count, with
a 5% RSE target, minimum 100 and cap 8192. Roulette uses a pilot of 16,
keep fraction 0.25 and floor 0.25. The diagnostic checks the monitor's
added variance and combined RSE against the production screen on the
stopped prefix. Only then does it evaluate the weighted error against
the mean of the input vector.

```bash
pixi run --locked python checks/line_roulette_stopping_1534.py population.npz
```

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

For h-BN, one primary carried 99.61% of the input mass. At each minimum
the only converged pair missed it entirely. The other 511 pairs reached
the cap and failed the variance-of-variance test in both arms. Every
converged rare-control pair also missed its largest primary. Increasing
the minimum reduced the frequency of this error on the control but did
not eliminate it. Resampling cannot expose tails absent from the input.
These results leave adaptive precision for selected reflections and
resolved spectra unqualified.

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
