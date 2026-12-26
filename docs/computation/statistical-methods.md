# Statistical methods

This page describes PyRITE's estimators, uncertainty estimates, and comparisons between sampled runs. The [validation methodology](../validation/methodology.md) defines the evidence required for validation.

## What is being estimated

Every observable is a **per-incident-electron expectation**. The estimator is the sample mean over the run's electrons, and the denominator is always the full incident count $N_e$ — including electrons that missed the target, which contribute a zero path and no rows.

That includes exit fractions (transmitted, backscattered, side-exited, stopped), path-length and energy moments, and spectra per unit energy and solid angle. Details of the normalization conventions live in [transport outputs](../physics/beam-transport/transport-outputs.md#tallies-and-normalization) and [spectral observables](../physics/radiation-physics/spectral-observables.md#units-and-normalization).

By default electrons carry no statistical weights and no variance reduction, splitting, or Russian roulette is applied: each electron contributes once to the sample mean. Two opt-in exceptions exist: [line-scoring roulette](#line-scoring-roulette) reweights only the incoherent line tally, and [detector-cone splitting](#detector-cone-splitting) adds weighted transport copies. For ordinary sample means, variance falls as $1/N$.

**No absolute flux.** A spectrum is per incident electron until a caller supplies a multiplier. No photons-per-second normalization is applied anywhere.

**No physical electron count.** Macro-particles are not conflated with the electrons in a real bunch. This matters statistically as well as physically: coherent emission scales with the *physical* count, so a coherent observable computed from a few hundred macro-particles is estimating a shape, not a magnitude.

## Error bars

Use binomial errors for fractions and sample standard errors for means.

**Fractions are binomial.** For an exit fraction $p = k/N_e$ with $k$ electrons counted out of $N_e$ incident,

```{math}
:label: eq-statistics-binomial-se

\sigma_p = \sqrt{\frac{p\,(1-p)}{N_e}} .
```

This is the right estimator because each electron either exits through a given face or does not — a Bernoulli trial — and the trials are independent by construction, since each electron's transport reads its own random stream and nothing else.

**Means are sample standard errors.** For a per-electron quantity $x_i$ such as path length, retained energy, or exit clock,

```{math}
:label: eq-statistics-sample-se

\bar{x} = \frac{1}{N_e}\sum_{i=1}^{N_e} x_i,
\qquad
\sigma_{\bar{x}} = \frac{s}{\sqrt{N_e}},
\qquad
s^2 = \frac{1}{N_e - 1}\sum_{i=1}^{N_e}(x_i - \bar{x})^2 .
```

The Bessel-corrected variance is used throughout; at production electron counts the correction is negligible, but it is applied at the small seed counts used for replication studies, where it is not.

**Independent errors combine in quadrature.** Comparing two unpaired quantities uses $\sigma = \sqrt{\sigma_1^2 + \sigma_2^2}$, and the comparison is reported as a shift in units of that combined error.

**Straggled rows are not independent observations.** Energy-loss increments are independent only conditional on their row states and counter addresses. Rows from one electron share the evolving energy and geometry, so treating segment losses as an i.i.d. sample understates uncertainty. Form per-electron observables first, or replicate whole runs by seed. The Urban sampler adds physical variance to path length, terminal channel, clock and spectra; it does not change the denominator, which remains the full incident count.

### Propagating through a spectral reduction

A spectrum bin is a sum over segments, and a coherent bin is a sum of squares of a complex field sum. The incoherent case propagates straightforwardly: bins are sums of non-negative per-segment contributions, so the per-bin relative error falls as $1/\sqrt{N}$ in the *effective* count of segments contributing to that bin — which is why sparsely populated bins at the edges of a window are noisier than the peak even at fixed $N_e$.

The coherent case does not propagate straightforwardly at all, and is treated below.

### Seed replication

For a small number of independent seeds, the mean and its error over seed replicates are used directly:

```{math}
:label: eq-statistics-seed-replication

\sigma_{\bar{x}} = \frac{s(\{\bar{x}_r\})}{\sqrt{R}}
```

over $R$ replicate realizations. Seed-to-seed spread estimates sampling uncertainty without a separate variance model for each observable. This is useful for peak heights, fitted widths, and other quantities that are not simple per-electron averages.

## Comparing two runs

Different transport cores, refinement levels, and step-control rules can produce different realizations. Compare those runs statistically, using sampling errors rather than a numerical tolerance.

### Paired-seed shift

When two arms share a seed, they are **not independent**, and treating them as independent throws away the sensitivity that pairing provides. Refinement decorrelates a trajectory only after enough energy has been lost for the substep grid to move a collision point, so the early history and the incident sampling are common to both arms.

Differencing seed by seed cancels that common variance:

```{math}
:label: eq-statistics-paired-shift

\frac{\Delta}{\sigma} = \frac{\overline{d}}{s(d)/\sqrt{R}},
\qquad d_r = x_r - x_r^{\text{ref}} .
```

This is strictly more sensitive to a systematic bias than combining the two arms' standard errors, and it degrades gracefully to the unpaired test when the arms are fully decorrelated.

Where the unpaired form is used anyway, the denominator treats the two arms as independent, which is **conservative** given a shared seed — a reported shift is if anything understated, never inflated. Stating which direction an assumption errs in is part of reporting the comparison.

Straggling on/off comparisons use this paired design deliberately. The two arms share incident sampling and the pre-existing free-path/scattering draws; after the first sampled loss changes the energy, later rows may decorrelate. Pairing therefore removes the common early-history variance without pretending the whole trajectories are identical. The committed observable check reports the mean and Bessel-corrected SEM of the eight seed-wise on-minus-off differences, not an error inferred from individual segments.

### Reading a shift table

A shift table is read for **sign pattern**, not for individual entries. At a $3\sigma$ flag threshold and a two-sided test, roughly 0.3 % of comparisons trip by chance, so a single starred cell in a large table is expected. What is not expected is a column of same-signed shifts: that is a systematic effect, and it is the thing these tables exist to expose.

The tables print every shift so sign patterns remain visible.

### Welch comparison

Where two arms have genuinely different variances and no shared seed, a Welch test is the appropriate form, with the caveat above about the conservatism of an independence assumption. In practice the paired form covers most of the comparisons that matter, because arms are deliberately run at matched seeds precisely to enable it.

(coherent-versus-incoherent-statistics)=

## Coherent versus incoherent statistics

The incoherent sum is well-conditioned. The global coherent sum is not, and this is a property of the **estimator**, not of any implementation choice.

The incoherent spectrum adds $|A_j|^2$ over segments. Every term is non-negative, so the sum is of the same order as its terms, and ordinary $1/\sqrt{N}$ statistics apply.

The global coherent spectrum squares a *sum of complex amplitudes*:

```{math}
:label: eq-statistics-coherent-conditioning

I \;=\; \Bigl|\sum_j A_j\Bigr|^2 ,
```

where cancellation can leave a small residual field. Relative errors in that residual can be much larger than relative errors in the individual amplitudes.

Energy-loss straggling acts differently on the two reductions. Incoherent intensities have no cross-row phase, so straggling affects them through the realized energy and path distribution. Coherent fields retain the random clock phase. For independent Gaussian phase noise, ensemble averaging would multiply the coherent cross term by $\exp(-\sigma_\phi^2/2)$, but the implemented Urban loss is few-collision and strongly non-Gaussian, and row phases share a trajectory. The Gaussian factor is therefore an interpretation aid, not the estimator. Measure the complex reduction over independent seed replicas.

Coherent results need additional care:

* **The error does not shrink under step refinement.** Refining the numerical step changes each term's phase slightly; when the sum is a residual of cancellation, a small per-term change produces a comparable change in the residual. Convergence in the terms does not imply convergence in the estimator.
* **It is ill-conditioned to *any* per-row change**, including ones that are exactly neutral for the incoherent sum — a reordering, a regrouping, a change of which rows are emitted.
* **Its realization-to-realization scatter is large and does not fall with $N_e$** when a transverse form factor is missing, because what is being sampled is one speckle realization rather than an ensemble average. See [random number streams](random-streams.md#where-inertness-stops).

Report uncertainty for the coherent observable directly. Do not assume it follows the incoherent observable's error scaling.

The structural mitigation — accumulating fields and squaring once, never reducing intensity per block — is described in [execution and acceleration](execution-and-acceleration.md#the-coherent-streaming-kernel).

The phase-sensitive straggling checks and their scope are recorded under `energy-loss-straggling` in the [physics validation ledger](../validation/physics-validation-ledger.md). A free-clock phase shift alone does not replace evaluation of the full coherent kernel.

(adaptive-electron-counts)=

## Adaptive electron counts

An adaptive case chooses its own electron count from a target relative standard error instead of a fixed `Ne`. Catalog profiles that set no fixed counts run it by default (target 0.05, 200–20,000 electrons; see [adaptive campaign sampling](../reference/campaign-configuration.md#adaptive-electron-counts)). Select it with `Numerics(sampling=AdaptiveSampling(...))` in the [Python API](../reference/python-api/config.md), or with `pyrite profile numerics adaptive-sampling set` on a catalog profile ([adaptive campaign sampling](../reference/campaign-configuration.md#adaptive-electron-counts)). `run_case` and both phases of `run_cases` retain the policy and report realized statistics under `adaptive_sampling`. The implementation is ledgered as `adaptive-sample-size-stopping`.

Grooved catalog profiles retain fixed counts. For periodic grooves, an explicit
adaptive case can stop on incoherent CXR line mass with per-electron CPU
transport, continuous loss, uncoupled radiation, no straggling and fixed grid
and reflection choices. Use analog scoring without splitting or batch means.
Each incident electron counts once across all visits, including misses.

**What is watched.** Transport runs in chunks (`montecarlo/runner/block_transport.py`), and at each decision point (below) the runner folds a per-electron scalar $m_i$ into running moments for each watched observable. The shared stop watches `"cxr"` by default. Stored policies use `"line"` for this observable, and `"line"` remains accepted as an alias. Requesting both CXR and brem enables independent brem stopping (see *Independent brem stopping*). With `cxr_source="none"`, the shared rule can watch brem or characteristic fluorescence.

* `"cxr"` — the electron's line mass $m_i = \sum_{\ell \in i} w_\ell \pi / a_\ell$ over the lines the kernel keeps for a fixed monitor band. This is the quantity of the #201 line-yield audit. Its mean is the band's line yield per electron.
* `"brem"` — the electron's bremsstrahlung integral over the same band, $m_i = \sum_E q_E\, \mathrm{d}N_i/\mathrm{d}E\,\mathrm{d}\Omega$, with trapezoid weights $q_E$ on the fixed bremsstrahlung grid. Band edges between nodes use linear interpolation; the integral includes the partial intervals at both edges and assumes no density outside the grid.
* `"characteristic"` — the total characteristic fluorescence photons per sr
  from one history in the same band. The scorer integrates the natural
  Lorentzian of each emitted line between the band edges, with the usual
  segment escape transmission. Each history contributes one value, including
  zero if it produces no yield.

The monitor scalars are independent of the resolved line grid. The monitor band is the case's line-policy bandwidth, else the end points of its line grid. None needs the final line grid, which an automatic policy resolves from the transport distribution. The stop therefore never compares spectra on different grids. After the stop, the line grid is resolved once from every realized electron and the spectrum is reduced once, exactly as in a fixed-$N$ run.

Characteristic RSE, VOV and VOV trend slope appear in
`adaptive_sampling["statistics"]["characteristic"]` on the same
`Ne_brem` histories used to score the characteristic spectrum. They are
diagnostic by default. Add `"characteristic"` to `AdaptiveSampling.observables`
to enforce the guards. With a separate brem prefix, both brem and
characteristic must pass at the same prefix decision point, using the
`brem_*` budget and target. Otherwise characteristic joins the shared
rule and uses its budget and target. Reaching the relevant cap with
a failed guard marks the case `statistics_limited`.

**Estimator.** The mean and its relative standard error after $n$ electrons are those of {eq}`eq-statistics-sample-se`:

```{math}
:label: eq-statistics-adaptive-rse

\bar{m}_n = \frac{1}{n}\sum_{i=1}^{n} m_i ,
\qquad
r_n = \frac{s_n}{\sqrt{n}\,\lvert\bar{m}_n\rvert} .
```

Transport runs in chunks sized for the device (below). Each chunk's per-electron values are kept on the host. At each decision point the values since the previous point are folded in as one segment: reduced to a count, sum, centred moments through fourth order, sum of squares and maximum, and merged with the Chan–Golub–LeVeque pairwise update, which is algebraically a one-pass Welford over the concatenated values. The moments, and so every decision, depend on the values and the policy only, never on the chunking (#1253).

**Decision points.** The rule is checked at

```{math}
:label: eq-statistics-adaptive-points

d_0 = n_{\min},\qquad d_{j+1} = \min\!\left(n_{\max},\ \max\!\left(d_j + 1,\ \lceil d_j(1+\delta)\rceil\right)\right),
```

ending at $n_{\max}$, plus the pilot count and its projection when a pilot is set. The default growth is $\delta = 0.1$ (`decision_growth`). A stop overshoots the last refused point by at most $\delta$ relative, and a run makes $O(\log(n_{\max}/n_{\min})/\delta)$ checks.

**Stopping rule.** Stop at the first decision point $n$ at which, the error target and guards below hold for every requested observable in the shared population. The variance-sampling gate applies to CXR and characteristic fluorescence. Here $d_{J-j}$, $j = 1..k$, are the $k$ points before $n = d_J$:

```{math}
:label: eq-statistics-adaptive-stop

r_n \le \varepsilon,
\qquad
\frac{\max_{i \le n} m_i}{\sum_{i \le n} m_i} \le c,
\qquad
\mathrm{ESS}_n = \frac{\left(\sum_{i \le n} m_i\right)^2}{\sum_{i \le n} m_i^2} \ge E_{\min},
\qquad
\frac{\lvert \bar{m}_{d_{J-j}} - \bar{m}_n\rvert}{\lvert\bar{m}_n\rvert} \le \max\!\left(f\varepsilon,\ z\, r_n \sqrt{\frac{n/d_{J-j} - 1}{\delta}}\right)\ \ (j = 1..k),\quad z = 0.9 .
```

The stability window spans a fixed share $1-(1+\delta)^{-k}$ of the sample, about 25 % at the defaults. For independent electrons the relative change of the running mean between $d$ and $n$ has standard deviation $r_n\sqrt{n/d - 1}$, so the second term keeps the guard from refusing at random near the target. Over one segment it is about $0.9\,r_n$, below the jump $\approx r_n$ a single dominant electron causes, so the check on which such an electron arrives is still refused. Early in a run, where $r_n \ll \varepsilon$, $f\varepsilon$ binds and the guard refuses any move of the mean above it.


**CXR variance sampling.** A high baseline can make contribution ESS large
while a few rare electrons determine almost all of the variance. With centered
sums $M_j=\sum_i(m_i-\bar m)^j$, require
$\mathrm{VOV}+1/n = M_4/M_2^2\le V_{\max}$ for CXR, or empirical CV
$s/|\bar m|\le\varepsilon$. The CV branch is a deliberate near-constant
policy exception, not a bound on unseen tails. A constant positive signal
passes this gate (CV = 0); zero signal still cannot converge. The record includes `variance_of_variance`
($M_4/M_2^2-1/n$), `coefficient_of_variation`, and the `variance_sampling`
pass flag; `guards` records both `min_effective_electrons` and
`max_variance_of_variance`. `vov_trend_slope` is the least-squares slope of
$\ln\mathrm{VOV}$ against $\ln n$ over decision points in the last half of the run.
It needs at least three points with positive VOV, otherwise it is `null`. A
sampled fourth moment gives about $-1$ (MCNP's $1/N$ check), while a late heavy
score gives a shallower or positive slope. The slope is reported only and never
stops a run. In the #1254 captures, the false 1 MeV stops still show about
$-1$, because the heavy electrons had not yet been drawn.

Each observable reports `requested_variance_guard_pass` for the comparison
of $\mathrm{VOV}+1/n$ with the threshold, before any policy exception or
streak. It is `null` when bypassed, disabled or unavailable. The
`variance_guard` record gives the guarded value, threshold, empirical
near-constant exception and streak separately. BremsLib reports raw VOV
and bypasses the variance guard and streak. For CXR and characteristic,
`current_stop_rule_pass` gives the combined production criteria at the
folded prefix. This flag also applies to active brem and is `null` for a
`monitored_only` observable. The actual stopping outcome is recorded as
`stop_reason`, including the effects of the look schedule and independently
stopped populations. The estimator metadata describes the original-primary
monitor scores. The timing scope ends at the decision, before final scoring
and output writes.

The `work_attribution` record reports the squared ratio of RSE to its target
and the ratio of the guarded variance statistic to its threshold. Its joint
`required_work_ratio` is the largest applicable ratio when all required
criteria can be evaluated. The per-observable rows identify the stopping
population and the state of both criteria. This monitor diagnostic uses the
policy's statistical target. It leaves tail qualification unresolved and
provides no projected population size or wall time.

**Reported precision diagnostics.** Beside VOV, each observable's record
holds three MCNP/Geant4 diagnostics that never stop or hold a run (#1339).
`tail_slope` is $1+\hat\alpha$, with $\hat\alpha$ a Hill estimate of the
tail index from the 201 largest per-electron scores, capped at 10. A slope
below 3 means the score variance may be infinite, so the RSE and VOV may
not be trustworthy; the statistics-limited warning mentions it as context.
It is `null` below 10 000 electrons, where light-tailed scores can still read
near or below 3 (an exponential reads below 3 up to about 540), or until 201
scores are positive. `shift` is MCNP's SHIFT,
$M_3/(2M_2n)$, the skewness offset of the 1-sigma interval centre, as a
fraction of the mean; `shift_over_se` gives it in standard errors.
`figure_of_merit` is $1/(r_n^2T)$ in 1/s, with $T$ = `elapsed_s` the wall
time of the adaptive transport up to the decision point. It is roughly
constant for a steady run and, unlike every other field, differs between
replays. None of the three can reveal a tail the run has not sampled. See
the [derivation](../validation/beam-transport/adaptive-sample-size-stopping.md#tail-slope-shift-and-figure-of-merit-1339).

$V_{\max}$ is `max_variance_of_variance`, separate from the ESS floor
`min_effective_histories` (#1262). The default $V_{\max}=0.01$ estimates the
variance to about 10 % and the RSE to about 5 %. It is the only value tested
that refused every former early stop at 1 MeV, 15° in the #1254 replays.
The MCNP/Geant4 convention $V_{\max}=0.1$ (variance about 30 %) is looser.
It admitted four of those stops: hBN at 4k and HOPG at 18k–24k histories.
Use it only for exploratory runs. Since $M_4/M_2^2\le1$, $V_{\max}=1$ disables
the gate. Setting `min_effective_histories=0` disables only the ESS floor.
Brem retains its existing stopping guards. See the [derivation and limitations](../validation/beam-transport/adaptive-sample-size-stopping.md).

**Variance reduction and this guard.** Transport-side
[detector-cone splitting](../research/beam-transport/detector-cone-line-variance.md)
targets rare trajectories ([opt-in](#detector-cone-splitting)). Its
statistical sample is the primary's score plus all weighted copy scores,
combined before computing moments, and copies do not increase the
independent history count. A measured gain in the h-BN 5 MeV scene does not
establish a gain for the 1 MeV thin-target populations examined in #1254.
[Line-scoring roulette](#line-scoring-roulette) instead saves spectrum-scoring
work while adding conditional variance. Its adaptive monitor remains analog,
so passing this gate does not establish the reweighted spectrum's precision.
Neither method makes an entirely unseen tail detectable by this guard.

Defaults are $c = 0.05$, $E_{\min} = 100$, $V_{\max} = 0.01$, $k = 3$ (`stability_checks`), $f = 0.5$ and $\delta = 0.1$. At $n_{\max}$ the run stops regardless. It completes, records `statistics_limited`, and warns `CxrYieldStatisticsWarning`. The warning names, for each population, its realized count and cap, the RSE against its target, and only the failed guards with their measured values and thresholds. The variance-sampling guard is reported as the gated quantity $\mathrm{VOV} + 1/n$ against $V_{\max}$; a VOV-only refusal states that the RSE target was met, since a looser target would not lift it. The full per-observable record stays in `adaptive_sampling["statistics"]`. The post-scoring line-yield check and the grid-ceiling tail bound warn separately; neither is this stopping rule.

The optional pilot projects $N = n_{\text{pilot}} \max_o (r_{o}/\varepsilon)^2$, clipped to $[n_{\text{pilot}}, n_{\max}]$, and adds $N$ to the decision points. No check runs until $N$ is reached. The rule then resumes at the decision points.

**Transport chunks.** Chunks never change the stop or the output. On CUDA a chunk holds at least the ~7k histories one transport launch fills (#1252), and on CPU at least 1024. It reaches the next decision point when that is farther, and it is capped so that its rows fit a 4 GiB measurement budget at about 4 KiB per row (measured 0.8–1.6 KiB on large chunks, #1253), using the largest rows per electron seen so far. When the rule stops at a point $d$ inside a chunk $[a, b)$, the chunk is discarded and $[a, d)$ is transported again. The streams are counter-addressed, so these are the same electrons and the result is the fixed-$N$ run at $d$.

**Independent brem stopping.** Bremsstrahlung never enters the shared (CXR) stopping test (#1398); because brem is a prefix ($N_{\rm brem}\le N_e$), the CXR stop is the first CXR-passing decision point at or after $N_{\rm brem}$. Listing `"brem"` next to `"cxr"` in `observables`, or setting any `brem_*` key, requests brem stopping, which always applies the same scalar rule to the brem population separately. The keys mirror the CXR keys: `brem_target_rse` mirrors `target_rse` and `brem_max_histories` mirrors `max_histories`, both required, and `brem_min_histories` mirrors `min_histories` with the same default (100, at most its maximum); the brem maximum cannot exceed `max_histories`. Guards, `decision_growth` and the pilot stay shared (the pilot is a scheduling device that projects a count from the first RSE, not a stopping target; it is clipped to each population's bounds). Brem freezes at its first passing decision point, or its own maximum, and later chunks skip its monitor reduction. A freeze inside a chunk keeps the brem prefix and transports the rest again with the line cutoff. CXR is rechecked at each of its decision points until brem has finished; it can therefore use more electrons than its first apparent convergence required. A failed brem target still marks the result statistics-limited when CXR succeeds. Without a request, brem is scored on all $N_e$ electrons and not monitored.

As of 0.39.0, independent brem stopping requires explicit `brem_target_rse`
and `brem_max_histories`. An omitted `brem_min_histories` defaults to 100,
capped at the brem maximum. See the [migration instructions](../reference/python-api/compatibility.md).

The prefix constraint is $N_{\rm brem}\le N_{\rm CXR}$. Electrons below $N_{\rm brem}$ use the minimum of both transport cutoffs; later electrons use only the line cutoff. Every chunk's interpolation tables span the entire transport population's energy range, including line-only electrons. Energy-spread replay recomputes both stopping decisions and the cutoff transition on the replay's tables. Spectra and optional batch means use their own population's denominator and rows; brem excludes `electron_id >= Ne_brem`. The provenance records each population's count, target, RSE, guards, pilot and stop reason. Identity contains the normalized requested policy (a brem request carries its explicit keys) and the adaptive stopping-model generation: `decision-points-v5` for policies that request brem stopping, `decision-points-v4` for CXR-only and brem-only policies, whose identities are unchanged. Equal targets alone do not force equal counts; equal fixed bounds do. Joint cost/variance allocation is not implemented.

Independent-population RSEs and batch errors are estimated precision diagnostics. The scalar coverage studies below do not establish coverage for the coupled stopping rule. Interpreting all CXR contributions as one physical observable also assumes that its post-transport cutoff reconstruction removes dependence on whether an electron belonged to the deeper brem prefix; fixed-pair equality alone does not validate that assumption for every transport model.

**The ESS guard and the error target are one inequality.** For non-negative $m_i$, the two bound the same pair of sums:

```{math}
:label: eq-statistics-adaptive-ess

r_n^2 = \frac{n}{n-1}\left(\frac{1}{\mathrm{ESS}_n} - \frac{1}{n}\right).
```

So $r_n \le \varepsilon$ already implies $\mathrm{ESS}_n \gtrsim 1/\varepsilon^2$ at large $n$. An ESS floor binds only above $1/\varepsilon^2$. What it adds is a minimum *effective* sample that does not depend on the target: enough electrons for a rare heavy class to have been drawn at all. With a single dominant electron, $r_n$ and the share are of the same order, as is the jump that electron causes in the running mean. The share cap $c < \varepsilon$ and the stability guard at the arrival check therefore bind in that regime; for CXR, the variance-sampling gate also refuses a sample whose variance one electron dominates.

**What no guard can see.** Every quantity in {eq}`eq-statistics-adaptive-stop` describes only the electrons drawn so far. If a heavy class with rate $p$ has not appeared in $n$ electrons (probability $e^{-pn}$), the run reports a small error around a biased mean. Only a large enough $n_{\min}$ or ESS floor guards against that. The rate-$p$ class is drawn with probability $1 - e^{-pE_{\min}}$ by the time the light electrons alone reach the floor. Variance reduction for such classes is #203.

**Deterministic replay.** Counter-addressed streams ([random number streams](random-streams.md)) make the same seed and settings reproduce the realized count and output on a given backend. The realized case is the fixed-$N$ case at that count, bit for bit. Table energy ranges and the bunch centroid belong to the realized population. When the energy-spread range of the first $n$ electrons differs from that of $n_{\max}$, transport replays $[0, n)$ over its own range and recomputes the statistics. If that replay fails the stopping rule, the count grows by one block and is replayed again until the guards pass or $n_{\max}$ is reached. The reported statistics describe the returned transport.

**Coherent route excluded.** The coherent line sum {eq}`eq-statistics-coherent-conditioning` couples electrons, so a per-electron error does not bound it, and its scatter need not fall with $N_e$. Adaptive runs refuse `coherent_emission`, as they refuse the lockstep core and GDF beams. Coherent cases keep a fixed count.

**Particle cascades.** With `secondary_threshold_eV` (and optionally pair production and positron transport) the sample is still one primary history: every descendant track carries its root primary's id, so its line mass and brem band integral add to that primary's value, and a primary whose cascade contributes nothing is still one sample. Cascade blocks are never joined. The stopping rule reads streamed blocks and keeps none; the realized count then runs once more as the fixed-count cascade, so the output is the fixed-$N$ run and the transport costs up to twice the realized work. With an independent brem stop, primaries past the brem prefix run to the line cutoff and their descendants stay outside the brem population. Pair electrons and transported positrons are descendants like any other track. Profiles without fixed counts or a policy run cascades under the default policy, as any incoherent case (#1240).

**Full-fiber CXR.** A full-fiber HOPG case (`CxrReflections(fiber=FiberAverage(...))`) runs adaptive like any incoherent case (#1503). Its per-electron line mass is the roll- and mosaic-quadrature average that the fiber scorer folds at each node's weight (#1489). The roll nodes and the Gauss–Hermite mosaic nodes (`mosaic_route="mc"`) are fixed, so each electron's value is still one deterministic function of its own history. The realized case is the fixed-$N$ fiber case at that count. Each monitor check costs one full roll × reflection-batch × mosaic-node pass over the chunk, with the fiber tables rebuilt each time, so many small chunks add monitor overhead. Fiber cases stream like other adaptive cases ([#1490](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1490), #1397): with an explicit grid the monitored pass scores its kept chunks; a `line_grid_policy` grid takes the measure route. Batch means keep the retained route. Bin-mean lines from separate reductions (streamed chunks, or per-bin batch means) agree with the run only to the Fourier reducer's residual, a few $10^{-6}$ of the peak.

**Per-bin errors.** Optionally, after the final reduction, the realized $n$ electrons are split into $K = \min(20, n)$ contiguous batches of $\lfloor n/K\rfloor$ or $\lceil n/K\rceil$ electrons, independent of the transport chunks, and each is reduced on the final grids. With batch means $\bar S_b$ over $n_b$ electrons and $S = \sum_b (n_b/n)\bar S_b$, the per-bin standard error $\big[\sum_b n_b(\bar S_b - S)^2/((K-1)\,n)\big]^{1/2}$, which is $s(\{\bar{S}_b\})/\sqrt{K}$ for equal batches, is reported for `spec` and `brem_wide` in a requested band. It never drives the stop, because the line grid is unknown while transport runs.

**Joint-history HOPG spectral precision.** Eligible automatic-grid CXR cases
default to a 1% RSE target over 100 true-energy bands from 500 to 1,500 eV,
with 65,536 to 100,000,000 CXR histories and three consecutive passing
variance checks. Brem stops independently at 1% RSE with 128 to 1,024
histories. The default applies when both fiber rolls and mosaic orientations
are sampled per primary and the automatic monitor band covers that energy
range. An explicit Python sampling policy or catalog adaptive-sampling table
takes precedence. A run that exhausts its budget reports `statistics_limited`.

Spectral precision monitors exact sinc-squared mass in `spectral_bands_eV`.
Set `spectral_resolution_eV` and
`spectral_range_eV` to generate adjacent bands independently of the scoring
grid. Each band participates in the CXR stopping rule.

To opt into experimental measured-energy bands, set `spectral_measured_bands_eV` and
`spectral_response`. Supply a calibrated probability matrix with a row per
measured band and a column per true band, in the declared order. Both sets of
bands must be non-overlapping. Each probability is constant over its true
band. Missing column probability accounts for losses and detections outside
the selected measured bands. Include all incident bands that can contribute
appreciably to the selected measured bands. The monitor folds the response on
each primary before forming moments so the uncertainty includes covariance
among that primary's true-energy contributions.

`adaptive_sampling["spectral_uncertainty"]` gives the true and, when
requested, measured band edges, means, absolute standard errors and realized
primary counts. These are band-integrated CXR estimates per incident primary
and steradian. The reported standard errors describe sampling variation at
the realized count. The final spectrum's solver bins, detector calibration
uncertainty, and simultaneous interval coverage across bands are outside this
estimate.

**Measured behaviour.** These are the regression tests in `tests/montecarlo/runner/test_adaptive_stopping.py`:

* A Gaussian population $\mathcal{N}(1, 0.5^2)$ at $\varepsilon = 5\,\%$ over 1000 seeds stops at about 100 electrons. The interval $\pm 1.96\, r_N$ covers the mean in 93.4 % of seeds with no guards and 94.3 % with the defaults, at 95 % nominal. The stopping bias is $+0.11\varepsilon$ without guards and $+0.03\varepsilon$ with them. Chow and Robbins show that this coverage tends to nominal as $\varepsilon \to 0$. The small positive bias is the sequential effect of stopping when $\bar{m}$ is high, because the denominator of $r_n$ is then large.
* The light real case is hopg at 30 keV, 1 µm thick, with the line mass watched. Its per-electron distribution has skewness about 8 and CV about 1. At $\varepsilon = 10\,\%$ with $n_{\min} = 200$, 20 seeds stop at 200–440 electrons. All 20 lie within $1.96\varepsilon$ of the pooled 16 000-electron mean. The paired stopping bias is $+0.06\,\% \pm 1.5\,\%$, below every reported error.
* The sample-based interval $\pm 1.96\, r_N$ covers only 17 of the 20 light-case seeds. At a fixed $N = 400$, two 80-seed sets cover 86–88 %; that undercoverage belongs to the skewed per-electron distribution at a few hundred electrons. The stop adds to it at small $n_{\min}$: pooled over 160 seeds at $\varepsilon = 5\,\%$, coverage is 82 %, 84 % and 88 % at $n_{\min} = 100$, 200 and 400. At $n_{\min} \lesssim 200$ the stopping bias is also $-0.3$ to $-0.4\varepsilon$, reduced to about $-0.14\varepsilon$ at $n_{\min} = 400$. A skewed population whose sample mean and variance are low together stops early on that pair. Choose $n_{\min}$ near the count the target implies.
* On a constructed heavy-tailed population, the bare rule stops at 200 electrons, 37 % low (44 % is the deficit expected from never meeting the heavy class), with a reported error of 6.5 %. Exp(1) electrons plus a +400 contribution every 500th electron make that population. With an ESS floor of 1000, the run meets the heavy electrons, the share cap holds, and it ends `statistics_limited` at $n_{\max}$. Over 40 random heavy-tailed seeds at rate $2\times10^{-3}$, false stops beyond 3 reported errors fall from 24 to 1 with that floor, but only to 12 with the default guards ($E_{\min} = 100$). The remaining case is one whose tail is still unsampled at the floor.

## Line-scoring roulette

The `line_roulette` case record (`LineRoulette(floor, keep_fraction, pilot_histories)`) scores the incoherent CXR lines of only some primaries, with inverse-probability weights, so that the same scoring time covers more histories. It is off by default and enters case identity when on. Select it with `Numerics(variance_reduction=VarianceReduction(line_roulette=LineRoulette(floor=...)))` from `pyrite.config`; the result's `provenance.line_roulette` reports the selection. It needs a scalar detector and has no campaign-profile option yet. The [derivation](../validation/beam-transport/line-scoring-roulette.md) gives the estimator and its variance.

* **What stays analog.** A screen pass computes every primary's line mass without a grid reduction, so line mass, truncation bounds and per-primary line-yield statistics carry no roulette noise. The result record `line_roulette` gives `line_mass_analog` beside the weighted `line_mass_estimate`. These analog statistics alone do not describe the uncertainty of the reweighted spectrum.
* **Adaptive precision (experimental).** For a fixed non-fiber reflection domain, an explicit line grid or a non-windowed `kinematic-ceiling` automatic grid, deterministic orientations and the default monitor band, stopping combines analog RSE with the conditional roulette variance computed from the monitor's pilot threshold and the squared masses of later low-stratum histories. The old probability-floor bound is reported separately as `relative_se_floor_bound`. No roulette draw enters the stopping rule; the VOV, ESS, max-share and stability guards still describe analog samples, and independent brem stopping is unchanged. `production_relative_se` records the final screen's independently measured combined RSE; a failed production check marks the result `statistics_limited` without changing the actual transport stop reason. This is a full-profile mass diagnostic, not a per-bin error or sequential coverage guarantee. Adaptive roulette with measured reflection selection, windowed automatic grids, sampled mosaic, full fiber, custom monitor bands or batch means remains refused. Measured bandwidths require the explicit reference-band model below. For the kinematic grid, `production_screen_band_matches` checks that the resolved axis retained the monitor's endpoints; a mismatch also marks the result limited. At fixed N the estimator and identity are unchanged.
* **Measured bandwidth (experimental).** With a non-windowed `resonance-population` policy, explicitly select `LineRoulette(floor=..., model="reference-band-two-stratum-v2")`. The reference screen uses the requested ceiling band before and after bandwidth resolution or extension. Its pilot and draws are independent of the realized axis; zero reference masses are kept surely. A separate mass-only pass on the production axis supplies its ordinary analog truncation audit and the `production_*` mass diagnostics under those same probabilities. The weighted reduction uses the production keep window, including its ceiling audit setting. Both reference and production combined RSE must pass the adaptive target; otherwise `statistics_limited` is set without changing the stop reason. The stopping guards still measure the reference domain, not the final axis or individual bins. The extra screen costs time and can reduce FOM. The default v1 roulette model and its fixed-count identity are unchanged.
* **What gets noisier.** Resolved spectra carry extra noise away from dominant lines, because each bin adds {eq}`eq-roulette-variance`. A spectrum with smooth contributions from many low-mass histories can lose more than it gains. Judge this option by per-bin RSE of the resolved spectrum at equal wall time, against analog scoring.
* **Measured result.** On h-BN 5 MeV, 1 mm (CUDA, `keep_fraction=0.05`, `floor=0.02`, `pilot_histories=4096`), roulette scored 7.6% of 2^20 primaries in the wall time analog needed for about 10^5. Over bins at or above 10^-3 of the analog peak, the median per-bin standard error fell to 0.25 times analog's, but the 95th percentile rose to 1.78 times, so the option failed its declared acceptance (both quantiles lower). The bins that lost are faint (10^-3 to 10^-2 of peak) and lit by rare histories. Use it where the strong lines matter, not the faint tail of the spectrum.
* **What is refused.** Coherent emission, temporal profiles, channeling, two-beam line scoring and flight-grouped substeps (`max_dE_frac`).
* **Unchanged scorers.** Characteristic lines and the continuum are not rouletted. Batch-means standard errors stay analog and repeat the line scoring, so they spend the time roulette saves.

## Detector-cone splitting

The `cone_split` case record (`ConeSplitting(cone_factor, min_energy_fraction, angle_scale, target_weight, max_copies_per_electron)` from `pyrite.config`) splits primaries at ELSEPA elastic events toward the single detector direction. A copy is launched into the cone of half-angle `cone_factor / γ0` above `min_energy_fraction · E0`, the analog primary is killed if it scattered into that cone itself, and copy weights are bounded by angle-scaled Russian roulette toward `target_weight`. A final roulette snaps every copy weight to a power of two, so each spectrum tally scores each weight stratum with the unchanged scorers. It is off by default, enters case identity when on, and runs on the per-electron CPU core or the exact FP64 CUDA/ROCm core. The result's `provenance["cone_split"]` records the policy, the cone and the realized copies per weight. Catalog profiles opt in with `pyrite profile numerics cone-split enable PROFILE` ([campaign configuration](../reference/campaign-configuration.md#detector-cone-splitting)).

**Use analog transport for 5 MeV through 1 mm of h-BN at 15°** with sample
tilt/azimuth 10°/100°. In the [#1533 monitor screen](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1533)
(job 25282, ROCm FP64, 16 paired seeds of 256 primaries per arm), the ratio of
split to analog figure of merit was 0.19–0.38 for CXR and 0.29–0.56 for
bremsstrahlung. Analog passed all CXR guards. **No cell is qualified for full
scoring.** Monitor timings omit the cost of resolving and scoring the spectra.

| Beam energy | 0.1 mm at 15° | 1 mm at 15° |
|---|---|---|
| 5 MeV | Failed the screen | Prefer analog |
| 10 MeV | Passed the screen, but one family supplied 96% of analog variance | Failed the screen |
| 30 and 100 MeV | Unresolved in the screen | Unresolved in the screen |

The screen required a gain of at least 1.5 with the bootstrap 10th percentile
above 1. At 30 and 100 MeV the original target weights yielded too few copies.
With the angle rule, fresh seeds (25284) suggest a large gain when analog
variance is estimated from split copies. Short analog runs missed rare entries,
so these estimates cannot establish a production gain. The [historical 90°
measurements](../research/beam-transport/detector-cone-line-variance.md) used
the same sample tilt and azimuth. Both #379 drivers default to 90°, cone factor
8 and target weight 0.001. Pass `--detector-deg 15` and the desired settings
to compare arms at 15°.

* **Automatic tuning.** After opt-in, each omitted field follows $u = \gamma_0\theta$, with $\theta$ the angle in radians between beam and detector. The nominal-energy envelope $B(x)=(1+x^2)^{-2}$ gives a cone factor $k=\min(8,\sqrt{(1+u^2)/\sqrt{10}-1})$ and a target weight $\min(0.5,8B(u))$. This places the edge at least tenfold above the beam in the envelope. Automatic radius selection requires $u>\sqrt{\sqrt{10}-1}\approx1.47$. The run records the applied half-angle and target weight in `provenance["cone_split"]`. Runs warn below 3 MeV or $u<5$. The latter cutoff lies between monitor points at 2.8 and 5.4 and does not predict a gain.
* **GPU transport.** Set `PYRITE_MC_TRANSPORT_CORE=cuda` to select the CuPy core on CUDA or ROCm, including for runs below the automatic GPU history threshold. Auto uses the analog GPU threshold and otherwise selects per-electron CPU transport. The GPU path evaluates the proposal and ladder in FP64 and stores up to `max_copies_per_electron` queue slots per primary in each transport block. Overflow raises before the weight-ladder rejection can hide it. Retained copies run once on the same device. GPU and CPU use the same event keys, with possible decision differences at floating-point boundaries. The ledger records the qualification status.
* **What a sample is.** Each primary plus its weighted copies is one history, `X_i = x_i + Σ w_c x_c`. The adaptive monitor, its ESS and max-share guards, the #1339 tail slope, SHIFT and FOM, and the post-scoring line-yield statistics all read these per-history sums. Copies never count toward `N`.
* **Combining with line roulette.** Use `LineRoulette(model="split-primary-two-stratum-v3", floor=...)`. One decision covers a primary and all its weighted copies. With mosaic tilt or full-fiber HOPG, use fixed counts and an explicit line grid. The [HOPG example](../reference/python-scene-recipes.md#check-splitting-and-roulette-together-on-hopg) shows the CPU settings and diagnostics.
* **Judging it.** Compare complete primary families at matched settings and precision. Where a few histories dominate, the `statistics_limited` warning suggests splitting only outside the low-gain region.
* **What is refused.** Lockstep and LUT transport, explicit mixed-precision GPU transport, coherent emission, temporal profiles, channeling, GDF beams, grooves, cascades (secondary electrons, pairs, positrons, photon transport), transition radiation, line roulette models other than `split-primary-two-stratum-v3`, mixed transport, non-ELSEPA elastic models, observation directions beyond the detector's, planar detectors and trajectory capture.
* **Validation.** See the [derivation and fresh-context checks](../validation/beam-transport/detector-cone-variance-reduction.md).

## Scrambled Sobol beam entrance

The `entry_sampling` case record (`EntrySampling(scramble_size)` from `pyrite.config`) draws each incident primary's entrance coordinates from randomized quasi-Monte Carlo point sets instead of independent pseudo-random draws. It is off by default and enters case identity when on. Select it with `Numerics(variance_reduction=VarianceReduction(entry_sampling=EntrySampling(scramble_size=4096)))`; the result's `provenance.entry_sampling` reports the record and its standard errors.

* **What is sampled.** The five entrance coordinates are the two Gaussian-spot or Twiss positions, the two Twiss slope residuals and the energy-spread normal. The point set has a sixth dimension for the groove phase, which entry-sampled runs never use because grooved targets are refused. Primary $i$ takes point $i \bmod P$ of scramble $\lfloor i/P \rfloor$, for scramble size $P$. Each scramble is an independently scrambled Sobol set of $P$ points. Transport after entry keeps the case's ordinary streams, so scattering, emission and absorption are sampled as before. Each point is marginally uniform, so every primary has the ordinary entrance law and every scramble mean is unbiased.
* **Error bars come from whole scrambles.** Primaries in one scramble are dependent, so the per-electron sample variance of {eq}`eq-statistics-sample-se` is not an estimate of the error. Independent scrambles are replicates in the sense of {eq}`eq-statistics-seed-replication`. After the final reduction the run scores up to 20 contiguous batches of whole scrambles with the production scorers. It reports batch-means standard errors of `spec`, `brem_wide` and `spec_characteristic` under `provenance.entry_sampling.batch_means`. This adds one extra scoring pass, which builds its line tables once for all batches. With `absorption_pruning` also on, the batch pass is not pruned: its means and standard errors describe the unpruned spectra, and `unscored_max_relative` shows the gap from the reported arrays. The batches include the diffracted bremsstrahlung in `spec` and the Kossel term in `spec_characteristic`, which are on for every perfect single-slab crystal. The Kossel term shares the characteristic lines' batches, so its error is exact. Diffracted bremsstrahlung is scored on the `brem_histories` population: when that equals `cxr_histories`, each batch sums both terms and the error is exact. Otherwise the two standard errors add, which is conservative for the variance in expectation but not a bound in any single run. Both diffracted terms are scored on the case's own reflections, as in the reported spectra, even after a measured reflection selection. Each summary's `unscored_max_relative` reports how far its batch mean misses the reported array. Studentize with $t$ quantiles on the recorded `degrees_of_freedom`: $K-1$ for $K$ batches, or $\min(K,K_{\rm brem})-1$ for `spec` when its standard errors were added. At the admitted minimum of two batches, $\pm1.96$ standard errors cover only about 70%.
* **Budgets.** `cxr_histories` and `brem_histories` must both be whole multiples of `scramble_size`, with at least two scrambles each. `scramble_size` is a power of two from 16 to $2^{20}$, 4096 by default: on the GPU, smaller scrambles cost about 1 ms each to generate. More scrambles give a better-determined error; fewer, larger scrambles keep more of the variance reduction.
* **When it helps.** Only the part of the variance that comes from the entrance coordinates can shrink. Fixed-budget measurements on 1000 Å Si films found 1.7–3.2 times lower variance at equal draws and cost for line flanks at 100–300 keV with 2 mrad divergence or 1% energy spread. Line centers gained 1.0–2.2 times, and the bremsstrahlung endpoint band gained 2.6–22 times with 10% energy spread. Integrated line yields, wide CXR, characteristic and low-energy bremsstrahlung bands, and a 10 000 Å film gained nothing measurable. In thin films those bands are dominated by rare long in-film paths, which entrance sampling cannot address ([#1898](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1898)).
* **What is refused.** Adaptive sampling, coherent emission (cross-electron terms over correlated points), temporal profiles, channeling, GDF beams, grooves, cascades (secondary electrons, pairs, positrons, photon transport), transition radiation, detector-cone splitting, line roulette, planar detectors, observation directions and live streamed scoring. Lockstep transport is not used; automatic selection runs per-electron on the CPU.
* **Validation.** The entrance source law is the one in [beam phase-space injection](../validation/beam-transport/beam-phase-space-injection.md).

## Convergence protocol

Check both sampling uncertainty and numerical step refinement.

* **Sample size and seed.** Compare aggregate observables with their standard errors. Ordinary Monte Carlo error falls as $1/\sqrt{N}$; coherent observables need the separate treatment described above.
* **Numerical step refinement.** Refinement can decorrelate trajectories, so changes in a single seed's flight count do not establish convergence. Compare ensemble means with Monte Carlo errors, using paired seeds to retain the shared early-history information.

Increasing sample size cannot remove step bias. Refining the step cannot compensate for insufficient sampling.

## Null results

A null result bounds an effect at the study's resolution; it does not prove exact invariance. Report:

1. The predicted bias and its sign, where known.
2. The measured shift and uncertainty, including the bound the study supports.
3. The tested core, geometry, parameters, and observables.

For example, collision-statistics bounds do not establish radiation invariance, which is a separate ledgered claim. Configurations outside the tested scope require their own evidence.

## Histogramming and binning

Spectra are accumulated onto an energy grid, and the grid is a choice with statistical consequences.

**Bin width trades resolution against noise.** Narrower bins resolve line structure and admit fewer segments each, so per-bin relative error rises. The line grid and the bremsstrahlung grid are separate for this reason: a continuum tolerates coarse binning that would destroy a line.

**Line observables depend on bin width.** A peak height read off a histogram is not a bin-width-independent quantity when the bin is comparable to or wider than the unbroadened source-model linewidth. Comparisons of peak height are only meaningful at matched grids.

**Peak-pick is unstable near a bin edge.** When a resonance falls close to a boundary, a small parameter change can move the argmax by one bin and the reported peak position discontinuously. Two mitigations apply: compare integrated intensity over a window rather than a single bin where the physics permits, and hold the grid fixed across the arms of a comparison so that any edge effect is common-mode.

The grid construction and its schema are documented separately — the derivation workflow under [campaign photon grids](../reference/campaign-configuration.md#photon-grids) and the schema decisions in [ADR 0005](../adr/0005-energy-grid-schema-decisions.md). Chunking the reduction over segments never affects binning; it partitions a sum and nothing more.

## Validation

The statistical machinery here is exercised by the ledger rows `energy-step-convergence` (binomial and sample standard errors, paired-seed shift, seed replication isolating a real one-signed bias, and the coherent ill-conditioning result), `substep-radiation-invariance` (convergence of a grouped reduction, reported as a bound), and `gpu-transport-core` (multi-seed aggregate comparison across a stream change), plus `energy-loss-straggling` (paired-seed response of terminal fractions, range, clock and spectra), and `adaptive-sample-size-stopping` (the sequential stopping rule, its guards, and its coverage and stopping bias).

The reproducible drivers are `checks/energy_step_convergence_matrix.py` and `checks/collision_statistics_refinement.py`, which print every shift with its error, as described in [reading a shift table](#reading-a-shift-table). The straggling counterpart is `checks/energy_loss_straggling_observables.py`.
