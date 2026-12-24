# Orientation draws coordinated across primaries (#1899)

Measurement record for a check-only pilot, `checks/orientation_draws_1899.py`.
No production estimator, default, identity or stopping rule changed.

## Question

The sampled crystallite routes give each primary its own fiber roll and mosaic
tilt shift ([joint roll and mosaic](fiber-joint-mosaic-1527.md),
[sampled mosaic](../../validation/materials/mosaic-mc-sampled.md)). Those
draws are independent between primaries. Can coordinating them across primaries
reduce the orientation work or the number of primaries at equal precision?

## Estimator and its bound

Every arm keeps the production Gaussian quantile, the within-primary rank-1
tilt lattice, the $1/K$ weights and one orientation identity per primary. Only
the three uniforms behind the roll and the two tilt shifts change:

| Arm | Roll | Tilt shifts |
|---|---|---|
| `iid` | production counter | production counter |
| `rollmid` | permuted stratum midpoints | production counter |
| `rolljit` | permuted, jittered strata | production counter |
| `sobol` | scrambled Sobol, axis 1 | scrambled Sobol, axes 2 and 3 |

Under `rolljit` and `sobol` each primary is jointly uniform in roll and both
shifts, so the summed intensity stays unbiased. Peak and FWHM are not additive
and carry no such guarantee. `rollmid` has a fixed stratum offset and is a
diagnostic only.

Write the score of a primary as
$X = \mu + A(\text{path}) + B(o) + C(\text{path}, o)$ for orientation $o$.
Assume that paths are independent between primaries, that the draws do not
depend on the paths, that each primary is jointly uniform in its three draws,
and that $N$ and $K$ are fixed with finite second moments. Every cross term then
vanishes, even for dependent draws:

$$\operatorname{Var}\bar X = \frac{\operatorname{Var}A+\operatorname{Var}C}{N}
+ \operatorname{Var}\Big(\tfrac1N\sum_i B(o_i)\Big).$$

Coordination can therefore remove only $\operatorname{Var} B$, and the variance
gain of an additive yield is at most
$1/(1-\operatorname{Var}B/\operatorname{Var}X)$ at any budget. The gain is 1 when
$\operatorname{Var}B=0$ and unbounded when $A=C=0$. For the centroid the bound
holds only asymptotically, for its linearised score. It does not cover peak or
FWHM.

Primaries of one coordinated run are dependent. Uncertainty here comes only
from whole runs with fresh transport and a fresh scramble. A per-primary
standard error describes the independent estimator.

## Where the 300 keV tails come from

Scene: 300 keV HOPG, 500 nm, 15°/180° tilt, joint-history roll and tilt, $K=1$,
the scene of the #1549 stopping failures. Each frozen population has 262,144
primaries. All primaries share each orientation of a 64-point panel, and the
largest 64 primaries plus 256 random controls are rescored on two independent
panels of 64 and of 512 orientations.

| Quantity, whole line mass | Discovery (seeds 101–103) | Fresh populations (seeds 201–203) |
|---|---|---|
| Path share of the variance | 0.60, 0.69, 0.76 | 0.47, 0.42, 0.31 |
| Orientation main-effect share | 0.19, 0.15, 0.12 | 0.26, 0.28, 0.34 |
| Bound on the variance gain | 1.23, 1.17, 1.13 | 1.36, 1.39, 1.52 |
| Top scores: panel mean / single draw | 0.99, 0.99, 0.98 | 0.97, 0.98, 0.99 |
| Top 16 shared by two 512-point panels | 16, 15, 16 | 16, 16, 16 |
| Orientation CV, top / control | 0.10–0.12 / 0.10 | 0.12–0.13 / 0.10 |

The largest scores are 4 to 6 times the control mean and survive averaging over
orientations. Independent dense panels agree on at least 15 of the top 16, and
their relative sensitivity to orientation is about that of random primaries.
**The whole-mass tails are properties of the trajectories.** They are not
narrow orientation patches, and no orientation scheme removes them.

Individual 50 eV bands differ: the path share is below 0.06 and the bound
reaches 2.4.

## 300 keV fixed-budget ladder

Variance ratio `iid`/`sobol` over 128 distinct seeds on CUDA (64 in the first
ladder and 64 fresh seeds), with paired-seed bootstrap 95 % intervals. A ratio
above 1 favours Sobol.

| Observable | 16,384 primaries | 65,536 primaries |
|---|---|---|
| Whole line yield | 1.84 [1.38, 2.42] | 1.60 [1.27, 2.11] |
| Non-basal yield | 1.91 [1.37, 2.62] | 1.96 [1.45, 2.60] |
| Basal yield | 1.13 [1.02, 1.31] | 0.80 [0.62, 1.24] |
| Centroid | 1.98 [1.41, 2.78] | 1.83 [1.39, 2.46] |
| Peak | 1.12 [0.67, 1.83] | 1.10 [0.75, 1.64] |
| FWHM | not interpreted | 0.84 [0.59, 1.17] |
| 50 eV bands, 500–1500 eV | 1.02–2.14, 14 of 20 resolved above 1 | 1.16–2.43, 13 of 20 resolved above 1 |

- **The measured yield ratios exceed their bound.** The frozen populations give
  $\operatorname{Var}B = (4.61 \pm 0.09)\times10^{-3}$ of the squared mean. With
  the per-primary variance of these ladders the bound is 1.29 at 16,384
  primaries and 1.21 at 65,536. The bound column of the tail table scatters
  more because its $\operatorname{Var}X$ is heavy-tailed.
- In the same units, $N$ times the variance removed is 9.9 ± 2.6 and
  11.1 ± 3.1, where at most 4.61 is possible. Each is about two standard errors
  high, and the two budgets share seeds and paths, so they are not independent.
  This looks like chance in heavy-tailed data, and the bootstrap intervals are
  probably too narrow. **The supported yield gain is about 1.2, not 1.6 to 1.8.**
- The fresh seeds alone give 1.49 [1.16, 2.26] at 65,536 primaries. That
  supports a gain above 1 but not its size.
- No bound was measured for the non-basal yield or the centroid, so their ratios
  carry the same caution.
- At 16,384 primaries the FWHM jumps between line maxima.
- Roll-only strata gain a similar amount in yield on the first 64 seeds at
  65,536 primaries: 1.70 [1.15, 2.43] for midpoints and 1.30 [0.95, 1.73] with
  jitter, against 1.72 [1.14, 2.52] for Sobol. The joint draw is not resolved
  from roll strata alone. The midpoint and Sobol yield values also exceed the
  bound.
- Scoring time does not change (1.67 s and 1.74 s per run at 65,536 primaries).
- At 1,048,576 primaries, 16 ROCm seeds give 1.29 [0.57, 3.29] for the yield.
  The gain is not resolved there. The bound is 1.20.
- ROCm repeats the first ladder on the same seeds to a relative L1 of
  $4.7\times10^{-11}$. This is hardware parity, not further statistics.

### Guards and coverage

The primary variance-of-variance guard (0.01) passes as often with either draw:
44 % and 44 % at 65,536 primaries (fresh seeds), and 2 of 16 for both at
1,048,576. The guard responds to the path tails, so **coordination does not
help the #1549 stopping failures.** The 0.01 cutoff applies to primaries and
was not applied to scramble means.

Coverage was measured against the mean of 16 independent runs of 1,048,576
`iid` primaries, whose standard error is 0.0035 % on the whole yield and at
most 0.08 % on a band. Student intervals from panels of independent Sobol
scrambles at 65,536 primaries covered the whole yield in 8 of 8 panels of 16
and 4 of 4 panels of 32, and the bands at 95.6 % and 96.3 %. The mean Sobol
yield differs from the reference by 0.002 ± 0.006 %.

### Automatic grids end to end

`live` runs the streamed production path at a fixed count of 65,536 primaries,
in blocks of 8,192, with the 20 band guards. Each arm transports, sizes its own
line grid without the cache, and scores. Seeds 4001–4008 ran on CUDA, and
4001–4004 also on ROCm.

| | `iid` | `sobol` |
|---|---:|---:|
| Median wall time, CUDA | 63.7 s | 64.8 s |
| Median wall time, ROCm | 32.5 s | 28.4 s |
| Grid points | 97,216–101,754 | 97,216–101,405 |
| Runs stopped at the count limit, CUDA | 8 of 8 | 8 of 8 |
| Whole-mass variance guard passed, CUDA | 3 of 8 | 3 of 8 |
| Largest per-primary band relative standard error, CUDA | 1.04 % | 1.08 % |

- Every run resolved a grid with no fallback transport. The arms chose the same
  grid for five of the eight CUDA seeds and differed by one 349-point step for
  the other three.
- The median paired wall-time ratio `sobol`/`iid` is 0.97 on CUDA and 1.06 on
  ROCm. The arm that runs second within a seed is often faster, so neither
  ratio is a resolved difference.
- Mean yields agree to 0.019 ± 0.017 %, and FWHM to −0.1 ± 0.4 %. Yield and
  centroid match the fixed-grid means within 0.04 %. Eight seeds do not resolve
  a variance ratio.
- CUDA and ROCm spectra agree to a relative L1 of $6\times10^{-11}$. On CPU, 64
  primaries scored in blocks of 16 and of 32 agree to $2\times10^{-8}$ in both
  arms.
- The per-primary standard error does not describe the coordinated run.
- No run hit its time limit.

## 30 keV orientation cost

Scene: 30 keV HOPG, 2 µm, 45°/180°, 0.8° mosaic, 16 transport seeds. The
reference is $K=256$ with two shifts on the same frozen paths at 16,384
primaries. The margins are those of #1143.

| Arm | FWHM RMS error | FWHM bias | Runs inside all margins | CUDA scoring |
|---|---:|---:|---:|---:|
| `iid` $K=64$ | 0.34 % | −0.11 ± 0.07 % | 32 of 32 | 10.7 s |
| `iid` $K=16$ | 1.21 % | −0.21 ± 0.18 % | 39 of 64 | 2.7 s |
| `sobol` $K=16$ | 1.25 % | −0.26 ± 0.13 % | 34 of 64 | 2.7 s |
| `iid` $K=4$ | 3.55 % | −2.4 ± 0.4 % | 7 of 32 | 0.65 s |
| `sobol` $K=4$ | 3.69 % | −2.0 ± 0.6 % | 8 of 32 | 0.63 s |

$K=16$ does not hold the 1 % FWHM margin, and Sobol shifts do not recover it.
The reason is the bound above: the orientation main effect is 0.14 % of the
yield variance at $K=1$ and below 0.001 % at $K=16$. Live yield and centroid
ratios are 1.00 at $K=16$ and every tested budget. The conditional test of
reduced primary counts was therefore not run.

The frozen margin measures orientation error alone. On live runs the FWHM
scatter comes mostly from the paths: 3.4 % at $K=64$ and 3.9 % at $K=16$, both
at 16,384 primaries. Variance times cost, with warm transport included,
favours $K=16$ over $K=64$ by a factor of 3.8 [3.8, 3.8] for the yield and
2.9 [2.5, 3.5] for the FWHM. ROCm gives the same factors. This saving comes from
$K$, not from coordination or from fewer primaries. At this scene's transport
cost, more primaries at $K=16$ are a better use of time than $K=64$. The
comparison uses one set of 16 seeds and leaves the per-run FWHM bias of
$K=16$ unresolved, so it does not change the $K=64$ guidance.

## Conclusion

- Do not promote coordinated draws at 30 keV: there is no gain.
- At 300 keV, Sobol draws lower the yield variance by a supported factor of
  about 1.2 at no scoring cost. The larger measured ratios exceed the bound. The
  centroid also improves, by an amount this pilot does not establish. Peak, FWHM and basal yield gain nothing resolved, and the
  adaptive guards pass no more often. Adoption would also need scramble-level
  uncertainty and a stop schedule validated for it, neither of which exists.
- The remaining tails belong to the transport. Path-side variance reduction is
  #1534 and its composition with crystal routes is #1535.

## Limits

- Fixed budgets, opt-in check code and additive intensities only. $K>1$ with a
  fiber roll has only small CPU identity checks and no variance measurement.
- Two frozen-tail jobs each lost their fourth seed (104 to the time limit, 204
  to host memory). The table uses the three completed seeds of each.
- An earlier tail job was cancelled after 30 minutes, and the first
  1,048,576-primary run failed on the 128 MiB band-tally limit before the
  bands were grouped.
- The first live jobs (25555 and 25556) saved atomic fluorescence in place of the
  crystal lines. Their spectra are void, and corrected jobs replaced them.
- Replay from a trajectory artifact was checked with coordinated draws on CPU
  only, with eight primaries at 30 keV and $K=1$ and $3$.

## Independent check

A fresh-context check derived the sampling measure, the weighted sum and the
bound before reading the code. Its own scalar reconstruction, one primary at a
time, matches the injected path to a relative L1 of $6.6\times10^{-8}$ on whole
spectra for both scenes, at $K=1$ and at $K=3$ or $5$. It found that the measured yield
ratios exceed the bound, and the text above includes that correction. It did not
cover GPU routes, line physics, or the timing and margin figures. It is not a
sign-off.

## Evidence

Jobs on qlmc: 25531, 25532, 25536–25538, 25540 and 25559 (ROCm, Radeon 8060S);
25533, 25534, 25547 and 25558 (CUDA, RTX 5080), at revisions `5bdd1b95c`,
`989020d79`, `cb7df45f5` and `dfca08253` of the pilot branch. Raw spectra, per-primary scores, job scripts
and the reduction scripts are in the bench archive under
`pyrite-benches/issue-1899/` with `SHA256SUMS.all`.
