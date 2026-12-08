# CXR line-roulette spectral residual

The pilot uses the inverse-probability draw from
[line-scoring roulette](line-scoring-roulette.md) for additive CXR on a fixed
axis. An original primary and all its weighted descendants form one family.

Condition on the transported families, domain, shape and probabilities. Let
$Y_i(E)$ be the unnormalized family density and $Z_i(E)=m_i h(E)$ its
prediction. The screen supplies whole-line mass $m_i$ on the production support
and the disjoint pilot supplies a fixed shape $h$ with unit integral on the
axis. Both densities have the same units per eV. Whole-line mass includes
tails beyond the axis.

The retained and skipped values are $Z_i+(Y_i-Z_i)/p_i$ and $Z_i$, with
probabilities $p_i$ and $1-p_i$. Their mean is $Y_i$. Their centered errors
are $(1/p_i-1)(Y_i-Z_i)$ and $-(Y_i-Z_i)$. The second and fourth centered
moments are

$$
\begin{aligned}
\mu_{2,i}&=(1/p_i-1)(Y_i-Z_i)^2,\\
\mu_{4,i}&=[p_i(1/p_i-1)^4+1-p_i](Y_i-Z_i)^4.
\end{aligned}
$$

For the mean spectrum, independent draws give the sum of second moments
divided by $N^2$. Bins of a family share one draw and their covariance uses
the product of their signed residuals. At $p_i=1$ the correction vanishes.
The zero-mass skip requires identical surviving-line support. A zero
reference-domain mass alone cannot establish a zero production score.
For split families, the screen folds mass using descendant transport weights
before drawing. The common shape allows one scalar correction per block.
Clipping signed estimates changes their expectation. Diagnostics requiring
nonnegative scores can use whole-line mass or the all-family reference.

The fixed-grid comparison coarse-grains the archived seed 138501 spectrum
into 128 logarithmic energy bands. Jobs 17931 and 17940 supply the analog
and weighted pilot shapes, respectively. The held-out runs use the frozen
167,518-point axis and the native 4,096-history roulette prefix, 0.05 keep
fraction and 0.02 floor. Adaptive scoring stays outside the pilot.

## Archived analog replay

Job 17931 saved the exact screen masses and the full-scoring and roulette
block spectra for seed 138502. The replay reproduced its 58,317 floor
assignments and 8,385 keeps from the case seed and native counter. The
archived inverse-probability mass sum also matched. The held-out seed 138502
uses a shape fitted to seed 138501. The correction is applied to the 16
archived block spectra with their existing normalization. This replay
contains no candidate timing.

| Measured on seed 138502 | All-family fine | Incumbent roulette | Residual replay |
| --- | ---: | ---: | ---: |
| Axis-integrated yield (photons per electron per sr) | 8.127599e-7 | 8.128300e-7 | 8.127599e-7 |
| Dominant peak energy (eV) | 3653.350 | 3653.350 | 3653.350 |
| Dominant peak height (photons per electron per sr per eV) | 4.037709e-10 | 4.009642e-10 | 4.009615e-10 |
| Centroid (eV) | 28813.647 | 28811.975 | 28812.734 |
| Sampled FWHM (eV) | 2.5221 | 2.5637 | 2.5637 |

With wall held equal, candidate-to-incumbent block standard-error ratios
at q50/q95 were 1.00016/1.00191 for bins at or above 0.1% of the fine peak
and 1.00005/1.00509 for the weak 0.1–1% subset. Near zero, the absolute
difference from the fine score was 3.40e-20/9.84e-16 at q50/q95 in density
units. FP32 scorer precision limits interpretation of the sampled width.
This replay provides no resolved-bin precision gain on the archived analog
cohort. Job 17940 preserved weighted-family block spectra but lacked the
screen masses needed for the same offline replay.

The separate conditional audit re-scores every stochastic family in a small
cohort so that it can report exact conditional second and fourth moments
for that cohort. It also records the per-family width-integrated absolute
residual tails. Keep this diagnostic outside the timed arms. In the timed
comparisons the near-zero absolute target is 0.1% of the archived fit
spectrum's peak, fixed before the evaluation seeds.

## Independent verification

A fresh verifier worked from the incumbent inverse-probability derivation
and the proposed claim before reviewing the scoring and moment code at
`6b51195c9242`. For the centered family contribution $D_i=Y_i-Z_i$, the
retained value is $(1-p_i)D_i/p_i$ and the skipped value is $-D_i$.
The verifier obtained the same first, second and fourth moments and
confirmed the density units and incident-primary normalization. For an
independent sum the cross term in the fourth moment is six times the sum
of the products of variances over distinct family pairs. Enumerating the
four outcomes for $D=(2,-1)$, $p=(1/4,1/2)$ and $N=2$ gives variance
$3.25$ and fourth centered moment $25.5625$ for the mean.

The source comparison passed the zero-support, signed-score and weighting
checks. The native same-domain zero-mass rule skips a zero fine score and a
zero predictor. A zero mass from a separate reference band is kept surely.
The weighted fold uses one original family for the draw and moment, which
preserves the cross terms between descendants. The exact mass diagnostic
uses the unnormalized whole-line screen independently of the finite-axis
score. The analytic anchors passed locally. The verdict is `rederived`.
Branch CI and held-out CUDA timing are outside this verification.
