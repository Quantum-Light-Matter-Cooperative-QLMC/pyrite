# BremsLib path control variate

## Quantity and sampling assumptions

For one fixed photon-energy bin and observation direction, $Y$ is a root's
bin-integrated directional BremsLib continuum score, in photons per steradian.
The target is $\mu_Y=\mathbb E[Y]$, in photons per steradian per incident root.
$Z$ is the path predictor in ångströms for the same root. Each observation
combines all contributing tracks of one incident root. Keep roots with zero
score in the sample and its denominator.

Use $n$ independent and identically distributed pairs $(Y_i,Z_i)$ from the
fine run and $m$ independent and identically distributed path scores $Z'_j$
from a transport-only run. The path means in the two populations must agree.
For identical transport populations their path variances also agree. The two
evaluation samples are independent of each other and of the training sample
used to choose $\beta$. Both scores have finite second moments. All following
expectations and variances condition on the frozen $\beta$.

## Derivation

Linearity of expectation gives

$$
\begin{aligned}
\widehat\mu_Y &= \frac{1}{n}\sum_{i=1}^{n}(Y_i-\beta Z_i)
 + \frac{\beta}{m}\sum_{j=1}^{m}Z'_j,\\
\mathbb E[\widehat\mu_Y\mid\beta]
 &= \mu_Y + \beta(\mathbb E[Z']-\mathbb E[Z]) = \mu_Y.
\end{aligned}
$$

The two sums are independent. The variance of each sample mean is its
population variance divided by its own sample count, so

$$
\operatorname{Var}(\widehat\mu_Y\mid\beta)
 = \frac{\operatorname{Var}(Y-\beta Z)}{n}
 + \frac{\beta^2\operatorname{Var}(Z')}{m}.
$$

For $n,m\ge 2$, unbiased estimates of those two conditional variance
contributions use the sample variances of $Y_i-\beta Z_i$ and $Z'_j$
with denominators $n-1$ and $m-1$, respectively. Preserving the pairing
retains the within-root covariance in the first term. The coefficient
$\beta$ is in photons per steradian per ångström, so its product with a
path score has the units of $Y$ and both variance terms have squared
yield units.

## Limits

At $\beta=0$ the estimator reduces to the fine sample mean and its variance.
For a deterministic path score common to both populations, the mean
correction and the independent variance term vanish. At $m\to\infty$ the
independent path-mean contribution to the variance vanishes. If
$Y=a+\beta Z$ holds exactly, the first term vanishes and finite $m$ still
leaves uncertainty in the path mean.

With identical path populations, the change in variance at fixed $n$
relative to the fine mean is

$$
 -\frac{2\beta\operatorname{Cov}(Y,Z)}{n}
 + \beta^2\operatorname{Var}(Z)\left(\frac{1}{n}+\frac{1}{m}\right).
$$

A fitted coefficient may increase variance, and a smaller variance at fixed
$n$ does not account for training and transport-only costs. If the path
populations differ in mean, the bias is
$\beta(\mathbb E[Z']-\mathbb E[Z])$. A conditional variance estimate describes
sampling error under the model. It does not bound continuum quadrature or
transport-model error.

## Comparison with the probe

`estimate` forms the paired residual and the coefficient-scaled independent
path score. Their means enter with the same signs as in the derivation, and
each sample variance uses `ddof=1` and its own root count. The analytic
fixture has paired residuals $(1,3,5)$ and scaled independent scores
$(0,6,0,6)$, giving a mean of $6$, a residual variance contribution of
$4/3$, and an independent variance contribution of $3$.
At $\beta=0$, the same fixture gives a mean of $7$, fine contribution
$16/3$, and independent contribution zero. These values test the sample
arithmetic. The fixture's two realized path means may differ even when the
population means agree.

`run_arm` adds the frozen slope times the independent mean path minus the
paired mean path to the fine band mean. This is the same point estimate
written without root-level fine residuals. The timed arm returns the mean
and timings. The separate `estimate` function supplies the two conditional
variance estimates. `confirm` rejects overlapping fine, independent, and
recorded screening seeds, and the two transports share the same case and
core with different seeds and root counts. The sampling argument assumes
the streams provide independent draws and that the supplied screening
seeds include all runs used to select the frozen plan.

In the probe's single-track route, the track is the incident root. The path
reduction sums lengths in ångströms with dimensionless angular weights and
allocates one entry per root, including those with no rows. The diagnostic
continuum reduction similarly returns a band integral per incident root
before averaging. The production continuum density is already divided by
the number of incident roots. The eV quadrature weights integrate the same
fixed band nodes in both paths, with the band mean equal to the mean of the
root integrals by linearity. `run_seed` checks that equality on captured
paths at relative tolerance $10^{-9}$, an implementation check for the
difference in summation order. The identity gives no accuracy claim for
the fixed-grid quadrature itself.

The estimator and its conditional variance terms agree with the independent
derivation. The analytic fixture verifies normalization and the uncorrected
limit. Empirical variance reduction and equal-precision cost for the h-BN
case require independent repeated trials with the frozen plan.
