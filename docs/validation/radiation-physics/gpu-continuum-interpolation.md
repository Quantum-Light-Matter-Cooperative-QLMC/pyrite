# GPU interpolation of the BremsLib continuum

Validation: `gpu-continuum-interpolation`. This check covers the final, unpruned
CuPy spectrum when BremsLib covers all contributing rows. An independent
verifier derived the expression before inspecting the implementation.

## Independent derivation

The [BremsLib directional estimator](bremslib-angular-model.md) uses the
scaled double-differential cross section{cite:p}`poskus2025bremslib`
$B_Z=(k/Z^2)\,d^2\sigma_Z/(dk\,d\Omega)$ in mb/sr. For row $s$, convert the
electron kinetic energy $T_s$ from keV to eV before forming $x=k/T_s$.
At positive photon energy $k$ in eV, the directional photon number density is

$$
F(k)=\frac{10^{-27}}{N_e k}
\sum_{s,Z\,:\,k\le T_s} n_Z L_s Z^2
B_Z(T_s,k/T_s,\theta_s)\,A_s(k).
$$

Here $N_e$ counts incident electrons, $n_Z$ is the number density of atoms
of atomic number $Z$ in $\mathrm{cm}^{-3}$, $L_s$ is the track length in cm,
$\theta_s$ is the photon angle relative to the electron and $A_s$ collects
nonnegative dimensionless weights including escape and dielectric suppression.
The factor $10^{-27}$ converts mb to $\mathrm{cm}^2$. The result is in
photons per eV per sr per incident electron. The angular density already
includes the solid-angle normalization.

Interpolating $G(k)=kF(k)$ removes the explicit inverse energy factor.
For adjacent retained energies $0<a<b$ and $t=(k-a)/(b-a)$, linear
interpolation gives

$$
\widehat F(k)=\frac{(1-t)aF(a)+tbF(b)}{k}.
$$

The two weights on $F$ are nonnegative and sum to one. The reconstructed
density stays between the endpoint densities. It is exact for affine $G$,
including a pure $1/k$ spectrum. Keeping every original node recovers
the direct spectrum.

For each $T_s$, keep the last grid node at or below it and the first
strictly above it, wherever these exist. The row still contributes at
equality. Every gap containing an omitted node then has the same set of
kinematically allowed rows throughout.

## Accuracy limits

Where $G$ is twice continuously differentiable, the linear interpolation
remainder gives

$$
\lvert\widehat F(k)-F(k)\rvert
\le \frac{(k-a)(b-k)}{2k}\max_{u\in[a,b]}\lvert G''(u)\rvert.
$$

Neighboring secant slopes cannot bound that maximum. An absorption edge
or a narrow peak between retained nodes can escape detection. In
particular, the reconstructed peak cannot exceed the largest sampled
density even if the direct peak does. Checking more nodes near a sampled
peak reduces that risk without guaranteeing the peak location or an
error tolerance on the full grid.

## Comparison with the implementation

In `_brem_fp64_fused.py`, `_spectrum` offers the fast continuum path only
in automatic mode outside trials and selection batches. It passes the
ordinary `_score` evaluator to `_brem_fast_grid.try_device_spectrum`.
The evaluator cancels its internal $4\pi$ and divides by $N_e$ before
interpolation. A refusal returns control to full-grid scoring.

For an eligible, nearly uniform, single-layer grid, `_device_plan` uses
the same $1000$ eV per keV conversion as the fused kernel. The right
insertion index in `searchsorted` and its predecessor protect the two
cutoff nodes. The plan also retains both grid endpoints, every eighth
node and neighbors of detected opacity changes. It declines if at least
half the nodes would be required initially.

For a gap of width $h=b-a$, `_refine` takes the larger absolute change
$\Delta$ in the secant slope of $G$ on either side. It scores the whole
gap directly if $h\Delta/(4a)$ reaches the smaller of $10^{-7}$ times
the sampled peak and $10^{-5}$ times the lower endpoint density. It also
scores gaps touching either end of the grid or a node within 0.5% of the
sampled peak. These thresholds govern resampling. They do not certify accuracy.
The implementation restores sampled values after interpolating $kF$ and
dividing by $k$. It rejects an all-zero initial sample and any negative
or nonfinite sample or result.

### Analytic check

A NumPy stand-in supplied the array transfers for a synthetic scorer on
the integer grid from 1000 to 3047 eV with zero opacity and 32,000 equal
2.5 keV rows. For $G=1$ through 2500 eV and zero above, the sampler
scored both 2500 and 2501 eV directly and recovered $F$ to rounding
precision. Adding a triangular bump to $G$, zero outside 1800–1808 eV
and of unit height at 1804 eV, left the sampled values unchanged. The
direct peak moved to 1804 eV while the reconstructed peak stayed at
1000 eV. This example tests the interpolation rule in arbitrary units.
It measures neither BremsLib accuracy nor GPU agreement.

**Verdict** — `rederived` for the numerical approximation. Units, limits,
signs and cutoff conventions agree.
