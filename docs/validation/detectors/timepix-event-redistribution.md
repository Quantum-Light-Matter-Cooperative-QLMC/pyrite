# Timepix event redistribution matrix

Validation: `timepix-event-redistribution`.

## Verification boundary

Fresh-context verification on 2026-12-23. The verifier did not write the code.
The derivation and the reference numbers below were produced from the ledger row
and docstring before the implementation body or its tests were read. The
reference numbers use no PyRITE helper.

## Claim

$R_{ji}=\varepsilon(E_i)\,P(\text{recorded in bin }j\mid\text{absorbed})$ for the
event model with $N\sim\mathcal N(E/W,FE/W)$ pairs, $3\times3$ sharing, a noisy
threshold and summed noisy time-over-threshold (ToT) charge of the fired pixels.

## Independent derivation

Condition on the hit position $\mathbf r$, uniform over one pixel, and on $N$.
Pixel $k$ holds $Q_k=f_k(\mathbf r)N$. Its firing probability is

$$
p_k=P(Q_k+\sigma_{\rm thr}\xi_k>Q_{\rm thr})
=\Phi\!\left(\frac{Q_k-Q_{\rm thr}}{\sigma_{\rm thr}}\right).
$$

For a fired set $A$ the recorded energy is Gaussian with mean
$W\sum_{k\in A}Q_k$ and variance $\lvert A\rvert W^2\sigma_{\rm ToT}^2$, because
the ToT noise is independent of the threshold noise. Total probability gives

$$
\boxed{
R_{ji}=\varepsilon(E_i)\left\langle\sum_{A\neq\varnothing}
\prod_{k\in A}p_k\prod_{k\notin A}(1-p_k)
\left[\Phi\!\left(\frac{e_{j+1}-W\sum_AQ_k}{W\sigma_{\rm ToT}\sqrt{\lvert A\rvert}}\right)
-\Phi\!\left(\frac{e_j-W\sum_AQ_k}{W\sigma_{\rm ToT}\sqrt{\lvert A\rvert}}\right)\right]
\right\rangle_{\mathbf r,N}}
$$

with $e_j$ the output bin edges. The detection efficiency is
$P_{\rm det}=\varepsilon\,\langle1-\prod_k(1-p_k)\rangle$. Hence

$$
\sum_jR_{ji}=P_{\rm det}(E_i)-
\varepsilon\,P(\text{fired and recorded outside }[e_0,e_{\rm last}]),
$$

so the column sum equals $P_{\rm det}$ only if the bins cover all recorded
energies at both ends.

## Limits

Without sharing, $Q=N$ and $N+\sigma_{\rm thr}\xi$ is Gaussian, so

$$
P_{\rm fire}=\Phi\!\left(\frac{E/W-Q_{\rm thr}}
{\sqrt{\sigma_{\rm thr}^2+FE/W}}\right).
$$

Far above threshold the recorded variance is $W^2(FE/W+\sigma_{\rm ToT}^2)$, the
one-pixel width. Near threshold, conditioning on a firing pixel selects large $N$:
the unshared mean moves above $E$ and the width falls slightly below that value.
Units: $Q$, $\sigma_{\rm thr}$ and $\sigma_{\rm ToT}$ are electrons; $W$ converts
to eV; $R$ is dimensionless.

The reference numbers use the boxed sum: Gauss–Legendre quadrature over the
position, Gauss–Hermite quadrature over $N$, and all $2^9-1$ fired sets.

## Comparison with the code

`_build_response` samples the model above term by term: uniform position,
Gaussian $N$, deterministic $Q_k=f_kN$, independent threshold noise, and an
independent ToT noise summed over fired pixels. The histogram is divided by
`n_mc` and multiplied by `eps_abs`.

The threshold noise is not the 61-electron noise charge alone. The code uses
$\sigma_{\rm thr}=\sqrt{61^2+35^2}=70.33$ electrons, which adds the pixel-to-pixel
threshold dispersion. The other constants are $Q_{\rm thr}=525$ and
$\sigma_{\rm ToT}=124$ electrons, $W=3.65$ eV and $F=0.115$.

Defaults ($\sigma=6.82$ µm), code with 400 000 events per energy against the
boxed sum:

| $E$ (eV) | fired fraction, code | reference | mean energy (eV), code | reference | rms (eV), code | reference |
| --- | --- | --- | --- | --- | --- | --- |
| 1500 | 0.01867 | 0.01854 | 1461.3 | 1460.9 | 465.0 | 457.6 |
| 2000 | 0.27900 | 0.27867 | 1910.6 | 1912.5 | 469.6 | 468.2 |
| 2500 | 0.62234 | 0.62301 | 2302.8 | 2301.7 | 504.9 | 505.1 |
| 4000 | 0.95007 | 0.95007 | 3367.5 | 3366.1 | 770.8 | 772.1 |
| 8000 | 0.99997 | 0.99998 | 7332.1 | 7334.5 | 969.9 | 966.9 |

For 500 eV output bins with more than 25 expected events, the largest deviation is
2.1 standard errors. The 1500 eV rms rests on about 7500 events, so its
difference is 2 standard errors. Twenty further seeds at 8000 eV give an rms of
$966.96\pm0.32$ against 966.82 eV.

With sharing switched off the code gives fired fractions 0.0537, 0.6280 and 0.9882
at 1500, 2000 and 2500 eV. The closed form gives 0.0533, 0.6271 and 0.9880. At
8000 eV, 40 million events give an rms of $456.35\pm0.05$ against 456.29 eV.

The code also clips $N$ and the recorded energy at zero. The reference omits both
clips. A pixel holding the threshold charge records zero only at $-4.2$ standard
deviations of the ToT noise, so the clips have no visible effect here.

The column sum equals `P_det` only when the output edges cover the recorded
energies. For a 4 keV line on edges from 3 to 4 keV, the column sum is 0.456 and
`P_det` is 0.950. Events below the first edge are dropped as well as those above
the last. `TimepixResponse` starts its edges at 0 eV and pads the top by
$4W\sigma_{\rm ToT}$, so there the loss is negligible.

## Assumptions that limit use

- Every photon uses the back-face diffusion width.
- The split is deterministic, without partition noise.
- Threshold dispersion is redrawn for each event. This describes an average over
  many pixels, not one pixel with a fixed offset.
- Pile-up, fluorescence escape, scattering and ToT nonlinearity are absent.

## Verdict

**`rederived`** for the functional form. Hardware accuracy is not assessed.
