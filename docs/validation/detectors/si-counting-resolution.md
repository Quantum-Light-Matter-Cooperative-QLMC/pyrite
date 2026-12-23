# Single-photon energy resolution of a silicon counter

Validation: `si-counting-resolution`.

## Verification boundary

Fresh-context verification on 2026-12-23. The verifier did not write the code.
The derivation and the reference numbers below were produced from the ledger row
and docstring before the implementation body or its tests were read. The
reference numbers use no PyRITE helper.

## Claim

$\mathrm{FWHM}=2\sqrt{2\ln2}\,W\sqrt{FE/W+n_{\rm pix}\sigma_e^2}$.

## Independent derivation

The measured charge is $q=N+\sum_{m=1}^{n_{\rm pix}}\eta_m$. The Fano factor
defines $\operatorname{Var}N=F\langle N\rangle=FE/W$. Independent pixel noises of
rms $\sigma_e$ add $n_{\rm pix}\sigma_e^2$. The energy estimate is $Wq$, so

$$
\operatorname{Var}(Wq)=W^2\left(\frac{FE}{W}+n_{\rm pix}\sigma_e^2\right)
=FWE+n_{\rm pix}(W\sigma_e)^2 .
$$

A Gaussian falls to half height at $\pm\sigma\sqrt{2\ln2}$, hence

$$
\boxed{\mathrm{FWHM}=2\sqrt{2\ln2}\;W\sqrt{\frac{FE}{W}+n_{\rm pix}\sigma_e^2}},
\qquad 2\sqrt{2\ln2}=2.354820.
$$

## Limits

- Units: the radicand is in electrons squared and $W$ is in eV per pair.
- $n_{\rm pix}=0$: $2\sqrt{2\ln2}\sqrt{FWE}$.
- $E\to0$: $2\sqrt{2\ln2}\,W\sigma_e\sqrt{n_{\rm pix}}$.

## Comparison with the code

The Eagle XO and ALEX-s functions evaluate the boxed form directly. The Timepix
function uses the equivalent $n_{\rm pix}(W\sigma_e)^2+WFE$. All use
$W=3.65$ eV, $F=0.115$ and the rounded prefactor 2.3548.

| detector | $\sigma_e$ | default $n_{\rm pix}$ | FWHM at 1 keV, code (eV) | reference (eV) |
| --- | --- | --- | --- | --- |
| Timepix | 124 | 1 | 1066.874 | 1066.883 |
| Eagle XO | 2.3 | 4 | 62.3757 | 62.3762 |
| ALEX-s | 3.5 | 4 | 77.1193 | 77.1200 |

The relative difference is $-8.5\times10^{-6}$ at every energy and for
$n_{\rm pix}=0$, which is the rounding of $2\sqrt{2\ln2}$. The three noise values
in the ledger note match the code. The ALEX-s value is its 50 kHz read noise.

The ALEX-s function uses $W=3.65$ eV, while its charge conversion elsewhere uses
the datasheet value 3.66 eV. The effect on the width is below 0.3 %, but the
docstring calls these the ALEX-s's own constants.

## Assumptions that limit use

This is the width of the full-energy peak. It excludes charge loss and any
threshold selection. For Timepix, $n_{\rm pix}$ counts the pixels that fired, and
the simulated width with charge sharing is about twice this value at 8 keV.

## Verdict

**`rederived`** for all three functions.
