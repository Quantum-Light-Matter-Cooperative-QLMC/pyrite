# Eagle XO photon-counting energy redistribution

Validation: `eaglexo-energy-redistribution`.

## Independent derivation

For `EagleResponse.apply(spec, *, return_outside=False)`, the
[linear response stages](../../physics/detectors/detector-response.md)
give a detected mass $m_j=S_j\,\mathrm{QE}(E_j)w_j$ at each true energy
$E_j$. Here $S_j$ is the incident density per eV, $\mathrm{QE}$ the detection
probability and $w_j$ the midpoint cell width in eV. Assume isolated photon
clusters and complete charge collection.

A photon produces a mean $E_j/W$ electron-hole pairs at energy cost $W$
per pair. The Fano factor $F$ multiplies this mean to give the variance.
Independent read noise of rms $\sigma_e$ electrons in each of $n_\mathrm{pix}$
pixels adds in variance. Converting charge back to energy gives

$$
\sigma_j^2=W^2\left(F E_j/W+n_\mathrm{pix}\sigma_e^2\right),\qquad
\mathrm{FWHM}_j=2\sqrt{2\ln 2}\,\sigma_j.
$$

Use $m_j$ and $\sigma_j$ in the [Gaussian redistribution](detector-gaussian-blur.md).
The measured density and both losses are linear in detected mass, so
$\sum_i w_i D_i+M_-+M_+=\sum_j m_j$. A resolved line well inside the
window has its incident energy's width regardless of how far the grid
extends. With resolution disabled, $D_j=m_j/w_j=S_j\,\mathrm{QE}(E_j)$
and both losses vanish.

## Implementation and numerical check

`EagleResponse.apply` multiplies by the tabulated efficiency before
passing one width per incident energy to `_redistribute_gaussian`.
It skips redistribution by default. The [silicon resolution](si-counting-resolution.md)
helper `energy_fwhm_eV` rounds the Gaussian factor to $2.3548$.
Dividing its FWHM by $2\sqrt{2\ln 2}$ therefore gives a standard deviation
$8.51$ parts per million below the ideal expression.

For four pixels, $W=3.65$ eV, $F=0.115$ and $\sigma_e=2.3$ electrons,
the rounded convention predicts widths of $62.914459$ and $191.407972$ eV
at $1029$ and $15069$ eV. Unit lines on a 1 eV grid starting at 100 eV
gave these widths from the second central moment at both upper cutoffs
(16.5 and 21 keV). Both lines were over 17 standard deviations from
either edge. Their detected masses agreed with the BN entries in
`eaglexo_qe.csv` ($0.9562$ and $0.0388$) within $10^{-14}$, allowing for
floating-point summation. This checks redistribution given the supplied QE.
