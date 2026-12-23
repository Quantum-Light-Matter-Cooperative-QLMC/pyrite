# Eagle XO photon-counting energy redistribution

Validation: `eaglexo-energy-redistribution`.

## Verification boundary

Fresh-context verification on 2026-12-23. The verifier did not write the code.
The derivation and the reference numbers below were produced from the ledger row
and docstring before the implementation body or its tests were read. The
reference numbers use no PyRITE helper.

## Claim

In photon-counting mode the detected density $S(E)\,\mathrm{QE}(E)$ is convolved
with one Gaussian whose FWHM is the grid median of `si-counting-resolution`.

## Independent derivation

For independent single-photon clusters the recorded density is linear in the
incident one:

$$
D(E')=\int S(E)\,\mathrm{QE}(E)\,G[E'-E;\sigma(E)]\,dE,\qquad
\sigma(E)=\frac{\mathrm{FWHM}(E)}{2\sqrt{2\ln2}} .
$$

The efficiency acts at the true energy $E$, so it multiplies before the blur. If
$\sigma(E)$ is replaced by a constant $\bar\sigma$, this becomes

$$
\boxed{D=(S\,\mathrm{QE})*G_{\bar\sigma}},\qquad
\bar\sigma=\frac{\operatorname{median}_m\mathrm{FWHM}(E_m)}{2\sqrt{2\ln2}} .
$$

$G$ has unit area, so the mass inside the grid plus the mass blurred outside
equals $\int S\,\mathrm{QE}\,dE$.

$\mathrm{FWHM}(E)$ increases with $E$, so the median over nodes is the width at
the median node, apart from averaging the two central nodes. It therefore depends
on both the grid extent and the node distribution. This constant is a modelling
choice, not a consequence of the detector physics. Its width error for a line at
$E$ is the ratio $\mathrm{FWHM}(E_{\rm med})/\mathrm{FWHM}(E)$.

## Limits

- Without energy resolution, $D=S\,\mathrm{QE}$ exactly.
- A narrow line becomes a Gaussian of width $\bar\sigma$ and area
  $\mathrm{QE}(E_0)$ times its incident area.
- On a grid so narrow that $\mathrm{FWHM}(E)$ is constant, the physical integral
  is recovered.

## Comparison with the code

`EagleResponse.apply` forms `spec * self.qe`, takes
`np.median(energy_fwhm_eV(self.E, self.n_pix))`, and passes that single width to
`convolve_detector`, which uses $\sigma=\mathrm{FWHM}/(2\sqrt{2\ln2})$. Without
`resolve_energy` it returns the product unchanged, and the output is bitwise equal
to the independent product.

A 60 eV-wide asymmetric feature at 4 keV was compared with direct quadrature of
the boxed convolution, using an independent interpolation of the QE table:

| grid | median FWHM (eV) | largest error / peak | mass inside plus outside / true |
| --- | --- | --- | --- |
| uniform, 100 eV–20 keV, 1 eV | 157.97 | $6.7\times10^{-5}$ | 1.000000 |
| uniform, 2–6 keV, 1 eV | 104.28 | $6.3\times10^{-5}$ | 1.000000 |
| logarithmic, 100 eV–20 keV, 2000 nodes | 69.68 | $2.8\times10^{-6}$ | 1.000002 |

The numbers in the ledger note are confirmed for a uniform grid: 158.0 eV median,
62.4 eV at 1 keV and 219.4 eV at 20 keV. The output width for single-node lines at
1, 4 and 18 keV is 157.9 eV each time, against physical widths of 62.4, 104.3 and
208.5 eV.

The third row shows that the median depends on the node distribution as well as the
extent: the same interval gives 158 or 70 eV.

**Coarse graded grids.** The graded-grid kernel is sampled at the nodes and is not
renormalized, so it conserves mass only where the cells resolve $\sigma$. A
600 eV-wide feature at 15 keV on logarithmic grids from 100 eV to 20 keV gives:

| nodes | cell width at 15 keV / $\sigma$ | detected mass / true |
| --- | --- | --- |
| 1500 | 1.8 | 1.004 |
| 1000 | 2.7 | 1.13 |
| 700 | 3.8 | 1.53 |
| 500 | 5.4 | 2.14 |

The detected mass then exceeds the incident mass times the QE, without a warning.
The assumption that the grid resolves $\sigma$ appears in `detector-gaussian-blur`
but not in this row. The median makes it easier to violate here, because dense
low-energy nodes lower the width applied to coarse high-energy cells. Uniform grids
are not affected, because their kernel is normalized.

## Assumptions that limit use

- One width at all energies: too broad below the median node, too narrow above it.
- Cells must be narrower than about $1.5\bar\sigma$ wherever there is flux on a
  graded grid.
- One photon per cluster, a fixed $n_{\rm pix}$, and no partial charge collection.

## Verdict

**`rederived`** for the stated operation on grids that resolve $\bar\sigma$. The
constant width is an approximation, not the detector's energy resolution.
