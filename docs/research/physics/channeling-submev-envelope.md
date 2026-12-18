# Sub-MeV channeling radiation: static screens

This [research record for #585](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/585) combines static band screens with optical and
film diagnostics with and without thermal scattering. **No sub-MeV regime in this study is
ready for production spectra.** The checks do not establish a universal
electron-energy threshold or change run admission.

## Interim support decision

Read the beam energies as sampled points only. Bulk rows have no thickness
model. The photon ranges describe the inputs or comparisons available at
each step. The [planar screen](#planar-results) uses independent atoms.
The [optical diagnostics](#optical-data-and-decision) use bonding charge.

| Electron case | Thickness and photon scope | Decision and limiting evidence |
| --- | --- | --- |
| Si and diamond (100), (110), 30–1000 keV | Bulk, vacuum | No bound-to-bound pair in the static screen. This says nothing about capture or total radiation. |
| Si(111), 30, 50, 100 keV | Bulk, fitted 9.93–40 eV | Phase diagnostic only. Strong extinction at the matches leaves the escaping signal unresolved. |
| Si(111), 200, 300, 500 keV | Bulk, same fit | Refuse full-band inference. Even at 200 keV four of 15 sampled pair centres lie above the fit. |
| Diamond(111), 30, 50, 100 keV | Bulk, vacuum | One bound band in the static screen. No bound-to-bound line there. |
| Diamond(111), 200, 300 keV | Bulk, measured 29.86–122.26 eV | No central forward phase match in band. Raising the real index to its upper errors produces two at 300 keV. Physical absence remains unresolved. |
| Diamond(111), 500 keV | 10, 50, 100 nm over the measured band | Prescribed transverse current only across all three thicknesses. No physical escape bound. |
| Diamond(111), 500 keV | 100 nm at 50, 70, 110 eV | [Matched current](#coherent-all-band-film-diagnostic) for one incident wave. Interface radiation and channeling contribute together. No scattering uncertainty bound. |
| Diamond(111), 500 keV | 100 nm at 70 eV | [Aligned beam](#aligned-beam-at-70-ev) with 2 mrad rms divergence. Collisionless only. No absolute yield or separation of backgrounds. |
| Diamond(111), 500 keV | 100 nm at 70 eV, p mode | [Thermal scattering](#thermal-scattering-at-fixed-direction) at fixed direction. [Widening the transfer window](#transfer-limits-in-both-directions) changes 50 mrad power by 0.50%. The tail remains unresolved. |
| Si and diamond (111), 750, 1000 keV | Bulk, respective optical tables | Refuse extrapolation to the vacuum centres. In-band phase matches alone cannot establish coverage. |
| [Axial candidates](#axial-screen), 30–1000 keV | Bulk, vacuum | Diagnostic only. Band classification, occupation and capture remain unresolved. W is a historical comparison. |

Numerical refinements below concern each individual model. The
[remaining physical uncertainties](#not-established) and absence of a
sub-MeV spectral anchor prevent promotion of any of these rows.
The underlying static claims remain `cr-transverse-eigenproblem`,
`cr-dipole-matrix-element`, `cr-doppler-line-energy`, `cr-initial-occupation`
and `cr-axial-2d-eigenproblem`.

## Planar method

`checks/channeling_submev_screen.py` prints the full JSON record. It fixes `bonding_charge=False` to reproduce the original independent-atom inputs and solves
`montecarlo.channeling.transverse_states` for Si and diamond (110), (111) and
(100) at 293.15 K, for 30, 50, 100, 200, 300, 500, 750 and 1000 keV. By time
reversal, $E_n(k)=E_n(-k)$. The scan therefore covers $k\in[0,g/2]$ with
trapezoid weights, including the zone centre and edge where 1D band extrema
lie. A band counts as bound where it lies below the planar barrier. A pair
counts as radiating where both bands are bound and the velocity-form dipole
$|x_{fi}|$ exceeds $10^{-6}$ Å. Line energies are vacuum and forward
($\theta=0$), from `line_energy_eV`.

The reference uses $M=32$ harmonics and 64 half-zone intervals. Refining to
$M=48$ changes bound band edges and pair gaps by less than $4\times10^{-11}$ eV.
Halving to 32 intervals leaves the band extrema unchanged. It moves the
pair-availability edges by at most 0.18 eV in gap and by $1/128$ in zone
measure. Every case keeps the same bound bands and pairs under both changes.

Entry populations use a plane-aligned beam with no face refraction and
Gaussian divergence $\sigma\in\{0, 0.5, 1\}\,\psi_c$, where
$\psi_c=\sqrt{2U_0/pv}$ and $U_0$ is the well depth. "Bound" sums the
populations of states below the barrier at each sampled entry $k$.

## Planar results

Bound-band counts are given as bound somewhere in the zone / bound throughout.

| Plane | Depth (eV) | 30–100 keV | 200–500 keV | 750 keV | 1 MeV |
| --- | --- | --- | --- | --- | --- |
| Si(110) | 21.0 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Si(111) | 23.0 | 2 / 1 | 2 / 2 | 2 / 2 | 3 / 2 |
| Si(100) | 11.7 | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| diamond(110) | 23.6 | 1 / 0 | 1 / 0 → 1 / 1 at 500 keV | 1 / 1 | 1 / 1 |
| diamond(111) | 28.4 | 1 / 1 | 2 / 1 | 2 / 2 | 2 / 2 |
| diamond(100) | 12.1 | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |

(110) and (100) in both crystals have at most one bound band throughout
30 keV–1 MeV. They have no bound→bound line in this model. They can still
channel, and free→bound capture is not excluded.

The radiating pairs are:

| Plane | T (keV) | Pair | Zone measure | Forward vacuum line (eV) | $\lvert x_{fi}\rvert$ (Å) |
| --- | --- | --- | --- | --- | --- |
| Si(111) | 30 | 1→0 | 0.51 | 15.5–19.0 | 0.50–0.74 |
| Si(111) | 50 | 1→0 | 0.55 | 17.6–22.1 | 0.47–0.72 |
| Si(111) | 100 | 1→0 | 0.66 | 22.7–29.6 | 0.42–0.67 |
| Si(111) | 200 | 1→0 | 1.00 | 33.0–45.0 | 0.38–0.60 |
| Si(111) | 300 | 1→0 | 1.00 | 43.8–55.9 | 0.38–0.55 |
| Si(111) | 500 | 1→0 | 1.00 | 67.5–78.3 | 0.39–0.49 |
| Si(111) | 750 | 1→0 | 1.00 | 99.6–108.1 | 0.39–0.44 |
| Si(111) | 1000 | 1→0 | 1.00 | 133.2–139.5 | 0.38–0.41 |
| Si(111) | 1000 | 2→1 | 0.16 | 124.6–126.7 | 0.63–0.65 |
| diamond(111) | 200 | 1→0 | 0.21 | 45.8–49.0 | 0.54–0.62 |
| diamond(111) | 300 | 1→0 | 0.37 | 62.0–72.2 | 0.41–0.55 |
| diamond(111) | 500 | 1→0 | 0.60 | 99.2–127.5 | 0.29–0.46 |
| diamond(111) | 750 | 1→0 | 1.00 | 154.4–211.2 | 0.25–0.39 |
| diamond(111) | 1000 | 1→0 | 1.00 | 217.6–271.8 | 0.25–0.35 |

At 1 MeV, Si(111) 2→0 also passes the dipole floor, but only at
$|x_{fi}|\le0.003$ Å. It is nearly parity-forbidden and is omitted above.

Zone measure is the fraction of the Bloch zone where the pair is available. It
is not an occupation probability. Below 200 keV in Si(111), and below 750 keV
in diamond(111), band 1 is bound only over part of the zone. The entry
populations at each $k$ then decide whether the line has any weight. Band 1
gets no population at plane alignment ($\sigma=0$, $k=0$) because it has the
wrong parity. With $\sigma=0.5\,\psi_c$ it holds 0.24–0.35 of the beam. That
figure is a static overlap only. Occupation evolution, dechanneling and capture
have not been run.

## What the planar screen shows

- In this model the lowest candidates are Si(111) from 30 keV and
  diamond(111) from 200 keV. Si(111) becomes zone-wide at 200 keV and
  diamond(111) at 750 keV. No other low-index plane qualifies.
- Every candidate line lies at 15–272 eV, in the EUV/soft-X-ray band. The
  bulk plasma energies are 31.05 eV (Si) and 38.19 eV (diamond)
  (`plasma_energy_eV`). The ratio of the top line to the plasma energy is 0.6
  for Si(111) at 30 keV and 0.94 at 100 keV. At 30–100 keV, the whole Si(111)
  line therefore sits at or below $\hbar\omega_p$, where the weak-refraction
  optics model fails. The vacuum line
  energy, intrinsic emission and escaped spectrum must be kept separate.
- The kinematic corrections omitted by `line_energy_eV` are small here.
  Photon recoil relative to the total energy is $\le1.8\times10^{-4}$.
  $U_0/pv\le4.9\times10^{-4}$, an upper bound on the longitudinal-speed
  correction. Neither is the binding limitation.
- The well depth does not depend on energy. The bound-band count rises with
  $\gamma m$ only slowly: Si(110) still has one band at 1 MeV, consistent with
  the walkthrough's computed count. Below 1 MeV the line energies scale with
  $2\gamma^2$ together with the dispersion of band 1. The scaling is not
  uniform.

## Planar scattering widths and optical coverage

The static tables above use independent atoms. The current bonding-charge
profile changes which states are bound. At 750 keV in diamond(111), for
example, the 1→0 pair occurs in eight of eight sampled blocks with independent
atoms and seven of eight with bonding charge. The sampling grid matters most
where the upper band crosses the barrier.

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pixi run --locked python checks/channeling_submev_width.py`
to reproduce `docs/validation/check-records/channeling-submev/planar-width.json`.
The screen uses the [scattering width](../../validation/channeling/cr-line-shape.md)
from the combined thermal and electronic kernels, with capture disabled and
zero margin. No particle propagates in depth. The MeV scattering model is
extrapolated here. No occupation, re-entry or yield follows from this test.

Each row below uses 12 plane-wave orders on either side of zero, 16 Bloch
blocks and bonding charge at 293.15 K. Width means the arithmetic mean of
each available block's transverse FWHM divided by its gap. Photon ranges
span forward vacuum line centres. Coverage counts centres within the
optical table among blocks carrying the pair. The counts carry no beam
or dipole weighting.

| Plane | Electron energy (keV) | Photon range (eV) | Width / gap | Covered / available |
| --- | ---: | ---: | ---: | ---: |
| Si(111) | 30 | 14.6–16.8 | 0.261 | 7 / 7 |
| Si(111) | 50 | 16.6–20.6 | 0.191 | 9 / 9 |
| Si(111) | 100 | 21.4–25.9 | 0.149 | 9 / 9 |
| Si(111) | 200 | 31.1–42.9 | 0.095 | 11 / 15 |
| Si(111) | 300 | 41.4–54.3 | 0.084 | 0 / 16 |
| Si(111) | 500 | 63.9–75.7 | 0.085 | 0 / 16 |
| Si(111) | 750 | 94.6–104 | 0.092 | 0 / 16 |
| Si(111) | 1000 | 126.7–133.9 | 0.101 | 0 / 16 |
| diamond(111) | 30 | No pair | — | — |
| diamond(111) | 50 | No pair | — | — |
| diamond(111) | 100 | No pair | — | — |
| diamond(111) | 200 | 41.9–43.3 | 0.133 | 3 / 3 |
| diamond(111) | 300 | 56.8–62.4 | 0.1 | 5 / 5 |
| diamond(111) | 500 | 91–113.3 | 0.07 | 9 / 9 |
| diamond(111) | 750 | 141.9–189.1 | 0.055 | 0 / 13 |
| diamond(111) | 1000 | 200.6–260.9 | 0.042 | 0 / 16 |

At eight blocks, increasing the order from 8 to 12 changes the mean ratio
by less than 0.00001. Increasing the block count from 4 to 8 at order 8
changes it by up to 0.032, and from 8 to 16 at order 12 by up to 0.012.
These differences measure grid sensitivity only. A missing pair excludes
this transition on the sampled grid. Free-to-bound capture remains separate.

### Optical data and decision

The [Allayarov et al. diamond measurements](https://doi.org/10.25835/jwwhwqrl)
span 29.861337–122.2586 eV. The [Franta et al. Si fit](https://doi.org/10.1016/j.apsusc.2017.02.021)
uses a 300 K sample model. The retained segment spans about 9.93–40 eV.
See `checks/fixtures/submev/README.md` for attribution, source hashes,
units and transformations. The check loads both through
[OpticalResponse](../../validation/radiation-physics/optical-material-response.md).
The Si temperature mismatch remains unquantified.

- **Diagnostic only.** Check diamond(111) at 200, 300 and 500 keV
  for a dispersive calculation. All sampled vacuum centres have measured
  optical inputs. Si(111) at 30, 50 and 100 keV has fitted inputs only.
- **Partial coverage.** At 200 keV in Si the 36.3 eV mean conceals four
  centres above the fit. Keep those blocks unresolved.
- **Missing data.** Neither table covers its 750 keV or 1 MeV vacuum centres.
  [Windt et al.](https://doi.org/10.1364/AO.27.000279) report thin-film
  constants spanning the relevant wavelengths. Sample equivalence, edge
  resolution and redistribution terms need review before use.

### Forward phase matching inside the data bands

At 500 keV in diamond(111), six of nine blocks carrying the 1→0 transition
have at least one forward phase match. This is the clearest case for a
finite-slab diagnostic on these inputs. At 200 and 300 keV all the vacuum
centres lie in the measured band, yet the central optical values give no
match there. Conversely, a vacuum centre outside the data can have an
in-band solution. The search therefore uses every measured interval,
independently of the vacuum screen.

The [phase condition](../../validation/channeling/cr-submev-phase-matching.md)
uses the real part of the passive refractive index at the candidate energy.
The calculation interpolates complex permittivity linearly between knots.
It includes multiple solutions in one interval and checks the original
phase residual after eliminating the square root. Roots within a relative
energy of 0.0000001 may merge. A root on a band boundary is flagged because
the adjacent interval outside the table is unknown. None of the central
roots below is on a boundary.

The table gives results at 16 blocks with bonding charge. Counts include
each block separately, even for symmetry-related gaps. Ranges give the
extreme candidates across all blocks and branches. The extinction
coefficient k is the imaginary part of the refractive index, dimensionless.

| Plane | Beam (keV) | Blocks with a match / pair | Matches | Energy extremes (eV) | k extremes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Si(111) | 30 | 7 / 7 | 7 | 10.95–12.27 | 0.992–1.275 |
| Si(111) | 50 | 9 / 9 | 9 | 11.15–13.36 | 0.784–1.226 |
| Si(111) | 100 | 9 / 9 | 9 | 11.44–13.34 | 0.787–1.161 |
| Si(111) | 200 | 15 / 15 | 23 | 11.67–33.37 | 0.019–1.113 |
| Si(111) | 300 | 16 / 16 | 31 | 11.69–39.90 | 0.011–1.107 |
| Si(111) | 500 | 16 / 16 | 32 | 11.52–23.96 | 0.057–1.144 |
| Si(111) | 750 | 16 / 16 | 32 | 11.16–22.96 | 0.065–1.224 |
| Si(111) | 1000 | 16 / 16 | 32 | 10.83–23.68 | 0.059–1.303 |
| diamond(111) | 200 | 0 / 3 | 0 | — | — |
| diamond(111) | 300 | 0 / 5 | 0 | — | — |
| diamond(111) | 500 | 6 / 9 | 10 | 31.91–69.52 | 0.024–0.248 |
| diamond(111) | 750 | 7 / 13 | 26 | 30.11–109.89 | 0.005–0.325 |
| diamond(111) | 1000 | 7 / 16 | 30 | 32.70–51.46 | 0.068–0.235 |

For diamond, `finest_phase_sensitivity_eV` lists the roots in the same
block order as `phase_diagnostics`. Move either n or k at every knot to
its reported upper or lower error bar, holding the other component fixed.
These are four sensitivity tests. No joint error distribution is available.

| Beam (keV) | Central count | n up | n down | k up | k down |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 | 0 | 0 | 0 | 0 | 0 |
| 300 | 0 | 2 | 0 | 0 | 0 |
| 500 | 10 | 9 | 6 | 10 | 10 |
| 750 | 26 | 11 | 28 | 26 | 26 |
| 1000 | 30 | 0 | 31 | 30 | 30 |

At 300 keV the two additional matches both lie near 35.22 eV. At 1 MeV
raising n removes every in-band match. Fine structure in the interpolated
data can create or remove roots, so counting them cannot establish a
number of resolvable peaks. The large k values in Si at 30–100 keV also
make a phase-only interpretation particularly limited. No conclusion
about out-of-band solutions, photon rates or detectability follows.


### Diamond(111) at 500 keV through a finite film

**The optical response depends on both thickness and collection angle.**
In a 10 nm film the central response differs from vacuum by at most 2.4%
for the two cones below. In a 100 nm film with a 250 mrad cone the response
falls to 30–72% of vacuum, depending on the transverse gap. A single
attenuation factor would miss this spread.

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_slab`.
The record `docs/validation/check-records/channeling-submev/diamond-slab.json`
takes the nine 1→0 gaps from blocks 4–12 of the 16-block bonding-charge
calculation. Each gap drives a separate prescribed transverse current
of constant magnitude and fixed phase evolution through the film. No
incident population or relative weight is assigned to the blocks.

The [reciprocal field calculation](../../validation/channeling/cr-submev-slab-overlap.md)
includes both vacuum interfaces, multiple reflection, refraction and
absorption. Integrating the complex amplitude over the path retains
finite formation effects even when the bulk phase condition has no root.
The electron enters normally. The slab has infinite lateral extent, with
the (111) planes parallel to the trajectory and the current normal to those
planes. The aperture is a circular cone in the exit vacuum.

For each block, divide the mean squared mode overlap in the film by the
same quantity in vacuum. Both means are uniform in solid angle and photon
energy over the full 29.861337–122.2586 eV measurement band. This ratio
compares prescribed sources. Interference and field transmission can make
it exceed one, so it cannot serve as an escape probability. The sensitivity
column spans all nine blocks and the four optical perturbations defined
above. It gives no confidence level.

| Film (nm) | Half-angle (mrad) | Film / vacuum | Sensitivity range | TR photons per electron |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 50 | 0.983–0.993 | 0.945–1.044 | 6.41e-9 |
| 10 | 250 | 0.976–0.987 | 0.939–1.038 | 2.91e-6 |
| 50 | 50 | 0.686–0.890 | 0.635–1.021 | 1.57e-8 |
| 50 | 250 | 0.623–0.815 | 0.575–0.941 | 5.41e-6 |
| 100 | 50 | 0.414–0.955 | 0.377–1.129 | 1.60e-8 |
| 100 | 250 | 0.301–0.723 | 0.270–0.877 | 6.14e-6 |

The last column integrates the separate [planar transition radiation
calculation](../../validation/radiation-physics/optical-planar-tr.md)
for one straight, constant-speed electron over the same band and cone,
using the central permittivity. Across the central and perturbed inputs
the largest real index at the knots is below one. Even combining the
largest real and imaginary parts of permittivity independently gives
a real index below 1.047, so the product with the electron speed in
units of c (0.863) stays below one throughout the interpolated band.
No bulk Cherenkov phase match occurs there.

The central calculations use 12 Gauss–Legendre nodes in direction cosine
and four equal trapezoids per optical interval. Doubling the angular order
from six at two subdivisions changes both the ratios and TR by less than
2e-13 relative. Doubling the energy subdivisions from two to four at the
final angular order changes the ratios by less than 4e-6 and TR by less
than 8e-6 relative. These checks concern quadrature only.

**Support decision.** Keep all six configurations diagnostic. The assumed
current remains coherent across the film. A photon prediction requires
the depth-dependent transition current correlation, including occupation,
scattering and the longitudinal contribution. Without its normalization
and coherence relative to other sources, the TR column cannot determine
signal contrast or bound interference. Radiation outside the measured
band remains unknown. No thickness or aperture is admitted for escaped
channeling spectra.

### Occupation and coherence through the diamond film

At 500 keV and 100 nm, allowing the bound population and coherence to
evolve reduces the calculated film response by **9.6% at 50 mrad** and
**8.0% at 250 mrad** on the finest Bloch grid tested. These percentages
compare two models for the same transverse source. They do not measure
the fraction of photons absorbed or the change in an absolute yield.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_current`
to reproduce `docs/validation/check-records/channeling-submev/diamond-current.json`.
The incident angular distribution is Gaussian with 2 mrad rms divergence
and zero mean tilt relative to the planes. This is a diagnostic beam
choice. The divergence sets the entry density only. The optical calculation
keeps the nominal trajectory normal to the film.

The solver uses the 293.15 K bonding-charge profile, 12 plane-wave orders
on each side, thermal and electronic scattering, and constant kinetic
energy. Setting the margin to zero discards states above the barrier
at entry and as they leave the bound space. There is no return, capture
or rescaling of the surviving population. This isolates the bound 1→0
contribution without applying the MeV escape calibration. It does not
validate an absorbing boundary at the barrier.

The [two-depth calculation](../../validation/channeling/cr-submev-current-correlation.md)
starts the radiating coherence at the earlier depth with the local upper
population in each block. It propagates that coherence to the later depth
with the full 1→0 group generator, including transfer between blocks.
The intensity depends on this correlation across the film. The upper
population at the exit alone cannot determine it.

Both ratios use the same energy and solid-angle averages as the finite-film
screen. **Film / vacuum** changes only the optical environment and keeps
the same evolving source. **Evolving / frozen** keeps the film optics and
compares against a mixture of coherent sources at their entry populations,
weighted by squared transverse velocity. The optical inputs use the central
measured values. The two numbers in each cell correspond to 50 and 250 mrad,
respectively. Upper populations are fractions of all incident electrons.

| Thickness (nm) | Bloch blocks | Blocks with pair | Upper population, entry → exit | Film / vacuum | Evolving / frozen |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 16 | 9 | 0.1409 → 0.1405 | 0.9863 / 0.9799 | 0.9901 / 0.9901 |
| 50 | 16 | 9 | 0.1409 → 0.1346 | 0.7461 / 0.6827 | 0.9482 / 0.9503 |
| 100 | 16 | 9 | 0.1409 → 0.1300 | 0.5566 / 0.4246 | 0.9114 / 0.9273 |
| 100 | 32 | 17 | 0.1351 → 0.1235 | 0.5449 / 0.4147 | 0.9062 / 0.9226 |
| 100 | 64 | 33 | 0.1321 → 0.1202 | 0.5391 / 0.4098 | 0.9036 / 0.9203 |

**Numerical limits.** The table uses 256 depth cells, two density steps
per cell, six angular nodes and the original optical knots. At 16 blocks,
doubling depth cells from 128 at fixed density step changes the two ratios
by less than 0.04% relative. Halving the density step at 128 cells changes
them by less than 5e-7 relative. At 100 nm and 16 blocks, doubling angular
order and bisecting optical intervals changes them by less than 0.002%.
All sampled correlation matrices were positive semidefinite within numerical
tolerance. The largest absolute population balance defect was below 1.1e-6.

The Bloch grid matters more. At 100 nm and 250 mrad the film / vacuum
ratio falls by 2.3% from 16 to 32 blocks and another 1.2% from 32 to 64.
The upper band is bound over only part of the zone. These differences
give a sensitivity estimate, not a convergence bound. The scattering
kernels remain extrapolations. No longitudinal transition current,
interference with other sources or absolute photon normalization is
included. All configurations remain diagnostic.

### The partially bound band at 500 keV

In the 293.15 K bonding-charge profile the diamond(111) upper band crosses
the barrier at $|k|/g=0.2384581$ and is bound toward the zone edges. The
bound 1→0 pair therefore occupies 52.3084% of the zone. For the same
aligned 2 mrad rms Gaussian beam, 13.3511% of incident electrons enter
the bound upper band. The 16-block grid overestimates that population by
5.54% relative and overestimates the 250 mrad frozen film/vacuum ratio by
3.04% relative.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_zone`
to reproduce `docs/validation/check-records/channeling-submev/diamond-zone.json`.
Let $u=k/g$ and $s=p\sigma/(\hbar g)$. The [Bloch entry projection](../../validation/channeling/cr-initial-occupation.md)
gives an upper-band probability density per unit $u$,

$$
P_1(u)=\sum_m \lvert c_{m1}(u)\rvert^2
       \frac{e^{-(u+m)^2/(2s^2)}}{\sqrt{2\pi}\,s}.
$$

For the zero-mean beam, time reversal makes the population and squared
transverse matrix element even. Bracket the barrier crossing by scanning
the positive half-zone, then use Gauss–Legendre quadrature from the
crossing to the zone edge with twice the measure. Integrate $P_1$ for
population and $P_1|\Delta x_{01}/(\hbar c)|^2$ for the relative current
weight. Weight the existing [coherent film overlaps](../../validation/channeling/cr-submev-slab-overlap.md)
with the latter measure. Use 100 nm, the central optical data, the full
measured band and the same angular and photon-energy quadrature as in the
coherence calculation above. Film and vacuum are integrated separately
before taking their ratio.

| Entry quadrature | Zone with pair | Upper entry | Frozen film / vacuum at 50 / 250 mrad |
| --- | ---: | ---: | ---: |
| Uniform, 16 blocks | 0.562500 | 0.140907 | 0.559734 / 0.419553 |
| Uniform, 32 blocks | 0.531250 | 0.135092 | 0.548219 / 0.409700 |
| Uniform, 64 blocks | 0.515625 | 0.132109 | 0.542401 / 0.404742 |
| Uniform, 128 blocks | 0.523438 | 0.133581 | 0.545348 / 0.407267 |
| Uniform, 256 blocks | 0.519531 | 0.132840 | 0.543886 / 0.406017 |
| Split at the barrier crossing | 0.523084 | 0.133511 | 0.545220 / 0.407158 |

The crossing was bracketed on both 32 and 128 half-zone intervals and
agreed within $10^{-13}$ in $u$. Doubling the split quadrature from 8 to
16 nodes changed the upper population and optical ratios by less than
$6\times10^{-12}$ relative. Doubling the plane-wave cutoff from 12 to 24
changed both ratios and the population by less than $2\times10^{-7}$
relative. These are numerical comparisons for this profile and scalar
response. The split calculation reproduces the trend of the earlier
frozen-source calculation, and the independent 16-block entry and
optical replay agree within $10^{-8}$ and $10^{-7}$ absolute,
respectively. Uniform refinement is nonmonotonic because the crossing
falls at a different position relative to the sample nodes.

This resolves the collisionless entry integral for the chosen beam,
potential and strict barrier cutoff. Scattering couples different Bloch
blocks. Substituting the split weights in the uniform-grid generator
would not establish convergence of the evolving source. A refined
scattering calculation must treat transfer across the partially bound
region and audit the absorbing boundary separately.

### Source requirements for the longitudinal current

Proposed collisionless diagnostic for diamond(111) at 500 keV.
Validation: [cr-submev-transition-current](../../validation/ledger-channeling.md#cr-submev-transition-current).

Wistisen and Di Piazza's full text uses the Dirac transition current
contracted with the photon polarization in Sec. III, Eqs. (16) and
(19). Equation (18) changes the final transverse
quasimomentum by the plane-normal photon momentum, modulo a reciprocal
vector. Their wavefunctions use an ultrarelativistic approximation.
The matrix element gives a vacuum comparison for a completed source
where that approximation is valid. It supplies no accuracy bound at
500 keV, where $\gamma\simeq1.98$, or at either surface of a finite film.
[Wistisen and Di Piazza, Phys. Rev. D 99, 116010 (2019)](https://arxiv.org/pdf/1904.02997#page=3).

Take $x$ along the channel normal and $z$ along the beam and film
normal. Remove the common carrier from the electron states and use
$i\hbar(\partial_t+v\partial_z)\psi=H_\perp(z)\psi$, where
$H_\perp(z)=-\hbar^2\partial_x^2/(2\gamma m)+U(x,z)$ and $v=\beta c$.
The real potential is common to both states and vanishes outside the
film. This expansion keeps first-order longitudinal dispersion and
quadratic plane-normal dispersion. It omits spin, backscatter,
longitudinal curvature and scattering. In the planar slice with no
$y$ dependence, subtracting the conjugate final-state equation times
$\psi_i$ from the initial-state equation times $\psi_f^*$ gives

$$
\begin{aligned}
\rho_{fi}&=Q\psi_f^*\psi_i,\qquad J_z=v\rho_{fi},\\
J_x&=\frac{Q\hbar}{2i\gamma m}
  [\psi_f^*\partial_x\psi_i-(\partial_x\psi_f^*)\psi_i],\\
\partial_t\rho_{fi}+\partial_xJ_x+\partial_zJ_z&=0 .
\end{aligned}
$$

Here $Q=-e$. For wavefunctions normalized per volume, $\rho_{fi}$
has charge per volume and $\mathbf J$ has charge per area per time.
If the model retains diffraction along $y$, its quadratic kinetic
term contributes a corresponding $J_y$ to continuity.

For a homogeneous region and photon energy $\hbar\omega$, let
$q=k_{\mathrm{ph},x}$ be the conserved optical tangential wavevector
along $x$, and use $\exp(-i\omega t+isz)$ for the source. The bulk
matrix elements per unit charge in the planar slice are

$$
R=\langle f|e^{-iqx}|i\rangle,\qquad
X=\frac{1}{2\gamma m}\langle f|\{p_x,e^{-iqx}\}|i\rangle,\qquad
s=\frac{\omega-\Delta/\hbar}{v}.
$$

$R$ is dimensionless, $X$ is a velocity, and $\Delta$ is the difference
of transverse energies at the initial and final Bloch momenta. Pair
plane waves at $p_{x,f}=p_{x,i}-\hbar q$ before folding the final
quasimomentum. The commutator of the transverse Hamiltonian with
$e^{-iqx}$ gives $\hbar q X=\Delta R$. Each plane-wave term in $X$
uses $(p_{x,i}-\hbar q/2)/(\gamma m)$. The existing bulk vacuum
operator weights by the incident momentum. Its ordering differs by
$\hbar q R/(2\gamma m)$, giving a residual in the finite-$q$ identity.
As $q\to0$, the two orders agree and the interband elements approach
$X=-i(\Delta/\hbar)x_{fi}$ and $R=-iqx_{fi}$ to leading order.
[Existing vacuum rate derivation](../../validation/channeling/cr-dipole-rate.md).

For the measured diamond band and a 250 mrad exit cone,
$|q|/g\le0.005024$ at 122.2586 eV, with the photon transverse wavevector
along $x$. A four-point bulk probe at $k/g=0,0.2,\pm0.23845$ used bonding
charge, 293.15 K, plane-wave orders $-24$ through $24$, and the upper
and lower bands at $k$ and $k-q$, respectively. The relative residual
$|1-\hbar q X/(\Delta R)|$ was at most $1.5\times10^{-11}$ with
symmetric ordering and $2.9\times10^{-5}$ with incident-momentum
ordering. These are bulk continuity checks at selected points. The
wavevector shift can cross a partially bound band's threshold even
when it is a small fraction of the zone.

At the two faces the first-order equation matches the same envelope
continuously in a common plane-wave basis. With fixed $v$ this also
matches $J_z$, so its distributional derivative has no sheet term.
A window $W(z)$ applied to the bulk charge and both bulk current
components instead leaves $W'(z)J_z$ in the continuity equation.
Continuity alone cannot pick the interface radiation of a windowed
source. The coherent diagnostic below propagates an incident vacuum
state forward from the entrance and an outgoing vacuum state back
from the exit to form the transition bilinear. Both states include
the exterior free propagation.

For each reciprocal vacuum mode, contract the complete source with
$\mathbf E_{\rm rec}$ using the bilinear overlap
$\int \mathbf E_{\rm rec}\cdot\mathbf J\,d^3r$, and retain the complex
$J_x$ and $J_z$ contributions through the polarization sum. Within a
homogeneous isotropic film the p mode's longitudinal field follows
$k_z E_z=-\mathbf k_\parallel\cdot\mathbf E_\parallel$ separately for
each propagation sense. The s mode has $E_z=0$. Sum squared amplitudes
over a common outgoing electron basis when comparing optical environments. Any
interference with a background requires amplitudes into the same
final electron and photon states.
[Schulz et al., Opt. Express 26, 19247 (2018), Eqs. (14) and (19)](https://arxiv.org/pdf/1803.01772).

Compare the coherent bulk result with the vacuum dipole limit before
adding scattering. For a resonant vacuum mode with
$\mu=\cos\theta$ and azimuth $\phi$ measured from $x$, the s and p
amplitudes have angular factors $-(1-\beta\mu)\sin\phi$ and
$(\mu-\beta)\cos\phi$ after extracting the common
$-iQ\omega x_{fi}$. The p factor contains the transverse–longitudinal
interference and vanishes at $\mu=\beta$. At 500 keV, the azimuthal
mean squared amplitude divided by its transverse-only value is 0.985
at 50 mrad and 0.732 at 250 mrad in this resonant vacuum limit.
These are fixed-angle values. For the interface check,
turn off both the crystal potential and the optical contrast and
require a straight free track to have zero emitted amplitude when
the exterior legs are included. A full beam calculation must still
check the finite aperture, the common final-state cutoff, and
whether the projected depth-dependent source can be joined to that
boundary solution. The transverse-only overlap supplies no
quantitative omission bound.

## Coherent all-band film diagnostic

Validation: [cr-submev-transition-current](../../validation/channeling/cr-submev-transition-current.md).

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_match`.
The record `docs/validation/check-records/channeling-submev/diamond-match.json`
uses a single incident plane wave at $k/g=0.35$ to probe a block with a
bound pair away from the zone edge. This choice avoids folding the final
wavevector for all sampled directions. The 128-node beam grid below also samples folds that
require relabeling the outgoing orders. The electron has 500 keV
kinetic energy. The 100 nm diamond(111) film uses bonding charge at
293.15 K and the central measured dielectric table.

Propagate all retained bands coherently, including the free legs. Sum
over outgoing plane waves and polarizations after combining the complex
transverse and longitudinal amplitudes. Average over solid angle in each
cone. The table reports the signed cross term
$2\operatorname{Re}\sum A_\perp^* A_z$ divided by the full squared
amplitude, using the ratio of cone means. The vacuum comparison retains
the electron potential and sets the optical permittivity to one.

| Photon energy (eV) | Cone half-angle (mrad) | Film cross term (%) | Vacuum cross term (%) |
| ---: | ---: | ---: | ---: |
| 50 | 50 | −0.065 | −0.79 |
| 70 | 50 | −0.093 | −0.79 |
| 110 | 50 | −0.33 | −0.78 |
| 50 | 250 | −0.066 | −21.0 |
| 70 | 250 | −0.10 | −20.2 |
| 110 | 250 | −2.78 | −17.4 |

At 70 eV and 250 mrad the film total is about 30 times the vacuum
total. The longitudinal contribution includes straight-charge interface
radiation. A small fractional cross term in the film therefore gives no
bound on the error from omitting the longitudinal current in an isolated
line. Subtracting a straight-track intensity would also leave interference
with radiation into the same final states.

For these cone totals, doubling the direction-cosine and azimuth orders
from 4 × 8 to 8 × 16 changes the result by less than $2\times10^{-6}$
relative at plane-wave cutoff 12. Increasing that cutoff to 24 changes
the finer result by less than $3\times10^{-7}$ relative. These differences
test discretization at three energies. They exclude uncertainty from
the optical data, incident beam distribution, scattering and the forward
envelope approximation. The earlier projected 1→0 source uses a different
ensemble and omits the free legs. Joining it to this calculation requires
a common treatment of the boundary states and scattering. No absolute
yield, background separation or support extension follows.

### Aligned beam at 70 eV

The `aligned_gaussian_beam` section of the same record uses the earlier
2 mrad rms plane-normal divergence, zero mean tilt and no initial
momentum along $y$. Each incident wave excites a coherent superposition
of bands. Average the resulting powers over incident waves, including
the signed interference within each wave. The [folded-order derivation](../../validation/channeling/cr-submev-transition-current.md#folded-orders-and-beam-average)
keeps the physical plane-wave momenta paired when photon emission
crosses a zone boundary. The incident and outgoing bases each have
41 rows at the finest cutoff. Their central rows can have different
reciprocal orders.

| Cone half-angle (mrad) | Film total | Vacuum total | Film / vacuum | Film cross term (%) | Vacuum cross term (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 7.0855e−6 | 2.5351e−6 | 2.795 | −0.0834 | −0.787 |
| 250 | 9.4269e−5 | 2.0567e−6 | 45.835 | −0.0993 | −19.783 |

The dimensionless totals use the same normalization as the single-wave
calculation. At 250 mrad the film total changes by less than 0.2% from
the single wave at $k/g=0.35$, while the vacuum total falls by about
34%. This explains most of the increase in their ratio. The calculation
still includes interface radiation and all retained band pairs.

Integrate within six standard deviations without renormalizing. The
omitted probability is below $2\times10^{-9}$. At 32 Gauss–Legendre
nodes the incident mass is already accurate to $10^{-13}$, yet the
50 mrad vacuum total is 5.3% above the 64-node value. For each refinement
below take the largest absolute fractional change across both apertures
and both optical environments, relative to the finer result.

| Refinement | Total | Signed cross term |
| --- | ---: | ---: |
| 128 to 256 incident nodes | 5.3e−6 | 1.3e−5 |
| 4 × 8 to 6 × 12 angular nodes | 3.1e−8 | 1.9e−8 |
| Plane-wave cutoff 12 to 20 | 2.2e−7 | 4.1e−7 |

These are numerical differences for a single photon energy. They do
not bound the contribution of the incident tails or the effects of
scattering, capture, energy loss or uncertainty in the optical constants.

### Thermal scattering at fixed direction

Validation: [cr-submev-scattering-overlap](../../validation/channeling/cr-submev-scattering-overlap.md).

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_scattering`.
The record `docs/validation/check-records/channeling-submev/diamond-scattering.json`
uses the same 500 keV electrons, 100 nm diamond(111) and central optical
data at 70 eV. Here 50 and 250 mrad specify individual directions in
the $xz$ plane, **not cone averages**. Only p polarization is included.

The incident electron and the amplitude accumulated from earlier emission
experience the same thermal diffuse scattering (TDS). Propagating their
joint second moment keeps interference with both exterior paths. The
periodic grid retains a finite range of momentum transfers and uses that
range consistently for gain and loss. It can wrap large electron momenta
back into the grid. Neither omitted transfers nor wrapping are physically
controlled by conserving probability.

For the single incident wave at $k/g=0.35$, compare the total power with
TDS to the collisionless value at the same electron cutoff. The entries
below are percentage changes at seven periods and 128 depth steps.
The transfer cutoff limits the harmonic index of the kick kernel. The
electron cutoff limits the relative plane-wave order of the states.

| Electron cutoff | Transfer cutoff | 50 mrad (%) | 250 mrad (%) |
| ---: | ---: | ---: | ---: |
| 18 | 5 | −0.033 | −0.133 |
| 18 | 9 | +0.675 | −0.159 |
| 18 | 13 | +1.413 | −0.167 |
| 24 | 13 | +1.411 | −0.167 |
| 24 | 17 | +2.026 | −0.169 |

At cutoffs 24 and 17, doubling to 256 steps changes the 50 mrad effect
by only 0.0003 percentage points. Widening the transfer cutoff from 13
to 17 changes it by 0.62 percentage points at 128 steps. The transfer
range remains unresolved even where depth refinement looks stable.

For the aligned 2 mrad rms beam at 250 mrad, the effect rises from
+0.00184% to +0.00422% when the transfer cutoff increases from 5 to 8
at electron cutoff 10, five periods, 32 steps and 128 incident nodes.
At transfer cutoff 8, doubling to 64 steps gives +0.00418%. These small
numbers cannot justify omitting scattering. They include interface
radiation, depend on the momentum window and exclude electronic losses.

Across the recorded cases the electron trace differs from unity by
less than $3\times10^{-13}$. With scattering switched off, two depth
steps reproduce the coherent p-mode power to within $1.2\times10^{-14}$
relative. These checks test the algorithm on its retained grid. The
low-energy validity of the Born and Markov approximations, rare large
kicks, capture and radiation outside this polarization and plane remain
unresolved.

### Momentum wrapping and the free longitudinal phase

Append `--boundary` to the scattering command to reproduce
`docs/validation/check-records/channeling-submev/diamond-boundary.json`.
Keep the single incident wave, seven periods and 128 depth steps.
Padding adds empty orders on each side **only during a scattering
screen**. After each screen project both histories back to the electron
window without renormalizing. This suppresses periodic returns at the
cost of discarding paths that could later return physically. Widening
the propagated window tests that loss separately.

| Electron cutoff | Transfer cutoff | Padding | Electron trace lost | 50 mrad (%) | 250 mrad (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 13 | 0 | <1e−12 | +1.41067 | −0.16731 |
| 24 | 13 | 18 | 1.14e−7 | +1.41025 | −0.16734 |
| 24 | 17 | 0 | <1e−12 | +2.02629 | −0.16879 |
| 24 | 17 | 18 | 1.20e−6 | +2.02214 | −0.16908 |
| 36 | 13 | 18 | 2.25e−11 | +1.41041 | −0.16733 |
| 36 | 17 | 0 | <1e−12 | +2.02408 | −0.16896 |
| 36 | 17 | 18 | 8.76e−10 | +2.02407 | −0.16896 |

At electron cutoff 24 and transfer cutoff 17, doubling padding to 36
leaves both percentages unchanged at the precision shown. At electron
cutoff 36 the periodic and padded calculations differ by less than
0.00001 percentage points at 50 mrad. Increasing the transfer cutoff
from 13 to 17 still adds 0.614 percentage points there. At 250 mrad
the corresponding change is −0.00163 points. The retained transfer
range drives the sensitivity. The contribution beyond 17 remains unknown.

Use the [free mass shell](../../validation/channeling/cr-recoil-line-energy.md#model)
at zero in-plane momentum. Write $P=pc$, $X=p_xc$, $w=\hbar\omega$,
$q=w\sin\theta$, $Z(E,X)=\sqrt{E^2-m^2c^4-X^2}$ and $L=d/(\hbar c)$.
Here $E$ includes rest energy. For each incident-sector order compare
the electron phase lag and the free-leg phase difference with their
quadratic, fixed-speed approximations over the full thickness.

$$
\begin{aligned}
\delta_e &= L[P-Z(E,X)-X^2/(2P)],\\
\delta_{if} &= L[Z(E,X)-Z(E-w,X-q)-w/\beta+q(X-q/2)/P].
\end{aligned}
$$

To isolate transverse curvature, evaluate the second expression with
the final energy held at $E$ and omit the carrier term $w/\beta$,
keeping $q$ fixed. At electron cutoff 36 the largest absolute curvature
correction is 0.0153 rad at 50 mrad and 0.0755 rad at 250 mrad (rounded
up). Allowing energy loss to the photon gives maximum absolute phase
differences of 1.38 and 1.41 rad. A common large electron phase can
cancel between the two histories.

With transfer cutoff 17 and padding 18, orders with $\delta_e>1$ rad
carry 0.332% of the exiting electron probability and 1.63% of the
50 mrad power. Orders with $|\delta_{if}|>0.1$ rad carry 1.47% of the
50 mrad power and 0.273% at 250 mrad. These thresholds label exit
orders only. A late kick spends little depth at large momentum, and
a returning path can accumulate phase before reaching a small exit
order. The free comparison omits potential mixing and transverse
motion along the plane. It gives no uniform small-phase justification
or error bound on the scattered yield. A test of the yield needs
consistent longitudinal propagation, current and exterior matching.

### Matched forward recoil

Run the scattering command with `--recoil` to reproduce
`docs/validation/check-records/channeling-submev/diamond-recoil.json`.
The [forward model](../../validation/channeling/cr-submev-forward-recoil.md)
uses the positive free longitudinal momentum at each electron energy,
including the photon momentum subtraction. Both histories retain the
same potential correction at incident speed. A symmetric transition
current satisfies continuity with these generators. Use the same
current and dispersion on both exterior paths. Keep the thermal
rates unchanged to isolate the effect of the kinematics and current.

For the same single incident wave and 18 padding orders per side,
hold the momentum along the planes $p_y$ at zero. The first two
percentages compare scattering with each model's own collisionless
power. The last column compares the two powers **with scattering**,
relative to the quadratic model. All rows use 128 steps.

| Angle (mrad) | Electron cutoff | Transfer cutoff | Quadratic TDS effect (%) | Forward TDS effect (%) | Forward power shift (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 24 | 13 | +1.41025 | +1.32832 | −0.13267 |
| 50 | 24 | 17 | +2.02214 | +1.88115 | −0.19006 |
| 50 | 36 | 17 | +2.02407 | +1.88256 | −0.19056 |
| 250 | 24 | 13 | −0.16734 | −0.21432 | −0.13571 |
| 250 | 24 | 17 | −0.16908 | −0.22797 | −0.14763 |
| 250 | 36 | 17 | −0.16896 | −0.22788 | −0.14766 |

At cutoffs 24 and 17, doubling to 256 steps changes the forward
TDS effect by less than 0.0003 percentage points at either angle.
The collisionless power shifts by −0.05193% and −0.08870% at 50 and
250 mrad. At 50 mrad increasing the transfer cutoff from 13 to 17
still adds 0.553 percentage points to the forward TDS effect.
The large-transfer sensitivity survives the change in dispersion.

In the quadratic model the common $y$ phase cancels. In the forward
model the longitudinal square roots depend on $p_y$ even for a photon
with zero $y$ momentum. As a sensitivity test at cutoffs 24 and 17,
fix $p_y c=50$ keV throughout the film. Relative to the quadratic
calculation, scattered power shifts by −4.09% and −6.98% at the two
angles. Much of this shift is already present without scattering
(−3.99% and −6.92%). This deliberately tilted incident wave gives
no estimate of how often a thermal kick produces that momentum.
A physical comparison needs the joint momentum history, including
$y$ diffusion. The common potential approximation, large-transfer
tail and backward electron waves also remain uncontrolled.

### Joint thermal transfers

Run the following command to reproduce
`docs/validation/check-records/channeling-submev/diamond-joint.json`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_joint
```

For the same 500 keV incident wave, start at $p_y=0$. The 70 eV
p-polarized photon lies in the $xz$ plane. Translation symmetry along
$y$ keeps both histories in the same $p_y$ bin. A thermal kick moves
them together. Each segment and the exit leg use the
[forward vertex](../../validation/channeling/cr-submev-forward-recoil.md)
at the momentum reached so far. This retains the correlation between
the two transverse components of each kick.

Let $C_j(x,x')$ be the real, reversal-symmetrized
[thermal gain](../../validation/channeling/cr-lindblad-jump-operators.md)
in inverse Å integrated over both signs of the $y$ transfer wave
number nearest to $j\Delta$, for $j=0,\ldots,J$. Clip the last bin
at $J\Delta$. With zero thermal cross covariance the two signs have
equal weight. A shift by $\pm j$ bins multiplies the Fourier transform
of the joint second moment by $\exp(\pm i j\Delta\eta)$, where $\eta$
is conjugate distance in Å. Averaging the signs gives the
[cosine transform](../../validation/channeling/cr-planar-exit-out-of-plane.md).
For a screen of thickness $s$ in Å each block therefore acquires

$$
\exp\left[s\sum_{j=0}^J\left(
C_j(x,x')\cos(j\Delta\eta)
-\frac{C_j(x,x)+C_j(x',x')}{2}\right)\right].
$$

At $\eta=0$ the screen recovers the retained marginal. In quadratic
propagation the common $y$ phase cancels, so summing the bins recovers
the marginal calculation in the absence of boundary losses. With
forward dispersion this cancellation fails. To isolate the difference,
compare each joint power with a fixed $p_y=0$ calculation using exactly
the same integrated gain and loss. Pad both momentum grids and discard
outgoing weight after each screen without renormalizing.

The table gives $100(P_{\rm joint}/P_{\rm fixed}-1)$ for diamond(111)
at 100 nm, three residue cells, 64 steps, electron order 12, ten
padding orders per side, $\Delta=4$ Å⁻¹, $J\Delta=64$ Å⁻¹ and
$|p_y|/\hbar\le96$ Å⁻¹. The last column is the missing electron
probability in the joint calculation.

| Transfer order across planes | 50 mrad (%) | 250 mrad (%) | Trace loss |
| ---: | ---: | ---: | ---: |
| 5 | −0.02814 | −0.04025 | 4.9e−8 |
| 9 | −0.04859 | −0.05512 | 8.5e−6 |

At transfer order 5, electron order 8 and 32 steps, raising the
in-plane transfer limit from 32 to 64 Å⁻¹ changes the 50 mrad shift
from −0.01719% to −0.02799%. At the lower limit halving the bin
spacing from 8 to 4 Å⁻¹ changes either shift by less than 0.001
percentage points. With spacing 8 Å⁻¹, doubling the propagation
window from 48 to 96 Å⁻¹ changes either shift by less than 0.00006
points. At the higher transfer limit, doubling either padding separately
changes the shifts by less than 0.00001 points.

These finite-grid differences do not bound the omitted transfers.
The rates still assume incident speed, first Born scattering and
independent thermal displacements. The calculation includes interface
radiation and omits electronic loss and backward electrons.
See the [independent derivation](../../validation/channeling/cr-submev-joint-transfer.md) for the signed transfer and loss checks.

## Large-transfer budget

At 500 keV the order-9 window through 64 Å⁻¹ omits **10.8% of the diffuse
optical depth and 77.4% of its first transport moment** in a uniform
100 nm diamond column. Rare large deflections carry much more weight
in the moment. The small electron trace loss after propagation only
tests the retained generator.

Use the same 293.15 K diamond(111) profile and three residues as the
joint calculation. For this check take a normally incident plane wave
and average over sites. The signed transfer bins at order 9 extend
from −27.97 to +30.00 Å⁻¹ including their outer half widths.
Compare the projected scalar kernel with two full-angle elastic laws,
a screened spin Born calculation and neutral free-carbon ELSEPA
{cite:p}`salvat2005`. Both use the same independent isotropic thermal
displacements. The [derivation](../../validation/channeling/cr-submev-transfer-tail.md)
separates the backward hemisphere before applying the rectangle.

The middle columns give dimensionless **missed forward** depths. The
last column includes backward events in the omitted share of the
ELSEPA moment weighted by $1-\cos\theta$.

| x order | y limit (Å⁻¹) | Projected | Spin Born | ELSEPA | Moment omitted |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 32 | 0.008219 | 0.008167 | 0.008220 | 90.5% |
| 5 | 64 | 0.007335 | 0.007284 | 0.007332 | 86.1% |
| 9 | 64 | 0.003434 | 0.003385 | 0.003415 | 77.4% |

At order 9 the ELSEPA retained depth is 0.02818. The backward depth
is $3.66\times10^{-6}$ across all windows. Reducing the kinetic energy
by the 70 eV photon energy changes that window's missed forward
depth by 0.0046% in ELSEPA. This tests the rate at two speeds only.
It excludes energy straggling and electronic stopping.

The linear angular panels integrate to a raw elastic cross section
about 0.315% above the vendor total. Switching to log-log interpolation
between positive nodes changes the missed forward depths by less than
0.12%. Raising the quadrature order from 8 to 16 changes the recorded
depths and moments by less than $1.5\times10^{-8}$ absolute. The
order-9 projected retained depth agrees with the Cartesian gain trace
within $6\times10^{-10}$. These checks leave the crystalline scattering
law, repeated kicks, return paths and interference unresolved. Neither
the event fraction nor the moment bounds the change in photon power.

Reproduce `docs/validation/check-records/channeling-submev/diamond-tail.json`
with a Fortran compiler and the vendored ELSEPA sources.

```bash
pixi run --locked python -m checks.channeling_submev_tail
```

## One large forward kick

How much does a missed event matter for a photon? Keep the same
500 keV diamond(111) incident wave ($k/g=0.35$), 100 nm film and
70 eV p mode in the $xz$ plane. Apply [one prescribed shift](../../validation/channeling/cr-submev-single-kick.md)
outside the order 9, 64 Å⁻¹ window. Average power uniformly over kick
depth, including the interference with both exterior legs. The table
divides each mean by the no-kick power at the same observation angle
($1.8574\times10^{-5}$ and $1.3884\times10^{-4}$ respectively).

| Shift $(d_x,d_y)$ in Å⁻¹ | 50 mrad | 250 mrad |
| --- | ---: | ---: |
| (−40, 0) | 7.062 | 1.035 |
| (+40, 0) | 3.145 | 0.726 |
| (0, 80) | 0.730 | 0.614 |
| (+40, 80) | 2.866 | 0.602 |
| (−40, 80) | 5.103 | 0.592 |

For the negative x kick alone at 50 mrad the entrance and exit powers
differ by a factor of 21. Uniform depth is a diagnostic choice. The
actual collision rate can depend on the electron distribution. Raising
the electron cutoff from 12 to 24 at 256 depth intervals changes the
means by less than $6\times10^{-8}$ relative. Doubling the interval
count at cutoff 24 changes them by less than $8\times10^{-6}$ relative.

The direction and depth dependence prevent using the missed optical
depth alone as a photon correction. These samples carry no angular
weights. Backward events remain in the separate optical-depth budget
above. The forward roots cannot describe their return to the entrance.
The powers include interface radiation and do not isolate a line.

Reproduce `docs/validation/check-records/channeling-submev/diamond-kick.json` with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_scattering --kick
```

## Angular average of large forward kicks

For the same diamond wave and film, the missed forward events change
the total 70 eV p-mode power much more at 50 mrad than at 250 mrad.
The [first-order calculation](../../validation/channeling/cr-submev-weighted-kick.md)
weights the uniform-depth mean power **minus the no-kick power** by
the diffuse carbon cross section outside the order 9, 64 Å⁻¹ window.
Each entry is a percentage of no-kick power. The signs refer to
horizontal momentum transfer.

| Photon angle | Negative x | Positive x | Sum |
| --- | ---: | ---: | ---: |
| 50 mrad | +1.29853% | +0.91355% | +2.21207% |
| 250 mrad | −0.01953% | +0.01478% | −0.00475% |

At electron cutoff 12 and 128 depth intervals, raising the Gauss
order from 16 to 24 in azimuth and log scattering variable changes
the sums by less than 0.00018 percentage points. At order 16 and
cutoff 6, doubling the depth intervals from 64 to 128 changes them
by less than 0.00008 points. Increasing the cutoff from 6 to 12 at
128 intervals changes the 250 mrad sum from −0.00391% to −0.00470%.
The cancellation makes its relative precision poor.
The change comes almost entirely from excluding more grazing angles.
With the angular domain fixed at cutoff 12 (`domain_cutoff` in the
record), the same basis refinement changes the sums by only 0.0000223
percentage points or less at 50 mrad and less than 0.0000004 points
at 250 mrad.

Requiring every order to propagate before and after photon emission
also shrinks the admitted angular range as the cutoff increases.
At cutoff 12 the admitted optical depth is 0.00340814. The excluded
forward depth is 0.00000509. Their sum agrees within 5 × 10⁻⁹ with
the [log-interpolated ELSEPA budget](#large-transfer-budget).
Neither grazing orders outside this domain nor backward events have
a calculated photon power here.

The estimate applies normal-incidence rates to a slightly tilted wave
and includes interface radiation. Uniform independent sites omit the
variation of scattering probability across a channel. The calculation
does not combine a large kick with the retained small kicks. Adding
this percentage to the joint calculation would require that coupling
and a consistent angular law. No line yield or uncertainty bound follows.

Reproduce `docs/validation/check-records/channeling-submev/diamond-weighted-kick.json` with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_tail --power
```

## Sensitivity to scattering near the planes

The uniform column can underestimate the effect of a large kick if
the wave concentrates near nuclei. In the same 100 nm diamond(111)
film the 500 keV incident wave samples **1.5103 times** the mean
nuclear density, averaged over depth. To test sensitivity, assume the
local kick rate follows that thermally smeared density. Keep the
uniform calculation's angular law and cutoff 12 acceptance fixed.

The [local-rate calculation](../../validation/channeling/cr-submev-local-kick.md)
uses the square root of the projected relative density to mix orders
at a kick. Both electron histories experience the same event. The
corresponding loss interferes with the unperturbed amplitude. Simply
multiplying the uniform result by 1.5103 misses both effects.

| 70 eV p mode | Uniform rate | Local rate | Local negative x | Local positive x |
| --- | ---: | ---: | ---: | ---: |
| 50 mrad | +2.21207% | +3.39412% | +1.97274% | +1.42138% |
| 250 mrad | −0.00475% | −0.00626% | −0.03451% | +0.02825% |

Entries are first-order changes relative to total no-kick power.
At 128 depth intervals and angular order 16, increasing the electron
cutoff from 6 through 9 to 12 gives +3.35179%, +3.38551% and +3.39420%
at 50 mrad. At 250 mrad the corresponding sums are −0.00811%, −0.00665%
and −0.00624%. At cutoff 12, doubling the depth intervals from 64 to
128 changes either sum by less than 0.00070 percentage points.
Increasing angular order from 16 to 24 changes either by less than
0.00009 points. Basis sensitivity remains larger, especially relative
to the small residual at 250 mrad.

This is a sensitivity test. The prescribed local rate lacks the
transfer-dependent correlations of the thermal scattering kernel.
Mixing orders also shifts actual transfers relative to the nominal
rectangle used to select events. Combining this estimate with the
small kicks would risk double counting. Neither estimate bounds the
line yield.

Reproduce `docs/validation/check-records/channeling-submev/diamond-local-kick.json` with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_tail --local
```

### Partition of the finite thermal covariance

Orders on opposite sides of the window can share a fluctuating atomic
source. Dropping the cross terms changes scattering near the planes.
Keeping them in the difference between full and hard-truncated gains
can give a negative rate. For example, a positive matrix with a zero
diagonal entry must have a zero row there, by the two-order principal
minor test.

The [orthogonal partition](../../validation/channeling/cr-submev-transfer-partition.md)
instead retains every source direction visible in the inner orders.
This **predicted** channel includes correlated exterior amplitudes.
The residual adds independent source directions. Each has its own
matched loss. Their generators add before propagation, so the **full**
calculation includes repeated scattering by both. The **hard** control
keeps only the inner principal block with its own loss.

Use the same 500 keV wave and 70 eV p mode in 100 nm diamond(111).
For each of three residues the inner orders run from −9 to 9 before
momentum reversal averaging. The spacing along $y$ is $128/17$ in
inverse Å, placing the upper edge of bin eight at 64 in inverse Å.
Include transfers through bin 13 and propagate through bin 16 on
each side with 13 bins of padding and 15 padding orders along $x$.
The mean depth is the cell average of the integrated diagonal gain,
equivalently the sum of momentum traces times 1000 Å.

Changes in total mode power relative to the hard control are

| Transfer order | Electron order | Steps | Predicted 50 mrad | Full 50 mrad | Predicted 250 mrad | Full 250 mrad |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | 16 | 32 | +0.32879% | +0.34074% | −0.01770% | −0.02944% |
| 13 | 16 | 32 | +0.62085% | +0.64448% | −0.03048% | −0.04380% |
| 13 | 18 | 64 | +0.62614% | +0.64994% | −0.03067% | −0.04407% |

At order 13 the hard, predicted and full mean depths are 0.0280735,
0.0295124 and 0.0297459. Most of the extra depth belongs to sources
already present inside the window. The residual still contributes
about 30% of the power change at 250 mrad in the last row. On that
grid the generators sum to the full generator within
$1.7\times10^{-19}$ in inverse Å and the full electron trace loss
is $3.2\times10^{-6}$. Raising the transfer order from 11 to 13
changes both full shifts more than the joint electron and step
refinement. The tail remains unresolved. This finite forward Born
calculation includes interface radiation and cannot be added to the
free-carbon angular estimate or used as a line yield bound.

Reproduce `docs/validation/check-records/channeling-submev/diamond-partition.json` with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_joint --partition
```

### Transfer limits in both directions

Vary the two transfer limits independently in the **full** thermal
screen. Use the same incident wave, film and photon as in the partition
test. Fix the electron order and the number of positive electron bins
along $y$ at 20 each, with 19 orders and 17 bins of padding respectively.
Use 32 steps. Each transfer grid ends at the centre of its last positive
bin, so the two integrations stop at 97.882 and 128 Å⁻¹. Taking the
first 14 bins of the wider grid would include an extra half bin.

The power columns give changes relative to the first row at each angle.
The depth is the dimensionless cell mean for the projected screen.
The final columns use the [free-carbon comparison](#large-transfer-budget)
at normal incidence with linear interpolation. The missed depth counts
forward events only. The omitted share of the first transport moment
also includes backward events.

| x order | y bins per side | Mean depth | 50 mrad | 250 mrad | Missed depth | Moment omitted |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13 | 13 | 0.029746 | 0 | 0 | 0.001736 | 67.16% |
| 13 | 17 | 0.029800 | +0.00278% | −0.00479% | 0.001682 | 65.37% |
| 17 | 13 | 0.030386 | +0.49587% | −0.01791% | 0.001093 | 61.82% |
| 17 | 17 | 0.030452 | +0.50437% | −0.02367% | 0.001026 | 59.57% |

The plane-normal transfer limit dominates the change at 50 mrad.
At 250 mrad both directions matter. Even the widest window misses
3.26% of the free-carbon diffuse depth and 59.57% of its transport
moment. The electron trace loss stays below 0.000005 in all four
runs. It measures leakage from the electron grid after applying the
selected transfers and cannot bound the omitted power.

The polar integral of the projected retained depth agrees with the
Cartesian trace within 3.1 parts in a billion in absolute depth.
Raising the angular budget quadrature order from 8 to 16 changes
depths and moments by less than 5 parts in a billion absolute.

**Matching decision.** For the uniform depth budget, count only the
complement of the full rectangle in the forward angular integral.
The three residues give unequal signed limits along $x$. Reversal
averaging weights the rectangle and its reflection equally, which
preserves the depth for an azimuthally uniform law. Adding the entire
exterior of the inner rectangle to the predicted channel would count
transfers already represented there. At order 13 the predicted channel
already carries 0.001439 of depth beyond the hard control.

The free-carbon differential cross section supplies probabilities.
It leaves the relative phases between different transfer orders
undetermined. A scalar replacement cannot establish their crystalline
covariance or its effect on the matched current. Keep the angular
budget separate from the photon power. Grazing and backward photon
contributions remain unresolved.

Reproduce `docs/validation/check-records/channeling-submev/diamond-windows.json` with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_tail --windows
```

### Angular phases at fixed differential cross section

The [finite forward comparison](../../validation/channeling/cr-submev-angular-amplitudes.md)
uses the same diamond(111) wave, 500 keV incident energy, 100 nm film
and 70 eV p mode. Turning off high-energy factorization in ELSEPA 2020
(`IHEF=0`) gives complex direct and spin-flip amplitudes for a free
carbon atom. Interpolate their real and imaginary parts linearly in
the squared half-angle sine. Compare the unpolarized spin trace with
a positive scalar amplitude equal to the square root of the same
differential cross section. The two calculations have equal cell-mean
depths. Their off-diagonal gains can differ, so each calculation takes
its own spatial loss from the same gain.

Use normal incidence for the collision law on both histories. Include
longitudinal momentum transfer in the isotropic displacement average
at each screen. Reset spin after each event. Keep the complex spatial
gain and remove the two unmatched positive transfer bins. For order
$H$ the common limits are $|q_x|\le (H+1/6)g$ and
$|q_y|\le 128H/17$ in inverse Å, where $g$ is the reciprocal period.
The film uses 16 depth steps and the same electron grid as the
preceding window study. The change of aperture, scattering law and
step count precludes attributing a difference from that study to
phases alone.

The last two columns give the change in matched photon power in
parts per million relative to the scalar control.

| Transfer order | Quadrature order | Mean depth | 50 mrad | 250 mrad |
| ---: | ---: | ---: | ---: | ---: |
| 13 | 8 | 0.0297587 | +69.129 | +12.406 |
| 13 | 16 | 0.0297603 | +69.131 | +12.406 |
| 17 | 8 | 0.0305088 | +71.676 | +12.977 |

At order 13, doubling quadrature order changes the paired differences
by less than 0.003 parts per million. At quadrature order 8, widening
the transfer window changes the spin-traced power by +0.519% and
−0.0245% respectively. The window matters more than the phase and spin
choice at both angles. Electron trace loss is below 0.0000052.

The comparison replaces the entire finite thermal gain once. It adds
no separate tail. The power includes interface radiation. Neither
grazing nor backward paths are evaluated. A free-atom amplitude applied
at normal incidence cannot establish the scattering phase of a tilted
crystal wave or bound the isolated line yield.

Reproduce `docs/validation/check-records/channeling-submev/diamond-amplitudes.json` with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_amplitudes
```

### Sensitivity to the assumed collision direction

Keep the incident electron at $k_x/g=0.35$ throughout this comparison.
Change only the incoming direction used to evaluate each thermal
collision. The [frozen direction calculation](../../validation/channeling/cr-submev-angular-amplitudes.md)
compares normal incidence with the incident carrier and its two
adjacent diffraction orders. These are separate calculations with
the same direction on both histories at every depth. They do not
weight the orders by occupation or follow the direction after a kick.

Use the preceding film, complex carbon amplitudes, quadrature order
eight and the same transfer limits as functions of $H$. Increase
the padding to 20 orders in $x$ and 19 bins in $y$ for all rows.
Entries give the change in total photon power in parts per million
relative to normal incidence at the same cutoff.

| $H$ | Collision $a/g$ | 50 mrad | 250 mrad |
| ---: | ---: | ---: | ---: |
| 13 | 0.35 | +0.890 | +0.054 |
| 13 | −0.65 | −1.747 | −0.143 |
| 13 | 1.35 | +3.237 | +0.120 |
| 17 | 0.35 | +1.324 | +0.077 |
| 17 | −0.65 | −2.629 | −0.186 |
| 17 | 1.35 | +4.754 | +0.211 |
| 19 | 0.35 | +1.474 | +0.083 |
| 19 | −0.65 | −2.943 | −0.195 |
| 19 | 1.35 | +5.261 | +0.231 |

At normal incidence the change from order 17 to 19 is +0.2081%
at 50 mrad and −0.00786% at 250 mrad. Both exceed the spread from
varying the collision direction. The directional differences themselves
still vary with the window. Electron trace loss increases from about
1.15 to 8.49 parts per million across the three cutoffs. At order 19
the transfer limits approach the retained electron limits of 20 orders
and 20 bins. A wider transfer study needs larger electron windows too.

These differences describe one incident wave and include interface
radiation. They give no bound on the contribution of scattered electrons
at larger angles or on the yield of a channeling line.

Reproduce `docs/validation/check-records/channeling-submev/diamond-directions.json` with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_amplitudes --directions
```

### Electron windows at fixed transfer cutoff

The transfer cutoff limits each kick. The electron window instead
limits the states retained between screens and at exit. To separate
the two, hold the complex normal-incidence collision law fixed at
$H=19$ and enlarge the electron window along each axis. Repeat the
joint window of 26 orders and 26 bins at $H=17$ for a direct transfer
comparison. Use the same 500 keV diamond(111) wave, 100 nm film,
70 eV p mode, 16 steps and quadrature order eight as above.

The electron basis keeps orders $-X$ through $X$ for each of three
Bloch residues and bins $-Y$ through $Y$ along the planes. Adjust
padding so the [joint screen](../../validation/channeling/cr-submev-joint-transfer.md)
always uses 99 samples per cell and 99 frequencies along the planes.
At $X=Y=29$ the retained indices span 176 steps of $g/3$ and 58
steps of $128/17$ inverse Å. Periodic images are therefore at least
$297-176=121$ and $99-58=41$ steps away. One loss harmonic or two
gain shifts span at most 114 and 38 steps respectively along the
two axes. These terms cannot wrap into the retained window. Higher
powers in the screen exponential can still wrap.

The table gives changes in total photon power relative to
$(H,X,Y)=(19,20,20)$ in parts per million. Trace loss is the missing
electron probability in parts per million. No power is rescaled to
compensate for it.

| $H$ | $X$ | $Y$ | Trace loss | 50 mrad | 250 mrad |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 26 | 26 | 0.531 | −2034.621 | +81.789 |
| 19 | 20 | 20 | 8.486 | 0 | 0 |
| 19 | 26 | 20 | 1.298 | +68.163 | +5.184 |
| 19 | 20 | 26 | 8.312 | +0.327 | +0.053 |
| 19 | 26 | 26 | 1.109 | +68.552 | +5.245 |
| 19 | 29 | 29 | 0.376 | +77.122 | +5.765 |

At order 19, changing only the padding from the preceding normal
case at $(X,Y)=(20,20)$ changes power by less than $10^{-12}$
relative at both angles. Widening the plane-normal electron basis
accounts for most of the change from 20 to 26. This also changes the
basis for coherent propagation. Trace loss alone cannot measure the
error in photon power.

At $(X,Y)=(26,26)$, raising the transfer cutoff from 17 to 19 changes
power by +2107.46 and −76.54 parts per million at 50 and 250 mrad.
By comparison, widening both electron windows from 26 to 29 at order
19 changes power by +8.57 and +0.52 parts per million relative to
the 26-window result. The electron window effect still exceeds the
preceding carrier-direction shift at both angles. The larger sensitivity
to the transfer cutoff persists. These comparisons give no bound on
the missing large-angle radiation or the isolated line yield.

Reproduce `docs/validation/check-records/channeling-submev/diamond-electron-windows.json` with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_amplitudes --electron-windows
```

## Axial screen

`checks/channeling_submev_axial_screen.py` prints the axial JSON record. It
solves `axial_states` for Si and diamond ⟨100⟩, ⟨110⟩ and ⟨111⟩ and W ⟨001⟩
and ⟨111⟩ at 293.15 K, at the same eight energies. The script's docstring
gives the definitions. In brief: the k scan covers the half zone (by time
reversal), states count as bound below the potential maximum $U_{\max}$, and
pairs need a velocity-form dipole above $10^{-6}$ Å and a transverse gap of
at least 1 eV. Below 1 eV, the members of one dispersing level give an
intra-level ratio, not a line. Line energies are vacuum and forward. The
record also gives the level count admitted by `axial_line_catalog`, the
production flat-band gate with 0.1 eV bandwidth.

Numerical checks cover all 64 rows. Raising the plane-wave cutoff from 2 to
3 well momenta at $k=0$ leaves every bound count unchanged. It moves levels
by at most 0.15 eV and adjacent gaps by at most 0.14 eV. Doubling the k grid
from 2 to 4 half-zone intervals, at cutoff 1.5, also keeps every bound count.
It moves band edges by at most 0.49 eV and pair gaps by at most 2.0 eV. The
set of pairs changes in 9 rows, all on multi-string axes: Si⟨110⟩ at 30 and
300–1000 keV, Si⟨111⟩ and diamond⟨110⟩ at 750 keV and above, and W⟨111⟩ at
500 keV. For those axes the pair availability, and the zone measures below,
are not converged at this sampling. Single-string pair sets are stable. The
full run took 71 min on 4 CPU threads, with a peak of 5.9 GiB, most of it in
W⟨111⟩.

Bound states are counted as bound throughout the zone / bound somewhere.
Degenerate members count separately. 50 keV matches 30 keV in every row.

| Axis | Strings per cell | Depth (eV) | 30 keV | 100 keV | 200 keV | 300 keV | 500 keV | 750 keV | 1 MeV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Si⟨100⟩ | 1 | 85.4 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 2 | 1 / 3 |
| diamond⟨100⟩ | 1 | 87.5 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| W⟨001⟩ | 1 | 820 | 3 / 4 | 4 / 4 | 4 / 4 | 4 / 5 | 5 / 7 | 8 / 9 | 8 / 9 |
| Si⟨111⟩ | 2 | 98.4 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 4 | 3 / 5 |
| diamond⟨111⟩ | 2 | 100.7 | 0 / 2 | 0 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| W⟨111⟩ | 2 | 946 | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 10 | 16 / 17 | 18 / 18 | 18 / 18 |
| Si⟨110⟩ | 4 | 127.3 | 4 / 6 | 4 / 6 | 6 / 8 | 8 / 10 | 10 / 12 | 13 / 14 | 14 / 16 |
| diamond⟨110⟩ | 4 | 134.5 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 6 | 5 / 6 | 6 / 8 | 10 / 11 |

A pair needs an excited level on a string, so a bound count no larger than the
number of strings per cell has no on-string line. Those states are the
string ground orbitals, and their splitting is inter-string tunnelling.

**Single-string axes.** These give the cleanest on-string transitions.

- W⟨001⟩: the 2p doublet and 1s are bound throughout the zone from 30 keV. The
  2p→1s forward vacuum line is 333–337 eV at 30 keV, 387–390 eV at 50 keV,
  518–520 eV at 100 keV, 800 eV at 200 keV, 1119–1120 eV at 300 keV,
  1877 eV at 500 keV, 3036 eV at 750 keV and 4413 eV at 1 MeV, with
  $|x_{fi}|$ falling from 0.10 to 0.066 Å. At 300 keV the gap is 250.2 eV,
  which reproduces the existing diagnostic fixture. The 2p band disperses by
  2.6, 2.0, 1.1, 0.27 and 0.06 eV at 30, 50, 100, 200 and 300 keV, so
  `axial_line_catalog` admits the line only from 300 keV. That floor is set by
  the numerical bandwidth gate, not by the band structure. Below 200 keV a
  dispersive near-barrier band adds 14–59 eV lines to the 2p levels. Its line
  to 1s is nearly forbidden ($|x_{fi}|\le0.03$ Å).
- Si⟨100⟩: one bound level through 500 keV, so no line. At 750 keV a second
  band is bound over 0.12 of the zone (214 eV, 0.27 Å). At 1 MeV it is bound
  over 0.94 (342–368 eV, 0.17–0.22 Å).
- diamond⟨100⟩: at most one bound level through 1 MeV, so no line. Below
  500 keV it is bound over only part of the zone.

**Two-string axes.** Si⟨111⟩ and diamond⟨111⟩ have two bound states up to
500 keV and 1 MeV respectively: the ground orbitals of the two strings, with
no pair of gap ≥ 1 eV. Si⟨111⟩ gains lines at 750 keV (276–282 eV over up to
0.75 of the zone, about 0.2 Å) and at 1 MeV (438–464 eV). W⟨111⟩ has eight
bound states from 30 keV, and its lines run from 34 to 447 eV at 30 keV.

**Four-string axes.** Si⟨110⟩ below 200 keV and diamond⟨110⟩ below 300 keV
have four states bound throughout: the ground orbitals of the four strings,
which form two dumbbells. Their pairs are inter-string splittings, with
forward lines of 7–61 eV (Si) and 14–53 eV (diamond). The top line is 0.9–2.0
times $\hbar\omega_p$. They are not on-string transitions. Above that the bound
count grows. The flat catalog admits lines from 200 keV (Si) and at 1 MeV
(diamond). The pair sets are not k-converged from 300 keV (Si) and 750 keV
(diamond). Nothing here classifies which
admitted catalog lines are inter-string splittings.

Entry overlaps use an axis-aligned plane wave without refraction, with
isotropic 2D Gaussian divergence on a 4×4 Gauss–Hermite grid, where
$\psi_c=\sqrt{2U_0/pv}$ and $U_0$ is the full well depth. At $\sigma=0$, 0.29–1.0
of the beam lies below $U_{\max}$. Most of that weight sits in delocalized
near-barrier bands, not in radiating levels. At $\sigma=0.5\,\psi_c$ the
bound fraction falls to 0–0.20. The reason is that $\psi_c$ uses the full
depth, while the cell-averaged potential lies close to $U_{\max}$. Per-band
populations are not recorded. The W 2p doublet is odd, so it gets no weight
at $k=0$. These are static overlaps, not occupations.

### What the axial screen shows

- In this static model, W⟨001⟩ has a zone-wide 2p→1s line from 30 keV, at
  333 eV and above. Its current 300 keV floor comes from the 0.1 eV flat-band
  gate. Si⟨100⟩ has no line below 750 keV and diamond⟨100⟩ none through 1 MeV.
  The ⟨111⟩ light-element axes have no line below 750 keV (Si) and none
  through 1 MeV (diamond).
- Sub-MeV lines in light-element ⟨110⟩ axes are inter-string splittings near
  $\hbar\omega_p$. They are not the on-string transitions of the MeV
  literature.
- The kinematic corrections are larger in W. $U_0/pv$ reaches
  $1.4\times10^{-2}$ (⟨001⟩) and $1.6\times10^{-2}$ (⟨111⟩) at 30 keV, and
  photon recoil over total energy reaches $5.4\times10^{-3}$. In Si and
  diamond they stay at or below $2.3\times10^{-3}$ and $5.1\times10^{-4}$. A
  percent-level longitudinal correction would be comparable to the 2p
  dispersion at 30 keV. The finite-β audit
  ({ref}`sec-submev-w001-finite-beta`) below finds the actual corrections an order of magnitude smaller.
- The W lines at 0.33–4.4 keV lie well above $\hbar\omega_p=80.2$ eV, but
  within W N- and M-shell absorption. Escape needs the dielectric/attenuation
  bound; vacuum line energy is not a detected spectrum.

### Focused W ⟨001⟩ entrance-population audit

`checks/channeling_submev_w001_entry.py` is a bounded follow-up to the broad
axial screen: it resolves the static *incident* probability into the 1s
band (index 0), the combined 2p doublet (indices 1–2), other bound states,
unbound states and incident orders outside the truncated plane-wave basis.
The sum is unity before any conditional renormalization; in particular, a
large total bound overlap does not establish population of the 2p emitter.
At exact axial alignment the 2p projector has zero overlap by symmetry.
The doublet is grouped to avoid arbitrary eigenvector rotations in its
degenerate subspace. Rank labels may cease to identify orbitals at crossings.

Run from the repository root with
`PYRITE_MC_BACKEND=cpu OMP_NUM_THREADS=4 uv run python checks/channeling_submev_w001_entry.py`
(optionally `--energies-kev ...`). Divergence is an isotropic 2D Gaussian in
the incident tilt, of width $\sigma = f\,\psi_c$. The overlaps vary on the
angular scale $g/p$ of one reciprocal vector, which is 0.19, 0.18 and 0.15
$\psi_c$ at 30, 100 and 300 keV. A tensor Gauss–Hermite grid of a few nodes
cannot resolve that: an earlier 4×4 versus 6×6 run disagreed by up to 0.36 in
the 2p weight and was off by up to a factor of three. The check therefore
writes the incident wavevector as $K = k + G$ with $k$ in the first zone. One
solve at $k$ gives the overlap of every basis order $G$, and the Gaussian
average becomes a midpoint sum over $k$ of $w(k+G)$ times the band projector
of row $G$. The sum over all $G$ is periodic in $k$, so the midpoint rule
converges exponentially once $\sigma$ exceeds the node spacing. The record
compares 16² and 24² zone grids and a 2→3 well-momentum cutoff. It sums the
Gaussian over an untruncated $G$ window as a normalization check. The
`outside_basis` weight is **numerical truncation**, not dechanneling.

The run at 30, 100 and 300 keV took 21 min on 4 CPU threads, with a peak of
0.65 GiB. Zone-grid deltas are at most $1.4\times10^{-3}$ and cutoff deltas at
most $1.3\times10^{-4}$. Every normalization is one to $10^{-6}$, and no weight
falls outside the basis. The 1s band and the 2p doublet are bound across the
whole zone at all three energies. The 2p doublet stays at least 9.3, 16.7 and
35.2 eV below band 3, so the rank labels cross nothing. The 2p dispersion is
2.8, 1.1 and 0.07 eV.

Incident probability at 24² zone nodes, cutoff 2:

| T | $\psi_c$ (mrad) | $f=\sigma/\psi_c$ | 1s | 2p doublet | other bound | unbound |
| --- | --- | --- | --- | --- | --- | --- |
| 30 keV | 167.7 | 0 | 0.084 | 0 | 0.895 | 0.021 |
| | | 0.01 | 0.084 | 0.022 | 0.872 | 0.022 |
| | | 0.02 | 0.084 | 0.064 | 0.824 | 0.028 |
| | | 0.05 | 0.080 | 0.166 | 0.604 | 0.150 |
| | | 0.1 | 0.071 | 0.209 | 0.276 | 0.445 |
| | | 0.25 | 0.040 | 0.109 | 0.061 | 0.790 |
| | | 0.5 | 0.017 | 0.038 | 0.017 | 0.928 |
| 100 keV | 94.5 | 0 | 0.073 | 0 | 0.875 | 0.052 |
| | | 0.01 | 0.072 | 0.008 | 0.864 | 0.055 |
| | | 0.02 | 0.072 | 0.028 | 0.834 | 0.067 |
| | | 0.05 | 0.069 | 0.097 | 0.628 | 0.206 |
| | | 0.1 | 0.061 | 0.147 | 0.296 | 0.496 |
| | | 0.25 | 0.035 | 0.089 | 0.065 | 0.811 |
| | | 0.5 | 0.015 | 0.033 | 0.018 | 0.935 |
| 300 keV | 57.9 | 0 | 0.052 | 0 | 0.691 | 0.257 |
| | | 0.01 | 0.052 | 0.002 | 0.681 | 0.265 |
| | | 0.02 | 0.052 | 0.008 | 0.649 | 0.291 |
| | | 0.05 | 0.050 | 0.036 | 0.472 | 0.442 |
| | | 0.1 | 0.044 | 0.071 | 0.220 | 0.664 |
| | | 0.25 | 0.026 | 0.057 | 0.048 | 0.869 |
| | | 0.5 | 0.011 | 0.023 | 0.014 | 0.952 |

What the table shows, within this static plane-wave model:

- The emitter is thinly populated at entry. The 1s band takes 5–8 % of an
  aligned beam. The 2p doublet takes none at exact alignment, by symmetry.
  Its weight grows roughly as $\sigma^2$ for small $f$, peaks near
  $f\approx0.1$ (0.21, 0.15 and 0.07 at 30, 100 and 300 keV), and falls off as
  the beam leaves the well.
- Most of the aligned bound weight sits in "other bound" bands, near the
  barrier and spread over the cell. The broad screen found their line to 1s
  nearly forbidden. This weight is not 2p→1s emitter population.
- At a fixed fraction of $\psi_c$, the 2p entry weight falls with energy.
  Since $\psi_c$ itself shrinks as $1/\sqrt{pv}$, a fixed angular divergence in
  mrad is a larger fraction of $\psi_c$ at higher energy.
- The 2p→1s line needs 2p population. These entry weights give no
  occupation evolution, coherence, linewidth or yield. They set only the
  scale of the initial 2p population at an ideal surface.

These overlaps omit surface refraction and the entrance potential step,
incoherent scattering, capture, occupation evolution, emission, absorption
and detector response. They give no support classification.

(sec-submev-w001-finite-beta)=
### Finite-β audit of the W ⟨001⟩ line

`checks/channeling_submev_w001_kinematics.py` tests the two approximations
between the transverse eigenvalues and the forward photon energy.

*Transverse Hamiltonian.* For a potential $V$ independent of the axial
coordinate $z$, the spin-free Klein–Gordon equation
$[(E-V)^2-c^2p^2-m^2c^4]\psi=0$ separates exactly. With
$\psi=e^{ip_zz/\hbar}\phi$ and $c^2p_z^2=E^2-m^2c^4-2E\varepsilon$,

$$
\Bigl[\frac{c^2p_\perp^2}{2E}+V-\frac{V^2}{2E}\Bigr]\phi=\varepsilon\phi .
$$

The transverse mass $E/c^2=\gamma m$ is therefore exact, not a paraxial
approximation; low $\beta$ does not by itself invalidate it. The production
Hamiltonian drops $-V^2/2E$. With $V=\bar V+U$, $\bar V$ the mean inner
potential and $U_{00}=0$, the dropped term is a constant plus
$-U\bar V/E-U^2/2E$. The check adds both, using
$\bar V=-35.75$ eV from `mean_inner_potential_eV`
(`cr-mean-inner-potential`) and the exact convolution of the stored $U$
coefficients for $U^2$.

*Line energy.* The production line
$\hbar\omega=\Delta\varepsilon/(1-\beta)$ (forward) is first order in
$\hbar\omega/E$ (`cr-doppler-line-energy`). The check solves the exact forward
conservation of total energy and $p_z$, with $\varepsilon$ re-solved at the
final energy:
$cp_z(E,\varepsilon_{2p}(E))-cp_z(E-\hbar\omega,\varepsilon_{1s}(E-\hbar\omega))=\hbar\omega$.
The photon is on the axis, so the Bloch $k$ is unchanged. A unit test checks
the secant root against an independent bracketed solve.

Both are evaluated at $k=0$ with cutoffs 2 and 3 well momenta. The run took
11 min on 4 CPU threads, with a peak of 1.3 GiB. Relative changes agree
between the cutoffs to $2\times10^{-6}$.

| T | Gap (eV) | KG gap change | First-order line (eV) | Exact kinematics | Both | $\hbar\omega/E$ |
| --- | --- | --- | --- | --- | --- | --- |
| 30 keV | 226.52 | $+7.5\times10^{-4}$ | 337.28 | $-1.09\times10^{-3}$ | $-3.4\times10^{-4}$ | $6.2\times10^{-4}$ |
| 50 keV | 229.08 | $+7.2\times10^{-4}$ | 390.04 | $-1.18\times10^{-3}$ | $-4.5\times10^{-4}$ | $7.0\times10^{-4}$ |
| 100 keV | 234.88 | $+6.7\times10^{-4}$ | 519.90 | $-1.39\times10^{-3}$ | $-7.2\times10^{-4}$ | $8.5\times10^{-4}$ |
| 200 keV | 243.89 | $+5.8\times10^{-4}$ | 800.45 | $-1.79\times10^{-3}$ | $-1.21\times10^{-3}$ | $1.1\times10^{-3}$ |
| 300 keV | 250.21 | $+5.2\times10^{-4}$ | 1119.62 | $-2.17\times10^{-3}$ | $-1.65\times10^{-3}$ | $1.4\times10^{-3}$ |
| 500 keV | 257.39 | $+4.2\times10^{-4}$ | 1876.87 | $-2.87\times10^{-3}$ | $-2.45\times10^{-3}$ | $1.9\times10^{-3}$ |
| 750 keV | 260.41 | $+3.4\times10^{-4}$ | 3035.60 | $-3.68\times10^{-3}$ | $-3.35\times10^{-3}$ | $2.4\times10^{-3}$ |
| 1 MeV | 259.99 | $+2.8\times10^{-4}$ | 4412.57 | $-4.44\times10^{-3}$ | $-4.16\times10^{-3}$ | $2.9\times10^{-3}$ |

Relative changes are against the production gap or line at cutoff 2. "Both"
is the exact root with the KG terms.

- The KG term lowers 1s by 0.11–0.18 eV and 2p by 0.01–0.04 eV, because $U$
  is deepest at the string core. The gap widens by at most $7.5\times10^{-4}$.
  $\bar V$ contributes $-\bar V/E\approx6.6\times10^{-5}$ of that at 30 keV.
  The scale $U_0/pv$ overstates the effect: only the difference of
  $\langle U^2\rangle$ between the two levels enters the gap.
- The exact kinematic root lies below the first-order line by about
  $1.5\,\hbar\omega/E$. The correction grows with energy, since
  $\hbar\omega/E\approx2\gamma\Delta\varepsilon/mc^2$. It is not a
  low-energy breakdown.
- At 30–100 keV the combined shift is 0.11–0.38 eV. That is comparable to
  the basis-cutoff change in the line (0.18–0.24 eV) and well below the 2p
  dispersion. The 2.8 eV dispersion at 30 keV spreads the forward line by
  about 4 eV. At 300 keV–1 MeV the shift is 1.8–18 eV, larger than both. A
  promoted line at these energies would need the exact root, or an explicit
  $O(\hbar\omega/E)$ tolerance.

This audit omits spin. The squared Dirac equation adds a term
$i\hbar c\,\boldsymbol\alpha\cdot\nabla V$ that the Klein–Gordon form
lacks; it is not bounded here. Also omitted are longitudinal lattice
harmonics, the dielectric response, off-axis emission (whose transverse photon
momentum changes the Bloch $k$), and $k\neq0$.

## Not established

These items are open under #585 and none is settled by this screen:

- full-text literature recovery for sub-MeV channeling-radiation photons, as
  distinct from electron diffraction, EELS and cathodoluminescence; the
  cursory search below found no sub-MeV anchor;
- longitudinal lattice harmonics, or full Bloch or multislice propagation, as
  against plane averaging;
- TDS and electronic scattering validity at these energies, along with
  occupation lengths and physical linewidths;
- dielectric modification of the emission and of escape through a finite
  slab;
- axial occupation evolution, radiating weight and capture; the
  [axial screen](#axial-screen) records zone-wide availability, and the
  focused W ⟨001⟩ audit only static per-band entry overlaps;
- a converged k grid and an inter-string versus on-string classification of
  multi-string axial pairs, and the flat-band catalog's admission of such pairs.
- spin terms of the squared Dirac equation, which the finite-β audit omits.

[Watson & Koehler (1982)](https://doi.org/10.1103/PhysRevB.25.3079) observed
axial lines at 1–3 MeV. They saw no planar lines above about 1 keV. That
result is consistent with the eV-scale planar candidates above. It does not
show that sub-MeV planar radiation is absent, and it gives no anchor for it.

## Literature: cursory search (2026-11-10)

A short web search looked for photon spectra from electrons below 1 MeV in
crystals. It found no report of a measured transverse bound→bound line below
1 MeV. That is not proof of absence. Every item below was read only as an
abstract or bibliographic record; none is full text, and none is a validation
anchor.

- **Coherent bremsstrahlung (CB) at microscope energies.** Spence, Reese,
  Yamamoto and Kurizki reported broad zone-axis peaks in TEM X-ray
  microanalysis spectra, identified by their orientation and beam-energy
  dependence (Phil. Mag. B **48**, L39 (1983),
  [record](https://scilit.com/publications/982ef0699fb3e1908c457a69709f02d5)).
  Reese, Spence and Yamamoto followed with "Coherent bremsstrahlung from
  kilovolt electrons in zone axis orientations", Phil. Mag. A **49**, 697
  (1984), [doi:10.1080/01418618408233297](https://doi.org/10.1080/01418618408233297).
  A secondary source treats CB and channeling radiation as two aspects of one
  process; the paper itself was not read. Later TEM work measured CB in Si
  ⟨110⟩ and ⟨100⟩ at 80–200 keV (Pantel et al., record only). Duval and
  Delacour found the elementary CB formula insufficient to identify such
  peaks ([MMM 1996](https://mmm.edpsciences.org/10.1051/mmm:1996103)). These
  peaks come from the lattice period along the beam, at keV photon energies.
  They are not transverse bound→bound lines. They are a sub-MeV background to
  separate, and evidence that zone-axis photon spectra are measurable in this
  geometry. The 1984 paper is the first full-text target.
- **Transverse bound states without emission.** An on-column 2p state with
  topological charge ±1 has been discussed for vortex-beam STEM
  ([arXiv:1204.0021](https://arxiv.org/abs/1204.0021)), the same 1s/2p
  structure as the W ⟨001⟩ emitter here. Paulauskas and Klie model kV-scale
  bound states as decaying roughly exponentially with depth
  ([arXiv:1811.09138](https://arxiv.org/abs/1811.09138)). That bears on
  occupation lengths, not on emission. STEM s-state (1s) models and
  channelling/ALCHEMI reviews treat propagation only.
- **Lowest-energy CR experiments found.** The Fermilab/ASTA design targets a
  line near 1.2 keV from about 4 MeV electrons
  ([arXiv:1407.6053](https://arxiv.org/abs/1407.6053); Blomberg et al.,
  FEL2013 MOPSO07). No measured spectrum was found. Watson and Koehler (above)
  remain the lowest-energy measured axial lines known here, at 1–3 MeV.
