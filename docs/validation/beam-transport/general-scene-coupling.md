# Charged visits and aperture yield in a finite scene

The [scene coupling claim](../ledger-transport-background.md#general-scene-coupling)
covers the CPU aperture estimator for one crystal slab (region zero) and
disjoint finite catalog filter boxes. It assumes midpoint energies, matched
electron populations and cutoffs, checked shell and radiation tables, and
field-free gaps. The ledger cites §§1.4.4 and 7.1 of {cite:t}`salvat2024penelope`
for transport. The identities below follow from conservation and counting.

## Independent derivation

For a gap of length $g$ along the outgoing unit direction
$\hat{\mathbf{u}}$, free flight adds $g\hat{\mathbf{u}}$ to position and
$g/\beta$ to $ct$, both in Å, where $\beta$ is speed divided by $c$.
Kinetic energy and direction are constant. A miss ends the track.
A rotation into a tilted plate preserves path length and kinetic energy.

For visit $v$, subtract deposited energy $D_v$, reserved binding energy
$B_v$ and hard radiation $H_v$ from incident kinetic energy. The remainder
is the sum of outgoing electron kinetic energies, including descendants.
Every outgoing electron reaching another region supplies exactly that
visit's incoming energy. Summing cancels these internal transfers in eV,
even when a track returns to the same region. For one original electron
of kinetic energy $T_0$ the balance is

$$
T_0 = \sum_v (D_v+B_v+H_v) + \sum_{a\in\mathrm{final}} T_a .
$$

Each material segment contributes its length times the local photon
production rate per unit length, evaluated at midpoint energy. The vacuum
rate vanishes. A return contributes a new segment with the slab composition.
An unattenuated source sampled with importance weights acquires its survival
probability through transport. Multiplying by another transmission factor
would square that probability for a purely absorbing path.

Let $w_j$ include proposal normalization for aperture hit $j$.
Divide the weighted count in bin $k$ by the number $N_0$ of incident
electrons and the bin width $\Delta E_k$ in eV to obtain photons per
incident electron per eV,

$$
Y_k = \frac{\sum_{j\in\mathrm{hits}(k)} w_j}{N_0\,\Delta E_k}.
$$

Without re-entry only slab segments remain. Additional visits change the
numerator alone. Weighted photons incur no further physical energy debit.

## Comparison with the CPU route

- `continue_primaries` converts each visit balance from keV to eV and
  accumulates losses by original parent. Only misses enter the final escape
  sum. `_cross_gap` advances the clock and position before the local cascade.
  The crossing limit raises an error instead of dropping a pending transfer.
- `combined_segments` appends the sample-frame visits once.
  `score_bremslib_continuum` orders compositions by slab then box, so the
  region index selects the material even on return. The sampler converts
  cross sections from cm² to Å² and multiplies by atomic density in Å⁻³.
  Segment length cancels the inverse length. Division by the energy and
  solid-angle proposal densities cancels the remaining inverse eV and sr.
  A segment enters the source distribution once but may be drawn repeatedly.
- `score_photon_sources` transports this batch without a second attenuation
  pass. `_score_exits` uses the incident count and bin widths in eV.

## Evidence and limits

In `test_aperture_through_hole_keeps_original_normalization`, two direct
5 keV rays of weights 2 and 3 cross an opening. For ten incident electrons
the integrated count is $5/10=0.5$ per electron. The 4–6 keV bin gives
$0.5/2000=2.5\times10^{-4}$ per electron per eV with zero redistribution.
This checks the shared tally independently of charged continuation.

`test_primary_reentry_capture_and_replay` checks the slab and plate rows,
including the tilted silica case, against the concatenated source. It
reconstructs the first gap from a ray–plane intersection, requires a return
to region zero, and checks closure by parent. Relative tolerances of
$10^{-13}$ for flight time and $2\times10^{-12}$ for energy allow
floating-point roundoff in coordinate transforms and accumulated sums.
Storage retry and saved replay use exact array comparisons.

**Verdict.** The visit balance and aperture normalization match the
derivation. Synthetic radiation tables test bookkeeping only. This result
does not establish absolute yields, coherent radiation on return, charged
continuation through meshes or Boolean solids, or GPU parity.

## Prepared charged flights with continuous stopping

For the separate CPU primary route, apply the field-free flight rule of
{cite:t}`salvat2024penelope` §1.4.4 to a ray with unit direction in the
sample frame. Intersect the material with its forward half-line. Each
ordered interval $[a_i,b_i)$ of positive length has one owner, selected
on the forward side at contact. With $b_0=0$, the vacuum distance is
$g_i=a_i-b_{i-1}$ and the available material chord is $L_i=b_i-a_i$
in Å. A repeated owner can have several visits. A turn invalidates the
remaining intersections.

Integrating $d(ct)/ds=1/\beta$ over the gap gives the free-flight
increment above at the preceding exit energy. Over a material step of
length $\ell\le L_i$, integration of the positive stopping power
$S_i$ (keV/Å) and elastic rate $\Sigma_i$ (Å$^{-1}$) gives

$$
T_{\mathrm{out}}=T_{\mathrm{in}}-\int_0^\ell S_i(T(s))\,ds,
\qquad
\tau_{\mathrm{left}}=\tau_{\mathrm{in}}-\int_0^\ell \Sigma_i(T(s))\,ds .
$$

Here $T$ is in keV and the residual collision depth is dimensionless.
Both integrands vanish in vacuum. A gap contributes no material row.
For constant rates and visits $[2,5)$ and $[9,10)$ in Å, the total
loss is $4\,\mathrm{Å}\,S$ and the gap contribution to $ct$ is
$2\,\mathrm{Å}/\beta(T_0)+4\,\mathrm{Å}/\beta(T_0-3\,\mathrm{Å}\,S)$.
Contact removes the second delay. With no forward interval there is
no next entry, and an initial miss contributes zero material length.

### Comparison with the prepared CPU route

$P(\tau>x+y\mid\tau>x)=\exp(-y)$ for exponential collision depth.
Thus a survivor at an interface can draw a fresh depth. This preserves
the distribution even though a split chord can change the sampled track.

- `SceneBoundary.visits` converts mm to Å, sorts by entry distance and
  retains each occurrence index. `entered` excludes initial misses.
  `advance` uses the gap and the current kinetic energy before the core
  records the material start time. The core carries subsequent intervals
  across crossings and retraces after a change of direction.
- Two unequal-width boxes touch at $z=0.5$ mm. From $z=0.053$ mm along
  positive $z$, the first chord is 4,470,000 Å. Subtracting each centre
  before clipping gave a second entry one binary64 step inside the first
  box. Using the [shared plane](assembly-photon-flights.md#geometric-conditions)
  gives zero intervening flight time. The regression checks both directions
  from two distances and keeps a positive gap when the backing centre
  advances one binary64 step from 0.75 mm.
- `make_cpu_transport_core` uses the occurrence index for material tables,
  limits the step at the chord end, and stores the same index with the
  segment. Its signed `dEds` equals $-S_i$. The midpoint model estimates
  stopping at the predicted midpoint and evaluates inverse speed at the
  mean endpoint energy. The elastic depth decrement is $\ell/\lambda_i$
  for mean free path $\lambda_i$ frozen over the step. A numerical substep
  retains the residual depth, while an internal crossing starts a new flight.
- A direct boundary check supplied the two intervals above in reverse
  order, with gap energies $m_ec^2$ and $m_ec^2/2$. The selected indices
  were 1 then 0, with entry positions 2 and 9 Å. The accumulated vacuum
  clock agreed with $(4/\sqrt{3}+12/\sqrt{5})$ Å to relative tolerance
  $10^{-14}$ for double precision roundoff. A parallel miss was excluded.

**Verdict.** The prepared primary flight matches the derivation for
resolved disjoint intervals. This checks how the core uses the intervals.
It does not validate mesh intersection algorithms or the stopping tables.
