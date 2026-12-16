# Shell collisions across material visits

This CPU reference follows one electron along a straight unit ray to its
first collision, energy limit or supplied distance. It uses prepared shell
tables, an elastic rate supplied by the caller and deterministic midpoint
stopping. The [shell transport derivation](shell-soft-hard-transport.md)
and [secondary energy balance](shell-secondary-transport.md) supply the
single-material laws. Independent checks in both records cover this
extension.

## Material distance and elapsed time

Let $[a_j,b_j)$ be the ordered disjoint visits to material regions $r_j$
in Å. Remove empty columns and declared voids, then merge exactly touching
pieces of the same region. For a point at ray distance $s$, the traversed
length in visit $j$ is

$$
\ell_j(s)=\max(0,\min(s,b_j)-a_j).
$$

For each independent process $p$ (elastic or hard inelastic), the survival
probability through one visit is $\exp(-\mu_{p,j}\ell_j)$ at frozen rate
$\mu_{p,j}$ in inverse Å. Multiplying survival probabilities gives remaining
dimensionless depth

$$
\tau_p(s) = \tau_p(0)-\sum_j \mu_{p,j}\ell_j(s).
$$

At a visit start, evaluate rates at the current energy. A positive rate
proposes a distance $\tau_p/\mu_{p,j}$. A zero rate offers no event. The
reference carries both depths across gaps without a new random draw.
The legacy flat core can redraw at a layer boundary. Exponential
memorylessness permits that choice in distribution, but identical random
streams across multiple layers cannot be inferred from first-event parity.

Elastic wins a tie with a hard collision. A collision exactly at a visit
end belongs to the incoming material. A coincident energy cutoff takes
priority over the collision. If only a geometric crossing and the cutoff
coincide, return the crossing at cutoff energy. A numerical energy cap
shortens an otherwise continuing step only when strictly closer.

For positive soft stopping $S$ in keV/Å, the midpoint update over material
length $l$ is $E'=E-l S(E-lS(E)/2)$. The cutoff estimate uses
$(E-E_c)/S((E+E_c)/2)$. A numerical cap bounds the start-rate prediction
by a fraction of $E$. In units of Å the clock advances by
$l/\beta((E+E')/2)$ in material and $g/\beta(E')$ over a following gap
of length $g$. Empty space consumes neither kinetic energy nor optical
depth. A finite horizon is a continuation point. A split inside material
can change the midpoint quadrature and the next start-energy rate.

## Collision and birth

The parent hard stream supplies channel, transfer, recoil and azimuth
draws. The caller retains its counter and the ordinal of every hard event,
including those below the launch threshold. At a collision distance $s$,
the daughter starts at $\mathbf x_0+s\hat{\mathbf d}$ with the parent's
clock and bunch offset. Its lineage key uses the parent's key, shell
process and ordinal. The outgoing direction determines the next material
at a shared face. No displacement is added.

For transfer $W$, reserve binding $B$ according to the selected shell.
Launch kinetic energy $K=W-B$ only when strictly above threshold. Otherwise
deposit $K$ locally. An absorbed primary deposits its remaining $E'-W$
even if a daughter launches. Thus the incident energy equals soft loss
plus outgoing parent energy, daughter kinetic energy, local deposit and
reserved binding.

## Evidence and limits

The analytic tests use constant synthetic rates. They cover a periodic
gap, a reversed ray through a tilted plate and slab, coincident events,
vacuum continuation, and a secondary crossing a gap into another region.
The seeded silicon comparison uses 32 primary keys at 20 keV, seed 2112,
a 10 keV cutoff, 50 eV hard split and screened Rutherford scattering.
It checks the first event against the exact per-electron CPU core.
The relative tolerance of $10^{-13}$ allows binary64 interpolation and
algebraically equivalent elastic-rate evaluation.

Independent re-derivation from the shell laws above agreed with the
material-only survival product, the clock integral and the split $K=W-B$.
For a separate numerical check, start at 16 keV with clock zero and
elastic and hard depths 3 and 0.75. Use visits $[1,3)$ and $[6,10)$ Å,
elastic rates 0.25 and 0.5 per Å, hard rates 0.125 and 0.25 per Å and
stopping powers 0.125 and 0.25 keV/Å. The cutoff is 1 keV and the
fractional step cap is 0.05. Both calculations place the hard event at
8 Å with 15.25 keV, elastic depth 1.5 and hard depth zero. Summing
$\ell(E+m)/\sqrt{E(E+2m)}$ for the four successive path lengths
1, 2, 3 and 2 Å at energies 16, 15.875, 15.75 and 15.5 keV with
$m=510.99895$ keV gives 32.96286244575308 Å. The computed clock
differs by one binary64 spacing.

The reference omits straggling, mixed
elastic transport, radiation and positrons. No
production backend or full-history equivalence is claimed.

## Assembly flight

The internal CPU adapter `advance_assembly` takes the disjoint occurrences
from [prepared photon geometry](assembly-photon-flights.md). The caller must
supply shell tables from the same catalog in occurrence order. The adapter
checks material keys, converts mm to Å and orders and clips all forward
visits to the requested horizon. A repeated visit keeps its occurrence
index. The flight law above then applies without drawing new depths.

In `test_shell_assembly_reentry_and_mesh_collision`, a ray from $x=-4$ mm
crosses silicon on $[-3,-1]$ and $[1,3]$ mm. The initial hard depth of
4.5 falls to 0.5 at a synthetic rate of one per mm. An aluminum
tetrahedron starts at $x=4$ mm and doubles that rate, so the collision
occurs after 8.25 mm of travel. Stopping powers of 0.125 and 0.25 keV/mm
leave $16-4(0.125)-0.25(0.25)=15.4375$ keV. Splitting the flight in the
hole preserves the collision position and clock. These artificial rates
test the adapter independently of the accuracy of material data.

## Electron cascades in a bounded assembly

The internal CPU reference `_shell_cascade.cascade` follows one primary
and processes shell daughters in birth order. PENELOPE-2024 §4.2 gives
exponential survival in optical depth. Conditional on survival through
depth $a$, the chance of surviving another $b$ is
$e^{-(a+b)}/e^{-a}=e^{-b}$. After a real collision the surviving parent
can therefore draw fresh depths for both processes. A numerical energy
cap retains both residuals. The primary stream supplies the elastic
depth and two angular draws for a caller-supplied elastic law. The hard
stream supplies its depth and four collision draws. Every hard event
advances the ordinal, including those without a launched daughter.

Daughters use their launch threshold as transport cutoff. This threshold
must cover the hard split and can differ from the primary cutoff. Each
daughter starts at its parent's collision clock and position. Retracing
the outgoing ray gives the last forward material exit. With no forward
visit the remaining kinetic energy escapes immediately. A step limit
aborts the entire history.

Summing the collision balances cancels every launched kinetic energy
against the corresponding daughter's initial energy. In keV this leaves

$$
E_0 = \sum_i (D_i + B_i + E_{\mathrm{escape},i}),
$$

where $D_i$ includes continuous losses, unlaunched kinetic energy and
stopped residuals. Endpoint rows can span several visits and cannot
assign that aggregate loss to an individual volume.

The seeded mesh test (2112) suppresses hard events in silicon, then
tracks a 100 eV daughter in aluminum to its 90 eV cutoff. The reversal
test forces backscatter after 3 mm in a synthetic aluminium model. Crossing the bore twice
costs no energy, so the final energy is $16-6(0.125)=15.25$ keV.

### Sheared frame backscatter

In local mm a shear $x'=x+y/2$ preserves the two arms along $y=z=0$.
The electron starts at $x'=-4$, reverses at $2$ and escapes at $-3$.
Its clock accumulates $10^7\sum_j d_j/\beta(E_j)$ Å over lengths
$(1,2,2,1,1,2,2)$ mm. Use the midpoint energy in material and the
unchanged energy in each gap. Independent calculation gives
$454503735.499$ Å to the digits shown. A hard photon directed along
positive $x'$ from $-2$ mm sees 3 mm of material. At the outgoing
inner wall at $-1$ mm the upstream arm owns the event and only the
far arm contributes 2 mm.

With the frame displaced from a second plate, the internal nonradiative
electron stage preserves six weighted 7500 eV histories under input
reversal. The largest absolute energy residual is below $10^{-12}$ eV.
This check uses synthetic shell rates and stopping. It does not cover
radiative return or positrons in a concave mesh.
