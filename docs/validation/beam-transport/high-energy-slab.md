# High-energy primary electron slab reference

Validation: `high-energy-slab`. **Rederived** for the frozen-rate sampling
scheme. This FP64 CPU reference tests how the individual models fit together.
It provides no Geant4 accuracy claim and leaves production limits unchanged.

## Geometry and sources

A pencil beam enters at the centre of a 1 cm square face at normal
incidence. TestEm5 targets are 1 mm Si or 100 µm W. The reference follows
only the primary electron down to 10 keV and records photons from 1 keV.
It omits straggling, atomic-electron angular deflection, recoil energy,
boundary radiation and transport of secondaries.

The silicon number density follows the benchmark catalog convention.
The stopping decks use 2.329 and 19.3 g/cm³ with mean excitation energies
173 and 727 eV respectively. The radiation lengths are 9.370 and 0.3504 cm
for [Si](https://pdg.lbl.gov/2024/AtomicNuclearProperties/HTML/silicon_Si.html)
and [W](https://pdg.lbl.gov/2024/AtomicNuclearProperties/HTML/tungsten_W.html).

The released ELSEPA table and [refined panels](high-energy-elastic.md)
above 100 MeV share the union of both angular grids. Inserting points
on a straight line preserves its integral and first moment. Generate at
least ten incident-energy intervals per decade above the switch.
Use the existing ELSEPA quantile interpolation and log-log rates.
Collision stopping uses log-log interpolation of extended SBETHE.
Use BremsLib through 100 MeV inclusive and the
[experimental host partition](../../physics/radiation-physics/hard-bremsstrahlung-events.md#experimental-high-energy-partition)
above it, including bulk suppression and opt-in angular transfer.

## Independent derivation

For number density $n$ in atoms per cubic angstrom and cross sections
in cm² per atom, $a=10^{16}n$ converts the event rate to inverse angstroms.
The independent reviewer derived the competing exponential clocks before
inspecting the implementation. With a soft first moment $S_s$ in eV cm²
and collision stopping in eV per angstrom,

$$
S=S_{\rm coll}+aS_s,\qquad h=a\sigma_h,\qquad r=a\sigma_{\rm el}.
$$

Freeze $S$ and $h$ at kinetic energy $T$ until the first emission, exit,
or continuous loss limit. For uniform $U$ the hard distance is
$-\log U/h$, infinite at zero hazard. Refresh $r$ at the beginning of
each elastic flight and draw its distance independently. For constant
rates the survival is $\exp[-(r+h)d]$. Conditional on elastic flights
$d_i$, the hard survival is $\exp[-h\sum_i d_i]$. Keep the same hard
clock across elastic collisions.

For each Cartesian coordinate $x$ with nonzero direction cosine $v$,
the distance to the plane ahead at $b$ is $(b-x)/v$. The first face,
next collision and loss limit compete. With $T_b$ the next lower source
boundary or electron stop and $f=0.005$, the loss limit is

$$
d_{\max}=\min(fT,T-T_b)/S.
$$

Advance by $d$, losing $Sd$. Restart at a loss limit by memorylessness.
Sample an elastic angle or hard photon at the updated kinetic energy.
An emission subtracts the photon energy and keeps the primary direction.
In the infinitesimal step limit $h\langle k\rangle=a S_h$ accounts
for the hard first moment once. For a straight track without hard events
and constant loss, the exit energy is $T_0-SL$. For every history,

$$
T_0=T_{\rm terminal}+\sum_i S_i d_i+\sum_j k_j.
$$

Include the residual kinetic energy in this identity even at cutoff.
The benchmark records zero escape energy for stopped primaries.

## Checks and remaining uncertainty

`tests/montecarlo/transport/test_high_energy_slab.py` brackets the analytic
first hard distance for a constant scaled spectrum, compares that distance
with and without competing elastic events, checks side escape, reflection,
cutoff and the 100 MeV handoff, and sums the track histogram in µm.
Fixed seed 440 makes the clock test reproducible. With external tables
enabled, seed 443 exercises emission for Si and W at 300 MeV, 1 and
10 GeV. The energy tolerance of 0.0001 eV allows rounding across steps
at 10 GeV. These are history checks. Quantifying finite-step bias,
elastic interpolation error and agreement with TestEm5 requires
statistical comparisons.
