# Signed corrections for isolated joint photon fields

Start with the [transported-current field](dtr-transported-current.md).
For a given energy, ray and history let $T$ be the per-crossing planar
transition field. For selected reciprocal row $g$, write
$\Delta_g=F_g-F_0$ where $F_g$ is the coupled transported-current field and
$F_0$ is the uncoupled transported-current field with CBS switched off.
Project all fields onto the same outgoing vacuum mode. The uncoupled output
is independent of the spectator harmonic because the two Maxwell blocks
decouple when the nonzero Fourier harmonics are removed.

For a history, each pair solve contributes a signed change to the same
planar baseline,

$$
C_g=\|T+\Delta_g\|^2-\|T\|^2
=2\operatorname{Re}(T^*\cdot\Delta_g)+\|\Delta_g\|^2.
$$

Store one copy of the planar TR spectrum and score each distinct selected
row once. The independent power estimate is $\|T\|^2+\sum_g C_g$ before
the per-history projection to nonnegative power. The common normalization
$E n_z^2/(16\pi^4)$ and the mean over incident histories give photons per eV
per sr per incident electron. Zero coupling and zero CBS potential recover
planar TR. One selected row recovers its original joint power, with its
interference sign intact.

In the hypothetical coherent sum of the independent fields, the omitted
term and a sharp phase-independent upper bound obey

$$
\left|2\operatorname{Re}\sum_{g<h}\Delta_g^*\cdot\Delta_h\right|
\leq 2\sum_{g<h}\|\Delta_g\|\,\|\Delta_h\|.
$$

This bound follows from the triangle and Cauchy–Schwarz inequalities. It
quantifies only interference of the computed corrections. It cannot bound
changes to those fields from solving coupled multi-wave propagation. The
independent estimate can fall below zero for destructive corrections.
Projecting it onto nonnegative power per history cannot increase its
distance from the squared coherent sum and preserves whole-history block
additivity. The signed line correction may still be negative.

The coherent companion uses the existing distinct-pair quadratic estimator
$Q=(1-s)\sum_a\|F_a\|^2+s\|\sum_a F_a\|^2$, divided by the number of
incident trials. The same expansion applies to each quadratic term. The
triangle bound for its cross terms is the sum of the two corresponding
bounds weighted by $\lvert1-s\rvert$ and $\lvert s\rvert$. This estimator
can be unresolved when the distinct-pair term amplifies sampling noise.
The line slot is the sum of $Q(T+\Delta_g)-Q(T)$ over the selected
rows under this same convention. Pure coherent TR cancels from that
difference. The scalar TR component remains the per-history baseline.

## Independent check

The fresh-context verifier derived the signed correction and the pairwise
bound from the transported-current field. A two-history probe reproduced
the projected history correction to $1.1\times10^{-16}$ and the coherent
signed correction to $2.4\times10^{-15}$, with one bare solve in each
route. The zero-drive benchmark checks that the coherent correction
vanishes while the stored history TR remains nonzero.
