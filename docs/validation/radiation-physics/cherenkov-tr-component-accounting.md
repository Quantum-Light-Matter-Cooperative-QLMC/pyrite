# Optical source ownership and energy screening

Validation: cherenkov-tr-component-accounting

## Coherent ownership

By [Chi et al., Eq. (2)](https://doi.org/10.1038/s41377-024-01712-x),
the reciprocal field projected onto a prescribed current is linear in
that current. Split a passage into exterior and interior legs. In one
outgoing mode their amplitudes give

$$
|A_{\rm ext}+A_{\rm int}|^2
=|A_{\rm ext}|^2+|A_{\rm int}|^2
+2\operatorname{Re}(A_{\rm ext}^* A_{\rm int}).
$$

An interface changes the reciprocal waves on both sides. Even below
the bulk Cherenkov threshold a uniform charge can radiate because the
endpoint primitives cease to cancel. A planar transition-radiation
solve of that same straight passage supplies the same outgoing solution
by uniqueness. Adding its intensity would double that limiting signal.
Recombining amplitudes would quadruple it for identical phases.
A change of sampling grid or a sum over histories cannot make the
shared contribution independent. The conservative policy excludes
standalone transition radiation throughout the case and requires
disjoint physical spectral support for other sources. Coupled radiative
stopping with unresolved spectral support also fails this condition.

## Passage budget

Integrate Poynting's theorem (Jackson, *Classical Electrodynamics*,
3rd ed., §6.7) over space and time. In a stationary passive system,
separate material work from the work of the prescribed current.
For a common frequency band, after consistent subtraction of the
charge's carried field, energy supplied by the current equals outgoing
flux plus energy retained or dissipated. For exact propagating vacuum
face energies $W_\pm$ and the remaining contribution $R$,

$$
W_{\rm supplied}=W_++W_-+R
\le \widehat W_+ + \widehat W_- + B = U,
\qquad
B\ge R+\sum_{\pm}|W_\pm-\widehat W_\pm|.
$$

The last condition suffices for numerical estimates $\widehat W_\pm$.
Use disjoint channels. Count guided energy once, whether retained or
escaping laterally. Even zero absorption leaves that channel open.
An internal production estimate and a detector projection describe
stages of the same radiation and supply no extra outward flux.

All terms are eV per passage. For study tolerances $f,g$, compare
$U\le f L_{\rm soft}$ and $E_{\max}\le g K_{\min}$ before averaging,
where $L_{\rm soft}$ is continuous loss, $E_{\max}$ the band ceiling
and $K_{\min}>0$ the minimum kinetic energy. Multiplication avoids
division by zero and permits zero bound at zero loss. These dimensionless
cuts screen energy and recoil scales. Poynting balance alone supplies
neither their values nor a proof of trajectory accuracy.

## Implementation comparison

`_require_joint_ownership` requires standalone transition radiation off
and uncoupled transport. Its closed intervals reject even a shared
endpoint with the joint band. The caller must provide all relevant
supports. The helper cannot detect omitted sources.

`_joint_energy_bound_eV` requires finite nonnegative face energies,
residual bound and soft loss, then tests the sum and the photon ceiling
with $f=0.01$ and $g=0.001$. For the policy fixture the sum is
$0.5+0.125+0.375=1$ eV against 100 eV loss, and 3 eV against
3000 eV kinetic energy reaches the recoil cut exactly. Both equalities
pass. At 2999 eV the recoil limit falls to 2.999 eV and fails.
A missing residual bound raises even if both face energies are known.

**Verdict.** Rederived for conditional accounting and source exclusion.
The fixture tests arithmetic. It supplies no physical residual estimate,
production integration evidence or calibration of the cuts.
