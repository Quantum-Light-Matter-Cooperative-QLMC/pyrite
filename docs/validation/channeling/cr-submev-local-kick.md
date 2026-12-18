# First variation for a local nuclear scattering rate

Claim `cr-submev-local-kick` applies the Lindblad (1976) dissipator
to the [matched film](cr-submev-single-kick.md) of Schulz et al.,
Eq. 14, with a hypothetical rate proportional to the smeared nuclear
density. The [angular measure](cr-submev-weighted-kick.md) supplies
the optical depth for uniform illumination.

## Independent derivation

Write the density as a sum of harmonics $n_j\exp(ijgx)$ in Å⁻³,
with $n_{-j}=n_j^*$ and $n_0>0$. In plane waves indexed from
$-N$ to $N$, integration over one period gives the dimensionless
local rate and its jump amplitude

$$
R_{ab}=n_{a-b}/n_0,\qquad D=R^{1/2}.
$$

A nonnegative density gives a nonnegative quadratic form, since
it weights the squared wavefunction. Take the positive square root
after projection so that $D^\dagger D=R$ even at the order cutoff.

At fractional depth $t$, stack the incident amplitude $u$ and the
already emitted amplitude $v$ into $h=(u,v)$. Let $T_q(t)$ propagate
both components through the remaining film and apply the exit face
subtraction for carrier shift $q=(d_x,d_y)$ in Å⁻¹. It includes all
later emission from $u$. Write $A=T_0 h$ for the unperturbed exit
amplitude, $P_0=A^\dagger A>0$ and $[M]=\operatorname{diag}(M,M)$.

For an infinitesimal uniform optical depth $ds$, the event sends
$h$ to $\sqrt{ds}[D]h$ in the shifted basis. The no-event map is
$I-ds[R]/2$ in the original basis, fixing the sum of probabilities
through first order. Squaring the two exit amplitudes separately and
differentiating gives the fractional power response and the incident
rate relative to uniform illumination,

$$
C(q)=\frac{1}{P_0}\int_0^1
\left(\|T_q[D]h\|^2-\operatorname{Re}(A^\dagger T_0[R]h)\right)dt,
\qquad
\bar r=\int_0^1 u^\dagger R u\,dt .
$$

The two halves of the anticommutator combine into one real part.
A scalar loss proportional to $\bar r$ would discard interference.
Both outputs are dimensionless. Uniform density gives $\bar r=1$
and the conditional power ratio minus one, hence zero at zero shift.
With structured density even zero shift can mix orders. For a free
wave in vacuum $P_0=0$ and only the unnormalized variation is defined.

## Comparison with the check

In `checks/channeling_submev_scattering.py`, `density_jump` puts the
positive harmonics in the first column and takes the Hermitian
spectral root. It treats negative eigenvalues down to $-10^{-12}$
as roundoff on the normalized scale and rejects larger violations.
In `local_response`, row storage requires the transpose of the
jump matrix. Applying it twice gives the loss insertion. The
unshifted exit amplitude is conjugated in the interference term.
The trapezoid spacing cancels between the two power integrals and
remains explicit for the mean rate.

For an independent numerical check take $N=1$, $n_1/n_0=0.3i$,
$n_2=0$, no potential and central incident order. The adjacent
orders couple to the centre through one normalized combination with
coupling magnitude $0.3\sqrt{2}$. Taking the square root of this
two-state matrix gives equal side probabilities
$p=(1-\sqrt{0.82})/4$ and central probability $1-2p$. The lower
adjacent entry of $D$ is $i\sqrt p$, matching $0.15367294i$ in
the check. The loss overlaps only the central order, giving $P_0$.

Use $g=3$, $k=0.8$ in Å⁻¹, relative permittivity $0.82+0.12i$
and $\theta=0.31$ rad in the 500 keV, 70 eV photon, 100 nm film.
I matched the tangential fields at the two faces and integrated
each scalar plane wave by its exponential antiderivative on each
side of the event. With zero potential an outgoing order $j$
amounts to a single shift $(d_x+jg,d_y)$. Averaging those powers
with the three probabilities above and nine equally spaced depth
nodes (trapezoid rule) gave the following fractional variations.

| Shift (Å⁻¹) | Scalar calculation | `local_response` |
| --- | ---: | ---: |
| (0, 0) | −0.00004124220939 | −0.00004124221145 |
| (2.3, −8.4) | −0.01745769763 | −0.01745769766 |

The mean rate was unity within $3\times10^{-16}$. The differences
in response are below $2.4\times10^{-11}$ absolute, consistent with
subtracting longitudinal energies of order $10^6$ eV to form phases
over $1000$ Å. This comparison holds the depth grid fixed.

**Rederived.** This checks the first variation for the assumed local
rate. It establishes neither the microscopic scattering law nor an
absolute photon yield.
