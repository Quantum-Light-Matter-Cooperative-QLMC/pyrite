# Isolation of photon reflections in a perfect layer

The driven Maxwell calculation projects onto the outgoing harmonic and one
sideband, following [Caticha's two-wave boundary problem](https://doi.org/10.1103/PhysRevA.40.4322)
and the [projected Maxwell equations](../../physics/radiation-physics/diffracted-transition-radiation.md).
For vacuum wavenumber $k=E/(\hbar c)$ and vacuum unit ray $\hat{\mathbf n}$, the
squared dispersion residual of sideband $g$ is

$$
D_g(k)=\|\mathbf g\|^2+2k(\hat{\mathbf n}_\parallel\cdot\mathbf g_\parallel+
s\lvert n_z\rvert g_z),\qquad s\in\{-1,1\}.
$$

The two signs admit waves directed towards either slab face at the same
tangential momentum. A pair can approach Bragg on opposite branches. This
test compares selected Fourier harmonics, including weak and off-centre rows.

In the homogeneous crystal the background longitudinal root is
$k\sqrt{n_z^2+\epsilon-1}$. Substituting this root into the dispersion
residual cancels the common $k^2\epsilon$ term. The change from the vacuum
residual is bounded by $2k\lvert g_z\rvert\lvert\epsilon-1\rvert/\lvert n_z\rvert$,
using the difference of squares and the passive square-root branch. A grazing
or evanescent observed wave has no reliable propagating reference for this
screen.

In a layer of thickness $L$, the normalized lossless longitudinal integral
has envelope $\min(1,2/(L\lvert\Delta q_z\rvert))$. The width
$\delta q_z=2/L$ maps into a squared residual no larger than

$$
W_{L,g}=\delta q_z\left[
2\left(k\lvert n_z\rvert+\lvert g_z\rvert+
k\lvert\epsilon-1\rvert/\lvert n_z\rvert\right)+\delta q_z\right].
$$

The scalar transverse-wave coupling scale is $k^2\lvert\chi_g\rvert$. For
a pair $g,h$, the width for $g$ adds an allowance for the difference harmonic
$g-h$, since it couples the sidebands directly. For each harmonic use the
larger magnitude of its two Fourier directions. Add these coupling widths,
the slab width and the refraction allowance. Each term has units Å⁻².
The solver uses the maximum optical scales sampled on the scored energy
nodes and the largest scored wavenumber. Undefined optical scales or an
unresolved layer give an unknown decision.

For each scored ray and sign pair, minimize
$\max(\lvert D_g\rvert/W_g,\lvert D_h\rvert/W_h)$ over the full energy
interval. The minimum of this convex piecewise-linear function occurs at
a band endpoint, a zero or a crossing of the two absolute affine functions.
A narrow coincidence between output nodes therefore still fails the screen.
The minimum over the scored rays and branch signs must be at least
$(N-1)/0.05$ for every selected pair, where $N$ counts distinct rows.
This allocates a nominal five-percent amplitude budget among off-resonance
neighbors using the local inverse-detuning transfer and finite-slab
envelopes. Making the slab thinner widens the acceptance regions for each
harmonic and makes isolation harder to establish. At infinite thickness the
slab width vanishes, leaving the optical widths.

This is a screening tolerance for the projected photon problem. The nodal
optical envelope applies to the node-sampled spectrum. The intervening band
check extends the vacuum detuning across gaps with that envelope. The budget
does not cover unselected lattice harmonics, optical variations between
nodes, unsampled detector angles, a full multi-wave boundary solution or
differences in the charge-current drive. The [field accounting](photon-isolated-joint-field.md)
gives a separate bound for the omitted interference of the computed
correction fields.

## Independent check

The fresh-context verifier derived the residual, refractive shift and
finite-slab width from the transverse wave equation. For a normal ray,
$\mathbf g_1=(0,0,-2)$ Å⁻¹, $\mathbf g_2=(0,0,-3)$ Å⁻¹,
$k\in[0.8,1.7]$ Å⁻¹ and $L=10^6$ Å, the verifier used
$\lvert\epsilon-1\rvert=10^{-3}$ and coupling widths of $0.02$ and
$0.04$ Å⁻². The analytic minimum separation was $33.170790192112634$,
matching the implementation's $33.17079019211269$. Separate scalar queries
also agreed with the batched optical envelope for three Si rows on six
scored nodes around the Si K edge.
