# Forward-cone downstream slab escape

Validation id `forward-cone-downstream-slab`. This independent derivation was
written before inspecting the slab implementation. The quantity is the
uncollided escape yield $D$ of the forward-cone BremsLib benchmark for a
straight row in a homogeneous rectangular box. It uses the source cone's
BremsLib differential cross section, the general escape calculation's
Beer–Lambert factor, and the lin-lin EPDL2025 removal coefficient.
[Source cone](forward-cone-relative-source.md),
[general escape](forward-cone-relative-escape.md),
[EPDL2025 removal](narrow-beam-total-attenuation.md).

## Downstream face certificate

Let $+\hat{\mathbf z}$ be the cone axis and the normal of the downstream box
face at $z=z_+$. Write $c=\hat{\mathbf u}\cdot\hat{\mathbf z}$ for a photon
direction's lab polar cosine. A cone of half-angle $\alpha$ has
$c\in[a,1]$, where $a=\cos\alpha>0$. Its solid-angle element in lab polar
coordinates is $d\Omega=dc\,d\varphi$ with $c$ integrated from $a$ to $1$.

At fractional track position $s\in[0,1]$ the depth to the downstream face is
$d(s)=z_+-z(s)$. The ray reaches that face after a distance $d(s)/c$.
Its transverse motion up to that point is bounded by
$d(s)\sqrt{1-c^2}/c\le d(s)\tan\alpha$. For both transverse coordinates,
require that the clearance to each side face be at least $d(s)\tan\alpha$.
The difference of clearance and this bound is affine on the row, so checking
both endpoints suffices. The endpoints must also be in the box. Convexity
keeps the ray between its origin and downstream intersection inside the
box. A tie at a box edge gives the same escape distance to either face.
An implementation can require strict clearance for a conservative test.

The survival at energy $k$ for uniform emission along the row is then

$$
\bar S(c,k)=\int_0^1\exp\!\left(-\frac{\mu(k)d(s)}{c}\right)ds.
$$

An endpoint maximum $d_{\max}$ bounds the depth of the whole row. If the
energy range admits an upper bound $\mu_{\max}$, the guard
$d_{\max}\mu_{\max}\le3$ bounds every normal optical depth
$\tau=\mu(k)d(s)$. Depth is in Å and $\mu$ is in Å$^{-1}$.

For each element and channel, retain the tabulated ordinates in the scoring
energy window and those immediately enclosing the window. A linear panel
lies between its endpoint ordinates. At an edge, include the two one-sided
ordinates when the interval touches the discontinuity, even if the evaluator
returns only the right-hand value exactly at the edge. A threshold branch
returning zero is bounded by the same nonnegative maximum. Thus for atomic
number densities $n_Z\ge0$ in Å$^{-3}$ and per-atom cross sections in Å$^2$,

$$
\mu_{\max}=\sum_Z n_Z\sum_i\max_{j\in\mathcal J_{Zi}}\sigma_{Zi,j}
\ \ge\ \mu(k)=\sum_Z n_Z\sum_i\sigma_{Zi}(k).
$$

Here $\mathcal J_{Zi}$ is the retained knot set, with an empty or unsupported
channel subject to the same coverage rules as the attenuation evaluator.
The channel maxima can occur at different energies. Their sum is still a
bound because each density and channel cross section is nonnegative.

## Interpolation and accepted-arc weights

Set $m=(1+a)/2$, $h=(1-a)/2$, and $x=(c-m)/h$. For $h>0$, use the five
roots $x_j=\cos((2j+1)\pi/10)$ of the fifth Chebyshev polynomial,
$j=0,\ldots,4$. Write $\ell_j(x)$ for their degree-four Lagrange cardinal
polynomials and $c_j=m+h x_j$. A zero-width cone has zero solid angle.
The interpolant of $f_\tau(c)=\exp(-\tau/c)$ is

$$
p_\tau(c)=\sum_{j=0}^4\ell_j(x)f_\tau(c_j).
$$

The depth average is linear, so interpolating the depth-averaged nodal
values gives $\sum_j\ell_j(x)\bar S(c_j,k)$.

Let $\theta$ and $\phi$ be photon polar angle and azimuth about the electron
tangent, with the azimuth origin toward the cone axis, and let $\beta$ be
the tilt of the tangent from that axis. Using the source cone's coordinates,

$$
c=A+B\cos\phi,\qquad A=\cos\beta\cos\theta,\qquad B=\sin\beta\sin\theta.
$$

For $B>0$, accepted azimuths obey $|\phi|\le\phi_0$ with
$\phi_0=\arccos\operatorname{clip}((a-A)/B,-1,1)$. For $B=0$ the ring
is full if $A\ge a$ and otherwise empty. Define
$Q_n=\int_{-\phi_0}^{\phi_0}\cos^n\phi\,d\phi$ for $0\le n\le4$.
Differentiating $\sin\phi\cos^{n-1}\phi$ and integrating gives

$$
Q_0=2\phi_0,\qquad Q_1=2\sin\phi_0,\qquad
Q_n=\frac{2\sin\phi_0\cos^{n-1}\phi_0}{n}+\frac{n-1}{n}Q_{n-2}
\quad(n\ge2).
$$

On the arc $x=U+V\cos\phi$ with $U=(A-m)/h$ and $V=B/h$. Its $n$th
moment is $\sum_{p=0}^n\binom np U^{n-p}V^pQ_p$. The zero-length arc
has all moments zero. For a full ring the odd $Q_p$ vanish. The cardinal
arc integral follows by contracting these moments with the polynomial
coefficients of $\ell_j$.

Write the angular table interpolant as $\sigma(k,\theta)=\sum_b\sigma_b(k)h_b(\theta)$,
where $h_b$ are the table-knot hat functions. Rotation into the electron frame
gives $d\Omega=\sin\theta\,d\theta\,d\phi$. Therefore the angular integral
for each row, element and energy is approximated by

$$
D(k)\simeq\sum_{b,j}\sigma_b(k)W_{bj}\bar S(c_j,k),\qquad
W_{bj}=\int_0^\pi h_b(\theta)\sin\theta\,d\theta
\int_{-\phi_0(\theta)}^{\phi_0(\theta)}\ell_j(x)\,d\phi.
$$

The inner integral is polynomial and the outer integral uses the source
cone's angular panels at table knots and tangencies. The angular weights
are in sr and the cross sections in cm$^2$ eV$^{-1}$ sr$^{-1}$.
Multiplying by the row's column density $10^{16}n_Z L$ in cm$^{-2}$
gives photons per eV, before the shared photon-energy integration.

## Error bound and limiting cases

The product of the five interpolation node factors is
$\prod_j(c-c_j)=h^5T_5(x)/16$, since $T_5$ has leading coefficient $16$.
For any real $y\in[a,1]$, the circle of radius $r<a$ about $y$ is contained
in $\operatorname{Re}(z)>0$. There $\operatorname{Re}(1/z)>0$, so
$|\exp(-\tau/z)|\le1$ for $\tau\ge0$. Cauchy's derivative estimate gives
$|f_\tau^{(5)}(y)|/5!\le r^{-5}$. Letting $r$ tend to $a$ in the
Lagrange remainder and using $|T_5(x)|\le1$ yields

$$
\lvert f_\tau(c)-p_\tau(c)\rvert\le\frac{1}{16}\left(\frac{h}{a}\right)^5.
$$

At $\alpha\le30^\circ$ the bound is $1.731\times10^{-7}$. For
$0\le\tau\le3$ the exact survival is at least
$\exp(-3/\cos30^\circ)>0.0313$, so the polynomial is positive and
its relative error is bounded by $5.529\times10^{-6}$.
Depth averaging preserves both bounds. A nonnegative DDCS and positive
quadrature preserve the relative bound for the attenuation interpolation
at fixed polar and energy quadratures in exact arithmetic. The bound
excludes angular and energy quadrature errors and floating-point roundoff.

For the transparent limit, $\mu=0$ gives $\bar S=1$ at all nodes.
The identity $\sum_j\ell_j=1$ gives $D=C$ with the common source quadrature.
At constant depth the segment factor is $\exp(-\mu d/c)$. On a row on
the exit plane it is one. For $\beta=0$, each accepted ring has a single
value of $c=\cos\theta$ at every azimuth, so the inner integral reduces to
$2\pi\ell_j((c-m)/h)$.

## Implementation comparison

| Term | Implementation | Result |
| --- | --- | --- |
| Endpoint clearance and optical depth | `_downstream_depths` checks both endpoints against the slab planes and, for a finite footprint, compares each clearance to $d\tan\alpha$ with a $10^{-5}$ Å inward margin. It also requires the cone axis to be $+\hat{\mathbf z}$ and admits $15^\circ\le\alpha\le30^\circ$. | Matches. The lower angle cutoff restricts cancellation when expanding powers of the mapped cosine. |
| Attenuation upper bound | `_max_slab_mu` brackets the closed window using left and right searches, with one enclosing knot added on each side where available. It sums per-channel maxima with atomic density weights. | Matches. All 500 packaged channels have nonnegative ordinates and terminate at the upper supported energy, so the bound need only cover interpolation and the zero branch below threshold. |
| Lab-cosine nodes and arc weights | `_cosine_rule` builds the five roots and cardinal coefficients. `_lab_cosine_moments` computes $Q_n/(2\phi_0)$, then expands the mapped powers binomially. `_slab_basis` multiplies by the source-cone quadrature's accepted-arc measure and the two neighboring hat functions. | Matches. The normalized arc mean is used with a measure that already includes the full arc width. |
| One affine piece at each cosine node | `slab_arc_geometry` supplies both depths divided by each cosine, a full-row fraction and unit azimuth weight. | Matches. The arc average is in the angular basis, so the path calculation contributes no additional arc factor. |
| Energy window and tile dispatch | `replay_cone_spectrum` passes the outer panel edges in eV. Each row-clipped rule draws from the same panels. `_relative_tiles` selects the five cardinal columns in node order for a certified tile and passes that order into both the shared and row-clipped survival reductions. | Matches. An uncertified tile uses the general escape rule. |

The checked source owners are
{source}`src/pyrite/perf/_escape_slab.py::_downstream_depths`,
{source}`src/pyrite/perf/_escape_slab.py::_max_slab_mu`,
{source}`src/pyrite/perf/_escape_slab.py::_slab_basis` and
{source}`src/pyrite/perf/_escape_slab.py::slab_arc_geometry`.

## Numerical checks

- For three rows in a finite box, a direct six-face intersection calculation
  at 1,000 sampled emission positions and directions per row gave the same
  escape distance as $d/c$. Moving one row to cross a side-exit region, or
  raising the attenuation bound beyond the optical guard, rejected the tile.
- For an isotropic DDCS, independent adaptive quadrature of
  $2\pi\int_a^1\bar S(c)\,dc$ agreed with the order-24 angular basis and
  segment factor within $2.22\times10^{-9}$ relative over half-angles
  $15^\circ$, $22.5^\circ$ and $30^\circ$, nine tilts from $0$ to $\pi$ and
  four endpoint-depth pairs including transparent, varying depth and constant
  depth cases with maximum normal optical depth $3$. This comparison includes
  the shared polar quadrature and floating-point error.
- For a Si/W mixture, sampling 2,001 energies in each of 25 windows,
  including windows around EPDL photoelectric edges, gave a largest ratio
  of sampled attenuation to the bound of $0.999872$.
- A six-row finite-box CPU replay with synthetic W BremsLib data and one row
  per tile selected the slab rule for one row and the general rule for the
  other five. With both shared and row-clipped photon panels, differences
  against the general rule at survival order 8 were within $8.05\times10^{-8}$
  relative for photon counts and $7.17\times10^{-8}$ for energy sums.

## Verdict

`rederived`. The geometry, attenuation bound, and interpolation contraction
agree with the implementation. The unit, limiting-case, sign and
normalization filters pass. Numerical comparisons ran on CPU. The packed
CUDA path was checked by tracing its column order and segment-mean inputs.
