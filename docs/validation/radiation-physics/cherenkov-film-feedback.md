# In-band energy bound for a lossless film

Validation: cherenkov-film-feedback

For one prescribed forward electron passage, bound the outgoing energy in both
vacuum hemispheres and all guided channels. The homogeneous, isotropic,
nonmagnetic film has thickness $d>0$ and extends to infinity laterally.
Vacuum surrounds it. Throughout the band $0<E_-\le E\le E_+$, assume
a real index $1\le n(E)\le N$. Write $k=E/(\hbar c)$ and $k_\pm=E_\pm/(\hbar c)$.
The interior path has length $\ell$ and total transverse travel
$\ell_t=\int\lVert d\mathbf r_t\rVert$. On each straight vacuum leg $i$
let $\beta_i$ be speed in units of $c$ and $t_i$ the transverse component
magnitude of its unit tangent. Require $N\beta_i t_i<1$.

Poynting balance (Jackson, *Classical Electrodynamics*, 3rd ed., §6.7)
counts radiated energy once in the outgoing channels. Propagating vacuum
waves and confined modes have disjoint in-plane wave numbers. Each
channel contributes photon energy times its photon density. Bound the
coherent sum along the path **before** squaring. There is no absorption
or edge outcoupling in this calculation.

## Vacuum channels

The [reciprocal slab field](cherenkov-joint-slab-field.md) gives
$\alpha\lvert k I_j\rvert^2/(4\pi^2)$ per steradian per unit photon
energy for polarization $j$. For transverse direction cosine $u<1$ set
$w=\sqrt{1-u^2}$ and $q=\sqrt{n^2-u^2}$. Write $r$ for the internal
reflection coefficient and $b$ for the tangential incident field.
The sum of absolute internal tangential amplitudes is bounded by

$$
\frac{b(1-r)(1+\lvert r\rvert)}{\lvert1-r^2e^{2ikqd}\rvert}
\le b\max(1,Y_0/Y_1),
$$

since $r=(Y_1-Y_0)/(Y_1+Y_0)$ for positive vacuum and film admittances.
For TE this gives $\max(1,w/q)=1$. For TM multiply by the full vector
length $n/q$ per unit tangential amplitude. With $b=w$ and
$Y_0/Y_1=q/(wn^2)$ the result is $\max(nw/q,1/n)\le1$ since
$q^2-n^2w^2=(n^2-1)u^2\ge0$. This bound extends to grazing by a limit.

For either face, equal exterior impedances and flux conservation bound
each reflected and transmitted electric amplitude by one. The incident
and reflected waves share one leg. The transmitted wave occupies the other.
Each vacuum primitive in $kI_j$ has phase denominator at least
$1/\beta_i-1$. Set $p_{i,s}=t_i$, $p_{i,p}=1$, $\ell_s=\ell_t$,
$\ell_p=\ell$ and $C_{i,j}=p_{i,j}/(1/\beta_i-1)$. For incidence on
leg $a$ with opposite leg $b$ the amplitude ceiling is

$$
F_{a,j}=k_+\ell_j+2C_{a,j}+C_{b,j}.
$$

The full hemisphere contributes at most $\alpha F_{a,j}^2/(2\pi)$
per unit photon energy.

## Guided channels

The [guided projection](cherenkov-guided-spectrum.md) gives
$\alpha\langle\lvert kL_m\rvert^2\rangle_\phi/(kI_m)$ per branch
per unit photon energy, with a full azimuthal **mean**. Each polarization
has at most $M=\lceil k_+d\sqrt{N^2-1}/\pi\rceil$ branches by strict
cutoff. For transverse core wave number $h$ the dispersion equation
gives $0<hd-m\pi<\pi$. Thus $(-1)^m\sin(hd)>0$ and the positive
tail norm may be dropped, leaving $I_m\ge w_jd/2$ with $w_s=1$ and
$w_p=1/n^2$.

For TE the scalar profile has modulus at most one, and only transverse
travel contributes. For TM the interior field has norm at most
$\sqrt{h^2+B^2}/(kn^2)=1/n$ for in-plane wave number $k<B<nk$.
In the exterior its longitudinal and transverse components are bounded
by $N$ and $\sqrt{N^2-1}$ respectively. The decay part of the tail
denominator only increases its modulus. The phase part divided by $k$
is at least $D_i=1/\beta_i-Nt_i>0$, regardless of azimuth or leg.
Consequently $k\lvert L_m\rvert$ is bounded by

$$
G_s=k_+\ell_t+\sum_i\frac{t_i}{D_i},\qquad
G_p=k_+\ell+\sum_i\frac{N+t_i\sqrt{N^2-1}}{D_i}.
$$

Combining the channels gives one possible uniform ceiling

$$
U\le (E_+-E_-)\alpha
\left[
\frac{1}{2\pi}\sum_{a,j}F_{a,j}^2
+\frac{2M}{k_-d}(G_s^2+N^2G_p^2)
\right].
$$

With lengths in mm and $\hbar c$ in eV mm the bracket is dimensionless.
The ceiling vanishes with bandwidth at fixed positive lower energy.
A normal straight path has no TE coupling, and $N=1$ leaves no guided
channels. Dropping phase cancellation can leave a positive vacuum bound
even for uniform motion in vacuum.

## Comparison with the implementation

The code uses tighter bounds on the overlaps and a simpler bound on
the mode count. To compare the two expressions, keep $k$ at the running
energy instead of replacing it by $k_+$.

**Vacuum.** The two polarizations can be bounded together. At each path
element, the TE projection uses the component normal to the plane of
incidence. Both TM waves use only the component in that plane. By the
unit internal field bounds derived above, the Euclidean norm of the two
projections is at most the length of the element. For one exterior wave
write its phase denominator as $1/\beta_i-x$ with $x$ the negative cosine
between the reciprocal wave vector and the tangent. The two unit polarizations span
the plane perpendicular to propagation. Reflection and transmission are
contractions on this pair. Thus each exterior vector primitive satisfies

$$
\lVert k\mathbf I_{\mathrm{wave}}\rVert
\le\frac{\sqrt{1-x^2}}{1/\beta_i-x}\le\beta_i\gamma_i,
$$

where the second inequality follows from $(x-\beta_i)^2\ge0$.
There are three primitives per hemisphere. With $P=\max_i\beta_i\gamma_i$,
the angular integral over both faces is bounded by
$\alpha(k\ell+3P)^2/\pi$. Both polarizations already enter that norm.

**Guided.** Put $V=\sqrt{N^2-1}$. For each energy the count per
polarization divided by $kd$ is at most
$C=1/(k_-d)+V/\pi$ because $\lceil y\rceil\le 1+y$.
For TM include the factor $n$ from the inverse square root of the core
norm in the overlap. This cancels the $1/n$ bound inside. In the tails
the derivative term is imaginary and the axial field real up to a
common phase, so the two projections add in quadrature. This gives the
sharper TM exterior constant below, alongside the unchanged TE constant,

$$
T_p=N\sum_i\frac{\sqrt{N^2+V^2t_i^2}}{D_i},\qquad
T_s=\sum_i\frac{t_i}{D_i}.
$$

**Integration.** Let $J(L,T)=\int_{E_-}^{E_+}(kL+T)^2\,dE$.
For a guiding film the resulting expression is

$$
U\le\alpha\left[
\frac{J(\ell,3P)}{\pi}+2C\left(J(\ell_t,T_s)+J(\ell,T_p)\right)
\right].
$$

In `_cherenkov_accounting.py::_lossless_film_bound_eV`, `integral`
evaluates $J$ exactly as bandwidth times $(a^2+ab+b^2)/3$ for endpoint
amplitudes $a,b$. The code uses $2\pi/(hc)$ in inverse eV Å, row lengths
in Å and $10^7$ Å per mm of film thickness. The largest real permittivity
at knots and band endpoints bounds the linear interpolant. Computing
$V$ directly from this permittivity preserves the guided term even if
$N$ rounds to unity. The endpoint
kinetic energies enter in keV and convert to eV for
$\tau=K/(m_ec^2)$, so `momentum` is $\sqrt{\tau(2+\tau)}=\beta\gamma$.
`_joint_energy_bound_eV` receives the whole ceiling once in eV and
applies the separate soft-loss and recoil screens.

**Numerical check.** Use $n=5/4$, $\ell=\hbar c/(1\,\mathrm{eV})$,
$d=4\ell/5$, a straight tangent $(3/5,0,4/5)$ and endpoint speeds
$4c/5$ and $3c/5$. Over 1.5–3 eV this gives
$3P=4$, $C=5/6+3/(4\pi)$, $T_s=102/55$ and
$T_p=(34/11)\sqrt{706}/16$. Simpson integration is exact for the
quadratic envelope and gives 1.663047043105779 eV with the project's rounded
constants. The function agrees to the digits shown in FP64. This is an analytic
check of the ceiling, independent of any experimental data or hardware
comparison.

**Verdict** — rederived for the stated ideal film. The ceiling cannot
predict the escaped fraction, heating or feedback in a finite body.

## Screen on transported paths

The [six passages](cherenkov-bent-disk.md#energy-per-passage) give
ceilings from 3.000 to 3.044 eV per electron in the 1.5–3 eV band.
For this check the lossless control sets the imaginary part of each
tabulated permittivity to zero and declares that assumption explicitly.
Every ceiling is below 0.627% of that passage's continuous loss. Even the
highest photon energy is below 0.00131% of minimum kinetic energy. These
pass the provisional 1% energy and 0.1% recoil screens. The calculation
does not constrain out-of-band radiation or prove a tolerance on changes
in trajectory or detector signal.
