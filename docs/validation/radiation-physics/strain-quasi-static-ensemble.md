# Quasi-static strain and tilt ensemble

## Independent derivation recorded before implementation inspection

Claim: `strain-quasi-static-ensemble`; owners
`src/pyrite/materials/strain.py::{LatticeStrain, strain_lattice, strained_catalog, strained_planar_profile, QuasiStaticDistribution, line_energy_ensemble}`
and `src/pyrite/montecarlo/channeling/strain.py::planar_strain_ensemble`.
Sources: [#1058 research note](../../research/physics/strain-acoustic-modulation-1058.md)
§1, §3–§5; Gauss–Chebyshev quadrature of the first kind (Abramowitz & Stegun
25.4.38); probabilists' Gauss–Hermite quadrature; isotropic linear elasticity.
Only the ledger row, the model page, the note and the docstrings/signatures were
read before this section was written.

### 1. Frozen-crystal ensemble

A 1 mm path takes $L/c\approx3.3$ ps, against an acoustic period $\gtrsim100$ ps
at $f\lesssim$ few GHz, so each electron sees a static displacement field.
With the acoustic wavelength $\Lambda=v_s/f$ large compared with the path (or
the wave running across the beam) the field is locally a rotation
$\delta\psi$ and a homogeneous strain $\varepsilon$. Incoherence between
electrons (beam spot $\gg\Lambda$) makes the observable a probability average

$$
\langle S\rangle=\iint p(\delta\psi)\,q(\varepsilon)\,
S(\psi_0+\delta\psi,\;a_0(1+\varepsilon))\,d\delta\psi\,d\varepsilon .
$$

Independence of $\delta\psi$ and $\varepsilon$ is an *assumption* (for a single
travelling plane wave the local rotation and strain are phase-locked, not
independent); with it the 2-D rule is the outer product $w_iv_j$.

### 2. Quadrature

**Arcsine law.** For $x=x_0+a\sin\phi$ with $\phi$ uniform,
$p(x)=1/(\pi\sqrt{a^2-(x-x_0)^2})$ on $|x-x_0|<a$. Substituting $x=x_0+at$,

$$
\langle f\rangle=\frac1\pi\int_{-1}^{1}\frac{f(x_0+at)}{\sqrt{1-t^2}}\,dt
\simeq\frac1n\sum_{k=1}^{n}f(x_0+at_k),\qquad
t_k=\cos\frac{(2k-1)\pi}{2n},
$$

the Gauss–Chebyshev rule of the first kind (A&S 25.4.38, weights $\pi/n$,
normalized here by the $1/\pi$ of $p$). It is Gaussian for the weight
$(1-t^2)^{-1/2}$ and so exact for polynomials of degree $\le2n-1$. Moments:
$\langle t^2\rangle=1/2$, $\langle t^4\rangle=3/8$, so
$\langle(x-x_0)^2\rangle=a^2/2$ (exact for $n\ge2$) and
$\langle(x-x_0)^4\rangle=3a^4/8$ (exact for $n\ge3$).

**Even fold.** The $2n$-point nodes $t_k=\cos((2k-1)\pi/4n)$ satisfy
$t_{2n+1-k}=-t_k$ and none vanishes ($2k-1\neq2n$). If
$f(x_0+at)=f(x_0-at)$ the $2n$ sum equals

$$
\frac{1}{2n}\sum_{k=1}^{2n}f(x_0+at_k)=\frac1n\sum_{k=1}^{n}f(x_0+at_k),
\qquad t_k>0,
$$

i.e. the $n$ positive nodes with doubled weights $2\cdot\frac1{2n}=\frac1n$,
exact for even polynomials of degree $\le4n-2$. Validity requires the
response to be even about $x_0$ *in the combined variable*. For planar CR the
symmetric well makes the response even in the total incidence
$\theta_{\rm in}=\theta_{\rm base}+x$, so the fold is exact only if
$\theta_{\rm base}+x_0=0$; any odd part of $f$ about that point is not
cancelled but silently doubled-and-dropped.

**Gaussian.** Probabilists' Hermite nodes $t_k$ and weights $W_k$ satisfy
$\int f(t)e^{-t^2/2}dt\simeq\sum W_kf(t_k)$ with $\sum W_k=\sqrt{2\pi}$; the
normalized weights $w_k=W_k/\sqrt{2\pi}$ and nodes $x_k=x_0+\sigma t_k$ give
$\langle f\rangle$ for $\mathcal N(x_0,\sigma^2)$, exact to degree $2n-1$
(mean $x_0$, variance $\sigma^2$ for $n\ge2$). The $2n$ rule is symmetric with
no zero node, so the same fold applies.

**Zero amplitude.** For $a=0$ every node collapses to $x_0$; returning one
node of unit weight is the exact limit.

### 3. Homogeneous strain on a cell

Direct vectors map as $\mathbf a_i'=F\mathbf a_i$; reciprocal vectors as
$\mathbf b_i'=F^{-T}\mathbf b_i$; $V'=\det F\,V$; number densities
$n'=n/\det F$ (atoms conserved, fractional coordinates fixed).

*Isotropic:* $F=(1+\varepsilon)I$. Lengths $a,b,c\to(1+\varepsilon)(a,b,c)$,
angles unchanged, $V\to(1+\varepsilon)^3V$, every $d_{hkl}\to(1+\varepsilon)d_{hkl}$,
$g\to g/(1+\varepsilon)$.

*Biaxial:* $\hat{\mathbf n}=\mathbf g_{\rm N}/|\mathbf g_{\rm N}|$, the unit
reciprocal vector of `normal_hkl` (the film-plane normal),

$$
F=(1+\varepsilon)I+(\varepsilon_n-\varepsilon)\hat{\mathbf n}\hat{\mathbf n}^{\mathsf T},
\qquad
F^{-1}=\frac{I-\hat{\mathbf n}\hat{\mathbf n}^{\mathsf T}}{1+\varepsilon}
+\frac{\hat{\mathbf n}\hat{\mathbf n}^{\mathsf T}}{1+\varepsilon_n},
\qquad
\det F=(1+\varepsilon)^2(1+\varepsilon_n).
$$

$F$ is symmetric, so $\mathbf g'=F^{-1}\mathbf g$. A plane parallel to the film
($\mathbf g\parallel\hat{\mathbf n}$) gets $d'=(1+\varepsilon_n)d$; a plane
perpendicular to the film ($\mathbf g\perp\hat{\mathbf n}$) gets
$d'=(1+\varepsilon)d$. For a general $\mathbf g$,
$d'/d=\big[\cos^2\chi/(1+\varepsilon_n)^2+\sin^2\chi/(1+\varepsilon)^2\big]^{-1/2}$
with $\chi$ the angle between $\mathbf g$ and $\hat{\mathbf n}$.

*Free normal strain:* equal in-plane stress $\sigma$, $\sigma_{zz}=0$, Hooke's
law for an isotropic solid gives $\varepsilon=\sigma(1-\nu)/E$ and
$\varepsilon_n=-2\nu\sigma/E$, so

$$
\boxed{\varepsilon_n=-\frac{2\nu}{1-\nu}\,\varepsilon}.
$$

(For cubic Si on (001) the exact anisotropic ratio is $-2C_{12}/C_{11}\approx-0.77$;
$\nu=0.28$ gives $-0.78$. Other orientations need the anisotropic ratio,
which the API accepts as `normal_ratio`.)

### 4. Levers

**Forward planar CBS.** The classical resonance
$E(1-\beta\hat{\mathbf u}\cdot\hat{\mathbf n})=\hbar\,\mathbf v\cdot\mathbf g$
at $\hat{\mathbf n}=\hat{\mathbf u}$ gives $E_1=\hbar c\beta\,\mathbf g\cdot\hat{\mathbf u}/(1-\beta)$.
For planes at angle $\psi$ to the beam, $\mathbf g\cdot\hat{\mathbf u}=g\sin\psi$:

$$
E_1=\frac{\hbar c\beta g\sin\psi}{1-\beta},\qquad
\frac{E_1(\psi+\delta\psi)}{E_1(\psi)}-1=\frac{\sin(\psi+\delta\psi)}{\sin\psi}-1
=\delta\psi\cot\psi-\tfrac12\delta\psi^2+O(\delta\psi^3).
$$

Isotropic strain: $E_1\propto g\propto(1+\varepsilon)^{-1}$, $\delta E/E=-\varepsilon+O(\varepsilon^2)$.
For a symmetric arcsine tilt ensemble the first-order RMS is
$E_1\cot\psi\,a/\sqrt2$ (the second-order term adds a relative
$O(a\tan\psi)$ correction).

**PXR.** $E=\hbar\,\mathbf v\cdot\mathbf g/(1-\beta\hat{\mathbf n}\cdot\hat{\mathbf u})$
is linear in $\mathbf g$ at fixed $\hat{\mathbf n}$, $\hat{\mathbf u}$:
isotropic strain gives $E/E_0=1/(1+\varepsilon)$ exactly on the classical root.
With $\theta_B$ the angle between beam and planes,
$\mathbf v\cdot\mathbf g=vg\sin\theta_B$; a rotation of the planes by
$\delta$ in the scattering plane changes $\ln E$ by $\pm\cot\theta_B\,\delta$,
the sign fixed by whether $\delta$ increases or decreases $\theta_B$. The claim's
$-\cot\theta_B\,\delta\psi$ therefore defines $\delta\psi$ as the rotation
that *decreases* the beam–plane angle. At $\theta_B=45^\circ$,
$\cot\theta_B=\tan\theta_B=1$, so a 45° test alone cannot distinguish
$\cot\theta_B$ from $\tan\theta_B$ (i.e. a beam–normal versus beam–plane angle
convention).

**Planar CR.** $E_{if}\simeq2\gamma^2\Delta\varepsilon_{if}$; harmonically
$\Delta\varepsilon\propto\sqrt{U''/\gamma}$. With
$U_m\propto(Z-f(g_m))/(V_{\rm cell}g_m^2)$, $U''\propto\sum_m(Z-f(g_m))/V_{\rm cell}$.
Holding the set of terms fixed, $V\propto(1+\varepsilon)^3$ gives
$d\ln E/d\varepsilon=-3/2$ plus the $f(g)$ slope. This is a heuristic, not a
bound: near the bottom of the electron well $U''(0)$ follows the plane areal
density times an unstrained projected atomic profile,
$U''\propto(1+\varepsilon)^{-2}$, i.e. $d\ln E/d\varepsilon\to-1$; a well wide
compared with the atomic profile, $U''\sim8U_0/d_p^2\propto(1+\varepsilon)^{-4}$,
gives $-2$. Exact line slopes should therefore lie in $(-2,-1)$, with
$-3/2$ a midpoint estimate. Tilt acts on entry populations
$|\langle n|e^{ip\delta\psi x/\hbar}\rangle|^2$ and only at
$O((\gamma\delta\psi)^2)$ on the Doppler factor.

### 5. Limits expected of a correct implementation

- $a\to0$: single node, member equals the direct call bitwise.
- $\varepsilon\to0$: $F=I$, so the strained cell, densities and planar profile
  equal the unstrained ones; bitwise only if the zero-strain path avoids any
  floating-point round-trip (e.g. no $F$ multiplication or frame rebuild).
- Biaxial with $\varepsilon_n=\varepsilon$ reduces to isotropic.

## Comparison with the implementation

Verified at commit `e6427dee4189d0cd983bd55c1e96657a8af88b08` (branch
`issue-1340-strain-ensemble`). Probes lived in ignored `scratch/` and used
SciPy roots and an independent $F$-matrix construction, not implementation
helpers, as references.

### Quadrature — matches

`QuasiStaticDistribution.nodes` (`src/pyrite/materials/strain.py:253-280`)
implements $x_0+a\cos((2k-1)\pi/2n)$ with weights $1/n$ and
`hermegauss` weights divided by $\sqrt{2\pi}$, exactly the rules of §2.

| Check | Reference | Result |
|---|---|---|
| Chebyshev nodes/weights, $n=1,3,4,8$ | `scipy.special.roots_chebyt`, weights $/\pi$ | $\le5\times10^{-20}$ (nodes), exact (weights) |
| Hermite nodes/weights, $n=1,3,4,8$ | `scipy.special.roots_hermitenorm`, weights $/\sqrt{2\pi}$ | $\le2.2\times10^{-16}$ |
| Arcsine exactness, $n=4$ | $\langle t^6\rangle=5/16$, $\langle t^8\rangle=35/128$ | degree 6 exact; degree 8 off by $-1/128$ (degree $2n-1$ bound is sharp) |
| Even fold, $n=3$ vs full 6-point rule | even monomials to degree 12 | $\le1.1\times10^{-13}$, both shapes |
| Odd part under the fold | $f=t+t^2$ | leaks 0.64 (arcsine), 0.86 (Gaussian): as derived, evenness must be declared truthfully |
| $a=0$ | single node $x_0$, weight 1 | exact |

The fold refuses a nonzero offset (`strain.py:268-269`) and
`planar_strain_ensemble` refuses a nonzero base incidence
(`src/pyrite/montecarlo/channeling/strain.py:117-119`), so the
$\theta_{\rm base}+x_0=0$ condition of §2 is enforced.

### Strain transform — metric matches; biaxial lab orientation does not

Isotropic (`strain.py:131-136`): $a,b,c\times(1+\varepsilon)$, factor
$(1+\varepsilon)^3$, system and angles kept. Biaxial (`strain.py:137-150`):
$\hat{\mathbf n}$ is the unit reciprocal vector of `normal_hkl` in the same
Cartesian frame as `_direct_lattice_vectors`, and $F$ is exactly §3. Against an
independent $F^{-1}$ reciprocal basis, for normals (001), (110), (111) and
(123), ratios $r=-0.778$ and $r=1$, and ten reflections: $|\mathbf g|$
relative error $\le2.2\times10^{-16}$, $\det F$ equal to 15 digits,
inter-plane angles to $4\times10^{-16}$ rad. $r=1$ reproduces the isotropic
$d$ ratio exactly. `strained_catalog` divides `composition` (atoms per
Å$^3$; Si $8/V_{\rm cell}$ checked) and multiplies `V_cell` by $\det F$, as
§3 requires. The `biaxial` constructor implements
$\varepsilon_n=-2\nu/(1-\nu)\,\varepsilon$.

**Discrepancy (biaxial lab orientation).** `strain_lattice` rebuilds the
strained cell as `"system": "general"` (`strain.py:148`), whose construction
frame puts $\mathbf a_1$ on $x$. The docstring (`strain.py:121-124`) states
that the implied rigid rotation "is reabsorbed by Miller-index orientation".
That holds only for the slab *normal*. `_orientation_R` uses a minimal
rotation of the `surface_hkl` normal onto $+z$, which leaves the in-plane roll
tied to the Cartesian construction frame. A biaxial strain about the surface
normal is a pure stretch, $F=F^{\mathsf T}$, and should not rotate in-plane
lattice directions. With Si (`surface_hkl` (440)) and
`LatticeStrain.biaxial(eps, (4, 4, 0), 0.28)`, the sample-frame directions of
the in-plane $[1\bar10]$ and $[001]$ instead rotate about the slab normal by

$$
\delta\phi=0.889\,\varepsilon=\tfrac12(\varepsilon-\varepsilon_n)
\qquad(\varepsilon=10^{-4},\,10^{-3}),
$$

with unchanged normal components. This is a pure artefact of the frame
rebuild; $|\mathbf g|$ and the planar profile are unaffected. For a line
energy $E\propto|\hat{\mathbf u}\cdot\mathbf g|$ the roll enters at first order
whenever $\mathbf g$ has an in-plane component off the tilt plane:

| `line_energy_ensemble`, Si, classical, `tilt_deg=45`, biaxial (440), $\varepsilon=10^{-3}$ | code $d\ln E/d\varepsilon$ | pure-stretch reference |
|---|---|---|
| (111), tilt azimuth on $\mathbf g_\perp$ | $+5.0703$ | $+5.0694$ |
| (111), tilt azimuth $+90^\circ$ | $+0.1505$ | $+0.7784$ |
| (311), tilt azimuth $+90^\circ$ | $+0.2347$ | $+0.7784$ |
| (004) CBS geometry of the test (tilt toward $\mathbf g$) | $-0.9994$ | $-0.9990$ |

The reference keeps the unstrained mount, applies $F^{-1}$ to the reciprocal
basis and re-levels only the surface normal. For the ledgered CBS geometry
(tilt toward an in-plane $\mathbf g$) the roll is second order, and for the
PXR (220) case $\mathbf g$ is along the normal, so no ledgered number is
affected. The biaxial strain lever of `line_energy_ensemble` is still wrong at
$O(1)$ relative for general reflections and azimuths. With `normal_hkl` along
a construction axis (Si (001)) the roll vanishes, which is the only biaxial
case the tests cover (`tests/materials/test_strain_ensemble.py:64-74`).

Separately, a `normal_hkl` different from `surface_hkl` (e.g. (111) on the
(440) cut) *physically* tilts in-plane planes relative to the surface by
$O(\varepsilon)$. Through the forward-CBS $\cot\psi$ lever this gives
$d\ln E/d\varepsilon=-335$ for Si (004) at $\psi=5$ mrad. Code and reference
agree on that normal component, so this is real Miller-plane geometry and not
a defect. It does make the biaxial CBS response depend strongly on which
plane is taken as the sample reference.

### Zero-strain and zero-amplitude limits — match

`strain_lattice` short-circuits on `strain == 0.0` (`strain.py:128-129`),
`strained_catalog` returns the input object (`strain.py:180-181`), and
`_planar_profile_from_info` is a verbatim move of the former `planar_profile`
body (`src/pyrite/materials/channeling/potential.py:200-269`; the diff
against `4c3157410` only adds the wrapper). Every `PlanarProfile` field is
bitwise equal for Si and diamond, (110)/(111)/(100), with and without
bonding charge, `s_max_inv_ang=2`, at 293.15 K and 100 K, for both isotropic
and biaxial zero strain. `line_energy_ensemble` at $a=0$ uses the base
catalogue, so the member equals `photon_energies` bitwise (pinned by the test).

### Levers — match

| Lever | Probe (classical unless stated) | Expected | Result |
|---|---|---|---|
| CBS tilt, Si (004), $\psi=5$ mrad, $\delta\psi=10^{-4}$ | test | $\sin(\psi+\delta\psi)/\sin\psi-1$ | within $10^{-10}$ (green) |
| CBS arcsine RMS, $a=10^{-4}$ | test | $E\cot\psi\,a/\sqrt2$ | within $10^{-3}$; the true residual is $O(a^2\tan^2\psi)$ |
| PXR isotropic strain, (220) | test | $1/(1+\varepsilon)$ | within $10^{-12}$ |
| PXR tilt, (220), `tilt_deg` 15/45/75 | probe | $-\cot\theta_B$, $\theta_B=90^\circ-$`tilt_deg` | $-0.26795$, $-1.00000$, $-3.73205$ exact; recoil root $-0.26836$, $-1.00052$, $-3.73482$ |

The sign convention is the one derived in §4: `tilt_deg` is the beam–normal
angle, so $\delta\psi>0$ lowers $\theta_B$. The test pins only $45^\circ$, where
$\cot\theta_B=\tan\theta_B$, and the model-page example and test comment
equate `tilt_deg=45` with $\theta_B=45^\circ$. That identification fails at any
other angle. The CBS geometry helper `_cbs_geometry` uses `_sample_g` only to
aim the tilt azimuth at the in-plane (004) vector; its expected values are
analytic, so the test is not tautological. With $g_z=0$ the projection is
$|-\sin T\,g|=g\sin\psi$, as the derivation requires.

Planar CR: strained profiles give period ratio $1+\varepsilon$ (isotropic) and
$1+\varepsilon_n$ (biaxial with normal (110)). The
test's centroid $d\ln E/d\varepsilon\in(-2,-1.2)$ and the #1058 per-line values
$-1.37$ to $-1.73$ sit inside the bracket $(-2,-1)$ derived in §4; the
$-3/2$ is a midpoint heuristic, not a derived constant.

### Planar ensemble regression is a plumbing check

`test_tilt_ensemble_is_weighted_member_mean_and_strain_redshifts_lines`
compares the folded ensemble with the mean over the *same* positive nodes, so
it does not test evenness. With the test's solver (`n_cells=2`,
`max_order=5`), $S(+t)$ and $S(-t)$ differ by $4.4\times10^{-2}$ of the peak at
both fold nodes. The folded $n=2$ and unfolded 4-node rules then differ by
$2.2\times10^{-2}$. The asymmetry is kernel truncation: it is
$1.2\times10^{-4}$ at `max_order=9` and $0$ at `n_cells=1`. The fold is
therefore exact only for a converged, mirror-symmetric solver.

## Physical-scope findings (not claim discrepancies)

- **Unstrained densities in the planar kernels.** `_site_densities`
  (`src/pyrite/montecarlo/channeling/operators.py:151-160`) reads
  `CRYSTALS[profile.crystal]["V_cell"]`, and absorption reads
  `_resolve_composition(solver.profile.crystal)`
  (`src/pyrite/montecarlo/channeling/emission.py:1044`). The TDS kernel and
  absorption therefore keep the unstrained number density (relative
  $-3\varepsilon$ isotropic), while the potential and electron density are
  strained. Line energies are insensitive, but the assumption list mentions
  only $B$ factors and bonding charge.
- **Uniaxial crystals.** A biaxial strain off the $c$ axis makes the rebuilt
  cell fail `_is_hexagonal`, and `planar_profile` raises
  `ChannelingDataError`. It fails loudly, not silently.
- **Independence of tilt and strain** is an assumption. A single travelling
  wave phase-locks local rotation and strain onto one curve, not an outer
  product. The weights are exact only for independent sources (for example a
  static strain plus an acoustic tilt).
- **Harmonic count.** $n_{\max}=\lfloor4\pi s_{\max}/g\rfloor$ can step with
  $\varepsilon$, a negligible discontinuity at the form-factor cutoff.
- `_RECIP_BASIS_CACHE` (`src/pyrite/materials/crystal.py:132-144`) gains one
  entry per strained lattice and never evicts (memory, not physics).

## Adjudication

- **Claim**: `strain-quasi-static-ensemble` —
  `materials/strain.py::{LatticeStrain, strain_lattice, strained_catalog, strained_planar_profile, QuasiStaticDistribution, line_energy_ensemble}`,
  `montecarlo/channeling/strain.py::planar_strain_ensemble` — #1058 note
  §1, §3–§5; A&S 25.4.38.
- **Filters**: units pass; limits pass ($a\to0$ and $\varepsilon\to0$ bitwise);
  signs/conventions pass for isotropic strain and tilt ($\delta\psi$ = `tilt_deg`
  increment; PXR $\theta_B=90^\circ-$`tilt_deg`). They **fail** for the
  biaxial lab orientation: spurious in-plane roll
  $\tfrac12(\varepsilon-\varepsilon_n)$ about the slab normal.
- **Re-derivation**: matches for quadrature, isotropic and biaxial metric,
  densities, CBS/PXR levers and the planar plumbing. It **differs** in the lab
  orientation of a biaxially strained cell. Code:
  $\mathbf g_{\rm lab}=R_{\rm surf}(L_{\rm gen})\,B_{\rm gen}\mathbf h$.
  Pure stretch: $R_{\rm surf}(L_0)\,F^{-1}B_0\mathbf h$ with $\hat{\mathbf n}$
  on the surface normal. The two differ by a rotation about the slab normal.
- **Verdict**: `discrepancy`. It is confined to biaxial strain with
  `normal_hkl` off the construction axes in `line_energy_ensemble`; every
  ledgered number holds.
- **Suggested fix**: in `strain_lattice`, compute the rotation $Q$ that takes
  the rebuilt `"general"` vectors onto $F\mathbf a_i$ (Kabsch/polar
  factor). Either have `line_energy_ensemble` undo the roll it induces about
  the slab normal, by shifting both `tilt_azim_deg` and `phi_obs_deg` (since
  $R_{\rm tilt}(T,a)R_z(\delta\phi)=R_z(\delta\phi)R_{\rm tilt}(T,a-\delta\phi)$),
  or add an orientation override to `_sample_g`. The alternative is to reject
  biaxial modes in `line_energy_ensemble` unless the roll vanishes, and
  correct the `strain_lattice` docstring. Pin it with: in-plane $[1\bar10]$
  fixed in the sample frame under `biaxial(eps, (4, 4, 0), 0.28)`; PXR Si
  (111), `tilt_deg=45`, azimuth $+90^\circ$ from $\mathbf g_\perp$:
  $d\ln E/d\varepsilon=+0.778$. Also add a non-$45^\circ$ PXR tilt node
  (`tilt_deg=15`: $-\cot75^\circ=-0.268$) and state
  $\theta_B=90^\circ-$`tilt_deg` in the docs.
- **Suggested ledger change**: `Status: discrepancy`, Notes: "biaxial
  `general`-cell rebuild leaves an in-plane roll $(\varepsilon-\varepsilon_n)/2$
  in `line_energy_ensemble` (#1340 verification)". Once fixed and re-verified,
  `rederived`. Add the unstrained TDS/absorption number density to the
  assumptions. Never `signed-off`.

## Re-verification at 83a312f9f

Fresh context, commit `83a312f9fce1c7fcaf8f98902576744069028d48` (branch
`issue-1340-strain-ensemble`). The commit says it fixes the biaxial rebuild
roll. Probes are in ignored `scratch/reverify_1340_*.py`.

### Code delta since the first verification

`e6427dee4` is the pre-rebase twin of `0113066b2`. `git range-diff` shows the
two differ only in generated status-summary counts, so the code verified at
`e6427dee4` is the code at `0113066b2`. `git diff 0113066b2 83a312f9f --stat`
touches `src/pyrite/materials/strain.py` (+86/−),
`src/pyrite/montecarlo/channeling/strain.py` (a docstring line only),
`tests/materials/test_strain_ensemble.py` and docs. In `strain.py` the change
is limited to three things: the new `_deformation` and `_biaxial_roll_deg`
helpers, the roll applied to both azimuths in `line_energy_ensemble`, and
docstrings. `QuasiStaticDistribution`, the isotropic branch of
`strain_lattice`, `strained_catalog`, `strained_planar_profile` and
`planar_strain_ensemble` are unchanged. The earlier findings for quadrature,
the CBS and PXR levers, the zero-strain and zero-amplitude limits and the
planar plumbing therefore carry over without being re-derived here.

### Independent expectation for biaxial film strain

Take $\hat{\mathbf s}$ as the cut normal, with the mount carrying
$\hat{\mathbf s}$ onto sample $+z$. Let $\hat{\mathbf n}$ be the biaxial
normal, with either $\hat{\mathbf n}\parallel\hat{\mathbf s}$ or
$\hat{\mathbf n}\perp\hat{\mathbf s}$. In both cases $\hat{\mathbf s}$ is an
eigenvector of the symmetric $F$, so a pure stretch keeps the unstrained mount
and maps $\mathbf g\to F^{-1}\mathbf g$. To first order,

$$
F^{-1}\mathbf g\simeq(1-\varepsilon)\mathbf g+(\varepsilon-\varepsilon_n)(\hat{\mathbf n}\cdot\mathbf g)\hat{\mathbf n}.
$$

In the classical root $E\propto\lvert\hat{\mathbf u}\cdot\mathbf g\rvert$,
taken at fixed beam and detector, this gives

$$
\frac{d\ln E}{d\varepsilon}=-1+\frac{(\hat{\mathbf n}\cdot\mathbf g)(\hat{\mathbf u}\cdot\hat{\mathbf n})}{\hat{\mathbf u}\cdot\mathbf g}\,\frac{1+\nu}{1-\nu}.
$$

Consider a film ($\hat{\mathbf n}=\hat{\mathbf s}$) with the tilt azimuth at
$+90^\circ$ from the in-plane part $\mathbf g_\perp$. Then
$\hat{\mathbf u}\cdot\mathbf g=(\hat{\mathbf s}\cdot\mathbf g)\cos T$ and
$\hat{\mathbf u}\cdot\hat{\mathbf s}=\cos T$, so the ratio is 1 and

$$
\boxed{\frac{d\ln E}{d\varepsilon}=-1+\frac{1+\nu}{1-\nu}=+0.7778\quad(\nu=0.28)}
$$

for every reflection and every tilt angle. A spurious roll $\delta\phi$ about
$\hat{\mathbf s}$ adds $\lvert\mathbf g_\perp\rvert\sin T\,\delta\phi/(\hat{\mathbf u}\cdot\mathbf g)$.
For Si (111) at $T=45^\circ$ and $\delta\phi=0.889\varepsilon$ that is
$-0.629$, which reproduces the earlier uncorrected $+0.150$.

The undo rule follows from the tilt convention in `photon_energies`: a
rotation $T$ about $\mathbf k=(-\sin a,\cos a,0)$, so
$M(a)=R_z(a)R_y(T)R_z(-a)$. If $\mathbf g_{\rm code}=R_z(\delta)\mathbf g_{\rm pure}$, then

$$
M(a+\delta)R_z(\delta)=R_z(\delta)M(a),
$$

so the lab vector is $R_z(\delta)$ times the pure-stretch lab vector. Shifting
the tilt azimuth by $+\delta$ restores the beam projection exactly. Shifting
the detector azimuth by $+\delta$ restores $\mathbf g\cdot\hat{\mathbf n}_{\rm obs}$,
which enters only through the recoil term. That is what
`line_energy_ensemble` does (`strain.py:459` and the `lines` helper).

### Numerical comparison

The reference uses only the catalogue lattice constant. It builds its own
cubic reciprocal basis, its own Rodrigues mount of the cut normal onto $+z$,
its own $F$, and its own classical and recoil roots, the recoil root
transcribed from Shi et al. Eq. (6) as quoted in the `photon_energies`
docstring. Neither the anchor test's helper nor any implementation geometry
helper is used. Si (111) absolute aligned energies agree with
`photon_energies` to $4\times10^{-16}$ (classical) and $2\times10^{-16}$
(recoil).

| Case (Si, (440) cut, $T=45^\circ$, $\theta_{\rm obs}=90^\circ$, $\varepsilon=10^{-3}$) | code $d\ln E/d\varepsilon$ | reference |
|---|---|---|
| film, (111), azimuth $\mathbf g_\perp+90^\circ$, classical | $+0.778383$ | $+0.778383$ |
| film, (311), same | $+0.778383$ | $+0.778383$ |
| film, (111), recoil, $\phi_{\rm obs}=25^\circ$ | $+0.778305$ | $+0.778305$ |
| film, (311), recoil | $+0.778195$ | $+0.778195$ |
| film, (400)/(220)/(331)/(113)/(422), classical | $+0.778383$ each | $+0.778383$ each |
| normal $\perp$ cut: (001), (111) / (311) | $-0.999001$ / $-0.485914$ | $-0.999001$ / $-0.485914$ |
| normal $\perp$ cut: $(1\bar10)$, (311) | $-1.512088$ | $-1.512088$ |
| normal $\perp$ cut: $(1\bar12)$, (111) / (311) | $-1.591462$ / $-0.656943$ | $-1.591462$ / $-0.656943$ |

The finite-difference value $0.778383$ is the first-order $0.777778$ plus the
$O(\varepsilon)$ term. The full film sweep covered 7 reflections, tilt
azimuths $\mathbf g_\perp+\{90^\circ,0^\circ,180^\circ,37^\circ,-61^\circ\}$,
$\varepsilon\in\{10^{-3},-5\times10^{-4},10^{-5}\}$, and both the classical
and recoil roots. The largest residual was
$\lvert r_{\rm code}-r_{\rm ref}\rvert/\lvert r_{\rm ref}-1\rvert=1.1\times10^{-9}$.
The fix is correct for the film case and for in-plane normals on this cut.

Refusal: biaxial normals (111) and (100) on the (440) cut are oblique, and
both raise `ValueError` ("... slab normal (cut)"). At zero strain the
oblique-normal path is never reached (`is_zero` short-circuit), so an
amplitude-0 oblique ensemble returns the aligned line instead of raising.
That is harmless.

Isotropic: (111), (311) and (220) at an arbitrary azimuth give
$r(1+\varepsilon)-1\le2.2\times10^{-16}$.

Limits: with amplitude 0 the ensemble has one node with energy equal to the
direct `photon_energies` call, bitwise, for isotropic and biaxial modes. The
aligned value is bitwise equal in every case. The roll is exactly `0.0` at
zero strain, and adding `0.0` to an azimuth is the identity, so the fix
leaves the $\varepsilon\to0$ and $a\to0$ paths bitwise unchanged. (The middle
node of an odd-$n$ arcsine rule is $6\times10^{-20}$, not exactly 0, so that
member takes the strained path. That affects only rounding.)

### Discrepancy: roll probe degenerates on reciprocal-axis cuts

The undo is correct only if the roll is measured accurately.
`_biaxial_roll_deg` (`src/pyrite/materials/strain.py:179-180`) chooses its
probe as the reciprocal axis most perpendicular to the **biaxial normal**
$\hat{\mathbf n}$. The angle it then measures is the azimuth of that probe
about the **cut normal** $\hat{\mathbf s}$ (`strain.py:189-190`). Suppose the
normal is perpendicular to the cut and the cut is itself a reciprocal axis:
(100)-type cubic cuts (diamond (400), and the `al`/`au`/`gaas`/`lif`/`ni`/...
(100) entries) or (001) hexagonal cuts. The selected probe can then be the
cut normal. Its in-plane projection is pure rounding, so `arctan2` returns a
meaningless angle. The magnitude check at `strain.py:185-188` passes, because
both vectors lie on $+z$.

Diamond (400) cut, $T=45^\circ$, azimuth $\mathbf g_\perp+90^\circ$,
classical, $\varepsilon=10^{-3}$:

| biaxial normal | true roll (in-plane probe) | `_biaxial_roll_deg` | (111) code / ref $d\ln E/d\varepsilon$ | (311) code / ref |
|---|---|---|---|---|
| (010) | $0$ ($F$ diagonal in the construction frame) | $0.1019^\circ$ | $+2.7736$ / $+0.2578$ | $+0.2585$ / $-0.5801$ |
| (011) | $0.0509^\circ$ ($=0.889\varepsilon$ rad) | $0.1018^\circ$ | $+0.2567$ / $-0.9990$ | $-0.5804$ / $-0.9990$ |
| (001) | $0$ | $\le7\times10^{-15}$ deg | $-2.2558$ / $-2.2558$ | $-1.4179$ / $-1.4179$ |
| (400) (film) | — | — | $+0.778383$ / $+0.778383$ | $+0.778383$ / $+0.778383$ |

The same wrong roll appears for $\varepsilon=10^{-4}$ and $-10^{-3}$ (it
scales with $\varepsilon$). The error is $O(1)$ in the strain lever and
raises no error. The docstring and ledger assumptions explicitly allow a
normal "normal to" the cut, so this is a supported input. The film case
($\hat{\mathbf n}=\hat{\mathbf s}$) on these cuts is unaffected, because the
probe then lies in the plane. No ledgered number is affected: every ledgered
check uses the Si (440) cut, where the probe is always in the plane. The
first divergent quantity is the probe selection: it should maximise the
in-plane component relative to $\hat{\mathbf s}$, for example
$\lVert\mathbf g\times\hat{\mathbf s}\rVert$ with
$\hat{\mathbf s}$ from `surface_hkl`, not
$\lVert\mathbf g\times\hat{\mathbf n}\rVert$. Suggested pin: diamond (400)
with `LatticeStrain.biaxial(1e-3, (0, 1, 0), 0.28)`, (111), azimuth
$\mathbf g_\perp+90^\circ$, against the pure-stretch reference
($+0.2578$ per unit $\varepsilon$ at $\varepsilon=10^{-3}$).

### Anchor coverage for `anchored`

All 15 tests in `tests/materials/test_strain_ensemble.py` and
`tests/montecarlo/channeling/test_planar_strain_ensemble.py` pass at this
commit.

- $a\to0$:
  `test_zero_amplitude_ensemble_is_the_aligned_line` asserts
  `mean_eV == aligned_eV == direct`, bitwise, and
  `test_zero_amplitude_and_zero_strain_reproduce_the_aligned_spectrum` asserts
  `np.array_equal` on the planar spectrum.
- $\varepsilon\to0$:
  `strain_lattice(lattice, LatticeStrain(0.0)) == (lattice, 1.0)`,
  `strained_catalog(..., LatticeStrain(0.0)) is catalog`, and
  `test_zero_strain_planar_profile_is_bitwise`. The last compares
  `potential_eV` and `period_ang` only; the earlier record checked every field.
- CBS against analytic $\delta E/E$:
  `test_cbs_tilt_shift_matches_analytic_cot_psi` pins Si (004) at
  $\psi=5$ mrad, $\delta\psi=10^{-4}$, to
  $\sin(\psi+\delta\psi)/\sin\psi-1$ within $10^{-10}$, and that value to
  $\delta\psi\cot\psi$ within $10^{-4}$. The expected values are analytic.
- Biaxial roll: `test_biaxial_film_strain_is_a_pure_stretch_in_the_sample_frame`
  is correct, and agrees with the fully independent reference above. Its
  reference helper reuses `_orientation_R` and `reciprocal_g_vector`, and it
  covers only the film normal on the (440) cut, so it cannot detect the probe
  degeneracy.

The acceptance anchors for `anchored` ($a\to0$, $\varepsilon\to0$, one CBS
shift against analytic $\delta E/E$) are present and green.

### Re-verification adjudication

- **Claim**: `strain-quasi-static-ensemble`:
  `materials/strain.py::{..., line_energy_ensemble}` (new helper
  `_biaxial_roll_deg`) and the #1058 note §1, §3–§5.
- **Filters**: units pass. Limits pass ($a\to0$ and $\varepsilon\to0$
  bitwise, isotropic exact). Signs and conventions pass for the roll undo
  ($M(a+\delta)R_z(\delta)=R_z(\delta)M(a)$). The roll *measurement* fails
  for an in-plane biaxial normal on a reciprocal-axis cut.
- **Re-derivation**: the biaxial film result **matches** ($+0.7778$ per unit
  $\varepsilon$, every reflection, residual $\le1.1\times10^{-9}$ of the
  shift, classical and recoil), as do in-plane normals on the (440) cut. It
  **differs** in `_biaxial_roll_deg`'s probe choice (`strain.py:179-180`):
  maximising $\lVert\mathbf g\times\hat{\mathbf n}\rVert$ instead of the
  in-plane component about the cut gives an $O(\varepsilon)$ spurious roll
  and an $O(1)$ wrong strain lever. Example: diamond (400) with normal (010),
  where (111) gives $+2.774$ against $+0.258$.
- **Verdict**: `discrepancy`. It is narrower than at `e6427dee4`: the film
  case reported there is fixed, and every ledgered number and acceptance
  anchor holds. What remains is a declared-supported branch (normal
  perpendicular to a reciprocal-axis cut) that returns wrong energies without
  raising.
- **Suggested ledger change**: keep `Status: unverified` (or `discrepancy`).
  Notes: "re-verification at `83a312f9f`: film roll fixed; `_biaxial_roll_deg`
  probe degenerates for an in-plane biaxial normal on a reciprocal-axis cut
  (diamond (400) + (010))". After the probe fix and a diamond (400)/(010) pin,
  `anchored` is supported. Alternatively, restrict the assumptions to
  $\hat{\mathbf n}\parallel$ cut and refuse in-plane normals. Never
  `signed-off`.

### Addendum: probe fix (uncommitted worktree diff on `83a312f9f`)

The lead's diff changes the roll probe in `_biaxial_roll_deg`
(`src/pyrite/materials/strain.py:178-182`). It now takes the reciprocal axis
with the largest in-plane part in the unstrained sample frame,
`argmax hypot((frame0 @ g)[:2])`. It also adds
`test_biaxial_in_plane_normal_on_a_reciprocal_axis_cut` (diamond (400)).

**Roll measurement: fixed.** The three reciprocal axes span space, so at most
one of them lies along $+z$. The chosen probe therefore has an in-plane part of
order $\lvert\mathbf g\rvert$. $F^{-1}$ maps the slab plane onto itself, so
that part stays nonzero. I reran the independent probes:

- Si (440) sweep: worst residual $1.1\times10^{-9}$ of the shift, as before.
- Diamond (400), normal (010): roll $\le10^{-30}$ deg (true value 0). Levers
  are $+0.257799$ and $-0.580068$, equal to the reference.
- Diamond (400), normal (011): roll $0.050924^\circ$, which is the true
  $0.889\varepsilon$. Both levers are $-0.999001$, equal to the reference.
- The film case is unchanged at $+0.778383$.
- 18/18 anchor tests pass.

**Remaining discrepancy: incomplete oblique-normal refusal.** The
along-or-perpendicular test (`strain.py:185-188`) compares only the one probe
vector. If the probe is an eigenvector of $F$ (parallel or perpendicular to
$\hat{\mathbf n}$), pure and rebuilt probes agree in $z$ and in in-plane
length, even when $\hat{\mathbf n}$ is oblique to the cut. In that case the
slab normal itself rotates under $F^{-1}$, and the azimuth undo is
meaningless. On the Si (440) cut the new probe is always $\mathbf c^*$, so any
oblique normal with $l=0$ escapes refusal:

| normal on Si (440) | refused at `83a312f9f` | refused with fix | code $d\ln E/d\varepsilon$, (111) / (311) | fixed-mount $F^{-1}\mathbf g$, (111) / (311) |
|---|---|---|---|---|
| (100) | yes | **no** | $-0.1099$ / $+0.5226$ | $-0.9990$ / $-0.4356$ |
| (010) | yes | **no** | $-0.1099$ / $-1.2548$ | $+0.7784$ / $-0.2981$ |
| (210) | **no** | **no** | $+0.6008$ / $+1.0824$ | $+0.0674$ / $+0.5081$ |
| (111), (101) | yes | yes | — | — |

The setup matches the earlier table: $T=45^\circ$, azimuth
$\mathbf g_\perp+90^\circ$, classical, $\varepsilon=10^{-3}$. The returned
values match neither the fixed-mount reference nor the claim. (210) already
slipped through at `83a312f9f`. The fix newly lets (100) and (010) through. The
existing refusal test uses (111), which is still refused, so CI stays green.

The first divergent quantity is the obliquity criterion: it is inferred from a
single probe instead of being tested on the slab normal. Suggested fix:
refuse unless
$\lvert\hat{\mathbf n}\cdot\hat{\mathbf s}\rvert\in\{0,1\}$ to tolerance,
with $\hat{\mathbf s}$ from `surface_hkl`. Equivalently, refuse unless
$F\hat{\mathbf s}\parallel\hat{\mathbf s}$. Suggested pin: Si (440) with
biaxial normals (100) and (210) must raise.

**Verdict after the addendum: `discrepancy`.** The roll measurement is now
correct for every along-cut and in-plane normal tested, and every ledgered
number and acceptance anchor holds. Supported inputs are correct. The
remaining defect is that some unsupported oblique normals are accepted and
return wrong energies without raising. It is a guard defect, not a physics
defect. Once the guard is tested on $\hat{\mathbf n}\cdot\hat{\mathbf s}$ and
pinned, this record supports `anchored`. Never `signed-off`.

### Final addendum: cut-normal guard (uncommitted worktree diff on `83a312f9f`)

`_biaxial_roll_deg` now tests the cut directly. It forms the Cartesian cosine
$c=\lvert\hat{\mathbf n}\cdot\hat{\mathbf s}\rvert$ between the reciprocal
vectors of `normal_hkl` and `surface_hkl`, and raises unless
$\min(c,1-c)\le10^{-9}$. It also raises when there is no declared cut. The
earlier single-probe check remains as a secondary guard. This is the criterion
derived above ($\hat{\mathbf s}$ an eigenvector of $F$). Using reciprocal
vectors makes it valid for non-orthogonal cells too.

Reran the independent probes on the current diff:

- **Oblique normals now raise.** (100), (010), (111), (101) and (210) on the
  Si (440) cut are all refused.
- **Allowed normals are unchanged.** In-plane normals (001), $(1\bar10)$ and
  $(1\bar12)$ on (440) are still accepted and equal the reference (for
  example (311) with $(1\bar10)$: $-1.512088$ in both). The Si (440) film
  sweep worst residual is $1.08\times10^{-9}$ of the shift. Diamond (400)
  normals (400), (010) and (011) equal the reference: $+0.778383$;
  $+0.257799$ / $-0.580068$; $-0.999001$.
- **Limits are still bitwise.** For $a=0$ and $\varepsilon\to0$, isotropic and
  biaxial, the ensemble equals the direct call bit for bit.
- **No catalog crystal loses support.** None declares `beam_uvw` without
  `surface_hkl`, so the new no-cut refusal removes no catalog case.
- **Tests:** 20/20 tests pass in the two anchor files.

Minor note, not a discrepancy: the tolerance is asymmetric. On the "normal to
the cut" side, $c\le10^{-9}$ allows $10^{-9}$ rad. On the "along the cut"
side, $1-c\le10^{-9}$ allows $\theta\le\sqrt{2\times10^{-9}}\approx4.5\times10^{-5}$
rad. Integer Miller indices on catalog cells do not reach that window, so it
has no practical effect. A symmetric angle test would be tidier.

**Final verdict: `verified` (supports `anchored`).** The independent
re-derivation matches the implementation for the following:

- quadrature (carried over, code unchanged);
- isotropic strain;
- biaxial film and in-plane normals, under both the classical and recoil
  roots, with the rebuild roll undone through the tilt and detector azimuths;
- refusal of oblique normals;
- the CBS and PXR levers;
- the planar plumbing;
- bitwise $a\to0$ and $\varepsilon\to0$ limits.

The acceptance anchors are present and green: $a\to0$, $\varepsilon\to0$, and
the CBS shift against analytic $\delta E/E$. So are the new biaxial pins
(Si (440) film, diamond (400) in-plane normals, oblique refusal). This verdict
applies to the worktree diff as reviewed; it must be committed unchanged for
the verdict to carry. Suggested ledger change: `Status: anchored` once that
diff lands. Extend Notes with the re-verification outcome, and extend Checks
with the diamond (400) and oblique-refusal pins. Never `signed-off`.
