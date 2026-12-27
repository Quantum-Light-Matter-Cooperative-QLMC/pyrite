# `cxr-nonresonant-multiwave`

**Decision for [#2185](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2185).**
Keep the current PXR/CBS scorer. The
[homogeneous Maxwell field](xray-in-medium-resonance.md#cxr-mean-field-normalization)
contains $1/\varepsilon_0$ on PXR alone. Other terms at the same order
can reverse the predicted change. Even the optical part depends on how an atomic scattering factor is
extended to virtual waves. The following derivation establishes the
coefficients for two specified models. Neither supplies a material-independent
correction or a prediction for a detector band.

## Independent derivation

A fresh verifier derived the expansion and the single-site integral from
the ledger, signatures, docstrings and primary sources before reading the
implementation. The calculation uses the spinless transition current of
[the leading CBS and PXR elements](cbs-amplitude.md), the wave equation
of {cite:t}`shi2024recoil`, supplementary Eq. (S7), and the relative sign
of {cite:t}`feranchuk2000`, Eqs. (13)–(15). The second iteration below is
derived here.

### What is held fixed

Count each susceptibility and each static potential divided by its
energy gap as first degree in a common coupling parameter. Consider a
nonzero reciprocal vector $\mathbf g$, a fixed external polarization and
a regular, isolated line. Use a static infinite crystal for the internal
scattering. The outgoing wave is taken out of the propagator. Its propagation,
interface matching, polarization rotation, width and escape attenuation
are outside this amplitude.

Let $r=\hbar c$ in eV Å, $\omega=E_\gamma/r$ and
$\mathbf k=\omega\hat{\mathbf n}$ in inverse Å. Electron momenta below
include a factor $c$ and are in eV. At the vacuum root of
{cite:t}`shi2024recoil`, Eq. (6), with the reciprocal label reversed,

$$
\begin{aligned}
 E(\mathbf p)&=\sqrt{(m_e c^2)^2+p^2}, &
 \mathbf p_f&=\mathbf p_i-r(\mathbf k+\mathbf g), &
 E_i-E_f&=r\omega .
\end{aligned}
$$

The scorer already moves the root and wavevector with the real index.
Evaluating an **additional quadratic** term at this leading root changes
it only at cubic order if the denominators and form factors are smooth.
This step is nonuniform near diffraction poles and absorption edges.

Write $\mathbf q_t=\mathbf k+\mathbf t$ with vector subscripts abbreviated.
Define the two free electron gaps and a dimensionless current by

$$
\begin{aligned}
 d_i(a)&=E_i-E(\mathbf p_i-r\mathbf a), &
 d_f(b)&=E_f-E(\mathbf p_f+r\mathbf b),\\
 \mathbf j_{ab}&=
 \frac{\mathbf p_i-r\mathbf a+\mathbf p_f+r\mathbf b}
 {E(\mathbf p_i-r\mathbf a)+E(\mathbf p_f+r\mathbf b)} .
\end{aligned}
$$

For $\mathbf a+\mathbf b=\mathbf g-\mathbf t$, the difference of the two
squared energies gives $r\mathbf q_t\cdot\mathbf j_{ab}=r\omega-d_i(a)+d_f(b)$.
In particular $\mathbf q_g\cdot\mathbf j_{00}=\omega$. A uniform static
potential cancels between the two states at fixed local kinetic energy.

### Mean field and the leading amplitude

For a local scalar dielectric the Fourier Maxwell operator and the
dimensionless field operator in the line convention are

$$
\begin{aligned}
 M_\varepsilon(\mathbf q)&=(q^2-\varepsilon\omega^2)I-\mathbf q\mathbf q^T,\\
 F_\varepsilon(\mathbf q)&=-\omega^2 M_\varepsilon^{-1}
 =\frac{\mathbf q\mathbf q^T/\varepsilon-\omega^2I}
 {q^2-\varepsilon\omega^2},\qquad F_t=F_1(\mathbf q_t).
\end{aligned}
$$

The vacuum longitudinal eigenvalue is $+1$. The transverse eigenvalue
is $-\omega^2/(q^2-\omega^2)$. Keep both until the final projection
$\Pi=I-\hat{\mathbf n}\hat{\mathbf n}^T$.
Write $\chi_a$ for the emission coefficient and $-U_a$ for the electron
potential in eV. The two orderings of supplementary Eqs. (S12)–(S15) of
{cite:t}`shi2024recoil`, with the convective current, give

$$
\mathbf P=\chi_g F_g\mathbf j_{00},\qquad
\mathbf C=U_g\left(\frac{\mathbf j_{g0}}{d_i(g)}
                   +\frac{\mathbf j_{0g}}{d_f(g)}\right),\qquad
\mathbf A_1=\Pi(\mathbf P+\mathbf C).
$$

Set $\varepsilon_r=1+\operatorname{Re}\chi_0$. At fixed real kinematics
the coded PXR term is $\chi_g\varepsilon_r F_{\varepsilon_r}(\mathbf q_g)\mathbf j_{00}$
through the required order. The virtual field uses $1+\chi_0$.
Differentiating the inverse gives $\partial_\varepsilon F_\varepsilon=-F_\varepsilon^2$.
After subtracting the real-index terms already present, the missing part is

$$
\Delta\mathbf A_{\rm mean}=
-\operatorname{Re}\chi_0\,\mathbf P
-i\operatorname{Im}\chi_0\, F_g\mathbf P .
$$

The first term is $2\delta\,\mathbf P$ to this order. The second is the
loss in the **virtual** field. Complex division of the real-kinematics
numerator alone would miss the transverse propagator change. Neither term
rescales $\mathbf C$.

### All regular pairs

In the incoming electron state an insertion gives $-U_a/d_i(a)$.
For the outgoing bra it gives $-U_b/d_f(b)$. This follows by iterating
the stationary free resolvent with potential $-U$. For the radiation,
a source $\mathbf J_t$ drives the internal waves according to

$$
 M_1(\mathbf q_t)\mathbf E_t
 =\omega^2\left(\mathbf J_t+\sum_s\chi_{s-t}\mathbf E_s\right).
$$

The amplitude before projection is $-\mathbf J_0-\sum_t\chi_t\mathbf E_t$.
Every further optical insertion therefore contributes $-F_t\chi$.
Exclude the external wave $t=0$ and separate the homogeneous insertion
already treated at $t=g$.

Sum over **ordered** pairs $\mathbf a+\mathbf b=\mathbf g$ with neither
vector zero. The optical term visits the intermediate wave $\mathbf k+\mathbf a$.
The mixed term permits either electron ordering. The static term puts
both scatterings before emission, one on each side, or both after it.

$$
\begin{aligned}
 \Delta\mathbf A_{\chi\chi}
 &=-\sum_{a+b=g}'\chi_a\chi_b F_aF_g\mathbf j_{00},\\
 \Delta\mathbf A_{\chi U}
 &=-\sum_{a+b=g}'\chi_a U_b F_a
 \left(\frac{\mathbf j_{b0}}{d_i(b)}+\frac{\mathbf j_{0b}}{d_f(b)}\right),\\
 \Delta\mathbf A_{UU}
 &=-\sum_{a+b=g}' U_a U_b
 \left(\frac{\mathbf j_{g0}}{d_i(g)d_i(a)}
       +\frac{\mathbf j_{ab}}{d_i(a)d_f(b)}
       +\frac{\mathbf j_{0g}}{d_f(g)d_f(b)}\right).
\end{aligned}
$$

Interchanging $a,b$ in the last denominator gives the same complete sum.
There is no symmetry factor. The gap terms in the current identity cancel
between orderings for a local potential. Normalization and nondegenerate
energy shifts start at second degree and multiply a nonzero-reflection
amplitude that itself starts at first degree. They enter at third degree.
This exhausts the regular second iteration of the stated equations.

For the sum $\Delta\mathbf A$ including the mean and any site subtraction,
the reported change in line intensity is

$$
 10^6\,\frac{2\operatorname{Re}(\mathbf A_1^\dagger\Pi\Delta\mathbf A)}
                   {\mathbf A_1^\dagger\mathbf A_1}
 \quad\text{ppm}.
$$

There is no squared correction. With $U=0$ only the optical terms remain.
With $\chi_0=0$ both mean increments vanish, while nonzero reciprocal
components can still scatter. Scaling **all** couplings to zero recovers
the current amplitude to leading order. A zero leading intensity has no
relative correction.

## Which atomic response is already present?

Put $X=-r_e\lambda^2/(\pi V)$ with the **vacuum** wavelength and cell
volume $V$. Use the scorer's conjugated negative reflection, so the basis
phase is positive and the anomalous imaginary part is negative inside
the atomic factor. For a fully occupied independent-atom cell,

$$
\begin{aligned}
 f_j(a)&=f_{0j}(|\mathbf a|)+f'_j(E_\gamma)-i f''_j(E_\gamma),\\
 D(a)&=\exp[-(B_\perp|\mathbf a_\perp|^2+B_{33}a_z^2)/(4\pi)^2],\\
 \chi_a&=X\sum_j e^{i\mathbf a\cdot\mathbf R_j}D(a)f_j(a),\\
 U_a&=\frac{4\pi e^2}{Va^2}
       \sum_j e^{i\mathbf a\cdot\mathbf R_j}D(a)[Z_j-f_{0j}(|\mathbf a|)] .
\end{aligned}
$$

Here $B$ is in Å² and $e^2$ is in eV Å. The forward $\chi_0$ uses exactly
$Z_j$ for $f_{0j}(0)$. The [susceptibility](pxr-amplitude.md) follows
{cite:t}`feranchuk2000`, Eq. (3). The static Poisson potential contains
the ground-state screening charge. It carries no anomalous factors.
Neither table sums successive scatterings of the **projectile**.

The {cite:t}`waasmaier1995` fits describe electron-density form factors
over $0\leq|\mathbf a|/(4\pi)\leq6$ Å$^{-1}$. The
{cite:t}`chantler1995` forward scattering and attenuation tabulation
(section 2, Eqs. 3–6, with the updates of {cite:t}`chantler2000`) supplies
dispersion and absorption by an atom. Extending those corrections
independently of momentum is an assumption. The data do not specify a
two-momentum transition operator for a longitudinal virtual incident
wave and an off-shell scattered wave. For example, {cite:t}`korol2006`,
Eqs. (5), (10)–(12) in the preprint, distinguish longitudinal and
transverse target responses.

This ambiguity survives even if the leading emission amplitude is known.
For a candidate scalar vertex $t(\mathbf p,\mathbf q)$ consider multiplying
it by

$$
 1+C\,b(\mathbf p)b(\mathbf q)
 \frac{|\mathbf p-\mathbf q|^2}{|\mathbf p-\mathbf q|^2+\omega^2},
 \qquad b(\mathbf p)=\frac{p^2-\omega^2}{p^2+\omega^2}.
$$

The multiplier is symmetric and equals one for forward scattering and
when either leg is a real photon. It preserves all those constraints for
every $C$ but changes the internal optical iteration. This example
demonstrates missing information, without proposing a microscopic model.

### Smooth medium or isolated optical sites

For a smooth thermally averaged dielectric, use the optical pair as
written. Alternatively, suppose the same scalar factors approximate
**dressed isolated optical sites**, each already including its entire
single-atom response. In the transition-operator expansion of
{cite:t}`mishchenko2016`, Eqs. (143), (148), two successive scattering
events must then occur at different physical sites.

To remove the same site from a product of means, put
$\mathbf a=\mathbf p-\mathbf k$ and $\mathbf b=\mathbf q_g-\mathbf p$.
Summing over the position of that one site enforces only the total
transfer $\mathbf g$. The intermediate wavevector is continuous.
The site Fourier volume is $VX D(a)f_j(a)$. The density of one copy
per cell cancels one factor of $V$. Add the following term to the
negative optical iteration,

$$
 \Delta\mathbf A_{\rm site}=
 \frac{X^2 V}{(2\pi)^3}\sum_j e^{i\mathbf g\cdot\mathbf R_j}
 \int d^3p\,D(a)D(b)f_j(a)f_j(b)
 F_1(\mathbf p)F_g\mathbf j_{00}.
$$

Translated copies of that atom in other cells remain. Independent site
displacements give $D(a)D(b)$ for the product being removed. A correlated
hit twice on the *same* displaced atom would instead carry $D(g)$.
The calculation keeps the electron potential smooth in both comparisons.
It does not model correlations of static and optical fluctuations,
atomic overlap, or a microscopic matching of the response near the atom.
Subtracting the optical site from the mixed or static terms has no basis
in these tables.

There is an outgoing pole in the continuum. With $H(s)$ the angular
integral of the numerator including $s^2$ from the volume element,
the emission convention gives, for $R>\omega$,

$$
\begin{aligned}
 \int_0^R \frac{H(s)\,ds}{s^2-\omega^2-i0}
 &=\int_0^R\frac{H(s)-H(\omega)}{s^2-\omega^2}\,ds\\
 &\quad+\frac{H(\omega)}{2\omega}
 \left[\ln\frac{R-\omega}{R+\omega}+i\pi\right].
\end{aligned}
$$

The residue fixes the sign. The subtracted integrand is regular, including
at a coincident quadrature node. A constant high-momentum vertex with
no thermal damping would give a longitudinal integral growing as $R^3$.
Convergence with positive $B$ tests the specified continuation only.

## Near diffraction conditions

Small $\mathbf v\cdot\mathbf a$ is neither necessary nor sufficient for
a pole. For either electron step $\mathbf s$ use the full recoil gap

$$
 E(\mathbf p)-E(\mathbf p+\mathbf s)
 =-\frac{(2\mathbf p+\mathbf s)\cdot\mathbf s}{E(\mathbf p)+E(\mathbf p+\mathbf s)} .
$$

At zero dot product the gap is finite for nonzero $\mathbf s$. A real
diffraction degeneracy occurs when the numerator vanishes. For example,
the 20 keV h-BN (002) line at 119° and zero crystal roll has
$d_f(330)=-0.010316$ eV and $|U_{330}|=0.037649$ eV. That single outgoing
component has magnitude 3.65. Deleting it would redefine the result.

On the retained pair set define three side-wave norms

$$
 m_i=\left\|\frac{U_a}{d_i(a)}\right\|_2,\quad
 m_f=\left\|\frac{U_a}{d_f(a)}\right\|_2,\quad
 m_\gamma=\left\|\chi_a\max\left(1,\frac{\omega^2}{|q_a^2-\omega^2|}\right)\right\|_2 .
$$

The photon factor is the operator norm of $F_a$. The check withholds the
entire lattice result if any one of the norms exceeds 0.2. At that value the first
electron side components alone have 4% squared weight relative to the
central component. A gap indistinguishable from zero at 64 machine epsilons
of the parent energy, or of $\omega^2$ for photon detuning, also precludes
a regular calculation. There is no per-wave cut on projected velocity or
fitted width. The norm criterion is a rejection screen. It bounds neither
higher iterations nor the relative error of a weak or cancelling line.

## h-BN central rays

Run `OPENBLAS_NUM_THREADS=1 pixi run --locked python -m checks.cxr_medium_2185`.
Use 20 keV incident energy, 17° tilt, 130° tilt azimuth and lab observation
angles 119° and 165°. Crystal roll is an additional rotation about the
sample normal. The catalog has $B_{33}=1.73$ Å² for the axial reflections.
Taking $B_\perp=B_{33}$ for intermediate waves is an explicit scenario.
The transverse data remain unresolved in
[#1482](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1482).

At zero roll both (002) rays fail, with $m_f=3.65$ and $0.402$.
For a sensitivity check sample 240 rolls from 0° to 59.75° in 0.25°
steps at cutoff 32 Å$^{-1}$. The maximum electron norm over both (002)
rays was at least one at 67 rolls and at most 0.2 at 51 rolls. Its
minimum was 0.1069, so a 0.1 screen admits no joint point. These are grid
counts, with no angular probability or inferred azimuthal mean.

The table uses **50.25° roll**, chosen so all eight lines pass the 0.2
screen. The largest norm is 0.1673 or smaller. Columns after energy are
linear interference in ppm of that line, rounded separately. The smooth
model sums the real mean, loss, optical pair, mixed and static columns.
The dressed model also adds the signed site column. Large values on the
higher harmonics warrant particular caution about higher orders.

| $l$ | Angle | eV | Real mean | Loss | $\chi\chi$ | $\chi U$ | $UU$ | Site | Dressed total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 119° | 846.90 | 2274 | −9.24 | 6356 | −16530 | −12775 | −7052 | −27736 |
| 2 | 165° | 760.32 | 2865 | −13.82 | 7245 | 22579 | 5888 | −8184 | 30378 |
| 4 | 119° | 1677.21 | 416 | −0.62 | 2472 | −42454 | −45283 | −2279 | −87128 |
| 4 | 165° | 1508.05 | 542 | −1.01 | 3450 | 23351 | 21367 | −2943 | 45766 |
| 6 | 119° | 2490.72 | 145 | −0.09 | 1188 | −50465 | −84341 | −1101 | −134574 |
| 6 | 165° | 2242.97 | 191 | −0.15 | 1434 | −24320 | −44148 | −1417 | −68259 |
| 8 | 119° | 3287.23 | 71 | −0.02 | 847 | −53175 | −119298 | −681 | −172236 |
| 8 | 165° | 2964.87 | 94 | −0.04 | 982 | −58798 | −116426 | −861 | −175010 |

For (002) the optical subtotal including the mean is +8621 and +10096 ppm
for the smooth model. Removing the same site leaves +1569 and +1912 ppm.
With $f_0$ alone the latter become +1468 and +1799 ppm.
The ratio to the real mean is model dependent. The signs of the mixed
and static terms also depend on roll.

| (002) roll | $B_\perp$ (Å²) | Dressed total at 119° (ppm) | At 165° (ppm) |
| ---: | ---: | ---: | ---: |
| 23° | 1.73 | −23725 | −50961 |
| 41.5° | 1.73 | +14291 | −12736 |
| 41.5° | 0.865 | +18588 | −16676 |
| 41.5° | 0.4325 | +20598 | −23351 |

The last two rows test sensitivity without assigning a transverse
displacement to h-BN. For the nominal table, retain
$\max(|\mathbf a|,|\mathbf b|)\le R$ and use the same radius for the
continuum in $\mathbf p$. There are 37,761 ordered pairs for (002) at
$R=40$ Å$^{-1}$. Use $N$ Gauss–Legendre nodes in polar cosine,
$2N$ uniform azimuths and $4N$ Gauss–Legendre radial nodes. One extra
radial node avoids evaluating a removable singularity numerically.

Against $(R,N)=(48,20)$, the largest absolute difference among any of the
eight lines' individual terms or totals was below 0.37, 0.0035 and 0.00004 ppm
at $(24,8)$, $(32,12)$ and $(40,16)$ respectively. The last of these
gives the table. For the smaller transverse factors the change from
$(56,20)$ to $(64,24)$ was below 0.0002 ppm. These are numerical
refinements within the atomic fit domain. They cannot resolve model error.

## Standard materials and cost

Add `--standard` to the command above. For each of 21 standard materials
and nine catalog beam energies take the first positive axial reflection
in the selected families, 45° tilt, 135° tilt azimuth, zero crystal roll
and the standard 90° central ray. The comparison fixes a single crystallite
even for HOPG. No texture, thickness, trajectory, line profile or detector
integration enters. The displayed mean range spans all 21 materials at
each energy. The last two columns give **all** admitted lattice totals.

| Beam (keV) | Real mean range (ppm) | h-BN dressed (ppm) | HOPG dressed (ppm) |
| ---: | ---: | ---: | ---: |
| 30 | +1044 to +18920 | −11912 | — |
| 40 | +1685 to +15313 | — | +5537 |
| 50 | +1395 to +12975 | +20308 | +23318 |
| 60 | −513 to +11318 | — | — |
| 100 | +811 to +7892 | −10963 | — |
| 150 | +616 to +6041 | −3011 | — |
| 200 | +518 to +5287 | −2177 | — |
| 250 | +459 to +5244 | −1598 | — |
| 300 | +420 to +5453 | −1939 | — |

For 180 of 189 lines, the side-wave screen precludes a combined result.
The script first checks $R=9$ Å$^{-1}$. Each partial squared norm is a
lower bound because every summand is nonnegative. Surviving rays use
$(56,20)$. The check prints the cutoff reached and both totals, marking
excluded lines `withheld`. The nine admitted dressed totals agree with
$(40,16)$ within 0.001 ppm.
A threshold of 0.1 would leave five lines. The separate loss term over all
rays ranges from −318 to −0.003 ppm. The mean columns are fixed-frequency
diagnostics even on rejected lines. In particular the NbTe₂ 60 keV ray
at 583.78 eV is near the Te M4 edge at 583.4 eV in the atomic database.
The mixing screen does not test edge proximity.

On a Core i7-13620H with Python 3.13.18, NumPy 2.5.5, CPU FP64 and one
OpenBLAS thread, the h-BN and standard runs took 3.54 and 3.60–3.71 s,
respectively, including interpreter startup. Peak resident memory was
at most 238372 and 322880 KiB in two runs. These deterministic calculations
use no random seed.

With `--timing` both arms use the same two prepared h-BN (002) rays at
50.25° roll. Each of two runs warmed both arms once and alternated their
order for five measured pairs. Over the ten pairs the direct Python
calculation including the mean terms took a median 0.563 ms (0.484–0.607 ms).
Adding the lattice and site calculation at $(40,16)$ raised that to
71.66 ms (71.18–75.09 ms). The median paired increment was 71.10 ms
for two rays. Peak RSS was at most 183448 KiB. A separate
75 ms profile attributed 27 ms cumulatively to the pair amplitudes and
17 ms to the site integral. NumPy reductions took 29 ms across the whole
call, overlapping both. This measures the diagnostic only. Production
does no extra work and its numerical results are unchanged.

## Independent checks and verdict

The fresh-context re-derivation **matches** for the two model choices.
Units, limiting cases, signs and normalization pass. The verifier found
two numerical issues. A coincident radial node now changes the quadrature
order, and the $f_0$ comparison uses the same dispersion switch at every
vertex, including elements for which the production table always enables
anomalous factors. The verifier retested both fixes.

- A separate four-mode calculation at the 119° (002) point used
  $(1,0,-1)$ and $(-1,0,3)$, with complex test couplings
  $\chi=(0.02+0.01i,-0.028-0.008i)$ and $U=(4.9-3.9i,-5.3+1.5i)$ eV.
  The even part of the coupled solution at scales 0.05 and 0.025, extrapolated
  to zero, agreed to relative vector errors of $5.6\times10^{-14}$,
  $3.2\times10^{-12}$ and $7.1\times10^{-12}$ for the three paths.
- For the site integral the verifier expanded each atomic fit including
  the anomalous constant as a sum of six Gaussians. Set
  $\alpha_j=(B+b_j)/(4\pi)^2$ for fit exponents $b_j$, including $b_6=0$.
  Each product at radial momentum $s$ has angular dependence
  $\exp(t\hat{\mathbf n}\cdot\hat{\mathbf v})$ with
  $\mathbf v=\alpha_i\mathbf k+\alpha_j\mathbf q_g$ and $t=2s|\mathbf v|$.
  The angular second moment is
  $4\pi[(i_0(t)-i_2(t))I/3+i_2(t)\hat{\mathbf v}\hat{\mathbf v}^T]$
  with modified spherical Bessel functions $i_l$. Adaptive Cauchy quadrature
  plus the residue gave −7051.774861 and −8183.610833 ppm for (002) at
  the two angles with $R=40$ Å$^{-1}$ and catalog $hc=12398.4198$ eV Å.
  The vector integrals agreed within $3.2\times10^{-15}$ relative.

{source}`tests/checks/test_cxr_medium_2185.py` pins these two site values
and tests an independent coupled system, the direct production amplitude,
complex mean derivative, analytic continuum residue, recoil degeneracies,
pair symmetry, phase convention and convergence. The research check is
{source}`checks/cxr_medium_2185.py`. The verdict is `rederived` for the
conditional expansion. The atomic continuation and the treatment of strongly
mixed waves still require independent physical input.
