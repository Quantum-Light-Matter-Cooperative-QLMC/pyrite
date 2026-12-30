# `optical-finite-boundary-field`

## Claim and source

- Claim: vector equivalent surface currents with the finite-distance outgoing Green function are a candidate finite-radiator TR/DR model; DR can be emitted without an electron crossing the material.
- Code: `src/pyrite/montecarlo/spectrum/optical_finite_screen.py::{circular_pec_transition_field, observe_screen_green, hemisphere_energy_per_eV}`; transport handoff `src/pyrite/montecarlo/spectrum/optical_finite_transport.py::entrance_pec_screens_from_crossings`.
- Sources: Shkvarunets and Fiorito, arXiv:0712.2848 (PRSTAB 11, 012801), Eqs. (15), (17), (19)–(25); Ginzburg–Frank backward TR from a perfect conductor as the infinite-screen limit.
- Units: SI. Two-sided temporal Fourier transform $\tilde{\mathbf E}(\omega)=\int\mathbf E(t)\,e^{+i\omega t}\,dt$ in V·s/m; $k_0=\omega/c$; output J/eV.
- Frozen revision: commit `3a98f542` (fresh-context verifier, 2026-10-23).

The derivation was written from the ledger row and the docstrings. The implementation bodies were read afterwards.

## Independent derivation

### Incident field of an oblique uniformly moving charge

A charge $q$ with velocity $\mathbf v=v\,\hat{\mathbf d}$ passes $\mathbf r_0=(x_0,y_0,0)$ at $t_0$. For a point $\mathbf u=\mathbf r-\mathbf r_0$ in the plane $z=0$, write $\mathbf p=\mathbf u-\hat{\mathbf d}(\hat{\mathbf d}\cdot\mathbf u)$, $b=|\mathbf p|$, $a=b/\gamma$, and $s=t-t_0-\hat{\mathbf d}\cdot\mathbf u/v$. The exact field is

$$
\mathbf E(t)=\frac{q\gamma\,(\mathbf p-\hat{\mathbf d}\,v s)}{4\pi\varepsilon_0\,(\gamma^2v^2s^2+b^2)^{3/2}} .
$$

With $\tau=\gamma v s/b$, $x=\omega b/(\gamma v)=\omega a/v$, and the integrals

$$
\int_{-\infty}^{\infty}\frac{\cos x\tau}{(1+\tau^2)^{3/2}}\,d\tau=2xK_1(x),
\qquad
\int_{-\infty}^{\infty}\frac{\tau\sin x\tau}{(1+\tau^2)^{3/2}}\,d\tau=2xK_0(x)
$$

(the second by parts from $\int\cos x\tau\,(1+\tau^2)^{-1/2}d\tau=2K_0(x)$), the transform is

$$
\boxed{\tilde{\mathbf E}_{\rm inc}(\mathbf u,\omega)=\frac{q\,\omega}{2\pi\varepsilon_0\gamma^2v^2}\,
e^{i\omega(t_0+\hat{\mathbf d}\cdot\mathbf u/v)}
\Bigl[\frac{\mathbf p}{a}K_1\!\Bigl(\frac{\omega a}{v}\Bigr)-i\,\hat{\mathbf d}\,K_0\!\Bigl(\frac{\omega a}{v}\Bigr)\Bigr]} .
$$

Units: $q\omega/(\varepsilon_0 v^2)$ is C·s$^{-1}$/(F·m$^{-1}$·m$^2$s$^{-2}$) $=$ V·s/m. For normal incidence ($\hat{\mathbf d}=-\hat{\mathbf z}$, $\mathbf p=\mathbf u$, $\mathbf p/a=\gamma\hat{\boldsymbol\rho}$) the tangential part is the radial

$$
\tilde E_\rho=\frac{q\,\kappa}{2\pi\varepsilon_0 v}K_1(\kappa\rho),\qquad \kappa=\frac{\omega}{\gamma v},
$$

the stated $q\kappa K_1(\kappa r)/(2\pi\varepsilon_0|v_z|)$. The longitudinal ($K_0$) term is purely normal at normal incidence and acquires a tangential projection $\hat{\mathbf d}_t K_0$ only for oblique incidence; the phase $\hat{\mathbf d}\cdot\mathbf u/v$ is the transverse incidence-time sweep. Both require the full speed $v$, not $v_z$.

As a second, independent representation (used numerically below), the source $\rho=q\delta(\mathbf r-\mathbf v t)$ has $\tilde\rho(\mathbf k,\omega)=2\pi q\,\delta(\omega-\mathbf k\cdot\mathbf v)$, and with $e^{-i\omega t}$ time dependence $\tilde{\mathbf E}=i(\omega\mathbf v/c^2-\mathbf k)\tilde\rho/[\varepsilon_0(k^2-k_0^2)]$. Integrating over $k_z$ gives the plane angular spectrum

$$
\mathbf A_{\rm inc}(\mathbf k_t)=\int\tilde{\mathbf E}_{\rm inc}\,e^{-i\mathbf k_t\cdot\boldsymbol\rho}\,d^2\rho
=\frac{i\,q\,(\omega\mathbf v/c^2-\mathbf k)}{\varepsilon_0\,|v_z|\,(k^2-k_0^2)}\Big|_{k_z=(\omega-\mathbf k_t\cdot\mathbf v_t)/v_z} .
$$

### PEC boundary and equivalent sheet

On a perfect conductor the total tangential field vanishes, so the scattered field obeys $\tilde{\mathbf E}_{s,t}=-\tilde{\mathbf E}_{{\rm inc},t}$ on the metal (Shkvarunets–Fiorito Eq. 15). The scattered field is source-free in the half-space $z>0$ containing the incoming charge and the backward radiation, so it is fixed by its tangential trace on the whole plane (Smythe/Rayleigh–Sommerfeld vector form, equivalent to a doubled magnetic sheet $2\,\tilde{\mathbf E}_s\times\hat{\mathbf z}$ radiating in free space):

$$
\tilde{\mathbf E}(\mathbf r)=2\nabla_{\mathbf r}\times\int\bigl(\hat{\mathbf z}\times\tilde{\mathbf E}_s(\mathbf r')\bigr)G\,dA'
=2\int\nabla_{\mathbf r}G(\mathbf r-\mathbf r')\times\bigl(\hat{\mathbf z}\times\tilde{\mathbf E}_s(\mathbf r')\bigr)dA',
\qquad G(R)=\frac{e^{+ik_0R}}{4\pi R},
$$

$$
\nabla_{\mathbf r}G=\hat{\mathbf R}\Bigl(ik_0-\frac1R\Bigr)G ,
$$

which keeps the exact $1/R$ and $1/R^2$ terms. With $\int E\,e^{+i\omega t}dt$, a delay $\Delta t$ multiplies by $e^{+i\omega\Delta t}$, so $e^{+ik_0R}$ is the retarded (outgoing) choice. Factor and sign check: a uniform $\tilde{\mathbf E}_s=E_0\hat{\mathbf x}$ gives $\hat{\mathbf R}\times\hat{\mathbf y}$ whose $\hat{\mathbf x}$ part integrates to $-2\pi z\int_z^\infty G'(R)\,dR=2\pi zG(z)=e^{ik_0z}/2$, so $\tilde{\mathbf E}=E_0\hat{\mathbf x}e^{ik_0z}$: factor 2 and sign are exact.

The model sets $\tilde{\mathbf E}_{s,t}=0$ off the metal. This is exact for an unbounded screen and is the physical-optics (Kirchhoff-type) approximation for a bounded disc or an aperture; the true scattered trace off the metal is not zero. It is the stated source model, not an identity.

### Energy and the angular quadrature

Let $\mathbf A(\mathbf k_t)=\int\tilde{\mathbf E}_{s,t}e^{-i\mathbf k_t\cdot\boldsymbol\rho}d^2\rho$ (V·s·m). Each plane wave has $E_z=-\mathbf k_t\cdot\mathbf A/k_z$ and Poynting flux $\propto(k_z/k_0)|\mathbf E|^2/Z_0$. Parseval for the two-sided transform, $\int f g\,dt=\pi^{-1}\int_0^\infty\operatorname{Re}\tilde f\tilde g^*d\omega$, gives

$$
\frac{dU}{d\omega}=\frac{1}{4\pi^3Z_0}\int_{k_t<k_0}d^2k\,\frac{k_z}{k_0}\Bigl(|\mathbf A|^2+\frac{|\mathbf k_t\cdot\mathbf A|^2}{k_z^2}\Bigr).
$$

With $u=\cos\theta=k_z/k_0$ and $\mathbf k_t=k_0\sin\theta\,\hat{\mathbf n}$, $d^2k=k_t\,dk_t\,d\phi=k_0^2u\,du\,d\phi$ and

$$
\frac{dU}{d\omega}=\frac{k_0^2}{4\pi^3Z_0}\int_0^1\!du\int_0^{2\pi}\!d\phi\,\bigl(u^2|\mathbf A|^2+(1-u^2)|\hat{\mathbf n}\cdot\mathbf A|^2\bigr),
\qquad \frac{dU}{dE}=\frac{1}{\hbar}\frac{dU}{d\omega}.
$$

The $1/k_z$ factor cancels, so the $u$-integrand is a polynomial in $u$ times a smooth transform. The same result follows from the far field of the Green integral, $\tilde{\mathbf E}\to(ik_0e^{ik_0r}/2\pi r)\,\hat{\mathbf r}\times(\hat{\mathbf z}\times\mathbf A)$, with $d^2U/d\omega\,d\Omega=r^2|\tilde{\mathbf E}|^2/(\pi Z_0)$. Hence the angular density is

$$
\frac{d^2U}{d\omega\,d\Omega}=\frac{k_0^2}{4\pi^3Z_0}\bigl(\cos^2\theta|\mathbf A|^2+|\hat{\mathbf r}_t\cdot\mathbf A|^2\bigr).
$$

A plane-sampled $(\pi Z_0)^{-1}\int|\tilde{\mathbf E}|^2dA$ equals this only for paraxial fields or on a far sphere; it is not the exact propagating flux on a finite plane.

### Limits

- Zero screen: $\tilde{\mathbf E}_s\equiv0$, so the field and energy vanish.
- Aperture DR without crossing (annulus $\rho_i<\rho<\rho_o$, charge through the hole): $\tilde{\mathbf E}_s\ne0$ on the metal because $K_1(\kappa\rho)$ is nonzero, so emission occurs with no crossing; for $\kappa\rho_i\gg1$ the amplitude falls like $e^{-\kappa\rho_i}$.
- Large disc, normal incidence: $\int\hat{\boldsymbol\rho}K_1(\kappa\rho)e^{-i\mathbf k_t\cdot\boldsymbol\rho}d^2\rho=-2\pi i\hat{\mathbf n}k_t/[\kappa(k_t^2+\kappa^2)]$, so $|\mathbf A|^2=q^2k_t^2/[\varepsilon_0^2v^2(k_t^2+\kappa^2)^2]$ with $\mathbf A\parallel\hat{\mathbf n}$, and $k_t^2+\kappa^2=k_0^2(1-\beta^2\cos^2\theta)/\beta^2$. Using $Z_0\varepsilon_0^2c^2=\varepsilon_0c$,

$$
\frac{d^2U}{d\omega\,d\Omega}=\frac{q^2\beta^2\sin^2\theta}{4\pi^3\varepsilon_0c\,(1-\beta^2\cos^2\theta)^2},
$$

the Ginzburg–Frank conductor result. Its hemisphere integral is

$$
\frac{dU}{d\omega}=\frac{q^2}{4\pi^2\varepsilon_0c}\Bigl[\frac{1+\beta^2}{2\beta}\ln\frac{1+\beta}{1-\beta}-1\Bigr],
$$

which tends to $q^2\beta^2/(3\pi^2\varepsilon_0c)$ as $\beta\to0$.

## Cheap filters

| Check | Result |
|---|---|
| Units | $q\omega/(\varepsilon_0v^2)$ is V·s/m; $\mathbf A$ is V·s·m; $k_0^2\lvert\mathbf A\rvert^2/Z_0$ is J·s $=dU/d\omega$; dividing by $\hbar$ gives J/eV. Pass. |
| Limits | Zero screen gives zero; annulus gives nonzero DR without a crossing, decaying as $e^{-\kappa\rho_i}$; large disc gives Ginzburg–Frank, angularly and hemisphere-integrated. Pass. |
| Conventions | $\int E\,e^{+i\omega t}dt$ gives retarded $e^{+ik_0R}$ and arrival phase $e^{+i\omega t_0}$; the Smythe form has factor 2 and $+$ sign (uniform plane-wave test); the tangential $K_0$ term and the phase $\hat{\mathbf d}\cdot\mathbf u/v$ use the full speed $v$. Pass. |

## Comparison with the implementation

- `circular_pec_transition_field`: `perp = u - unit*(unit·u)`, with `perp_z = -unit[2]*projection` because $u_z=0$. `a = |perp|/gamma`, argument $\omega a/v$, phase `exp(1j*omega*(arrival_time_s + projection/speed))`, prefactor `-charge_c*omega/(2*pi*eps0*gamma**2*speed**2)` and bracket `perp/a*K1 - 1j*unit*K0` (x,y only), all on the metal mask $\rho_i\le\rho\le\rho_o$. This is exactly $-\tilde{\mathbf E}_{{\rm inc},t}$ of the boxed formula, with $\omega=E/\hbar$.
- `observe_screen_green`: `kernel = exp(1j*k0*rr)*(1j*k0*rr - 1)/(4*pi*rr**3)` is $G'(R)/R$, so $\nabla G=\mathbf R\,G'/R$. The code's components $(-2R_zE_x,\,-2R_zE_y,\,2(R_xE_x+R_yE_y))\cdot$`kernel` are $2\,\mathbf R\times(\hat{\mathbf z}\times\tilde{\mathbf E}_s)\,G'/R=2[\hat{\mathbf z}(\mathbf R\cdot\tilde{\mathbf E}_s)-\tilde{\mathbf E}_sR_z]G'/R$. Pixel-centre quadrature uses $dA=$`dx_m*dy_m`, with $R_z$ measured from `field.z_m`. Matches, including the $1/R^2$ term.
- `hemisphere_energy_per_eV`: Gauss–Legendre nodes $u=(t+1)/2$, weights $w/2$, uniform $\phi$ with $2\pi/n_\phi$. The direct transform is $e^{-i\mathbf k_t\cdot\boldsymbol\rho}$ times `dx*dy`, $F_z=-(\mathbf k_t\cdot\mathbf F)/k_z$, and the sum $\sum w\,k_zk_0u\,|\mathbf F|^2/(4\pi^3Z_0\hbar)$. This is $\frac{1}{4\pi^3Z_0\hbar}\int k_0^2u\,du\,d\phi\,(k_z/k_0)|\mathbf F|^2$, the derived expression with the stated Jacobian. Matches.
- `spectral_energy_per_eV` (same normalization, not an anchor of this claim): $\sum(k_z/k_0)|{\rm FFT}|^2\,dx\,dy/(n_xn_y\pi Z_0\hbar)$ is the discrete Parseval form of the same flux. `far_field_photons_per_eV_sr` uses $k_0^2\cos^2\theta(|\mathbf A|^2+|\mathbf k_t\cdot\mathbf A|^2/k_z^2)$, which equals $k_0^2(\cos^2\theta|\mathbf A|^2+|\hat{\mathbf r}_t\cdot\mathbf A|^2)$. Both match.
- `entrance_pec_screens_from_crossings`: $(x,y,z)\to(x,-y,-z)$ is a proper rotation (det $+1$) applied to the offset and to $\boldsymbol\beta$, giving $\beta_z<0$ for an entering $+z$ electron. It uses $\gamma=1+T/m_ec^2$ with $m_ec^2=510.99895$ keV, charge $-e$, and $t_0=(t-t_{\rm origin})[\text{Å}]\cdot10^{-10}/c$. The entry row is vacuum $\to$ layer 0 at interface 0, one per history $0..M-1$, at $z=0$. Matches the stated handoff.

### Independent numerical checks

Scripts used only `scipy.constants`, scipy special functions and quadrature, and the public entry points under test. No implementation helper served as a reference.

1. Oblique incident field: at $E=1.5$ eV, $\boldsymbol\beta=(0.25,-0.15,-0.8)$, an off-node intercept and $t_0=3$ fs, the direct time integral of the exact moving-charge field ($\tau=\sinh x$ substitution, dense trapezoid) agrees with `circular_pec_transition_field` $=-\tilde{\mathbf E}_{{\rm inc},t}$ to $\le3\times10^{-8}$ at 4 points. The boxed closed form agrees with the code to $8\times10^{-10}$, a CODATA constant difference.
2. Normal-incidence large disc, 30 keV ($\beta=0.3284$), 1 eV, $R=1.5$ µm ($\kappa R\approx22$): `hemisphere_energy_per_eV` divided by the closed-form Ginzburg–Frank hemisphere gives $0.9999947$ ($n=256$) and $0.9999997$ ($n=512$) with the charge centred. With the charge offset by a fraction of a pixel, the ratio is $1.0162/1.0041/1.0018$ at pitch $12.9/6.4/4.3$ nm, converging as pitch$^2$. This is sampling of the integrable $1/\rho$ source near the axis, not a normalization error.
3. Oblique 30° incidence, same $\beta$ and energy: the independent reference is the infinite-plane angular spectrum $\mathbf A_{\rm inc}(\mathbf k_t)$ from the $k$-space charge field, integrated with $d^2U/d\omega\,d\Omega$. It equals $0.7625$ of the normal GF hemisphere; the same integrator reproduces the normal GF closed form to $10^{-12}$. The code's 1.5 µm oblique disc gives $1.0053$ ($n=512$) and $1.0023$ ($n=768$) of this reference, converging as pitch$^2$.
4. Aperture DR (annulus $0.1$–$1.5$ µm, charge through the hole, no crossing): a 1-D Hankel reference $\int_{\rho_i}^{\rho_o}\rho K_1(\kappa\rho)J_1(k_t\rho)\,d\rho$ gives $0.4126$ of GF. The code gives $1.0017$ ($n=512$) and $1.0031$ ($n=768$) of it. The non-monotone 0.2–0.3% residual comes from the staircase hole edge at $\rho_i=1.5\kappa^{-1}$.
5. Green far field: for the 1.5 µm disc observed at $r=0.5$ mm, $r^2|\tilde{\mathbf E}|^2/(\pi Z_0)$ from `observe_screen_green` equals the Ginzburg–Frank angular density to 5 digits at $\theta=20^\circ,45^\circ,70^\circ$.
6. Green near field (1/$R^2$ terms): for a 0.4 µm disc, the reference is an independent Hankel angular-spectrum integral that includes evanescent waves, $E_\rho=(2\pi)^{-1}\int k\,a(k)\,iJ_1(k\rho)e^{ik_zz}dk$ and $E_z=-(2\pi)^{-1}\int k^2a(k)k_z^{-1}J_0(k\rho)e^{ik_zz}dk$. At $(\rho,z)=(0.2\,\mu{\rm m},\lambda/4)$ and $(0.6\,\mu{\rm m},\lambda/2)$, `observe_screen_green` agrees to $1$–$2\times10^{-5}$ in both $E_x$ and $E_z$, with zero phase difference.
7. A zero-radius screen gives an identically zero field and zero hemisphere energy.

## Adjudication

No divergent factor, sign, exponent, unit or convention. The oblique incident transform, the PEC sign, the factor-2 Smythe/magnetic-sheet Green curl with its exact $1/R$ and $1/R^2$ terms, the two-sided-transform energy normalization with $1/\hbar$, the $d^2k=k_0^2u\,du\,d\phi$ Jacobian, and the transport handoff all match the independent derivation. Verdict: **rederived**.

What this does and does not establish:

- It establishes the stated *model*: tangential source $-\tilde{\mathbf E}_{{\rm inc},t}$ on the metal and zero elsewhere. That source is exact for an unbounded PEC and is a physical-optics (Kirchhoff-type) approximation for a bounded disc or aperture, where the true scattered trace off the metal does not vanish. The ledger's "candidate" wording is appropriate; no published finite-disc or DR benchmark was reproduced. Schmidt et al. Fig. 7 remains the proposed anchor.
- Shkvarunets–Fiorito equation numbers were not checked against the paper text in this context. The physics was rederived from Maxwell's equations and the vector Smythe identity.

### Findings

1. Low, wording: the physics page and the `spectral_energy_per_eV` docstring state $dU/d\omega=(\pi Z_0)^{-1}\int|\tilde{\mathbf E}|^2dA$. The code (correctly) uses the propagating normal flux $(k_z/k_0)|\tilde{\mathbf E}|^2$ in $k$-space, including $E_z$. The plane form holds only paraxially or on a far sphere. Suggest "the normal Poynting flux, $(\pi Z_0)^{-1}\int|\tilde{\mathbf E}|^2dA$ in the paraxial limit".
2. Low, consistency: the ledger quotes hemisphere-vs-GF agreement to $10^{-4}$, the physics page to $10^{-5}$. Check 2 gives $3\times10^{-7}$ for a centred charge and up to $4\times10^{-3}$ for a sub-pixel-offset charge at 6 nm pitch. A future anchor should state the intercept offset and pitch.
3. Low, scope: state the physical-optics validity envelope explicitly (screen and hole dimensions $\gg\lambda$, edge distances $\gg\lambda$) beside the existing "induced-current approximation" phrase.

### Caveats

- The incident field is that of an infinite straight trajectory, the standard PEC-image construction; no finite-track, deflection or thickness effects.
- All checks are synthetic and numerical; no measured data.


## Independent backend-scope re-derivation (2026-10-23)

This fresh verifier read the ledger row, public signatures/docstrings and research
requirements, and resolved the primary sources before inspecting implementation
bodies, tests, diffs, or the earlier sections of this document. This section was
appended before implementation inspection. Scope: oblique moving-charge PEC
source, actual-electron realization sums, weighted distinct-electron angular
moments and finite-plane bilinear flux under explicit NumPy/CuPy selection.

Sources: [Shkvarunets and Fiorito](https://arxiv.org/pdf/0712.2848), Eq. (8)
including the longitudinal field, Eq. (15) for the tangential boundary and
Eqs. (17), (19)–(25) for outgoing vector propagation;
[Schmidt et al.](https://arxiv.org/html/1803.00608), Eq. (4) for the uniformly
moving charge, Eq. (6) for the Ginzburg–Frank limit and Eqs. (11)–(15)
for finite-radius propagation. These establish the physical-optics model;
a finite mask is not an exact finite-body Maxwell solution.

### Derivation recorded before code inspection

Use the temporal transform $\widetilde{\mathbf E}(\omega)= \int\mathbf E(t)e^{i\omega t}\,dt$, with inverse time dependence
$e^{-i\omega t}$, and the spatial transform
$\widehat{\mathbf E}(\mathbf k_t)=\int\widetilde{\mathbf E} e^{-i\mathbf k_t\cdot\mathbf r_t}\,d^2r_t$.
Let $\mathbf d=\boldsymbol\beta/\beta$, $v=c\beta$,
$\gamma=(1-\beta^2)^{-1/2}$, $\mathbf u=(x-x_0,y-y_0,0)$,
$\ell=\mathbf d\cdot\mathbf u$, $\mathbf p=\mathbf u-\mathbf d\ell$,
$a=|\mathbf p|/\gamma$ and $\tau=t-t_0-\ell/v$.
The Lorentz-transformed Coulomb field becomes

$$
\mathbf E(t)=\frac{q}{4\pi\epsilon_0\gamma^2}
\frac{\mathbf p-\mathbf d v\tau}{(a^2+v^2\tau^2)^{3/2}}.
$$

Fourier integration of the even transverse term and odd longitudinal term gives

$$
\widetilde{\mathbf E}_{\rm inc}=
\frac{q\omega}{2\pi\epsilon_0\gamma^2v^2}
 e^{i\omega(t_0+\ell/v)}
\left[\frac{\mathbf p}{a}K_1\!\left(\frac{\omega a}{v}\right)
-i\mathbf d K_0\!\left(\frac{\omega a}{v}\right)\right].
$$

The odd term has the negative imaginary sign because $\int\tau (a^2+v^2\tau^2)^{-3/2}e^{i\omega\tau}d\tau$ is positive imaginary.
Both the incidence phase and Bessel arguments use the full speed, not its
normal component. The source is $\widetilde{\mathbf E}_t= -\chi_{\rm metal}\widetilde{\mathbf E}_{{\rm inc},t}$;
$\chi_{\rm metal}$ selects the disc or annulus about the screen centre.
The virtual incident field over a hole is not an outgoing source.

The prefactor has units $\mathrm{V\,s/m}$; the bracket is dimensionless.
At normal incidence the tangential longitudinal term vanishes, leaving
$q\omega K_1(\omega\rho/(\gamma v))/(2\pi\epsilon_0\gamma v^2)$
radially. Removing the metal gives zero. Charge reversal reverses the field;
arrival delay multiplies it by $e^{i\omega\Delta t}$.
The infinite-plane, resolved-grid limit must recover the absolute
Ginzburg–Frank angular yield, including its full $\beta$ dependence.
The trajectory singularity needs a stated grid regularization and convergence;
it does not alter the continuum formula away from the trajectory.

For outgoing vacuum modes, $k=\omega/c$, $k_z=\sqrt{k^2-k_t^2}$,
$\widehat E_z=-\mathbf k_t\cdot\widehat{\mathbf E}_t/k_z$.
Stationary phase of the inverse spatial transform gives the far-field
amplitude $r\mathbf E=-ik_z\widehat{\mathbf E}/(2\pi)$ up to a common
outgoing phase. Real-field Parseval gives positive-frequency energy
$\epsilon_0c|r\mathbf E|^2/\pi$ per angular frequency and solid angle.
Thus the photon density per eV and solid angle is

$$
\frac{d^2n}{dE_{\rm eV}\,d\Omega}
=\frac{\epsilon_0c\,k_z^2}{4\pi^3\hbar E_{\rm eV}}
 \left|\widehat{\mathbf E}\right|^2.
$$

For independent weighted samples define $p_j=w_j/\sum_lw_l$ and
$D=1-\sum_jp_j^2$. For vector responses $\mathbf A_j$,

$$
S=\sum_jp_j|\mathbf A_j|^2,\qquad
P=\frac{|\sum_jp_j\mathbf A_j|^2-
\sum_jp_j^2|\mathbf A_j|^2}{D}.
$$

The total bunch is $NS+N(N-1)P$, and the per-electron result is
$S+(N-1)P$. The denominator normalizes the distinct ordered sample pairs;
the squared weights in the subtraction are essential. This is the stated
self-normalized weighted independent-sample prescription, not a proof of
unbiasedness for arbitrary importance-sampling schemes. For equal weights it
reduces to the ordered-pair U-statistic. A zero denominator cannot estimate a
nonzero population pair term. An actual realization instead sums each physical
electron field once and takes its squared norm, with no Monte Carlo pair
subtraction; coincident responses give $N^2$, and $N=1$ gives the self term.

At finite distance replace the norm by the real bilinear normal flux. With
$\mathbf H=(\mathbf k\times\mathbf E)/(\mu_0\omega)$ for each vacuum mode,

$$
S_z=\sum_jp_j\operatorname{Re}(\mathbf E_j\times\mathbf H_j^*)_z,
\quad
P_z=\frac{\operatorname{Re}[(\sum_jp_j\mathbf E_j)
\times(\sum_jp_j\mathbf H_j)^*]_z-
\sum_jp_j^2\operatorname{Re}(\mathbf E_j\times\mathbf H_j^*)_z}{D}.
$$

The photon flux is $[NS_z+N(N-1)P_z]/(\pi\hbar E_{\rm eV})$;
area integration uses the physical pixel area. Aperture and Jones operations
must act linearly on each field before these moments. The same weighted
subtraction must apply to the full electric–magnetic bilinear, not an
intensity surrogate. No monochromatic $1/2$ belongs in this temporal-transform
positive-frequency normalization. Individual interference estimates may be
negative and must retain their sign. Backend selection may change array
execution but must preserve all these phases, normalizations and bilinears.


### Scoped comparison after implementation inspection

The bodies were inspected only after the preceding derivation was appended.
`circular_pec_transition_field` matches the derived full-speed coefficient,
three-dimensional perpendicular distance, positive incidence/arrival phase,
negative imaginary longitudinal term, PEC minus sign and disc/annulus mask.
The singular sampled trajectory is rejected rather than regularized silently.
`_source_bessel_functions` selects SciPy on NumPy and `cupyx.scipy.special`
on the active CuPy backend. The backend change does not replace the physical
speed by its normal component or remove the longitudinal contribution.

`_moments` retains both transverse components and the Maxwell longitudinal
component in each norm. Its `sum_one` uses the first power of weight and
`sum_two` uses the second power. `finite_screen_bunch_angular` subtracts
`sum_two` from the norm of the weighted field sum and divides by
$W^2-W_2$, where $W=\sum_jw_j$ and $W_2=\sum_jw_j^2$.
Its prefactor contains $k_z^2(\Delta x\Delta y)^2$ divided by
$4\pi^3 Z_0\hbar E_{\rm eV}$ with $\hbar$ expressed in joule seconds
through `_HBAR_EV_S * _E_CHARGE_C`. Since $1/Z_0=\epsilon_0c$, this
matches the independently derived angular normalization. The pixel area
squared converts the unnormalized discrete FFT to the spatial integral.
The realization branch divides the unweighted field-sum norm by the history
count for the per-electron result, then restores the physical population for
the bunch result. `finite_screen_realization_field` sums the complex source
fields directly, rejecting sampled laws. `_validate_histories` refuses
macro-particle weights for a realization and insufficient histories for a
sampled population with pairs.

For analytic temporal laws, `_form_factor` multiplies the pair contribution
only; sampled and realization laws use unity because their field phases
already carry the timing. This preserves the distinction between a resolved
sampled arrival distribution and a separately specified independent temporal
law. It does not apply an extra temporal form factor to the self radiation.

`_bunch_plane_one` constructs each field using the selected backend and
propagates it before reducing the fields. `_plane_electric_magnetic` uses
$\widehat E_z=-(k_x\widehat E_x+k_y\widehat E_y)/k_z$ and
$\mathbf H=\mathbf k\times\mathbf E/(Z_0k)$, including complex $k_z$.
`_collected_energy` computes exactly
$\operatorname{Re}(E_xH_y^*-E_yH_x^*)$, integrates the same aperture weights
with $\Delta x\Delta y$, and divides by $\pi\hbar_{\rm eV\,s}$.
Its return is energy per eV; subsequent division by photon energy in joules
therefore reproduces the derived photon normalization. The finite-plane pair
subtraction uses squared-weight individual bilinear fluxes, the same
$W^2-W_2$ denominator, and the coherent sum of both electric and magnetic
fields. It does not substitute an electric-field norm for flux. The
realization branch returns the actual summed-field flux without pair
estimation. Jones filtering occurs before both electric and magnetic fields
are reconstructed, and the aperture weighting is common to all moments.

**Scoped verdict: rederived.** Units, continuum limits and phase/sign conventions
pass symbolically; no divergent factor, sign, exponent, unit, weight power,
pair denominator or flux convention was found in the requested backend scope.
This comparison does not execute accelerator parity, certify an arbitrary
importance-sampling law, or upgrade the physical-optics finite-screen model
to an exact finite-body solution. Existing broader physical limitations and
published-anchor requirements remain outside this backend audit.

Suggested ledger change: retain `rederived`; optionally record this fresh
source-first backend-scope verification in Checks, without claiming an anchor
or human sign-off.

## Fresh-context review of `finite_screen_spectral_convergence` (2026-11-08)

Scope: `optical_finite_convergence.py::finite_screen_spectral_convergence` at `b0860fbfa`. It is a numerical diagnostic, not a physics claim.

- **Simpson rule.** The rule is $\frac h3[f_0+f_n+4\sum f_{\rm odd}+2\sum f_{\rm even}]$ on odd node counts. Refinement uses $2(n-1)+1$ nodes. `np.linspace` nests exactly (checked for three bands), so the float-keyed cache reuses the earlier nodes.
- **Units.** Photons per eV are $(dU/dE)/(E\,e)$, with $dU/dE$ in J eV$^{-1}$ and $E\,e$ in J. This is correct.
- **Reference.** The large-disc reference integrates `ginzburg_frank_photons_per_eV_sr` over the hemisphere as $\pi\sum_iw_if(\theta_i)$, with $u=(t+1)/2$, $d\Omega=2\pi\,du$. In SI, $e^2/(4\pi^3\varepsilon_0c)=\alpha\hbar/\pi^2$, so it is the conductor Ginzburg–Frank form derived independently in `optical-ctr-population` above. That form is an independent closed form, not the finite-screen solver. The reference is valid for $R\gg\gamma\beta\lambda/2\pi$: at $\beta=0.95$ and 1 eV, $\gamma\beta\lambda/2\pi\approx0.6\,\mu$m, against $R=3\,\mu$m. The 1/E planar law makes the band count $f(1\,{\rm eV})\ln2$ exact. The $2\times10^{-3}$ pointwise tolerance is consistent with the residual edge term at $R/(\gamma\beta\lambda/2\pi)\approx5$.
- **Verdict.** **rederived** as a numerical diagnostic. No divergent factor or unit was found. Finite-aperture collection is not covered, as the page states.

## Fresh-context review of the Schmidt et al. finite-disc anchor (2026-11-09)

Scope: `tests/montecarlo/spectrum/test_optical_finite_schmidt.py` at `6e12e4de0`. Source read: Schmidt et al., arXiv:1803.00608, Sect. 2.3, pp. 6–8 (Eqs. (8)–(20), Figs. 5–7). The checks below use scipy and a scratch 2D quadrature. They do not use the PyRITE solver, except where the probe is labelled.

**Eq. (12) transcription.** The printed form is

$$
T(\theta,k)=\frac{ka}{\beta\gamma}J_0(ka\sin\theta)K_1\!\Bigl(\frac{ka}{\beta\gamma}\Bigr)+\frac{ka}{\beta^2\gamma^2\sin\theta}J_1(ka\sin\theta)K_0\!\Bigl(\frac{ka}{\beta\gamma}\Bigr),
$$

as in `_t_correction`. Its small-angle, $\beta=1$ form with $ka/\gamma=2\pi\xi$ and $\theta_s=\gamma\theta$ is Eq. (18), so the two printed equations are mutually consistent.

**Eq. (13) prefactor and the Eq. (12)–(13) identity.** The prefactor is $e^2k^4/(4\pi^3\varepsilon_0c\beta^4\gamma^2)$. Using $\int_0^\infty\rho J_1(b\rho)K_1(c\rho)\,d\rho=b/[c(b^2+c^2)]$ with $b=k\sin\theta$ and $c=k/\beta\gamma$, together with $1+\beta^2\gamma^2\sin^2\theta=\gamma^2(1-\beta^2\cos^2\theta)$, the $a\to\infty$ limit is

$$
\frac{d^2U}{d\omega\,d\Omega}=\frac{e^2\beta^2\sin^2\theta}{4\pi^3\varepsilon_0c\,(1-\beta^2\cos^2\theta)^2},
$$

the SI Ginzburg–Frank conductor form for $\omega>0$. The prefactor is therefore correct independently of the paper's $(2\pi)^{-3/2}$ Fourier convention in Eq. (9). Numerically, GF$\cdot(1-T)^2$ equals the prefactor times $|\int_0^a|^2$ to $5\times10^{-12}$ ($a=3$ and 30 mm, five angles).

**Unit conversion.** With $\tilde{\mathbf E}(\omega)=\int\mathbf E\,e^{i\omega t}dt$, Parseval gives $\int|\mathbf E|^2dt=\pi^{-1}\int_0^\infty|\tilde{\mathbf E}|^2d\omega$. Then $d^2U/d\omega\,d\Omega=R^2|\tilde{\mathbf E}|^2/(\pi Z_0)$, and photons per eV per sr follow by dividing by $\hbar_{\rm eV\,s}$ ($d\omega/dE$) and by $E\,e$ (photon energy in J). This matches `_solver_photons` and `_hankel_photons`.

**Fig. 6.** From Eq. (12): at $\xi=1$, $(1-T)^2=0.952,\,0.998,\,0.999$ at $\theta_s=0.01,\,1.4,\,2.4$; at $\xi=0.5$, $0.559,\,1.102,\,0.934$. For $\xi=0.5$ the maximum is 1.103 at $\theta_s=1.37$ and the minimum is 0.933 at 2.34. These agree with the plotted curves and with the test's values within 0.02.

**Fig. 7 lobes.** Read from the plot: (a) finite-disc peak at $\gamma\theta\approx4.6$, GF at 1. (b) near-field peak at about 3.2, secondary bump at about 6.5, far field at 1. All agree with the tested values. The published curves are individually normalized ("arbitrary units"). The absolute agreement is therefore with the paper's printed Eqs. (14)–(15), not with published numbers.

**Independence.** The reference is a 1D scalar paraxial Hankel quadrature. The solver is a 2D Cartesian magnetic-equivalent-current source with the exact retarded vector Green function. They share only the physical-optics source: the radial $K_1$ incident field on the disc and zero off it. Schmidt et al. assume the same (Eqs. (8)–(9)). The anchor checks absolute normalization, discretization and the Green operator against a published theoretical calculation. It does not test physical optics itself (edge fields, finite conductivity).

**Near-axis deviation in Fig. 7(b): the attribution is wrong.** The dropped phase terms of Eq. (10) were quantified with a scratch scalar Kirchhoff integral over $(\rho,\varphi)$. It uses the $x$-projection $E_\rho\cos\varphi$ and the exact $R'$. At the rim, $k\rho^4/8R^3=0.27$ rad as stated, but the source has decayed there ($K_1(6.3)$). Including the quartic term alone changes $|E|^2$ by $+7\times10^{-4}$ at $\gamma\theta=0.2$. All third- and fourth-order terms together change it by at most $4\times10^{-3}$ at $\gamma\theta\le9$. These terms cannot produce the 6 % deviation.

The solver's deviation is instead reproduced by the Smythe vector field. With $h=(ik-1/R')e^{ikR'}/R'$, the field components are $E_x\propto\int E_\rho\cos\varphi\,(D/R')\,h$ and $E_z\propto-\int E_\rho\,(x\cos\varphi-\rho)/R'\,h$.

| $\gamma\theta$ | 0.2 | 0.4 | 0.6 | 0.8 | 1.2 | 3.2 | 6.2 | 9.0 |
|---|---|---|---|---|---|---|---|---|
| solver / Eq. (15) − 1 (probe, $dx=0.1$ and 0.05 mm identical) | +0.0569 | +0.0141 | +0.0062 | +0.0033 | +0.0014 | +0.0001 | +0.0025 | −0.0040 |
| $(\lvert E_x\rvert^2+\lvert E_z\rvert^2)$ / Eq. (15) − 1, scratch Smythe | +0.0569 | +0.0142 | +0.0062 | +0.0033 | +0.0014 | +0.0001 | +0.0025 | −0.0040 |
| $\lvert E_x\rvert^2$ / Eq. (15) − 1, scratch Smythe | +0.0001 | +0.0001 | 0.0000 | −0.0002 | −0.0002 | −0.0004 | −0.0010 | −0.0117 |

The near-axis excess is the longitudinal field. $E_z$ is of order $(\rho/R)E_\rho$ with $a/D=0.15$, and it is finite on axis while the transverse field vanishes as $\theta$. That gives the $\theta^{-2}$ excess in $|\mathbf E|^2$. Eq. (15) is a transverse scalar quantity and drops $E_z$. The solver counts $|\mathbf E|^2$, including $E_z$, as the flux $R^2|\mathbf E|^2/Z_0$. For Fig. 7(a) ($a/D<10^{-3}$) the effect is absent. The probe there gives $-9\times10^{-4}$ at $dx=0.05$ mm (the test's step) and $\le3\times10^{-4}$ at 0.025 mm, i.e. discretization only.

The test comment and ledger note ("quartic Fresnel phase … differs by up to 6 %") have the right magnitude but the wrong cause. The 1 % comparison at $\gamma\theta\ge0.5$ is valid: the $E_z$ term is $\le0.62$ % at the test grid angles there (first node $\gamma\theta=0.6$; about 0.9 % would apply at exactly 0.5). Near the axis, which quantity is meant as "energy per sr" in the near zone ($|\mathbf E|^2$, $\mathbf S\cdot\hat{\mathbf r}$ or $\mathbf S\cdot\hat{\mathbf z}$) is a definition choice that the comparison does not settle.

**Verdict: anchored scope supported; no divergent factor.**

- Eq. (12)–(14) transcription, prefactor and unit conversion pass.
- Fig. 6 values and Fig. 7 lobes are reproduced.
- The Fig. 7(a) absolute agreement is $\le10^{-3}$, and the Fig. 7(b) agreement at $\gamma\theta\ge0.5$ is $\le0.62$ %.
- The near-axis cause is misattributed. This is a documentation finding, not a defect in the code.

Scope: published theoretical finite-disc calculation (physical-optics PEC, normal incidence, $\gamma=100$, $\lambda=0.3$ mm); no measurement. The tests pass (3 in 3 s).

### Owner disposition (2026-11-09)

Applied `anchored`, scoped to the published theoretical finite-disc calculation. The near-axis attribution was corrected from the quartic phase to the longitudinal $E_z$ in the ledger, the physics page and the test. The test now also pins transverse-only agreement with Eq. (15) to $2\times10^{-3}$ for $\gamma\theta\le3$.

## Measured slit diffraction radiation screen (2026-11-09)

Source: M. Castellano et al., *Phys. Rev. E* **63**, 056501 (2001), Sect. III–IV and Figs. 5–8.

Setup in the paper:

- Beam: 225 MeV, 1 nC.
- Screen: a 45° aluminized Si screen made of two 44 × 20 mm² halves, with a horizontal slit of width $a = 0$–10 mm.
- Collection: a 200 mm focal-length parabolic mirror with the screen at its front focus, followed by a Martin–Puplett interferometer that keeps only the vertical polarization.
- Measurement: total coherent power, normalized to the closed slit (Fig. 8 points: 1, 0.93, 0.755, 0.64, 0.535, 0.44 at $a = 0,2,\dots,10$ mm).

The paper's model (Eq. (3)) is the Fresnel image of the screen source at detector distance $b$. Neither $b$ nor the detector aperture is stated; both are deferred to its ref. [13].

`checks/castellano_slit_dr.py` covers the following:

- Source: the PEC source from `circular_pec_transition_field`, restricted to the projected slit screen (31.1 mm wide, halves 20 mm tall).
- Detection: the y-polarized image, with phase $\exp[ik\rho^2(1-b/f)/2f]$, integrated over a detector disc of angular radius $\theta_d$.
- Weighting: the digitized universal coherent curve of Fig. 7.

| | $\theta_d=0.02$ | 0.05 | 0.1 |
|---|---|---|---|
| $b=f$ (far field of the finite screen) | 0.459 | 0.322 | 0.208 |
| best $b/f\in\{2,3,5,7,10\}$ | 0.042 ($b/f=10$) | 0.037 ($b/f=5$) | 0.042 ($b/f=3$) |

(rms deviation from Fig. 8)

Reading:

- **Focal-plane detection is excluded.** The far field of a finite screen falls too slowly with slit width: 0.74–1.13 at 10 mm, against 0.44 measured. This agrees with the paper's conclusion that the actual collection geometry is needed.
- **Plausible near-field geometries match** to the digitization level, but only after fitting the two unpublished parameters. That makes this a consistency screen, not an anchor. The claim's status is unchanged.
- **Simplifications in the check:** a point electron (the 5 mm × 0.5 mm rms beam is ignored, as in the paper's model), projected normal incidence, and a scalar lens.
- **Ref. [13] checked (2026-11-09).** Castellano et al., NIM A 435, 297 (1999) is generic Kirchhoff theory for three schemes (diaphragm, focal-plane lens, image plane). It gives no TTF detector distance or aperture.
- **Model difference from ref. [13].** Its Eq. (15) truncates the pseudophoton spectrum at $\kappa\le k$ before restricting the field to the finite target. That truncation produces PRE Eq. (3)'s $J_0(k\rho)/\rho$ term. Our source keeps the full incident field.
- **Effect of that difference.** Rerunning the scan with their truncated source changes the ratios by less than 1 % for $b/f\le7$, at every aperture. It does not explain the focal-plane miss.
- **Interferometer topology (Leissner et al., PAC 1999, p. 2172; PRE ref. [15]).** No distances are given, but the optics are:
  - a parabola collimates the radiator light;
  - the Martin–Puplett splits and recombines it;
  - a second parabola focuses it onto horn-antenna pyroelectric detectors.

  With the radiator at the first focus and the detectors at the second, this is an imaging relay (NIM A 435, scheme (c)), not PRE Eq. (3)'s single lens with a free $b$.
- **Image-plane model.** The check filters the y image by the pupil half-angle $\theta_a$ and integrates it over a screen-referred detector disc $\rho_d$ (horn radius / magnification). PRE's "200 mrad" acceptance is ambiguous between full and half angle, so both readings are run:

  | $\rho_d$ [mm] | 5 | 7 | 10 | 12.5 | 15 | 20 | ∞ |
  |---|---|---|---|---|---|---|---|
  | rms, $\theta_a=0.1$ | 0.272 | 0.177 | **0.036** | 0.048 | 0.088 | 0.160 | 0.209 |
  | rms, $\theta_a=0.2$ | 0.303 | 0.209 | 0.111 | 0.054 | **0.017** | 0.052 | 0.085 |

  The $\rho_d\to\infty$ column equals focal-plane detection over the same pupil (Parseval, asserted to < 0.01; agreement 3e-3).
- **Reading of the image-plane result.** One free parameter fits Fig. 8 to the digitization level at 10–15 mm, which is a plausible horn footprint at near-unit magnification. Because that radius is unpublished, this is still a screen, not an anchor.
- **Relay geometry (Leissner, diploma thesis, PITHA 99/4, 1998, Ch. 4 and Sect. 7.1).**

  | Element | Value |
  |---|---|
  | Parabolas | both f = 200 mm, 85–90 mm apertures, 953 mm apart |
  | Radiator → first mirror | 220 mm (footnote 3: the focal distance could not be reached) |
  | Exit window | Ø ≈ 60 mm at 130 mm |
  | Horns | 55.9 mm mouth → 6.2 mm throat, 83 mm long |
  | Pyro crystals | Ø 5 mm |

  - Two equal focal lengths image the radiator at unit magnification for any mirror spacing. The 20 mm offset leaves a residual defocus of $B\approx-20$ mm, which changes the ratios by about 0.001.
  - The first mirror fixes the pupil half-angle at 0.20–0.22 rad, which is PRE's "200 mrad".
- **Horn acceptance.** Brightness conservation fixes the horn throughput, $\pi^2 r_t^2$, but not its shape in phase space. Three readings with equal étendue and no fitted parameter:

  | Horn reading | Fig. 8 rms |
  |---|---|
  | Disc of radius $r_t/\sin\theta_a$ under the full pupil | 0.015 (throat, 0.20), 0.035 (throat, 0.22), 0.053 (crystal, 0.20), 0.086 (crystal, 0.22) |
  | Whole mouth at the image, angles $\le\arcsin(r_t/r_{\rm mouth}) = 0.111$ rad | 0.191 |
  | Throat at the image plane | 0.435–0.438 |

- **Reading:**
  - With the published geometry, the solver reproduces the measured slit dependence to within the digitization level, with no fitted parameter, under the disc horn reading.
  - The other readings of the same étendue do not reproduce it, so the agreement is conditional on the horn's phase-space acceptance.
  - It is also conditional on the 1998 TR-station distances applying to the 2000 DR run, which used the same interferometer (PRE ref. [15]).
  - This is a model-conditional consistency, not an anchor. The claim's status is unchanged.
  - The check's screening criterion is *separation*: every disc variant is below 0.10 and every other reading is above 0.15. Thresholds were set after seeing these results.
- **Path to an anchor:** a horn acceptance model (multimode conical-horn pattern at 0.05–0.4 THz) or a measured horn/detector angular response. With it, pin the predicted curve.

## Subpixel source integration (2026-12-24, issue #616)

Fresh-context check at `bfe2e35d3`. The quantity under review is the action
of `circular_pec_transition_field(..., subpixel_core=True)` on a smooth
observation kernel. Start with the uniformly moving charge above and the
PEC condition (Shkvarunets and Fiorito, Eq. (15)). Write
$\mathbf u=h r\mathbf n$, where $h$ is the square pixel pitch in metres,
$r$ is dimensionless and $\mathbf n$ a unit vector in the plane. Put
$\mathbf m=\mathbf n-\hat{\mathbf d}(\hat{\mathbf d}\cdot\mathbf n)$.
Since $K_1(x)\sim 1/x$ and $K_0(x)$ grows only logarithmically, the
outgoing tangential field $\mathbf F=-\tilde{\mathbf E}_{\rm inc,t}$ satisfies

$$
\lim_{r\to0} r\mathbf F=
-\frac{q e^{i\omega t_0}}{2\pi\varepsilon_0 v h}
\frac{\mathbf m_t}{|\mathbf m|^2}.
$$

Thus a polar integral exists even for a hit exactly on a grid node.
For a radial core weight $w$ supported inside metal, interpolate the
observation kernel $G$ with cardinal polynomials $L_j$. Exchanging sum
and integral in the core contribution gives

$$
\int w\mathbf F G\,dA\simeq h^2\sum_j G_j\mathbf D_j,
\qquad
\mathbf D_j=\int w(r) r\mathbf F L_j\,dr\,d\phi .
$$

The complementary point weights are $(1-w)\mathbf F$. No conjugation is
involved. Partition of unity preserves the core integral for constant
$G$, and the weights retain V s/m. For normal incidence opposite angles
cancel for constant $G$, while the first radial moment survives.

**Comparison.** `_deposit_core` uses 24 Gauss nodes over five pitches
and 48 equally spaced angles. Its radial Jacobian and tensor product
of 12 cardinal functions per axis match the expression above.
The complement vanishes as $r^6$, so omitting the exact hit is valid.
The furthest stencil corner is at most $6\sqrt{2}$ pitches away,
inside the nine-pitch metal margin.

For an independent numerical check use $G=\exp(-i\mathbf k\cdot\mathbf u)$
on the infinite plane. Set $\mathbf d=\hat{\mathbf d}_t$,
$A=I-\mathbf d\mathbf d^T$, $a=\omega/(\gamma v)$ and
$\mathbf p=\mathbf k-\omega\mathbf d/v$. Changing variables to
$A^{1/2}\mathbf u$ in the transform of $K_0$ and differentiating in
space for the $K_1$ term gives

$$
\int \mathbf F G\,dA =
\frac{i q\omega e^{i\omega t_0}}{\varepsilon_0\gamma^2v^2\sqrt{\det A}}
\frac{\gamma\mathbf p/a+\mathbf d}{a^2+\mathbf p^T A^{-1}\mathbf p}.
$$

At 1 eV, $\mathbf k=(0.6,-0.3)\omega/c$, $t_0=1.2$ fs, intercept
$(50,-50)$ nm and $\beta_z=-0.33$, a 3 µm disc extends more than
40 decay lengths from the intercept. Relative complex vector errors
on CPU for pitches 100, 50 and 25 nm were respectively
$2.96,0.96,0.56$ in units of $10^{-5}$ at normal incidence and
$1.46,1.48,0.76$ in the same units for $\beta_x=0.033$, $\beta_y=0$.
The first pitch puts the hit on a node. **Rederived** for smooth
kernels. These errors need not decrease at every step and do not
establish accuracy for arbitrary propagation distances.

## Upstream aperture drift

A fresh review of `_pec_screens` at `f88dcb717` rederived the launch
handoff from straight vacuum motion. For a launch at $z=0$ with unit
direction $\mathbf u$, $u_z>0$, the upstream plane at $-g$ is a distance
$L=g/u_z$ back along the trajectory. For kinetic energy $K$ use
$\gamma=1+K/(m_ec^2)$ and $\beta=\sqrt{1-\gamma^{-2}}$. In launch
coordinates (Å), subtract $L\mathbf u$ from position and $L/\beta$
from the clock $ct$. After subtracting the screen centre and clock origin,
rotate position and velocity by $\mathrm{diag}(1,-1,-1)$. For transverse
position and time this gives

$$
(x',y')=10^{-10}(x_0-Lu_x-x_c,-y_0+Lu_y+y_c),\qquad
t'=\frac{10^{-10}}{c}(ct_0-ct_{\rm ref}-L/\beta).
$$

Here $c$ is in m/s, the result in m and s. Normal incidence shifts
only the clock during drift. As $g\to0^+$ the launch state is recovered
in screen coordinates. Every scored primary must pass strictly inside
the hole, including primaries that miss the downstream target.

`test_upstream_vacuum_drift_preserves_phase_and_checks_clearance`
checks a 3–4–5 trajectory at $\gamma=2$. The path is 500 Å,
the local offset is $(40,-15)$ Å and the relative clock in Å is
$100-500/\beta$. `test_run_case_through_hole_from_launch_snapshots`
replayed eight primaries without material rows at the reviewed revision.
A common time shift cancelled and the flux was 64 times the single-electron
flux. The [current fixture](../../physics/radiation-physics/optical-wavefront-and-detectors.md)
checks the same quadratic scaling for three primaries on CPU and eight on GPU. Both tests
passed. The handoff is rederived independently of the published disc
anchor. Neither test validates the physical-optics aperture approximation.
