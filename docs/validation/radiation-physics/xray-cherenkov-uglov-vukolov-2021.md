# Soft X-ray Cherenkov radiation from oxidized Be and Si

## Independent derivation

[Uglov & Vukolov (2021), §2 and Appendix A](https://arxiv.org/pdf/2103.00579#page=13)
use the total electron energy $5.7\,\mathrm{MeV}$, hence
$\gamma=5.7\,\mathrm{MeV}/(m_e c^2)$ and $\beta^2=1-\gamma^{-2}$.
Take $+z$ downstream, $E=\hbar\omega$ in eV, $K=E/(\hbar c)$ in
$\mathrm{nm}^{-1}$ and fields proportional to $e^{-i\omega t}$.
The imaginary part in Eq. (2.1) means $\epsilon=1+\chi'+i\chi''$
with $\chi''\geq0$. For a vacuum ray $(s,0,k_3)$, Eq. (A.8) gives
$s=\sin\theta$, $k_3=\cos\theta$ and $k_j=\sqrt{\epsilon_j-s^2}$
on the outgoing branch with nonnegative imaginary part and positive real part
for propagating waves.

For each transverse polarization $\lambda$, send a unit electric plane wave
back from the detector through the same reciprocal stack. Lorentz reciprocity
projects the moving charge's current onto this field without conjugating
the material response. Choose the common phase so the dimensionless outgoing
amplitude is

$$
F_\lambda=-i\omega\int_{-\infty}^{\infty}
\boldsymbol{\beta}\cdot\mathbf E^{\rm rec}_\lambda(\mathbf r(t))
e^{i\omega t}\,dt .
$$

The far-zone Fourier field has magnitude $Z_0 e\lvert F_\lambda\rvert/(4\pi r)$.
The positive-frequency energy flux is
$r^2\lvert\widetilde{\mathbf E}\rvert^2/(\pi Z_0)$ per angular frequency
and solid angle. Dividing by photon energy and using $d\omega=dE/\hbar$ gives

$$
\frac{d^2N}{dE\,d\Omega}
=\frac{\alpha}{4\pi^2 E}\sum_\lambda\lvert F_\lambda\rvert^2 .
$$

For normal incidence only TM contributes. Put the foil at $z<-a$, oxide
at $-a<z<0$ and vacuum at $z>0$. The incident reciprocal wave has
transverse phase $e^{-iKs x}$. Write $h=-Z_0H_y$, so $E_z=-sh/\epsilon$
and the tangential electric field is $\pm k_j h/\epsilon_j$ for waves toward
decreasing and increasing $z$, respectively. Let $h$ have amplitudes $t$ in
the foil, $d,u$ in the oxide referenced to $-a$, and $1,r$ in vacuum
referenced to zero. Define

$$
\begin{aligned}
p&=e^{iKak_2},\qquad b=e^{-iKa/\beta},\\
P_\pm&=\epsilon_1 k_2\pm\epsilon_2 k_1,\qquad
L_\pm=k_2\pm\epsilon_2 k_3,\\
A&=\frac{p}{P_+L_+-P_-L_-p^2}.
\end{aligned}
$$

Continuity requires $d+u=t$, $k_2(d-u)/\epsilon_2=k_1t/\epsilon_1$,
$d/p+up=1+r$ and $k_2(d/p-up)/\epsilon_2=k_3(1-r)$.
Thus $A=A_\parallel$ of Eq. (A.9) and

$$
\begin{aligned}
t&=4A\epsilon_1\epsilon_2k_2k_3,\qquad
(d,u)=2A\epsilon_2k_3(P_+,P_-),\\
r&=-L_-/L_++4A\epsilon_2 k_2 k_3 P_-p/L_+ .
\end{aligned}
$$

Integrating $iKs\,h(z)e^{iKz/\beta}/\epsilon$ along the track with adiabatic
convergence in vacuum gives

$$
\begin{aligned}
\frac{F_p}{\beta s}
={}&\frac{tb}{\epsilon_1(1-\beta k_1)}
+\frac{d(p^{-1}-b)}{\epsilon_2(1-\beta k_2)}
+\frac{u(p-b)}{\epsilon_2(1+\beta k_2)}\\
&-\frac{1}{1-\beta k_3}-\frac{r}{1+\beta k_3}.
\end{aligned}
$$

Splitting $r$ into its two terms gives twice the six amplitudes of
Eqs. (A.2)–(A.7) in order. Their coherent sum yields Eq. (A.1),
$\alpha\beta^2 s^2\lvert\sum B\rvert^2/(\pi^2 E)$ photons per eV per sr
per electron. The product $A/p$ stays finite for an opaque oxide.

The foil entrance contribution decays as $e^{-K\,{\rm Im}(k_1)D}$ for foil
thickness $D$. The semi-infinite limit requires that factor to be small at
the energy considered. The forward pole satisfies $1-\beta k_1=0$ in the
transparent limit, or $s^2=\chi'-(\gamma^2-1)^{-1}$. Positive absorption
broadens it. Adding an independent Cherenkov intensity would double count
radiation. Matched vacuum cancels, $a=0$ gives the bare foil interface, and
normal incidence gives zero on axis at finite loss.

## Mirror and detector

Convert [Henke forward factors](https://henke.lbl.gov/optical_constants/intro.html)
to this time convention using
$n=1-r_e\lambda^2\sum_j N_j(f_{1j}-if_{2j})/(2\pi)$ and $\epsilon=n^2$,
with number density $N_j$ in inverse cubic length and wavelength $\lambda=2\pi/K$.
The [CXRO tables](https://henke.lbl.gov/optical_constants/asf.html) flag
missing low-energy $f_1$ values. The 12–30 eV response needs a separate model.
An upward chemical shift $\Delta$ samples the affected edge at $E-\Delta$.

For ray $\hat{\mathbf n}$ and mirror normal $\hat{\mathbf m}$, the grazing
sine is $g=\lvert\hat{\mathbf n}\cdot\hat{\mathbf m}\rvert$. Set
$q_j=\sqrt{\epsilon_j-1+g^2}$, $Y_s=q_j$ and $Y_p=q_j/\epsilon_j$.
Starting with zero return in the substrate,
[Parratt recursion](https://doi.org/10.1103/PhysRev.95.359) combines the
interface amplitude $r_{ij}=(Y_i-Y_j)/(Y_i+Y_j)$ and the deeper return $X_j$
across thickness $d_j$ as

$$
X_i=\frac{r_{ij}+X_j e^{2iKq_jd_j}}
{1+r_{ij}X_j e^{2iKq_jd_j}},\qquad R_\lambda=\lvert X_{0,\lambda}\rvert^2.
$$

For normalized beam weights $w_b$ and outgoing transverse vectors $\mathbf F_b$,
form $C=\alpha\sum_b w_b\,{\rm Re}(\mathbf F_b\mathbf F_b^\dagger)/(4\pi^2E)$.
With mirror basis $\hat{\mathbf s}\parallel\hat{\mathbf n}\times\hat{\mathbf m}$
and $\hat{\mathbf p}=\hat{\mathbf s}\times\hat{\mathbf n}$, the scan in counts
per sr per electron is

$$
\frac{1}{\Omega_{\rm acc}}\int_{\rm acc}d\Omega\int dE\,
\eta(E)\,[f+(1-f)T_{\rm NC}(E)]
\sum_{\lambda=s,p}R_\lambda\,\hat{\mathbf e}_\lambda^T C\hat{\mathbf e}_\lambda .
$$

[Sections 3–4 and Fig. 11](https://arxiv.org/pdf/2103.00579#page=8) give a
$6.5^\circ$ viewing angle, nominal half-widths $0.67^\circ,0.74^\circ$,
oxide thicknesses 180 nm for Be and 70 nm for Si, and pinhole fraction
$f=0.015$. Normalize the angular average by the same window used for
integration. Unit reflectances recover $\operatorname{tr} C$, an opaque filter
passes fraction $f$, and zero detector efficiency gives zero counts.
The oxide, low-energy response and angular acceptance limit interpretation
of the absolute scale.

## Comparison with the implementation

The fresh-context derivation above preceded inspection of the implementation.

| Quantity | Checked source |
|---|---|
| Outgoing Cartesian field | {source}`src/pyrite/montecarlo/spectrum/transition_radiation.py::planar_transition_radiation` |
| Polarization tensor | {source}`checks/xray_cherenkov_588.py::coherency` |
| Independent six-term intensity | {source}`tests/checks/test_xray_cherenkov_588.py::_appendix_a` |

The outgoing Cartesian field $\mathbf a$ returned by `planar_transition_radiation`
uses the entrance crossing as its time origin. With $L$ the finite stack
thickness in nm and
$q=(1-\hat{\mathbf n}_\perp\cdot\boldsymbol{\beta}_\perp)/\beta_z$,
the reciprocal amplitude above satisfies

$$
\mathbf a=-i\,e^{iKLq}\frac{2\pi\sqrt{\alpha}}{E n_z}\mathbf F .
$$

The phase cancels in `coherency`.
Its factor $E n_z^2/(16\pi^4)$ therefore gives the required photon density.
Layer thicknesses convert from nm to Å once. The six terms in `_appendix_a` reproduce
Eqs. (A.2)–(A.7){cite:p}`uglov2021`, including the two negative reflected
vacuum terms. The code uses $\alpha^{-1}=137.035999$ versus the paper's
rounded $137.04$, a $0.0029\%$ scale difference. `source_peak` uses the
paper's approximate $\gamma^{-2}$ for the reported threshold interval.
The field calculation retains the exact velocity.

Independent reciprocal-wave integration agreed within $7\times10^{-14}$
in relative tensor norm across eight cases including bare and oxidized
exits and tilted tracks through a finite foil. At $6.5^\circ$, the 99.52 eV,
70 nm test gives $0.00195782843$ photons per eV per sr per electron.
Direct layer-by-layer Fresnel recursion agreed within $8\times10^{-16}$
absolute for 216 power reflectances spanning zero, one and 100 periods.
A separate seven-energy Si/SiO₂ fold with nine rays and nine beam directions
agreed within $2\times10^{-14}$ relative at $52^\circ$ and $62^\circ$.

The material calculation keeps $\epsilon\simeq1+2(n-1)$ through first order
in density from [Henke et al., Eq. (3)](https://ned.ipac.caltech.edu/level5/Sept16/Henke/Henke.pdf#page=4){cite:p}`henke1993`.
The corresponding filter intensity transmission is
$\exp[-Kd\,{\rm Im}(\epsilon)]$. Independent SI-unit evaluation agreed
within $10^{-15}$ absolute. At 12 eV the modeled $\lvert\epsilon-1\rvert$
reaches 1.74 for Be, 2.59 for Si and 1.98 for the filter. The omitted
quadratic term can be large there. These checks establish implementation
agreement for the specified approximation. They leave the low-energy
background and fitted leakage physically uncertain.

The native [Fig. 11 panels](https://arxiv.org/pdf/2103.00579v4#page=12)
support all 18 Be and 28 Si markers, including the overlapping Si pair.
The 45 fit ordinates agree within one pixel. The last Si marker has no
visible bar or corresponding fit. Independent least squares gives an
effective fraction of $3.9235\%$ for all 46 points and $3.8954\%$ for
the 34 points outside the two $\pm3^\circ$ windows.
The [Fig. 7](https://arxiv.org/pdf/2103.00579v4#page=9) central-ray
calculation gives $5.075\times10^{-3}$ at $52.6^\circ$ and
$2.843\times10^{-3}$ at $62.5^\circ$ photons per sr per electron for Be
and Si. Direct recursion confirms all four `mirror_check` peaks.
[Fig. 10](https://arxiv.org/pdf/2103.00579v4#page=11) shows noticeably
higher reflectance near 12 eV.

The checks of units, limits and signs pass. The coherent field, linearized
material response and detector normalization match the independent derivation
within the stated assumptions. The claim is `rederived`. This verdict
does not establish absolute experimental calibration. See the
[research comparison](../../research/physics/xray-cherenkov.md) for the
reproduction, numerical sensitivity and limits on interpretation.
