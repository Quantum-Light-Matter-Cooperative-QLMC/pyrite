# Guided photons from one electron crossing

The claim `cherenkov-guided-spectrum` concerns the TE and TM photon densities
per eV from one prescribed path through a lossless, laterally infinite,
nonmagnetic film of thickness $d$ in vacuum. At photon energy $E$ use the
real scalar index $n$ and $k=\omega/c=E/(\hbar c)$. The path includes both
straight vacuum extensions. Guided energy describes lateral propagation
within this ideal geometry. A finite edge or absorption would change its fate.

## Modes and signs

Measure $z$ from the midplane. Choose the in-plane propagation direction
$\hat{\mathbf{u}}$ at azimuth $\phi$ and let $\hat{\mathbf{s}}=\hat{\mathbf{z}}\times\hat{\mathbf{u}}$.
Suppress the phasor $\exp(i B u-i\omega t)$, with $u=\hat{\mathbf{u}}\cdot\mathbf{r}$.
For TE take $E_s=f$ and for TM take $Z_0 H_s=f$ with vacuum impedance $Z_0$.
The allowed interval $k<B<nk$ is empty in vacuum. Within it set
$h^2=n^2k^2-B^2$ and $a^2=B^2-k^2$, taking positive roots.
Inside the film $f$ is $\cos(hz)$ or $\sin(hz)$, and outside it decays from
each boundary as $\exp[-a(\lvert z\rvert-d/2)]$.

Write $\epsilon$ for the local relative permittivity. Maxwell's curl equation
gives the TM field and the electric profiles for the reciprocal projection are

$$
\mathbf{E}_{\rm TE}^*=\hat{\mathbf{s}} f,\qquad
\mathbf{E}_{\rm TM}^*=\frac{i\hat{\mathbf{u}} f'-B\hat{\mathbf{z}}f}{k\epsilon}.
$$

Continuity of $f$ and $w f'$ with $w=1$ for TE and $w=1/\epsilon$ for TM
therefore requires

$$
hd=m\pi+2\arctan\frac{a}{w_{\rm in} h},\qquad
0\le m\pi<kd\sqrt{n^2-1}.
$$

Even $m$ gives the cosine. As $h$ increases, the left side grows and
the right side decreases, giving one solution per allowed integer.
The strict cutoff excludes an unconfined tail. The time-averaged forward
power per unit transverse width follows by integrating the Poynting flux,

$$
P=\frac{B I}{2k Z_0},\qquad
I=\int w f^2\,dz
=w_{\rm in}\left[\frac d2+(-1)^m\frac{\sin(hd)}{2h}\right]
+\frac{f(d/2)^2}{a}.
$$

## From a current to photons

[Mode excitation from currents, §4.2, Eq. (4.3), p. 32](https://backend.orbit.dtu.dk/ws/files/222973980/MFP_thesis_20180505_after_defence_A4.pdf#page=47)
projects an electric current onto the counterpropagating field. For the
arbitrary mode scale above, take a periodic transverse width $W$ and a cut
normal to the in-plane $x$ axis. The reciprocal flux difference between
forward and time-reversed waves has magnitude $4PW\lvert\cos\phi\rvert$
because the two cross products add and peak phasors give twice the
time-averaged flux. With charge $-e$, the outgoing Fourier amplitude is
$e L/(4PW\lvert\cos\phi\rvert)$ up to an overall phase, where

$$
L=\int_{\rm path}\mathbf{E}^*(z)\cdot d\mathbf{r}\,
\exp[i(\omega t-Bu)] .
$$

For each linear cell decompose $f$ into waves $\exp(\pm ihz)$.
Their integrated phase factors are the midpoint phasor times
$\operatorname{sinc}[(\omega\Delta t-B\Delta u\pm h\Delta z)/2]$
with $\operatorname{sinc}(x)=\sin(x)/x$. For the two exterior legs
parameterize by distance from the boundary. With forward unit tangent
$\hat{\mathbf{v}}$ and speed $v$, multiply the forward boundary projection
and phase by

$$
\frac{1}{a\lvert\hat v_z\rvert\mp i(\omega/v-B\hat v_u)}
$$

using minus for departure and plus for arrival. Sum all amplitudes before
squaring. A normal path has zero TE projection everywhere.

For real fields, positive-frequency Parseval weights the squared amplitude
by $2PW\lvert\cos\phi\rvert/\pi$ per angular frequency. Periodic transverse
wave numbers have spacing $2\pi/W$, so the density per azimuth on each
outgoing half-plane is $WB\lvert\cos\phi\rvert/(2\pi)$. Multiplying gives
$e^2 B\lvert L\rvert^2/(16\pi^2 P)$ in energy per angular frequency per
azimuth. Divide by photon energy, convert frequency to energy and use
$e^2 Z_0=4\pi\alpha\hbar$ in SI. For each polarization,

$$
\boxed{\frac{dN}{dE}=\frac{\alpha}{\hbar c}
\sum_m\frac{1}{I_m}\int_0^{2\pi}\frac{d\phi}{2\pi}\lvert L_m\rvert^2}.
$$

The normalized profiles are dimensionless, so the quotient of squared
overlap and norm is a length. Using $\hbar c$ in eV mm gives photons
per eV for paths in mm. Counting outgoing power at fixed frequency already
accounts for propagation, without a group velocity multiplier.

## Comparison with the implementation

In `_cherenkov_guided.py::_guided_spectrum`, `energy_eV` and `thickness_mm`
set $k$ in inverse mm and $D=kd$ after the Å to mm conversion.
`_branches` uses the reciprocal of this page's $w$ and solves for
$g=h/k$ and $A=a/k$ by angular bisection. Shifting the origin to the
entrance gives $\cos(gkz-\delta)$ with $2\delta=gD-m\pi$, equivalent
up to an overall sign. Thus `norm` is $kI$.
In `_polarized`, $i f'/k$ supplies the factors $\mp g$ for the two
interior waves and $\pm iA$ at the entrance and exit faces respectively.
Subtracting the final tail reverses its integration limit, including
when a track returns through the entrance. The `subdivisions` parameter
sets the linear clock cells. The overlap is $kL$ and the uniform
`n_phi` average approximates the full azimuthal mean. The remaining
factor $\alpha/E$ therefore gives the derived normalization.

For the normal path in `test_single_even_tm_branch`, $n^2=2$,
$g=2/\sqrt{5}$, $A=g/2$, $D=\pi/(2g)$ and $1/\beta=2g$.
The TM condition gives $\delta=\pi/4$ and $D<\pi$ excludes higher orders.
At the face the clock phase relative to the center is $\pi/2$.
Factoring out $-B/k$, the core contribution to $kL$ is
$\int_0^{D/2}\cos(gx)\cos(2gx)\,dx=\sqrt{2}/(3g)$.
The two tails give $-\sqrt{2}\int_0^\infty e^{-Ax}\sin(2gx)\,dx=-8\sqrt{2}/(17g)$.
Thus at 2 eV the exact reference is

$$
kI=\frac{10+\pi}{8g},\qquad
\frac{dN_{\rm TM}}{dE}=\frac{\alpha}{2\,\mathrm{eV}}\,
\frac{6}{5}\left(\frac{7\sqrt{2}}{51g}\right)^2\frac{8g}{10+\pi}.
$$

This agrees with the test expression. The relative tolerance $10^{-12}$
allows floating-point cancellation between core and tails, including
after subdividing a uniform path. The thick-film test instead allows
finite interface contributions to a bulk comparison. Its 1% tolerance
is a regression criterion for that geometry, with no general error bound.

A second normal crossing keeps $n^2=2$ and takes $g=A=1/\sqrt{2}$,
$D=2\sqrt{2}\arctan 2$ and $b=1/\beta=\pi/D$. The same centered integral
now gives

$$
\lvert kL\rvert=\sqrt{3/10}\,b
\left\lvert\frac{1}{b^2-1/2}-\frac{2}{b^2+1/2}\right\rvert,\qquad
kI=D/4+2\sqrt{2}/5.
$$

The predicted TM density at 1 eV is approximately
$6.84\times10^{-4}\,\mathrm{eV}^{-1}$, consistent with the implementation
probe scaled from 2 eV at fixed $D$ and index
($6.8366241\times10^{-4}\,\mathrm{eV}^{-1}$).

**Verdict** — rederived. The discrete-mode projection, relative signs and
photon normalization agree. This comparison uses analytical references
and makes no claim of measured yields or hardware parity.
