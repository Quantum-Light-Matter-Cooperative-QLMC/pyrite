# `cxr-internal-source-coarse-graining`

Fresh-context independent verification for issue #2079. The
[derivation](#independent-derivation) was written from the ledger row, the
docstrings and the upstream ledgered line weight, before the function bodies,
tests and research note were read.

## Independent derivation

Units: $c=1$, $\omega$ is a wavenumber, and $t$ is $c$ times the laboratory
time. Both use the same length unit. $A$ is a transverse velocity-like coupling
and has no unit.

### Field and exact identity

A prescribed current emits a first-order number spectrum per polarization,

$$
\frac{d^2N}{d\omega\,d\Omega}=\frac{\alpha\,\omega}{4\pi^2}\lvert a(\omega)\rvert^2,
\qquad
a(\omega)=\int A(t)\,e^{i[\omega s(t)-\mathbf g\cdot\mathbf r(t)]}\,dt,
\qquad s=t-\hat{\mathbf n}\cdot\mathbf r(t).
$$

This is the classical energy spectrum
$(e^2/4\pi^2)\,\omega^2\lvert\cdot\rvert^2$ divided by $\hbar\omega$. Since
$ds/dt=D=1-\mathbf v\cdot\hat{\mathbf n}>0$, $s$ is a valid variable. Define
$b(s)=A\,e^{-i\mathbf g\cdot\mathbf r}/D$, so that $a(\omega)=\int b\,e^{i\omega s}ds$.
For a frequency-flat $A$, Parseval gives

$$
\int_{-\infty}^{\infty}\lvert a\rvert^2d\omega
=2\pi\int\lvert b\rvert^2ds=2\pi\int\frac{\lvert A(t)\rvert^2}{D(t)}\,dt .
$$

No continuity of $A$, $D$ or the phase is used, so the identity holds across
collisions. For two disjoint flights the same step gives

$$
\int_{-\infty}^{\infty}a_j a_k^*\,d\omega=2\pi\int b_jb_k^*\,ds=0 .
$$

The cross term therefore vanishes for any constant weight, including flights
with different resonances. Freezing the weight of flight $j$ at
$\omega_{\mathbf g,j}=\mathbf v_j\cdot\mathbf g/D_j$ gives

$$
\boxed{\;
\frac{d^2N}{d\Omega\,dt}=\frac{\alpha}{2\pi}\,
\frac{\omega_{\mathbf g}\lvert A\rvert^2}{D}\;}
$$

Its unit is inverse length per steradian. Multiply by $c$ for a rate per unit of
laboratory time. A damping factor multiplies $\lvert A\rvert^2$ locally if the
attenuation is flat across the line. For one uniform flight this is the
`finite-time-lineshape` area:
$(\alpha\omega_{\mathbf g}/4\pi^2)\lvert A\rvert^2\,t_L^2\,(2\pi/Dt_L)$.

### Order of the remainder

The identity needs a flat weight and the whole real line. The physical integral
has the weight $\omega$, only positive frequencies, and a coupling that depends
on $\omega$. Let $S_j=D_jt_j$, let $N_j=\omega_{\mathbf g}S_j/2\pi=\mathbf v_j\cdot\mathbf g\,t_j/2\pi$
be the periods crossed in **one flight**, and let
$\Delta b$ be the jump of $b$ at a kink or track end. Away from resonance,
each jump contributes the phase-averaged tail
$\lvert\Delta b\rvert^2/(\omega-\omega_{\mathbf g})^2$ to $\lvert a\rvert^2$.
Relative to the flight number, with $\rho=\lvert\Delta b/b\rvert^2$:

| Source | Relative size per jump |
| --- | --- |
| Removing $\omega<0$ | $\rho/(4\pi^2N_j)$ |
| True weight $\omega$ instead of $\omega_{\mathbf g}$, upper limit $\Lambda$ | $\rho\,\ln(\Lambda/\omega_{\mathbf g}-1)/(4\pi^2N_j)$ |
| Phase of $A$ changes at the kink, true weight $\omega$ | $\operatorname{Im}(b_j^*b_{j+1})/(2\pi N_j\lvert b\rvert^2)$ |
| Coupling slope $\kappa=d\ln\lvert A\rvert^2/d\ln\omega$ | order $\kappa$ times the two weight rows above |

The third entry follows from
$\int\omega\lvert a\rvert^2d\omega=2\pi\operatorname{Re}\int b^*\,i\partial_sb\,ds$,
which is local and returns $\omega_{\mathbf g,j}$ inside each flight, plus a
term at each jump. Two consequences follow.

- The remainder is $O(N_j^{-1}\ln(\Lambda/\omega_{\mathbf g}))$, with $N_j$
  counted per flight. A longer track does not reduce it, because the number of
  kinks grows with the track.
- With the true weight $\omega$ and a flat coupling, the integral diverges
  logarithmically. The complete line number exists only after the prefactor
  is frozen or a frequency band is set. It is a defined model quantity,
  which matches the production convention of freezing the prefactor at
  resonance.

The estimate fails where $\kappa$ is not of order one, such as near an
absorption edge or a Bragg pole of the photon field.

### What does not follow

Splitting a flight into $M$ incoherent rows gives
$M(t/M)^2=t^2/M$ at the peak and $M(t/M)=t$ in the area. The number is kept, the
peak falls by $M$ and the width grows by $M$. The frequency is therefore
nonlocal.

The Wigner function $W(s,\omega)=\int b(s+u/2)b^*(s-u/2)e^{i\omega u}du$ has the
right marginals, $2\pi\lvert b\rvert^2$ and $\lvert a\rvert^2$. It is negative
somewhere for every pure field that is not Gaussian (Hudson), hence for every
sharp-edged flight. Wigner's theorem excludes a nonnegative law that is
**bilinear in the field** and has both marginals. It does not exclude every
positive law: the product $\lvert b(s)\rvert^2\lvert a(\omega)\rvert^2$,
normalized by the total, is positive and has both marginals. The correct
statement is that the theory does not select a joint law.

## Filters

- **Units.** $\omega_{\mathbf g}$ is an inverse length, the rest of the rate is
  dimensionless, and the result is photons per steradian per unit of $ct$. Pass.
- **Limits.** One flight returns the `finite-time-lineshape` area, zero coupling
  returns zero, and $N_j\to\infty$ returns a sharp line. Pass.
- **Signs.** $D>0$ for every $v<1$, and the global Fourier sign cancels. Pass.

## Comparison with production

`mc_cxr_spectrum` uses the line
$(\alpha\omega_{\mathbf g}/4\pi^2\hbar c)\lvert A\rvert^2t_L^2\operatorname{sinc}^2$
with width `a_width` $=Dt_L/2\hbar c$. Its energy integral is
$\alpha\omega_{\mathbf g}\lvert A\rvert^2t_L/(2\pi D)$, which is the rate above
times $t_L$. With exact recoil, $D$ becomes the recoil slope $\kappa_{\rm r}D_{\rm exact}$
with $\kappa_{\rm r}=E/(E-\hbar\omega)$.

**One flight, $\mu\to0$.** The amplitudes below come from an independent
evaluation of the Born PXR field and of the
Liénard–Wiechert CBS term. Only `chi_g` and `U_g` are shared with production. The flight is
718 Å at the representative energy 19.78 keV, the direction is the 119° axis, and
the production recoil constant is set to zero.

| Line | Production / independent $-1$ |
| --- | ---: |
| (002), 853 eV | $-5.3\times10^{-4}$ |
| (004), 1707 eV | $-1.2\times10^{-4}$ |
| (006), 2560 eV | $-6.7\times10^{-5}$ |
| (008), 3414 eV | $-5.4\times10^{-5}$ |

The window 0 to 20 keV cuts the tails, so a small negative residual is expected.
With recoil restored and a classical amplitude at the start energy, the difference
is 1% to 10% and grows with $\hbar\omega/E$. That is the recoil correction, which
belongs to `line-recoil-in-medium-root`.

**Across real kinks.** The production coherent route adds the fields of all
flights, and the incoherent route adds their intensities. Both were integrated from
50 eV to 20 keV for (002) at $\mu\to0$.

| Flights | Coherent / incoherent number $-1$ | Largest bin change / peak |
| ---: | ---: | ---: |
| 1 | $-4.8\times10^{-4}$ | $4.9\times10^{-4}$ |
| 4 | $-2.2\times10^{-4}$ | 0.69 |
| 12 | $+3.4\times10^{-4}$ | 0.59 |
| 42 | $-5.6\times10^{-3}$ | 1.45 |

The number survives 41 collisions within 0.6% while single bins change by more
than the peak. The production prefactor is frozen per row, so this tests the
frozen-weight identity.

**Order of the remainder.** Eight-flight tracks with random resonances
($\pm20\%$), amplitudes and phases were integrated over positive frequencies up
to $\Lambda$ in units of the mean resonance. The table gives the rms error over 12 tracks.

| Weight | $\Lambda$ | $N=5$ | $N=20$ | $N=80$ |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 10 | 1.0e-2 | 2.7e-3 | 7.4e-4 |
| Frozen | 100 | 9.0e-3 | 2.5e-3 | 7.1e-4 |
| True $\omega$ | 10 | 1.3e-2 | 3.6e-3 | 9.3e-4 |
| True $\omega$ | 100 | 3.4e-2 | 9.3e-3 | 2.4e-3 |

The error falls as $1/N$ and, for the true weight, grows with $\Lambda$. At
fixed $N=20$ the mean error is 3.1e-3, 2.7e-3 and 2.7e-3 for 4, 16 and 64
flights, so it does not depend on the track length.

**Check script.** `retarded_number` is $\int\lvert A\rvert^2/D\,dt$ and `spectrum_of`
is the piecewise field with zero carrier frequency. Both match the derivation.
The test covers random phases, amplitudes and $D$ over a symmetric frequency
window. It does not cover unequal resonances, the weight $\omega$ or one-sided
frequencies. The production split (1, 2, 4, 8 rows) reproduces the stated
numbers, and the 0.28% drift agrees with an edge-tail estimate of 0.28%.

## Verdict

`rederived`, for the line-integrated number with a frozen weight and coupling.
Two limits belong with the claim: the remainder is counted per flight and carries
a logarithm of the upper frequency, and no joint time and energy law is
*selected*. A positive law is excluded only if it must also be bilinear in the
field and have both marginals.

Feranchuk et al. (2000) was not available to this reviewer. The identity was
derived from the classical radiation field, so it does not rest on an equation
number from that paper.
