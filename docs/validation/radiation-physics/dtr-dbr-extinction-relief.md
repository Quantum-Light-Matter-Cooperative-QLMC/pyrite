# Extinction relief for real photons

## Independent derivation

[Apolloni et al., p. 4, Eqs. (1a,b)](https://arxiv.org/pdf/0802.3722) couple the two amplitudes with $i k\chi_{\mp h}/2$ per ray length. Here we impose symmetric Bragg boundary data. Let $z$ increase from the detector face to thickness $T$ in micrometres. The direction cosines $\pm\sin\theta_B$ give opposite signs in the normal derivatives. For sigma polarization with conjugate coupling a constant rephasing makes the coupling magnitude $\kappa=k|\chi_h|/(2\sin\theta_B)=1/(2\Lambda)$, where $\Lambda$ is `extinction_um`. Scalar absorption contributes $a=1/(2L)$ to the amplitude decay rate for normal intensity length $L$.

Measure rocking angle from the refracted centre. A small angular error $\epsilon$ changes the normal mismatch $2k\sin\theta-|\mathbf h|$ by $2k\cos\theta_B\,\epsilon$. Splitting the relative phase equally between waves removes a common phase and gives half-width $w=\kappa/(k\cos\theta_B)$ in radians. Set $x=\Delta\theta/w$ and represent the strain term by the prescribed shift $b(z)=\mathrm{tilt}\,(z/T-1/2)/w$. With $d=\kappa(x-b)+ia$ we obtain

$$
\frac{d}{dz}\binom{F}{H}=i\begin{pmatrix}d&\kappa\\-\kappa&-d\end{pmatrix}\binom{F}{H},\qquad F(0)=1,\quad H(T)=0.
$$

The net flux derivative is $-2a(|F|^2+|H|^2)$. Reversing both detuning and tilt maps the solution to $(F^*,-H^*)$. A uniform offset only translates the rocking curve. For a perfect slab let $q^2=\kappa^2-d^2$. Squaring the generator gives $q^2 I$, so backward propagation from the far face gives

$$
H(z)=\frac{i\kappa\sinh(q(T-z))/q}{\cosh(qT)-id\sinh(qT)/q}.
$$

In particular lossless on-Bragg reflectivity is $\tanh^2(T/(2\Lambda))$. By reciprocity an incoherent source coupled to the diffracted branch samples $A(z)=\int_{\mathbb R}|H(z,x)|^2\,dx$. DTR samples $A(0)$ and DBR averages $A$ uniformly within each bin then weights by bin mass. Flat angular density supplies a common factor $w$, which cancels in the ensemble area divided by the perfect area.

Single scattering at $u\ge z$ contributes magnitude $\kappa e^{-a(2u-z)}du$ and rocking phase $2\kappa xu$ up to a common phase and a tilt-dependent chirp. Integrating over $x$ pairs equal depths by $\pi\delta(u-v)/\kappa$. The thin or rapidly swept limit $|b'|\gg\kappa$ therefore has

$$
A_1(z)=\pi\kappa\int_z^T e^{-(2u-z)/L}\,du=\frac{\pi\kappa L}{2}(e^{-z/L}-e^{-(2T-z)/L}).
$$

Without absorption this is $\pi\kappa(T-z)$, so uniform DBR has half the surface single-scattering area. The source model assumes only the selected real-photon branch and excludes coherent PXR.

## Comparison with implementation

The independent verifier found agreement in units, signs, limits and normalization.
In `_area`, depth is in units of $1/\kappa$, the imaginary detuning is
$a/\kappa=\Lambda/L$ and the half-span is $|\mathrm{tilt}|/(2w)$.
Each step applies the backward exponential at midpoint detuning to
$(1,r)$ with $r=H/F$. Dividing deeper intensity by the squared forward
factor before adding the nearer trapezoid endpoint restores unit incident
normalization. The yield functions multiply by the ensemble area ratio.

`tests/montecarlo/spectrum/test_extinction.py` compares the perfect slab
to the closed form above. Truncation at 64 half-widths loses about
$1/64$ in dimensionless area from the two oscillatory tails, within 1%
for this slab. At a sweep of 100 full widths the single-scattering optical
depth is about $\pi/100$. The 4% surface and 5% depth tolerances allow
for finite sweep, tail truncation and depth integration.
