# Reciprocal diffraction on either slab face

For DBR and Kossel radiation take the [two-wave matrix](diffracted-bremsstrahlung.md)
$N$ of Authier's slowly varying equations, with $k=E/(\hbar c)$ in inverse
ångströms. Orient $s$ toward the detector, set $u$ to distance from that face
in ångströms and write $Q_s=(kn+g)\cdot s$. With real positive coupling
magnitude, $N_{21}=k^2 |\chi_g| C/(2Q_s)$ changes sign on reflection.
The emitter phase stays in the [Kossel term](diffracted-characteristic-radiation.md).

Let $U(v)=\exp(iNv)$ and $e=(1,0)^T$. In Laue geometry both incoming
amplitudes are specified at zero, giving $P(u)=U(u)e$. For $Q_s<0$ the
incoming diffracted amplitude vanishes at the opposite face $L$. Propagating
back from that face and setting the incident amplitude to unity gives

$$
P(u)=\frac{U(u-L)e}{U_{11}(-L)}.
$$

Factoring out the exponential of the eigenvalue with larger imaginary part
keeps the remaining exponential bounded. At zero coupling only bare transmission
remains. In the absence of absorption the conserved flux
$(n\cdot s)|T|^2+(Q_s/k)|D|^2$ equals $(n\cdot s)|T(L)|^2$ in Bragg geometry.
Grazing samples contribute no correction. The isolated perfect-slab model
retains mean absorption and omits anomalous absorption and multiple reflections.

Independent verification used a direct matrix exponential with $k=2.000008$,
$n=(0.6,0,0.8)$, $g=2[(0,\sqrt{0.84},\pm0.4)-n]$ in inverse ångströms,
$L=85000$ Å, $|\chi_g|=10^{-5}$ and $\chi_0=-1.2\times10^{-5}+1.8\times10^{-6}i$.
Both face orientations agreed within $5\times10^{-12}$ absolute in the
intensities and complex cross term. The regression uses a direct boundary
solve with a $2\times10^{-10}$ tolerance for cancellation in the detuning.
