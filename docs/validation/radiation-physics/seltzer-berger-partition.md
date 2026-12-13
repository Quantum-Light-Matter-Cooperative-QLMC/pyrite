# Seltzer–Berger photon energy partition

Validation: `seltzer-berger-partition`. **Anchored** for the host energy
partition. The independent review used the scaled spectrum definition
before inspecting the implementation at `66e0fcc03`. This check excludes
angular sampling and the separate [LPM correction](lpm-suppression.md).

## Independent derivation

For a neutral atom the [Seltzer–Berger table](brem-source-comparison.md)
gives $\chi=\beta^2 k(d\sigma/dk)/Z^2$ in mb. It already includes
electron–electron radiation. At fixed $x=k/T$ interpolate $\ln\chi$ linearly
in $\ln T$ with kinetic energy in MeV for the lookup. In eV let
$\gamma=1+T/(m_ec^2)$, $\beta^2=1-\gamma^{-2}$,
$a=\gamma\hbar\omega_p$ and $C=10^{-27}Z^2/\beta^2$. Including the bulk
[dielectric factor](dielectric-suppression.md) gives

$$
d\sigma=C\chi\frac{k\,dk}{k^2+a^2}.
$$

Linear interpolation in $x$ gives $\chi=b+mk$ within a cell. Define
$L=\frac12\ln(1+k^2/a^2)$ and $Q=k-a\arctan(k/a)$. Polynomial division
gives the rate and first-moment primitives

$$
R=C(bL+mQ),\qquad M=C[bQ+m(k^2/2-a^2 L)].
$$

In vacuum take $L=\ln(k/k_0)$ for any reference energy $k_0$, $Q=k$ and
$a^2 L=0$. Write $R(u,v)$ and $M(u,v)$ for sums of primitive differences
over cells between $u$ and $v$. With $0<c=k_c\le T$, the hard cross
section $R(c,T)$ has units cm² per atom. Soft and hard losses sum to
$M(0,c)+M(c,T)=M(0,T)$ in eV cm² per atom, giving
$CT\int_0^1\chi\,dx$ in vacuum. For $c<T$, positivity allows inversion
of $R(c,k)=uR(c,T)$ for a uniform draw $u$. A constant scaled spectrum gives

$$
k^2+a^2=(c^2+a^2)^{1-u}(T^2+a^2)^u.
$$

This gives a log-uniform photon energy in vacuum. At $c=T$ all loss is soft.

## Comparison

The implementation agrees. The host stores $\chi/\beta^2$ and restores
$10^{-27}Z^2$ in both moments and sampling. The dielectric primitives
match after rescaling by $a$. The sampler bisects the selected cell 52 times.

For carbon with constant $\chi=4$ mb, $T=1$ GeV and $c=1234.5$ eV, the
independent expressions give the following values per atom.

| Plasma energy (eV) | Hard cross section (cm²) | Total first moment (eV cm²) | Median photon energy (eV) |
|---|---:|---:|---:|
| 0 | 1.9590981e-24 | 1.4400004e-16 | 1111081 |
| 31.05 | 1.3979246e-24 | 1.4398629e-16 | 7797642 |

`tests/montecarlo/cascades/test_seltzer_berger_partition.py` checks these
limits and the installed Si and W spectra. The 1% ESTAR comparison checks
normalization because the underlying radiative data are shared. The 6%
handoff tolerance comes from the [BremsLib extension](bremslib-high-energy-extension.md).
