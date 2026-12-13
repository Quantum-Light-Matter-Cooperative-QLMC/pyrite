# High-energy electron elastic panels

Validation: `high-energy-elastic`. **Anchored** against ELSEPA at the sampled
energy nodes. This comparison tests the representation of the vendor law.
It does not establish agreement with experiment, interpolation accuracy
between energies, or full-track accuracy.

## Independent derivation

In [ELSEPA 2020](https://doi.org/10.17632/w4hm5vymym.1),
`elsepa2020.f` lines 161–163 select `HEBORN` for a neutral atom with
`IHEF=2` above 100 MeV. Take electrons (`IELEC=-1`) and the Helm
uniform–uniform nucleus (`MNUCL=3`). With $\mu=(1-\cos\theta)/2$ and
$q^2=4k^2\mu$ in atomic units, where $k$ is the incident wave number,
`DCSHB` (2102–2138) returns $\mu^m D(\mu)$. The DCS per atom in cm²/sr is

$$
D=C R_{\rm Mott}(\theta)
\left[\frac{F_{\rm DF}(q^2) F_{\rm Helm}(q)}{1+q^2}\right]^2.
$$

Here $C$ is the vendor Rutherford prefactor. Set `MOM=0` for new angular
samples because `HEBORN` leaves it at 2. Axial symmetry gives
$d\Omega=4\pi\,d\mu$ and the fractional longitudinal momentum loss is
$2\mu$. The two cross sections in cm² match `ECS` and `TCS1` (2050–2074).

$$
\sigma=4\pi\int_0^1 D\,d\mu,\qquad
\sigma_1=8\pi\int_0^1 \mu D\,d\mu.
$$

For a linear interval $[a,b]$ of width $h=b-a$, integrating the two endpoint
basis functions gives the area $A$ and first moment $B$.

$$
A=h(D_a+D_b)/2,\qquad B=aA+h^2(D_a+2D_b)/6.
$$

The panel total is $4\pi\sum A$. At the vendor collision rate the sampled
first transport cross section is $2\sigma\sum B/\sum A$. A constant DCS
gives $\sigma_1=\sigma=4\pi D$, while forward concentration drives
$\sigma_1/\sigma$ to zero. Refinement resolves the narrowing peak because a
fixed screening scale in $q^2$ corresponds to $\mu\propto k^{-2}$.

## Implementation and numerical evidence

The independent review found agreement. The driver resets the moment
selector before sampling. Simpson integration in `_check_moments` is exact
for the quadratic product of $\mu$ and each linear DCS segment. The test
density proportional to $1+\mu$ gives $\sigma_1/\sigma=10/9$.
Each of the total and normalized transport checks gets a 1% tolerance,
one fifth of the 5% full-track comparison budget.

`tests/xsgen/test_extern_codes.py::test_high_energy_elastic` compares the
experimental generator with fresh `elscata` processes. It retains every
native DCS value and both vendor cross sections. Adding 601 logarithmic
nodes from $10^{-17}$ to $10^{-2}$ gives the following ratios of sampled
to vendor first transport cross section.

| Kinetic energy | Si native | Si refined | W native | W refined |
|---|---:|---:|---:|---:|
| 300 MeV | 1.00489 | 1.00059 | 1.00657 | 1.00060 |
| 1 GeV | 1.01142 | 1.00072 | 1.01064 | 1.00075 |
| 3 GeV | 0.84598 | 1.00072 | 0.93114 | 1.00076 |
| 10 GeV | 0.24556 | 1.00071 | 0.29172 | 1.00074 |

The refined total differs from the vendor integral by at most 0.053% on
these eight panels. The native grid at 10 GeV overestimates that integral
by factors of 7.02 for Si and 3.95 for W. Normalizing the native angular
CDF alone therefore leaves a large error in deflection.
