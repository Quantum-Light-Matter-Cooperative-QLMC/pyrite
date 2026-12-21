# First-order power change from missed forward kicks

Claim `cr-submev-weighted-kick` combines the [ELSEPA transfer depth](cr-submev-transfer-tail.md)
with the [single-kick p power](cr-submev-single-kick.md) from Schulz et al.,
Eq. 14. The angular rate assumes normal incidence even for a tilted electron.
The calculation omits backward events and gives no bound on physical yield.

## Independent derivation

Let $\mu=(1-\cos\theta)/2$ range from zero to one half. For each
horizontal sign $s=\pm1$ use the first quadrant $0<\phi<\pi/2$ and write

$$
r=2k\sqrt{\mu(1-\mu)},\qquad
(x,y)=(s r\cos\phi,r\sin\phi).
$$

All wave numbers and shifts are in Å⁻¹. Reflection in $y$ preserves
the power and acceptance. Combining the two signs of $y$ with the
solid-angle Jacobian gives the dimensionless measure for one sign of $x$,

$$
d\tau_s=4 N S(\mu)\left[1-\exp(-4a^2 k^2\mu)\right]d\mu\,d\phi .
$$

Here $N$ is the site column in Å⁻², $S$ the log-log interpolated cross
section in Å²/sr and $a^2$ the independent Gaussian displacement variance
per axis in Å². The exponent uses the full squared transfer. Vanishing
variance removes all events.

The missed set $M_s$ requires $|x|>b_s$ or $y>b_y$ for the stated
side distances. Each [forward root](cr-submev-forward-recoil.md) in
sector $j$ needs $(u+x)^2+y^2<k_j^2$ for baseline order $u$.
Convexity makes the two endpoint orders sufficient in each sector.
Call the intersection of these constraints $A$. Integrate the measure
over $M_s\cap A$ and $M_s\setminus A$ separately. Both depths are
nonnegative and their sum is independent of the sector cuts.

Let $\bar P(x,y)$ average the conditional power uniformly over fractional
depth and $P_0=\bar P(0,0)>0$. Scaling the admitted event rate by
$\epsilon$ reduces the no-kick probability by $\epsilon$ times the
admitted depth to first order. Adding the single-event contribution
therefore gives the following coefficient of relative power change per sign.

$$
C_s=\int_{M_s\cap A}\left(\frac{\bar P(x,y)}{P_0}-1\right)d\tau_s .
$$

Constant power gives zero. Reflecting the horizontal orders, power and
aperture exchanges the two coefficients. Excluded events have no assigned
power and contribute to neither term in this difference.

## Comparison with the implementation

A fresh verifier derived the expression before inspecting
`checks/channeling_submev_tail.py`. For an endpoint $u$ the positive
radial limit is $\sqrt{k_j^2-u^2\sin^2\phi}-s u\cos\phi$.
`weighted_kick` takes the smallest such root and splits the missed
interval there, clipping to the forward disk. Its log-coordinate weight
includes $d\mu=\mu\,d\ln\mu$. The subtraction and sign conventions agree.

`power_record` converts cm² to Å² by multiplying by $10^{16}$ and
uses a 1000 Å column. The 500 keV and 499930 eV kinetic energies set
the shell radii. Subtracting the 70 eV photon's horizontal wave number
in the second sector and averaging the powers at equally spaced depths
with half endpoint weights implements the specified conditional mean.

For an independent numerical comparison, integrate adaptively in
$\theta,\phi$ with measure $2NS(1-e^{-2a^2k^2(1-\cos\theta)})\sin\theta$
per horizontal sign. In the units above take $k=5$, $N=2$, $S=1$,
$a^2=0.03$, sides $(1,2,1.5)$, sector triples $(5,-0.3,0.5)$ and
$(4,-0.4,0.7)$, and $\bar P=2+x/5+y^2/25$ for numerical shifts in Å⁻¹.

| Sign and integration | Admitted depth | Excluded depth | Relative change |
|---|---:|---:|---:|
| Negative, adaptive | 0.44698044 | 2.57406133 | −0.02992333 |
| Negative, order 16 | 0.44700307 | 2.57403871 | −0.02991658 |
| Positive, adaptive | 0.32387510 | 2.67362124 | 0.08982488 |
| Positive, order 16 | 0.32387510 | 2.67362124 | 0.08982488 |

On the negative side the limiting endpoint switches near the vertical
axis, inside a quadrature panel. The depth partition shifts by about
$2.3\times10^{-5}$ while the sum agrees. This check verifies the measure
and conventions. Actual film powers require separate convergence checks.
