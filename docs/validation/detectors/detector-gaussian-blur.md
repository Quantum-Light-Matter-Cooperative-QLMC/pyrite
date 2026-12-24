# Gaussian energy redistribution on a graded grid

Validation: `detector-gaussian-blur`.

## Independent derivation

For `convolve_detector(E_grid_eV, spec, fwhm_eV, *, return_outside=False)`,
let $S_j$ be the density per eV at energy $E_j$. The
[grid convention](../../physics/radiation-physics/energy-grid-semantics.md)
assigns mass $m_j=S_j w_j$ to that node, with cell width
$w_j=\epsilon_{j+1}-\epsilon_j$ from {eq}`eq-grid-midpoint-edges`.
Assume zero incident flux outside the window $[a,b]=[\epsilon_0,\epsilon_N]$.

For a Gaussian centred at $E_j$, the half-maximum condition
$\exp[-(\mathrm{FWHM}_j/2)^2/(2\sigma_j^2)]=1/2$ gives
$\sigma_j=\mathrm{FWHM}_j/(2\sqrt{2\ln 2})$ in eV. Integrating the normalized
Gaussian below and above the window gives the loss probabilities, where
$\Phi$ is the standard normal cumulative distribution,

$$
L_j=\Phi((a-E_j)/\sigma_j),\qquad
U_j=\Phi((E_j-b)/\sigma_j),\qquad P_j=1-L_j-U_j.
$$

The sampled profile $g_{ij}=\exp[-(E_i-E_j)^2/(2\sigma_j^2)]$ must carry
mass $m_j P_j$ inside the window. Dividing by its own weighted sum cancels
the Gaussian prefactor and gives the density per eV and the two lost masses,

$$
D_i=\sum_j m_j P_j\frac{g_{ij}}{\sum_k w_k g_{kj}},
\qquad M_-=\sum_j m_j L_j,\qquad M_+=\sum_j m_j U_j.
$$

Summing over output cells gives $\sum_i w_i D_i+M_-+M_+=\sum_j m_j$.
Every coefficient is nonnegative. As $\sigma_j\to0$, only $g_{jj}=1$
survives and $D_j\to S_j$. On a fine grid the weighted sum approaches
$\sqrt{2\pi}\sigma_j P_j$. Coarse cells retain the mass guarantee alone.

The fixed-width uniform filter instead samples a symmetric Gaussian out
to four standard deviations, normalizes the stencil and pads with zeros.
It preserves a constant interior. Its omitted discrete weights can differ
from the continuous tails at either edge.

## Implementation and numerical check

`LegacyEDS.score` applies any efficiency before calling `convolve_detector`.
On graded grids `_graded_response_kernel` samples
$w_j g_{ij}/(\sqrt{2\pi}\sigma_j)$. In `_redistribute_gaussian`,
`_normalize_columns` sets its target-width integral to $w_j P_j$.
`_gaussian_outside_mass` uses the original source masses for both tails.
This matches the derivation. Uniform grids use the discrete filter above.

For unit lines placed separately at $(100,120,150,200)$ eV with
$\sigma=10$ eV, the widths are $(20,25,40,50)$ eV and the window is
$[90,225]$ eV. Direct scalar sums with complementary error functions
reproduced all four profiles and tails to floating-point roundoff.
The first line lost $0.158655254$ below the window and the last lost
$0.006209665$ above it. Each total including losses was unity to within
$10^{-15}$.
