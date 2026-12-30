# Interpolating finite-time line intensities on the GPU

## Independent derivation

The claim `gpu-line-interpolation` concerns the increment to `target` in
`try_accumulate(plan, centres, slopes, weights, grid, target, *, config=None)`.
The grid gives increasing photon energies in eV. The requested observable is
the incoherent intensity at each node, with automatic support and no pruning.

Start from the finite interaction length of {cite:t}`feranchuk2000` in the
convention of [the finite-time lineshape](finite-time-lineshape.md),
{eq}`eq-finite-time-amplitude`. A segment of duration $T$ in length units
has amplitude $Q=\int_{-T/2}^{T/2}\exp(2iPt)\,dt=T\sin(PT)/(PT)$.
For a line centred at $E_j$ with fixed detuning slope $a_j$, write
$y_j=P_jT_j=a_j(E-E_j)$. In the linear Doppler example
$a_j=D_jT_j/(2\hbar c)$, where $D_j$ is the dimensionless Doppler factor.
The calculation below requires only a constant $a_j$ in rad/eV.

Let $w_j\geq 0$ include the peak factor $T_j^2$ and the normalization per
unit photon energy. With independent intensities, cross terms between
amplitudes vanish. At an original grid energy $E_i$ the increment is

$$
\Delta I_i=\sum_j w_j f(a_j(E_i-E_j)),\qquad
f(y)=\left(\frac{\sin y}{y}\right)^2,\qquad f(0)=1.
$$

The argument is in radians. The profile is dimensionless and even, with
$0\leq f\leq 1$ and $f(y)=1-y^2/3+O(y^4)$ near zero. A vanishing slope
therefore gives $w_j$ at every energy. The first zeros lie at
$E_j\pm\pi/\lvert a_j\rvert$ for a nonzero slope. The all-energy area of
one such line is $\pi w_j/\lvert a_j\rvert$ by
{eq}`eq-finite-time-normalization`. Node sampling preserves the units of
$w_j$ without an extra area factor, bin width or division by the line count.

## Interpolation error

On an interval of width $h>0$ in eV and midpoint $M$, set
$x=2(E-M)/h$. Split the lines into a smooth set $S$ with
$b_j=\lvert a_j\rvert h\leq 5$ and a directly sampled remainder. Only the
sum $F(x)=\sum_{j\in S}w_j f(a_j(M+hx/2-E_j))$ needs interpolation.

Squaring the amplitude integral and grouping pairs of times by their
absolute separation $uT$ gives a triangular weight,

$$
f(y)=2\int_0^1(1-u)\cos(2uy)\,du.
$$

Each differentiation in $x$ introduces a factor of magnitude $u b_j$.
Integrating this bound gives

$$
\lVert F^{(m)}\rVert_\infty
\leq \frac{2}{(m+1)(m+2)}\sum_{j\in S} w_j b_j^m .
$$

For $m$ distinct nodes $x_k$ in $[-1,1]$, the polynomial interpolant
$p_{m-1}$ has pointwise remainder bounded by

$$
\lvert F(x)-p_{m-1}(x)\rvert
\leq \frac{2}{(m+2)!}
\left\lvert\prod_{k=1}^{m}(x-x_k)\right\rvert
\sum_{j\in S} w_j b_j^m .
$$

For ideal Chebyshev roots $x_k=\cos((2k-1)\pi/(2m))$, the monic product
is $2^{1-m}T_m(x)$ with $T_m(\cos\theta)=\cos(m\theta)$. Thus even at
the interval edges,

$$
\lVert F-p_{m-1}\rVert_\infty
\leq \frac{2^{2-m}5^m}{(m+2)!}\sum_{j\in S} w_j .
$$

This is an absolute error bound in intensity units. A relative bound at a
line zero does not follow. For rounded nodes the product must use the actual
abscissae. Floating-point errors in the sampled intensities, interpolation
and reduction are separate. As each $b_j$ tends to zero the interpolation
error vanishes, and an exactly constant intensity needs only one sample.

## Comparison with the implementation

In `_batched.py`, `_escape_weights` uses the segment's detuning slope
times $T_j/(2\hbar c)$ for `a_width`. The peak prefactor in
`_cxr_weight_core` already includes $T_j^2$. The resulting `centres`,
`slopes` and `weights` enter `_fast_device.py::try_accumulate` in eV,
rad/eV and spectral density units respectively. The scorer accepts only
finite, nonnegative slopes and weights. Its scope starts with the lines
supplied by the caller, after any upstream selection.

For each tile width, `_levels` uses the largest energy span across tiles,
including the last tile shifted left to fill its width. It rounds the
slope threshold towards zero in the grid precision. `_partitioned` sends
each slope to the first qualifying width, with a strict lower and inclusive
upper threshold. Remaining lines use all original grid energies directly.
Thus no line in the batch loses its wings. Each output index belongs to
one tile per slope class even when the last two interpolation intervals
overlap. Summing the class bounds counts each weight at most once.

In `_fast_device_kernels.py`, `knots` maps $m=16$ roots into the tile
and rounds their energies $e_k$ to the grid precision. Its reciprocal
product is $B_k=h^{15}/\prod_{\ell\ne k}(e_k-e_\ell)$. At a query energy
$E$ distinct from every knot, `interpolate` forms

$$
p_{15}(x)=
\frac{\sum_k B_k F(x_k)/(E-e_k)}{\sum_k B_k/(E-e_k)},\qquad
x_k=\frac{2(e_k-M)}{h}.
$$

The common $h^{15}$ cancels. Multiplication by $\prod_k(E-e_k)$ in both
sums recovers the Lagrange interpolant. An exact knot hit returns its
sample. Clipping a negative polynomial value to zero cannot increase the
absolute error because $F\geq 0$.

### Ideal and rounded knots

The ideal bound for $m=16$ is $1.455\times10^{-9}\sum_{j\in S}w_j$,
rounded up. The closest two ideal knots are about $0.01912h$ apart.
The planner requires at least 64 floating-point spacings at the upper
endpoint across the tile, so rounding to the grid alone moves a knot
by at most $1/64$ in $x$. The following conservative bound allows
$1/63$ total displacement in $x$, including root and mapping errors.

Let $r_k$ be the ideal roots rounded to four decimal places. For any
$x\in[-1,1]$, choose the nearest $i/1024$. Since
$1/63+10^{-4}+1/2048<1/60$, the actual monic product satisfies

$$
2^{15}\left\lvert\prod_k(x-x_k)\right\rvert
\leq
2^{15}\max_{0\leq i\leq 1024}
\prod_k\left(\left\lvert\frac{i}{1024}-r_k\right\rvert+\frac{1}{60}\right)
<10 .
$$

Symmetry halves the finite check. Using rational arithmetic, the maximum
is between 9.27 and 9.28 at $i=1024$. Each root lies within $10^{-4}$
of its $r_k$, verified by opposite signs of $T_{16}$ at the endpoints
of the 16 disjoint brackets. Thus the rounded-knot interpolation error is
below $1.46\times10^{-8}\sum_{j\in S}w_j$ under the stated displacement
and phase-span conditions, for exact samples and polynomial arithmetic.

### Sample evaluation and numerical checks

The FP64 `profile` uses unity at $\lvert y\rvert<10^{-5}$, with absolute
error at most $y^2/3$ by $1-\cos z\leq z^2/2$ in the integral for $f$.
At intermediate phases it subtracts an integer multiple of $\pi$ before
taking the sine, keeping the original $y$ in the denominator. Squaring
removes the sign change. The reduced argument, sine, division and square
use FP32. At $\lvert y\rvert\geq 10^5$ the ratio uses FP64. The FP32
route in `cxr_jit_kernel.py` substitutes $10^{-20}$ at exact zero,
giving unity at working precision. Both paths accumulate into FP64
outputs. These comparisons assume representable intermediate phases and
sums.

For a host check, use 4097 consecutive representable energies starting
at 1024 eV in each grid precision, a single unit-weight line centred at
index 64 (zero-based), and the `_levels` slope limit for width 128.
Evaluate the first 128 nodes and the final node, which uses a shifted
tile. Compare with the direct squared sine ratio at 60 decimal digits.
The first error column uses the rounded knots and 60-digit interpolation.
The second emulates the device arithmetic on the host, rounding the host
sine to FP32 where applicable. Both give maximum absolute errors.

| Grid | Interpolation alone | Host emulation |
| --- | ---: | ---: |
| FP32 | $1.509\times10^{-9}$ | $4.645\times10^{-8}$ |
| FP64 | $1.509\times10^{-9}$ | $8.422\times10^{-8}$ |

The interpolation errors slightly exceed the ideal-root bound and fit
the rounded-knot bound. The larger errors after sample evaluation show
why neither bound certifies overall GPU accuracy. These are host checks
of a single line. They do not measure device sine or multi-line reduction
errors.

## Adjudication

The phase, peak normalization and incoherent sum match the independent
expression. The method approximates the original node intensities without
introducing a support cutoff. The interpolation bound applies to the
specified smooth lines in absolute density units.
