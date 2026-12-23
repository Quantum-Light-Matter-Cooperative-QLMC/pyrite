# Gaussian charge sharing between square pixels

Validation: `timepix-charge-sharing`.

## Verification boundary

Fresh-context verification on 2026-12-23. The verifier did not write the code.
The derivation and the reference numbers below were produced from the ledger row
and docstring before the implementation body or its tests were read. The
reference numbers use no PyRITE helper.

## Claim

For a Gaussian cloud of per-axis rms $\sigma$ centred at $(x,y)$, each pixel
collects the product of one-dimensional error-function differences over its
edges.

## Independent derivation

Place the origin at the centre of the hit pixel, with pitch $p$. Pixel $(i,j)$
covers $[(i-\tfrac12)p,(i+\tfrac12)p]\times[(j-\tfrac12)p,(j+\tfrac12)p]$. The
isotropic Gaussian and the square domain both factorize, so

$$
f_{ij}=\int_{\rm pixel}\frac{e^{-[(u-x)^2+(v-y)^2]/2\sigma^2}}{2\pi\sigma^2}\,du\,dv
=g_i(x)\,g_j(y),
$$

$$
\boxed{g_i(x)=\frac12\left[
\operatorname{erf}\frac{(i+\frac12)p-x}{\sqrt2\,\sigma}
-\operatorname{erf}\frac{(i-\frac12)p-x}{\sqrt2\,\sigma}\right]}.
$$

Summing over the $3\times3$ block telescopes on each axis to the integral over
$[-\tfrac32p,\tfrac32p]$. The remainder is charge outside the block.

## Limits

- Units: the error-function arguments are ratios of lengths.
- $\sigma\to0$: $g_i\to1$ for the pixel containing $x$ and zero otherwise.
- Corner hit $(p/2,p/2)$: $g_0=g_1=\tfrac12\operatorname{erf}[p/(\sqrt2\sigma)]$,
  so each of the four pixels tends to $\tfrac14$ for $\sigma\ll p$.
- $g_i(-x)=g_{-i}(x)$.

## Comparison with the code

`_split_fractions` computes the same edge differences with
`s2 = np.sqrt(2.0) * sigma_um` and takes their outer product. It does not
renormalize, so charge outside the block is lost, as the ledger states.

- For $p=55$ µm, $\sigma=7$ µm and $(x,y)=(20,-11)$ µm, adaptive
  two-dimensional quadrature gives $f_{+1,0}=0.140680942722$; the code gives
  $0.140680942722$. The first index is $x$.
- For 500 random hits at $\sigma=3$, 6.82, 20 and 40 µm, all nine fractions agree
  with a normal-distribution evaluation to $4\times10^{-16}$.
- A corner hit at $\sigma=6.82$ µm gives four values of 0.25 and at most
  $2\times10^{-16}$ elsewhere.

The charge lost outside the block is negligible at the default width. For a
corner hit it is 0.6 % at $\sigma=20$ µm and 17 % at 40 µm.

At exactly $\sigma=0$ the arguments divide by zero. An interior hit still gives a
single pixel, but a hit exactly on an edge gives NaN. The limit $\sigma\to0^+$ is
correct.

## Assumptions that limit use

The fractions are expected values. The event model applies them as a deterministic
split, so binomial partition noise, of variance $Nf(1-f)$, is absent. For
$N=1100$ and $f=\tfrac12$ it is about 17 electrons rms, against 124 for the ToT
noise.

## Verdict

**`rederived`** for the NumPy path. The optional Ferrite kernel was not examined.
