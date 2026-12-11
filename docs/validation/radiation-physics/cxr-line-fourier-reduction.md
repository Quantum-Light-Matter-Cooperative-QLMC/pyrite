# cxr-line-fourier-reduction

Ledger row: [`cxr-line-fourier-reduction`](../ledger-core-coherent-physics.md#cxr-line-fourier-reduction). Status: anchored. Validation: `cxr-line-fourier-reduction`.

Implementation-context derivation for #1192: the incoherent bin-mean line sum evaluated in the Fourier domain. It computes the same quantity as the exact [`sinc-bin-integration`](sinc-bin-integration.md) mean, without the [`sinc-bin-far-envelope`](sinc-bin-far-envelope.md) approximation. The cost scales with lines times modes, not lines times bins. The host FP64 reference is `montecarlo/spectrum/cxr/_bin_fourier.py`. The CUDA bin-mean reduction uses the device port (`_fourier_cuda.py`) by default on uniform unclamped axes; see [Production route](#production-route).

## Claim

Take lines $l$ with resonance $E_l$, inverse width $a_l>0$ [eV$^{-1}$], first-zero width $W_l=\pi/a_l$, and weight $w_l$ [photons/eV]. Their density is

```{math}
:label: eq-clfr-density

\rho(E)=\sum_l w_l\,\frac{\sin^2(a_l u_l)}{(a_l u_l)^2},\qquad u_l=E-E_l .
```

The bins are uniform: width $h$, centres $c_k=c_0+kh$ for $k=0,\dots,n-1$. This is the `bin_axis` convention on a uniform node axis whose low edge is not clamped. Let $U$ be the span of the band together with all resonances, $U'=U+h/2$, and let the period be $P=Nh$, with $D=P-U'\ge h$. The reduction

```{math}
:label: eq-clfr-synthesis

\bar\rho_k=\frac1P\Bigl[G_0+2\operatorname{Re}\sum_{j\ge1}G_j\,e^{2\pi i jk/N}\Bigr]-C(c_k),\qquad
G_j=\operatorname{sinc}\!\Bigl(\frac{t_jh}{2\pi}\Bigr)\sum_l w_l\frac{\pi}{a_l}\Bigl(1-\frac{t_j}{2a_l}\Bigr)_{+}e^{-i(E_l-c_0)t_j},
```

with $t_j=2\pi j/P$, modes $j\ge N$ folded onto $j\bmod N$, and the envelope image correction

```{math}
:label: eq-clfr-correction

C(c)=\sum_l\frac{w_l}{2a_l^2}\Bigl(\frac{\pi}{P}\Bigr)^2 g\Bigl(\frac{\pi(c-E_l)}{P}\Bigr),\qquad g(x)=\frac{1}{\sin^2x}-\frac1{x^2},
```

equals the exact bin mean $\sum_l w_l\bar S_{l,k}$ to within, per line,

```{math}
:label: eq-clfr-bounds

|\Delta\bar\rho_k|\le w_l\,\frac{W_l^2}{6D^2}\Bigl(1+\frac{h^2}{D^2}\Bigr),\qquad
\Bigl|\frac{\Delta Y_l}{Y_l}\Bigr|\le\frac{W_l^2}{4\pi D^2}+\frac{\pi^2W_lh^2B}{270D^4},
```

where $Y_l=\pi w_l/a_l$ is the whole-line mass, $\Delta Y_l$ is the change in the band integral, $B=nh$ is the band length, and $D\ge h$. The Chebyshev interpolation of $C$ and FP64 rounding come on top of these bounds; see the error budget below.

## Derivation

**Line transform.** With $\hat f(t)=\int f(E)e^{-iEt}\,\mathrm dE$, the box $\mathbf 1_{|t|<a}$ has inverse transform $\sin(au)/(\pi u)$. So $\sin(au)/(au)$ transforms to $(\pi/a)\mathbf 1_{|t|<a}$. Squaring in $E$ convolves in $t$, with a factor $1/2\pi$:

```{math}
\widehat{\Bigl[\tfrac{\sin^2 au}{(au)^2}\Bigr]}(t)=\frac{1}{2\pi}\Bigl(\frac{\pi}{a}\Bigr)^2(2a-|t|)_+=\frac{\pi}{a}\Bigl(1-\frac{|t|}{2a}\Bigr)_+ .
```

The support is $|t|<2a$, not $|t|<a$ as the #1192 issue text first stated. At $t=0$ the value is the line mass $\pi/a$, which is the total-mass identity. A shift by $E_l$ multiplies by $e^{-iE_lt}$.

**Bin mean.** The mean over $[c-h/2,c+h/2]$ is the convolution with a unit-mass box. The box transforms to $\operatorname{sinc}(th/2\pi)=\sin(th/2)/(th/2)$, so

```{math}
\bar\rho(c)=\frac1{2\pi}\int\hat\rho(t)\operatorname{sinc}\Bigl(\frac{th}{2\pi}\Bigr)e^{ict}\,\mathrm dt .
```

**Poisson summation.** $\bar\rho\in L^1$ is continuous, and it decays as $1/c^2$. Its transform is compactly supported and of bounded variation. Poisson summation therefore gives, exactly,

```{math}
\sum_{n\in\mathbb Z}\bar\rho(c+nP)=\frac1P\sum_{j\in\mathbb Z}\hat\rho(t_j)\operatorname{sinc}\Bigl(\frac{t_jh}{2\pi}\Bigr)e^{ict_j},\qquad t_j=\frac{2\pi j}{P}.
```

The right side is a finite sum, because $\hat\rho(t_j)=0$ for $|t_j|\ge 2\max a_l$. At $c=c_k$, $e^{ic_kt_j}=e^{ic_0t_j}e^{2\pi ijk/N}$, so $j$ enters only modulo $N$. Folding $j\to j\bmod N$ is exact, and lines narrower than a bin, whose transforms extend beyond Nyquist, need no truncation. $\rho$ is real, so $G_{-j}=\overline{G_j}$, which gives the $G_0+2\operatorname{Re}\sum_{j\ge1}$ form in {eq}`eq-clfr-synthesis`. The phase reference $c_0$ only relabels $k$.

**Images.** Subtracting the $n\ne0$ terms leaves the true bin mean. For a band bin and any resonance, $|u_l|=|c_k-E_l|\le U$. Bin points of image $n$ therefore satisfy $|v|\ge|n|P-U'\ge|n|D$, for any $P>U'$. Split $\sin^2(av)/(av)^2=\frac{1}{2a^2v^2}-\frac{\cos 2av}{2a^2v^2}$:

- *Envelope.* The bin mean of $1/v^2$ is $1/(v_c^2-\delta^2)$, with $v_c$ the bin-centre image distance and $\delta=h/2$. Summed over $n\ne0$ at the bin centre ($\delta\to0$), and using $\sum_{n}(x+n\pi)^{-2}=\csc^2x$, the sum is $(\pi/P)^2g(\pi u/P)$. That is {eq}`eq-clfr-correction`. The dropped $\delta$ term is $\sum_{n\ne0}\delta^2/[v_c^2(v_c^2-\delta^2)]\le 2\zeta(4)\delta^2/(D^2(D^2-\delta^2))$. With $v_c\ge D\ge h=2\delta$, $v_c^2-\delta^2\ge\tfrac34v_c^2$. Per unit weight, $q=W^2/(2\pi^2)$, so the term is positive and at most $\pi^2W^2h^2/(270D^4)$ per bin. Pointwise, that is inside the $(1+h^2/D^2)$ factor in {eq}`eq-clfr-bounds`. Summed over a band of length $B$ and divided by $Y_l/w_l=W$, it gives the yield's second term. That term is linear in $W$, so for narrow lines it dominates the first; it was found by the fresh-context verification (finding 1). $g$ is evaluated by its Laurent series through $x^{12}$ ($\tfrac13+\tfrac{x^2}{15}+\tfrac{2x^4}{189}+\tfrac{x^6}{675}+\tfrac{2x^8}{10395}+\tfrac{1382x^{10}}{58046625}+\tfrac{4x^{12}}{1403325}$) for $|x|<0.2$, where the first omitted term $3617x^{14}/10854718875$ is $<6\times10^{-17}$, and directly elsewhere. $|x|\le\pi U/P<\pi/2$, so no pole is approached.
- *Oscillatory remainder* (not corrected). Pointwise, the bin mean of $|\cos(2av)|/(2a^2v^2)$ is at most $1/(2a^2n^2D^2)$. Summed over $n\ne0$ with $2\zeta(2)=\pi^2/3$, it is at most $\pi^2/(6a^2D^2)=W^2/(6D^2)$ of the line peak. For the band integral of image $n$, the bins tile one interval $[X,Y]$ that excludes $0$ and has $|X|,|Y|\ge|n|D$. Integration by parts with $\int\cos 2av=\sin(2av)/2a$ gives $|\int_X^Y\cos(2av)v^{-2}\,\mathrm dv|\le 3/(2a\,n^2D^2)$. Summing over $n\ne0$ and dividing by $Y_l=\pi/a$ (per unit weight) gives $W^2/(4\pi D^2)$.

**Period choice.** `fourier_period` sets $D\ge\max(3U',\,W_{\max}/\sqrt{6\,\tau},\,h)$, with $\tau$ = `residual_tol`. Every line's pointwise bound is then at most $\tau(1+h^2/D^2)\le2\tau$, and at most $\tau$ to $10^{-9}$ relative once $D\ge3\times10^4h$. The bound is driven by the widest line: $N\approx(U'+D)/h$ grows like $W_{\max}/(h\sqrt\tau)$.

## Assumptions

- The incoherent finite-time $\operatorname{sinc}^2$ profile and bin convention of `sinc-bin-integration`. Each line weight is constant across the line.
- The bins are uniform, and the low edge $c_0-h/2>0$ is not clamped. Nonuniform or clamped axes are refused (`uniform_bin_axis`). Production line grids that are nonuniform (resonance-local, windowed) need a separate decision.
- The resonances lie inside the span $U$ that sets $P$. There is no out-of-window treatment: lines far above the band enlarge $U$, and with it $N$.
- FP64 throughout, except the device route's direct-rectangle phase factors since `fourier-auto-v6` ([FP32 direct phase factors](#fp32-direct-phase-factors)). Phases $|(E_l-c_0)t_j|\le 2a_lU$ are formed in FP64. The host reference sums modes directly ($O(\sum_l 2a_lP/2\pi)$). A NUFFT spreader (Plan item 4) replaces only how $G_j$ is computed.

## Limiting cases

- *Single line, total mass.* $G_0=\sum_l w_l\pi/a_l$. A band that captures a line's window gives the `sincsq_window_mass` captured mass (test: $10^{-9}$).
- *$a\to\infty$ (delta line).* $\hat S\to\pi/a$ for all $|t|<2a$, and folding makes the band sum $(\pi/a)\,\mathbf 1[\text{bin}]/h$ exactly. A $10^{-4}$ eV line on 1 eV bins puts its mass in the resonance bin to $10^{-3}$, and the remainder agrees with the exact mean.
- *Bin narrower than a line.* $\operatorname{sinc}(th/2\pi)\to1$ recovers node sampling of the periodic density.
- *$P\to\infty$.* Both bounds in {eq}`eq-clfr-bounds` vanish as $D^{-2}$, and $C\to\sum_l w_l\pi^2/(6a_l^2P^2)\to0$.

## Error budget

| term | size | control |
| --- | --- | --- |
| oscillatory image remainder, pointwise | $\le w_lW_l^2(1+h^2/D^2)/(6D^2)$ | `residual_tol`, default $10^{-6}$ of each line's peak |
| oscillatory image remainder, yield | $\le Y_lW_l^2/(4\pi D^2)$ | the same $D$; $\le 0.48\,\tau$ relative |
| bin-centre envelope correction, yield | $\le Y_l\pi^2W_lh^2B/(270D^4)$ | $D\ge3U'\ge3B$: $\le 4.6\times10^{-4}\,W_lh^2/U'^3$ |
| Chebyshev interpolation of $C$, 24 nodes | $\lesssim\rho^{-24}\max\lvert C\rvert$ | nearest pole $\ge D\ge3U'$ beyond a band of length $\le U'$, so the ellipse parameter is $\rho\ge 7+\sqrt{48}=13.9$, a ratio $<10^{-27}$ |
| FFT and mode-sum rounding | $O(\varepsilon_{64}\log N)\sum_l w_l\pi/(a_lh)$ | FP64; `residual_tol` $\ge10^{-12}$ is enforced, because below it rounding exceeds the bound (verification finding 3) |
| device direct rectangles, FP32 phase factors (v6) | $\le\sqrt2\,\delta\sum_l\lvert w_l\rvert$ pointwise, $\delta=5\times10^{-7}$ | worst case over aligned rounding; `direct_precision="fp64"` removes it ([below](#fp32-direct-phase-factors)) |

### Reflection grouping on the host (#1492)

The host reducer chooses the FFT period from the resonances and widths in
each flush. Grouping the same lines into different calls can therefore
change the uncorrected oscillatory image remainder. The sum of the two
calls' image allowances bounds the image contribution to their difference.
For a repartition of the same positive weights, each reduction contributes
at most $2\tau\sum_l w_l$ regardless of grouping.

The four-history HOPG fixture in
`test_fiber_campaign_1483.py::test_host_hopg_bin_mean_reflection_grouping`
compares all 30 non-basal reflections with a sum of single-reflection
calls. Batch and singles use periods of 51,030 eV and 10,780–50,820 eV,
respectively. At 10 eV bin spacing the peak-normalized difference is
$1.76\times10^{-8}$ and falls below $2\times10^{-16}$ when a common period
is forced. The test bounds this fixture's default deviation by $10^{-6}$
of the dense spectrum peak and checks dense regrouping to $10^{-13}$.
The fixture uses seed 1, a 30 keV beam, a 100 nm slab at 15° tilt, a 45°
observation angle, and a single roll at $\pi/12$.

## Numeric checks (host)

`tests/montecarlo/spectrum/test_bin_fourier.py` compares against `_host_bin_mean(..., exact_widths=None)` summed over lines.

| case | `residual_tol` | max pointwise / $\sum w$ | relative yield |
| --- | --- | --- | --- |
| 60 random lines, $W\in[0.2,40]$ eV, 400×1 eV bins, $N\approx1.2\times10^4$ | $10^{-4}$ | $7.1\times10^{-7}$ | $2.1\times10^{-7}$ |
| same | $10^{-6}$ | $8.6\times10^{-9}$ | $7.7\times10^{-9}$ |
| same | $10^{-8}$ | $1.9\times10^{-10}$ | $1.5\times10^{-11}$ |
| lines of 0.01, 0.05, 0.3 eV on 1 eV bins (folded) | $10^{-6}$ | $6.3\times10^{-10}$ of peak | $5.7\times10^{-10}$ |

The pointwise error falls as $D^{-2}$ ($D$ from 100 to 3000 widths: $3.1\times10^{-6}\to8.4\times10^{-9}$), as {eq}`eq-clfr-bounds` predicts.

## Cost (to measure, #1192 Plan items 1 and 5)

Total modes are $\sum_l\lceil 2a_lP/2\pi\rceil=\sum_l P/W_l$. Narrow lines dominate the mode count, and the widest line sets $P$. A NUFFT bucketed by $a_l$ costs $O(\text{lines}\times\text{spread}+\sum_bM_b\log M_b)$, with $M_b\approx P/W_{\min,b}$, against the current $O(\text{lines}\times\text{bins in }\pm64W)$. The production estimate needs the measured $W$ distribution.

Human sign-off pending.

## Exact integer-cutoff transform plan

The experimental planner `_fourier_cutoffs.py` reorganizes the existing
positive-mode sum without approximating widths or triangle support. It is
not connected to the production scorer or to a NUFFT dependency.

Set $J_l=\lfloor2a_l/\Delta t\rfloor$. A zero-amplitude endpoint at
$t=2a_l$ may be included. Sort lines by $J_l$, then partition the active
pairs $\{(l,j):1\le j\le J_l\}$ into disjoint rectangles. Starting with
a power-of-two mode interval $[1,2^k+1)$ covering all active modes, emit
the lines whose cutoffs cover the entire interval. Bisect the interval
for the remaining lines, discarding inactive pairs. At unit-length leaves
every remaining active pair is emitted. Thus each active pair occurs once,
and every emitted rectangle has a power-of-two mode count. Line membership
is a contiguous slice in the cutoff-sorted array; the traversal stores only
a depth-first stack, without duplicating line-index arrays.

Within each rectangle all triangle factors are active. Two transforms of
the same phases $\phi_l=(E_l-c_0)\Delta t$ suffice:

$$
A_j=\sum_l\frac{\pi w_l}{a_l}e^{-ij\phi_l},\qquad
B_j=\sum_l\frac{\pi w_l}{2a_l^2}e^{-ij\phi_l},\qquad
G_j=A_j-t_jB_j.
$$

The sums here are over the rectangle's lines only. Summing its contributions
recovers the original coefficient exactly in real arithmetic. The bin sinc
multiplier, zero mode, folding and image correction remain separate.
`partitioned_positive_modes` accepts a batched transform callback with this
contract; tests use a direct DFT and compare against an independent full
triangle sum, including signed weights and remote resonances. Regrouping
changes floating-point summation and can cause cancellation near a triangle
endpoint; no backend error bound or speedup is inferred from exact indexing.

A prototype callback in `_fourier_transform.py` uses optional FINUFFT type 1
with two source rows. For an interval of $m=j_1-j_0$ modes, the centred
library indices $k=-\lfloor m/2\rfloor,\ldots,\lceil m/2\rceil-1$ are
shifted by $s=j_0+\lfloor m/2\rfloor$: modulating source strengths by
$e^{-is\phi_l}$ and using `isign=-1`, `modeord=0` returns increasing requested
indices $j=k+s$. The prototype requests complex128, `eps=1e-12` and one CPU
thread explicitly. FINUFFT remains an isolated optional runtime import, not
a declared dependency or production route. Its requested tolerance is not a
bound on the final spectrum, especially after subtracting triangle moments.
The callback convention was checked against the current
[FINUFFT Python interface](https://finufft.readthedocs.io/en/latest/python.html)
and [mode ordering options](https://finufft.readthedocs.io/en/latest/opts.html),
then tested with version 2.5.1.

The provisional hybrid uses FINUFFT only for rectangles with at least 64
sources, 32 modes, and 262144 source-mode pairs. Other rectangles use a direct
DFT blocked over both source and mode axes, with at most 262144 complex
exponentials per temporary matrix. This limits that workspace, not total
process memory or output arrays. These thresholds match the frozen cost
audit; they are not measured CPU/GPU crossover rules. Tests check signs,
odd/even shifted intervals, batching, bounded direct blocks, and that small
fallbacks do not import FINUFFT. Optional tests skip when it is unavailable;
the explicit isolated test run includes them.

A line can participate in multiple transforms (at most the number of binary
digits of its last mode). Many small rectangles may make transform setup
expensive. Input duplication, transform counts and direct-fallback work must
be measured on frozen scenes before choosing this as the device design.

## Broad-line split

Validation: `cxr-line-broad-interpolation`. **Status: rederived**; this
implementation-context derivation is separate from the anchored Fourier claim
above. The fresh-context [verification](cxr-line-broad-interpolation.md) found
the bound valid but loose by orders of magnitude (127 vs a Lebesgue constant
of 3.61; the moment bound by $(m+1)(m+2)/2$).

`fourier_bin_mean_reduce(..., broad_width_eV=W0)` retains every line but
evaluates widths $W_l\ge W_0$ separately, using 64 Chebyshev root nodes over
the bin-centre interval. Only the remaining lines set the Fourier period.
The host default `None` preserves the unsplit reference; the CUDA production
route splits at $W_0=1000$ eV. Line weights must be constant in energy. Signed weights are
allowed, with all error bounds scaled by $\sum_l|w_l|$.

For a unit-peak line, the triangular Fourier transform above is a positive
measure of unit total mass supported on $|t|\le 2\pi/W_l$. Differentiating
its inverse transform therefore bounds the $m$th energy derivative by
$(2\pi/W_0)^m$. Averaging over a fixed-width bin preserves this bound.
On an interval of length $L=(n_{\rm bins}-1)h$, the monic polynomial whose
roots are the $r=64$ Chebyshev nodes has supremum $2(L/4)^r$. The interpolation
remainder is thus at most

$$
\epsilon_I\sum_l|w_l|,
\qquad \epsilon_I=\frac{2}{r!}\left(\frac{\pi L}{2W_0}\right)^r.
$$

The bin averages at interpolation nodes use four-point Gauss--Legendre
quadrature. Its positive normalized weights sum to one and it integrates
degree-seven polynomials exactly. Expanding a line about its bin centre
through degree seven bounds both the integral remainder and quadrature
remainder by $(\pi h/W_0)^8/8!$. Their difference is bounded by

$$
\epsilon_Q=\frac{2}{8!}\left(\frac{\pi h}{W_0}\right)^8.
$$

Each nonconstant Chebyshev coefficient of interpolation-node errors bounded
by $\epsilon_Q$ has magnitude at most $2\epsilon_Q$ by the discrete cosine
formula; the constant coefficient is at most $\epsilon_Q$. Since
$|T_k(x)|\le1$, the interpolated quadrature error is at most
$(2r-1)\epsilon_Q$. The total exact-arithmetic pointwise bound is

$$
|\Delta\bar\rho_k|\le
\left[\epsilon_I+(2r-1)\epsilon_Q\right]\sum_l|w_l|.
$$

`broad_bin_mean_error_bound` computes this coefficient using the minimum
actual broad width; the reducer refuses a split exceeding `residual_tol`.
FP64 evaluation, summation, phase formation and interpolation rounding are
additional errors. This is an **absolute** bound; it does not guarantee
relative band yield for distant resonances or cancellation of signed weights.
Multiplying by $n_{\rm bins}h$ gives an absolute bound on integrated error.

Limits: $W_0\to\infty$ suppresses both error terms; $h\to0$ removes the
quadrature term; an underresolved broad split is refused instead of silently
approximated. An all-broad call avoids any padded FFT. Nonuniform/clamped
bins remain refused, and energy-dependent attenuation/escape cannot be
silently absorbed into constant weights.

Tests in `tests/montecarlo/spectrum/test_bin_broad.py` compare broad-only and
mixed reductions with the exact bin primitive, include negative weights,
out-of-band resonances, threshold equality, a high-precision bin integral,
and refusal of inadequate interpolation or bin quadrature resolution.
These regression checks do not constitute independent validation.

## Production route

`CXR_BIN_REDUCTION_MODEL = "fourier-auto-v4"` made this the default bin-mean reduction on CUDA. `resolve_bin_reduction` picks it when the bin axis is uniform and unclamped (`fourier_bin_axis`) on a CuPy backend (`fourier_backend_available`). Otherwise it falls back to the near/far kernel (`sinc-bin-far-envelope`, `sinc-bin-near-far`). Nonuniform axes keep their previous routes; CPU takes the host route below. Batched and layered per-hkl scorers queue lines and flush them through `cuda_fourier_bin_mean_reduce`. `bin_reduction_override("auto")` forces the old kernel for comparisons.

Large mode rectangles use a type-1 NUFFT. Since `fourier-auto-v5` (#1230) this is `_fourier_spread.es_mode_transform` on CUDA and ROCm alike, a portable CuPy transform using exponential-of-semicircle (ES) spreading, `cupy.fft` and kernel-transform deconvolution (Barnett, Magland and af Klinteberg, SIAM J. Sci. Comput. 41 (2019) C479). It uses FINUFFT's width rule $w=\lceil\log_{10}(1/\epsilon)\rceil+1$, $\beta=2.30w$ and upsampling 2, and is cross-checked on CUDA against direct sums and cuFINUFFT (`test_fourier_cuda.py`). Under v4, CUDA used cuFINUFFT, which stays selectable with `nufft="cufinufft"`. On an RTX 5080 (job 13454), ES was 1.7–2.1× faster than cuFINUFFT on the #944 production flushes (HOPG 300 keV with 4.4M lines, h-BN 5 MeV with 6.1M, MoS₂-on-Si with 11.6M) at 0.2, 0.05 and 0.025 eV spacing, up to 2.5M bins. The two agreed to at most $1.2\times10^{-11}$ of the spectrum maximum. ES also avoids cuFINUFFT's one-time first-plan start-up of about 0.3 s per process, which its separate CUDA 12 runtime and cuFFT incur. Its tolerance, $\epsilon=10^{-12}$ through v5 and $10^{-9}$ on the device since v6 ([FP32 direct phase factors](#fp32-direct-phase-factors)), is relative to the summed strengths and is far below `residual_tol`.

### FP32 direct phase factors

Validation: `cxr-line-fourier-reduction`. Since `CXR_BIN_REDUCTION_MODEL = "fourier-auto-v6"` (#1296) the device direct rectangles (`_fourier_cuda.py`, `direct_precision="fp32"`, the default) evaluate $e^{-ij\phi_l}$ in single precision. The kernel forms $\theta=j\phi_l$ in FP64, reduces it to $\theta'=\theta-2\hat\pi\,\mathrm{rint}(\theta/2\hat\pi)$ with one FP64 FMA ($2\hat\pi$ the FP64 value of $2\pi$), rounds $\theta'$ to FP32 and calls `sincosf`. Weights $c_l(j)=\frac{\pi w_l}{a_l}(1-t_j/2a_l)$ and the accumulation stay FP64. `direct_precision="fp64"` keeps the FP64 `sincos` route.

*Per factor.* $|\theta'|\le\pi+O(|\theta|\,2^{-52})<4$ (`rint` of the FP64 quotient can round the wrong way near half-integers), so rounding to FP32 moves it by at most $\pi\,2^{-24}=1.87\times10^{-7}$; cosine and sine are 1-Lipschitz. CUDA documents `sinf`/`cosf` (and so `sincosf`) to 2 ulp without fast math, at most $2^{-22}=2.38\times10^{-7}$ for results in $[-1,1]$; the kernel is compiled without `--use_fast_math`. The same source runs on ROCm through hiprtc; its single-precision accuracy there is not separately documented here and is covered by the CUDA/ROCm regression only. The FP64 reduction adds $(|\theta|/2\pi+1)\,|2\hat\pi-2\pi|\le(|\theta|/2\pi+1)\,2.5\times10^{-16}$, below $10^{-9}$ for $|\theta|<10^{7}$. Each of cosine and sine is therefore within $\delta=5\times10^{-7}$ (`DIRECT_FP32_PHASE_ERROR`) of its FP64 value, the complex factor within $\sqrt2\,\delta$. The margin $5\times10^{-7}-4.25\times10^{-7}$ absorbs the representation term up to $|j\phi_l|\le2a_l\max_l|E_l-c_0|\approx2\times10^{9}$ rad (no runtime guard; production widths $\gtrsim10^{-2}$ eV stay near or below $10^{8}$ rad, and beyond $2\times10^9$ rad the shared FP64 argument error already exceeds $\delta$); the FP64 route's own argument rounding, $|\theta|\,2^{-53}$, is common to both.

*Per mode.* $|\Delta G_j|\le\sqrt2\,\delta\sum_{l\in\text{direct}(j)}|c_l(j)|$, summed over the direct rectangles that hold mode $j$ (the regression pins exactly this inequality).

*Per bin.* In {eq}`eq-clfr-synthesis` $|\operatorname{sinc}|\le1$, and folding only adds terms, so $|\Delta\bar\rho_k|\le\frac2P\sum_{j\ge1}|\Delta G_j|\le\frac{2\sqrt2\,\delta}{P}\sum_l\sum_{j=1}^{J_l}|c_l(j)|$ with $J_l=\lfloor2a_l/\Delta t\rfloor$, $\Delta t=2\pi/P$. From $J_l\Delta t\le2a_l<(J_l+1)\Delta t$,

$$
\sum_{j=1}^{J_l}\Bigl(1-\frac{j\Delta t}{2a_l}\Bigr)<J_l-\frac{J_l(J_l+1)}{2(J_l+1)}=\frac{J_l}{2}\le\frac{a_lP}{2\pi},
$$

so $\sum_j|c_l(j)|\le P|w_l|/2$ and

```{math}
:label: eq-clfr-fp32-direct

|\Delta\bar\rho_k|\le\sqrt2\,\delta\sum_{l}|w_l|\approx7.1\times10^{-7}\sum_l|w_l| ,
```

the sum running over lines with at least one direct mode. This is a worst case for aligned rounding errors, of the order of the image bound at the default `residual_tol` ($\le2\tau$ of each line peak). Rounding errors of random sign cancel: on the mos2 30 keV / 15° production flushes (#1296, RTX 5080, job 13647) the FP32 direct route differed from FP64 by $4\times10^{-14}$–$4\times10^{-12}$ of the spectrum peak.

Fresh-context read-only verification (2026-11-18, `61e7636b7`) rederived the per-factor, per-mode and per-bin bounds and the triangle-sum inequality. A CPU emulation (float32 `sin`/`cos` as a proxy for `sincosf`, mpmath reference) gave per-factor errors $1.4$–$1.7\times10^{-7}$ up to $10^9$ rad, a largest per-mode error of 0.20 of the bound (median 0.007; $8.6\times10^4$ of it without range reduction), and a largest per-bin error of $2\times10^{-4}$ of $\sqrt2\,\delta\sum|w|$. Not run on device hardware. Because rounding signs are random, the regression catches a missing range reduction (by $10^4$–$10^5$) but not an underestimate of $\delta$ by less than about 5×. Verdict: `rederived`; the regression keeps `anchored`.

*Limits.* $\delta\to0$ recovers the FP64 route. A rectangle with no direct modes (all NUFFT) is unaffected. The bound does not depend on $N$, $P$ or the number of rectangles a line occupies.

The same model also requests ES accuracy $\epsilon=10^{-9}$ (width 10, was 13 at $10^{-12}$), still three orders below the default `residual_tol`; as above, the request is not a strict coefficient bound. On the same flushes the v6 route (FP32 direct, $\epsilon=10^{-9}$, NUFFT crossover $2^{24}$ instead of $2^{22}$ pairs, fused FP64 envelope pass) differed from v5 by at most $8\times10^{-11}$ of the peak.

### Warp-gather ES spreading

Validation: `cxr-line-fourier-reduction`. Since `CXR_BIN_REDUCTION_MODEL = "fourier-auto-v7"` (#1297) the device ES transform spreads with `spread="gather"` (`_fourier_spread.es_gather_moments`), the default of `cuda_positive_modes`. The atomic spreader stays selectable with `spread="atomic"`. The atomic spreader adds, for each source $k$ with fine coordinate $u_k=(x_k\bmod2\pi)\,n_f/2\pi$ and first point $l_{0,k}=\lceil u_k-w/2\rceil$, the terms $\phi\bigl((l_{0,k}+p-u_k)/(w/2)\bigr)\,c_k$ for $p=0,\dots,w-1$ into point $(l_{0,k}+p)\bmod n_f$ (terms with $\phi$'s argument outside $(-1,1)$ are skipped). The gather instead sorts the source copies of a batch of rectangles by key $(l_{0,k}\bmod n_f)$. Fine point $l$ takes exactly the copies keyed $l-w+1,\dots,l$ (modulo $n_f$; $n_f\ge2w$, so each copy appears once). For each copy it recovers $p=(l-l_{0,k})\bmod n_f$ and evaluates the same FP64 expression at the same unwrapped point $l_{0,k}+p$. A point's sorted copies form at most two contiguous ranges. They are split into work items of at most 256 copies, each summed in registers by one group of 32 threads, reduced through shared memory and added with one FP64 atomic per item and component. The modulated strengths $c_ke^{-i s x_k}$ come from FP64 `sincos` of the same FP64 product $-s x_k$ that the atomic route passes to CuPy's complex `exp`.

So the two spreaders form the same (source, point, $\phi$) terms. Only FP64 rounding differs: the summation order, the gather's possibly FMA-contracted `phi * c` accumulation (the atomic route rounds each product before its `atomicAdd`), and possible last-ulp differences between `sincos` and the complex `exp`'s cosine and sine. Both are FP64 rounding, which this page already excludes from the image and broad bounds. The ES approximation, set by $\epsilon$, is unchanged. No new error term is introduced. A batch holds at most $2^{23}$ source copies, or a single larger rectangle; this bounds the workspace (about 80 B per copy) except for such a rectangle. Rectangles keep their own fine grids and FFTs. Shared-memory subproblem spreading (cuFINUFFT's SM method) and privatized shared grids were measured and rejected: on an RTX 5080 they were slower than global FP64 atomics. On the mos2 30 keV / 15° production flushes the gather is 1.31–1.54× faster per flush than v6 (0.21–0.28 s, from 0.33–0.39 s) and agrees with it to $\le4.7\times10^{-15}$ of the peak (`checks/fourier_spread_1297_results.json`); the whole mos2 run's 101 reductions take 24.1 s instead of 35.5 s, and its spectrum phase 44.1 s instead of 54.1 s. Anchor: `tests/montecarlo/spectrum/test_fourier_cuda.py::test_gather_spreader_matches_atomic_across_batches_and_wrap` (device only; CI has no GPU). Fresh-context read-only verification (2026-11-18, `52796a913`) rederived the term-set equivalence. A CPU emulation of the key, item, batch and gather index logic reproduced the atomic spreader's (rectangle, source, point, unwrapped $l$, $z$) multiset exactly on the regression's inputs and on 40 randomized cases (widths 2–16, empty rectangles, random batch caps). The verifier did not run it on a device, and it has not been run on ROCm.

**Polynomial kernel values in the gather (#1987).** Since `CXR_BIN_REDUCTION_MODEL = "fourier-auto-v21"` the gather keeps the same (source, point) terms and skip decisions but takes $\phi$ from degree-16 polynomials (`_fourier_spread._horner_table`) instead of FP64 `exp` and `sqrt`. With $x_f=l_{0,k}-u_k+w/2\in[0,1)$, point $p$ has $z_p=(x_f-w/2+p)/(w/2)$. For $p=1,\dots,w-2$ the row is the degree-16 Chebyshev interpolant of $\phi(z_p)$ in $t=2x_f-1$. At the edge points $p=0$ and $p=w-1$, $\phi$ has a square-root branch point in $x_f$ at $|z|=1$. There $\phi=e^{\beta(s-1)}$ with $s=\sqrt{y(2-y)}$, $y=x_f/(w/2)$ or $(1-x_f)/(w/2)$, is entire in $s\in[0,s_{\max}]$, $s_{\max}=\sqrt{1-(1-2/w)^2}$. Each half of that range has its own interpolant. The interpolants come from explicit cosine sums at Chebyshev points, with no least-squares solve, and are evaluated by FP64 Horner steps. The source kernel decides the skipped $|z|\ge1$ edge terms with the atomic route's FP64 expression $z=(\mathrm{double}(l_{0,k}+p)-u_k)/(w/2)$, so the skipped term set is unchanged. Over widths 2–16 and $2\times10^5$ points per interval, $|\phi_{\rm poly}-\phi|\le6.1\times10^{-15}$ (peak 1); the code states $\varepsilon_H=10^{-14}$ (`HORNER_PHI_ERROR`). Each fine point then errs by at most $\varepsilon_H\sum_{k\in\text{window}}|c_k|$, and the whole grid by at most $w\,\varepsilon_H\sum_k|c_k|$. The FFT and the deconvolution factor $d_m=2/(w\,\hat I(m))$ give a mode error of at most $w\,\varepsilon_H\max_m d_m\sum_k|c_k|$. Here $\max_m d_m=1.41$ at $w=10$ and $1.87$ at $w=13$, so the bound is $1.4\times10^{-13}$ and $2.4\times10^{-13}$ of $\sum|c_k|$. That is four orders below the production device request $\epsilon=10^{-9}$ ($w=10$), but $0.24\epsilon$ at an explicit $\epsilon=10^{-12}$ ($w=13$, not a production device setting). The deconvolution still uses the exact kernel's transform. The polynomial error is an additional term of that size, not a change in $\epsilon$. The atomic spreader keeps the exact kernel. Anchors: `test_fourier_cuda.py::test_gather_kernel_polynomials_stay_inside_their_bound` (host, widths 2–16, mirrors the kernel's row, variable and skip choice) and `::test_gather_spreader_matches_atomic_across_batches_and_wrap` (device, $\le10^{-13}$ of the summed strengths). Measured on the #1956 HOPG flushes (RTX 5080, job 22550): flush spectra within $2.9\times10^{-16}$ of the peak of v19, the same as v19's run-to-run spread.

**Host route (#1230).** Since `CXR_BIN_REDUCTION_MODEL = "fourier-auto-v5"`, the NumPy backend reduces uniform unclamped axes through `_fourier_host.host_fourier_bin_mean_reduce`. It uses the same exact per-line cutoff, period, broad route and image correction. Since #1981 the dense host planner combines the three low cutoff bits into one direct rectangle per cutoff, reducing repeated phase setup. The wider modes and sparse host planner use the binary partition. Large rectangles use a numba port of the ES spreader with `scipy.fft`; smaller ones use a direct numba sum. Since #1390 large rectangles transform on worker threads and small ones in parallel over (rectangle, mode), but both add their contributions in rectangle order, so the result does not depend on thread count. `resolve_host_bin_reduction` picks the route. `bin_reduction_override("auto")` restores the exact dense host evaluator. The batched and per-hkl CPU scorers queue lines per target (`_bin_queue.HostBinLineQueues`) and flush every 4M lines. Since #1970 a full queue reduces on one background thread while the scorer builds the next lines. At most one batch is in flight, so at most two are resident, and its contributions are added on the scorer's thread in the synchronous batch and target order; the sums are bitwise unchanged. History-roll rows (`_fiber_history.accumulate_history_rolls`) can be built on up to `HISTORY_ROW_WORKERS` threads (default 1, off) and committed (audit, pruning, queueing) in sequential row order. Both need a Numba threading layer that accepts concurrent launches (TBB or OpenMP) and otherwise stay on one thread. Requested ES accuracy `eps` is not a rigorous coefficient or final-spectrum bound; its approximation and FP64 rounding are additional to the image and broad-interpolation bounds. Anchors in `tests/montecarlo/spectrum/test_fourier_host.py`:

- the host ES transform matches direct mode sums to 1e-10;
- the reduction matches exact bin means to 5e-6 of the peak, including broad lines, and the host reference to 1e-9.

On the `_long_flights` fixture, the CPU spectrum differs from the exact dense route by at most 5.0e-6 of its peak, and yield by 4.4e-7. A 250k-line, 400k-bin synthetic flush takes 4.1 s on one laptop core; the dense evaluator would need 1e11 sinc evaluations.

The host type-1 mesh is already a power of two. The cutoff partition
returns rectangles with $2^b$ modes. A rectangle needs at least 32 modes
to use the host NUFFT, and the ES kernel width is at most 16, so its fine
mesh has exactly $2^{b+1}$ points. QLMC jobs 16414 and 16419 confirmed
that FFT-friendly padding changes no mesh lengths in the frozen MoS₂
and HOPG flushes. Prime-heavy raw transforms bypass the rectangle
partition and can benefit from padding.
[Host measurements](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1540)

Fresh-context read-only verification of host port `5c301b0bf` (2026-11-16)
independently recovered the triangle support, phase convention, ES
shift/deconvolution, FFT normalization, mode folding and disjoint broad split
before implementation inspection. Symbolic comparison matched; 33 reducer
and 14 focused integration tests passed. Additional signed, narrow,
outside-band and large-rectangle cases agreed with exact bin integration:
maximum absolute error divided by $\sum_l|w_l|$ was $1.29\times10^{-7}$,
$2.16\times10^{-8}$ and $2.54\times10^{-13}$ for narrow, mixed and broad-only
sets. Host/reference differences were at most $3.02\times10^{-14}$.
Odd/even shifted ES intervals, including negative modes and wrapped phases,
gave coefficient errors of $3.4$–$5.8\times10^{-12}$ relative to the maximum
coefficient with requested `eps=1e-12`. Thus the request is not a strict
coefficient bound. Queue review found the original survivor weights reach
each target once, with no extra bin-width or electron normalization.
Verdict: `rederived`; regression anchors retain `anchored`. Human sign-off
and production qualification remain outstanding.

The host scheduler refinement (`c1d4d1473`, #1230) batches small direct
rectangles into one compiled call and caches up to eight immutable
deconvolution arrays. Admission at at most $2^{20}$ float64 entries per
array bounds retained factor-array payload to 64 MiB; temporary workspace
and Python overhead are additional. Fresh-context re-verification found
only floating-point summation reordering: coefficient differences from the
previous scheduling were at most $4.48\times10^{-16}$ on the tested signed
mixed direct/ES population. The analytic triangle-coefficient regression
and 33 existing reducer tests pass. This improves measured host overhead;
it does not establish a speedup at every line count.

**Host route on non-uniform axes (#1390).** Resonance-local grids (`resolution = "resonance-local"`, `quadrature = "bin-mean"`) give piecewise-uniform bin axes, which the uniform route above does not accept. Since `CXR_BIN_REDUCTION_MODEL = "fourier-auto-v9"` the NumPy backend no longer evaluates them with the dense `(line, bin)` matrix of `_bin_quadrature._host_bin_mean`. The scorers queue lines per target (`_bin_queue.HostSegmentedLineQueues`, flushed every 4M lines), and each flush calls `_fourier_host.host_segmented_bin_mean_reduce`. A bin mean depends only on its own edges, so the axis can be split without changing any bin's value:

- `uniform_runs` splits the edges into maximal runs of equal width (to $10^{-9}$ relative). Runs of at least `HOST_SEGMENT_MIN_BINS = 64` bins take the Fourier route on their own sub-axis. Since v10 they share one line transform ([Shared-mode runs](#shared-mode-runs-on-piecewise-uniform-axes-1392)).
- `leftover_bins` puts every other bin on one ascending axis. Gaps between runs become extra bins whose values are discarded. One call to the numba near/far evaluator (`_bin_mean_jit.host_near_far_edges_reduce`, the host mirror of the device kernel, under the `sinc-bin-far-envelope` contract) covers them all. A separate call per isolated bin would leave the evaluator one thread.

The device `"segmented"` method (`_bin_quadrature._run_segmented_reduction`) uses the same split. `bin_reduction_override("auto")` restores the dense host evaluator for comparison. Anchors in `tests/montecarlo/spectrum/test_sinc_bin_integration.py`:

- `test_host_segmented_queue_matches_exact_and_near_far_bin_means_per_run`: within $5\times10^{-6}$ of the peak of exact bin means on Fourier runs, and within $10^{-12}$ of the peak of near/far on the other bins;
- `test_nonuniform_bin_mean_spectrum_takes_the_queue_and_matches_dense`: an end-to-end spectrum takes the queue and matches the dense route to $10^{-12}$ of its peak.

The run splitting itself is checked in `tests/montecarlo/spectrum/test_fourier_host.py` (`test_uniform_runs_cover_every_bin_and_merge_short_runs`, `test_leftover_bins_share_one_axis_with_gap_bins`).

On the #1320 thick-target case (mos2 5 MeV, 1 mm, 15°, N = 8, `thick_hiE_1295_45deg`), one flush holds 4.25M lines on 85,246 bins, 85,194 of them in 19 runs of at least 64 bins. One real flush agrees with exact bin means to $8.9\times10^{-8}$ of the peak, inside the $1.3\times10^{-5}$ far-envelope allowance. End-to-end CPU runs with 8 cores, per-electron transport and cProfile:

| Job | Code | Host flush | Outcome |
|---|---|---|---|
| qlmc 15392 | `57a4be1fc` (dense, before #1390) | — | not finished after 28,790 s; `_host_bin_mean` 26,149 s over 144k calls |
| Hoffman2 2545249 | `2505fb48a` (near/far on the whole axis) | ~2,000 s | 4 flushes before the 9,600 s limit |
| Hoffman2 2569898 | `71cd11aa6` (per-run Fourier) | 76 s | spectrum phase completed (~18,300 s) |
| Hoffman2 2624237 | `45143ec78` (gathered leftovers, v10 shared modes) | 21 s | `run_case` 8,291 s; spectrum phase 8,245 s |

The completed runs end after the spectrum phase in `CxrGridToleranceError`: the measured line bandwidth truncates 0.0268 of the yield with production weights. That is a property of the case configuration (#1243), not of the reduction. In 2624237 the reduction takes about 4,250 s and line generation about 3,750 s. The CPU route is a fallback: the same case takes 559 s on an RTX 5080 (King 15406).

cuFINUFFT (optional, `nufft="cufinufft"`) is part of the `nvidia` extra. Its 2.5.x wheels link CUDA 12 runtime and cuFFT, which `cufinufft_module` preloads from the `nvidia-*-cu12` wheels alongside the CUDA 13 CuPy.

Measured on the layered MoS2-on-Si g30 frozen replay (job 12560, RTX 5080), on the first, middle and last of 79 reflection chunks:

| Chunk | Fourier (s) | Near/far (s) | Speedup |
|---|---|---|---|
| 0 | 1.43 | 160.4 | 112× |
| 39 | 0.36 | 35.7 | 98× |
| 78 | 0.34 | 29.2 | 85× |

Over the three-chunk sum the relative yield changes by $8.4\times10^{-8}$ and every #1143 band metric by at most $1.5\times10^{-6}$. The pointwise $|\Delta|/\text{peak}\le8\times10^{-6}$ is inside the near/far route's own $1.2\times10^{-5}$ far-envelope bound. A full 79-chunk Fourier pass takes 53 s.

On ROCm (qlmc 12572, Radeon 8060S iGPU, ES transform), the same replay's chunks 0 and 78 match the CUDA near/far reference within $4.1\times10^{-6}$ and $8.0\times10^{-6}$ of peak, with yield ratios $1+7.7\times10^{-8}$ and $1+2.3\times10^{-8}$. They run 3.3× and 5.7× faster than the ROCm near/far route. That route, which the default replaces on ROCm, returns only 1.5–3% of the CUDA yield on this layered scene. This is a pre-existing ROCm defect, tracked separately. A full Fourier pass takes 258 s there.

## Shared-mode runs on piecewise-uniform axes (#1392)

Validation: `cxr-line-fourier-reduction`. Since `CXR_BIN_REDUCTION_MODEL = "fourier-auto-v10"` the uniform runs of a non-uniform axis (`"segmented"`, #1390) share one line transform per flush (`_fourier_runs.fourier_runs_reduce`; host `_fourier_host.host_fourier_runs_reduce`, device `_fourier_cuda.cuda_fourier_runs_reduce`). Before, each run $j$ with axis $(c_{0j},h_j,n_j)$ took the uniform route on its own and reran the exact-cutoff type-1 transform of every line: 19 times per flush on the #1320 thick-target case (4.25M lines, 85,246 bins), 60–65% of wall time on host and device.

**Why one transform serves every run.** The [Derivation](#derivation) evaluates the bin mean of the period-$P$ periodized line sum,

$$\bar\rho(c)=\frac1P\Big[G_0+2\operatorname{Re}\sum_{m\ge1}\operatorname{sinc}\!\Big(\frac{t_mh}{2\pi}\Big)A_m\,e^{it_m(c-c_0)}\Big]-\mathcal E(c),\qquad A_m=\sum_l w_l\frac{\pi}{a_l}\Big(1-\frac{t_m}{2a_l}\Big)_+e^{-i(E_l-c_0)t_m},$$

with $t_m=2\pi m/P$ and $\mathcal E$ the envelope-image correction. It holds at every centre $c$ and for every $P$ that meets the clearance condition of `fourier_period`; $P=Nh$ and folding modulo $N$ only let one inverse FFT evaluate it on the grid $c_0+kh$. The line coefficients $A_m$ depend on the lines, $P$ and the phase origin $c_0$, not on $h$. Moving the origin to $c_0'$ gives $A_m(c_0')=A_m(c_0)\,e^{it_m(c_0'-c_0)}$, and the evaluation factor changes by the inverse, so the evaluation points absorb the shift. So one set $A_m$ at a common $P$ and origin $c_0=c_{01}$ gives every run: the run takes its multiplier $\operatorname{sinc}(t_mh_j/2\pi)$ and is evaluated at its own centres $x_{jk}=(c_{0j}-c_0+kh_j)\,2\pi/P$. Runs with the same $h_j$ share one evaluation.

**Common parameters keep each run's bounds.**

- Broad threshold $W_0=\max_jW_{0j}$, with $W_{0j}$ from `broad_width_for_axis` for run $j$. `broad_bin_mean_error_bound` falls as the threshold grows, so every run keeps its broad-route bound. Lines with $W_{0j}\le W_l<W_0$ move from run $j$'s broad route to the Fourier route, which holds for any line.
- Period $P=\max_jP_j$, with $P_j$ from `fourier_period` for the shared Fourier line set and run $j$'s band. The image bounds (`image_residual_bounds`) depend on $D_j=P-U_j-h_j/2$ and fall as $D_j$ grows. $P\ge P_j$ meets run $j$'s clearance, so every run keeps the pointwise and yield image bounds of its own route. On the #1320 flush the $P_j$ differ by under 1% ($1.2926$–$1.3045\times10^7$ eV). They are set by $W_{\max}/\sqrt{6\tau}$, not by the 0.25 MeV band.
- Over-cap lines ($\lfloor Pa_l/\pi\rfloor>$ `FOURIER_MAX_LINE_MODES`) are selected at the common $P$, so a line near the cap may now take near/far for every run, with the `sinc-bin-far-envelope` allowance stated for #1320.
- The envelope correction $\mathcal E$ stays per run: its 24-node Chebyshev fit spans the run's centres and uses the common $P$, for which its closed form holds unchanged.

**Type-2 evaluation.** $\sum_mB_me^{imx}$ at arbitrary points uses the ES type-2 transform (`host_es_mode_evaluate`, `_fourier_spread.es_mode_evaluate`). On a common fine grid it is the adjoint of the type-1 spreader. Synthesis applies the real deconvolution factors, runs an inverse FFT onto the fine grid, then interpolates at each point using the same width $w$ and $\beta=2.30w$. Host and ROCm type-2 synthesis can use a larger fine grid than the type-1 transform. This replaces folding and the inverse FFT. Its error is the ES kernel tolerance $\epsilon$ relative to $\sum_m|B_m|$, as for the type-1 (FINUFFT's rule; not a rigorous final-error bound). It adds to the image, broad and spreading errors and is far below `residual_tol` ($\epsilon=10^{-12}$ on host, $10^{-9}$ on device). Each point sums its window in a fixed order, so results do not depend on thread count or launch order.

**Limiting case.** A single run gives the uniform route's $A_m$, multiplier and correction; the two differ only by type-2 interpolation against folding, within $\epsilon$. Uniform axes keep the `"fourier"` route and are unchanged.

**Checks.** `test_fourier_host.py`:

- Type-2 against direct sums within $10\epsilon\|B\|_1$, and adjointness $\langle T_1s,B\rangle=\langle s,T_2B\rangle$ against the host spreader.
- Shared-mode against the per-run route within $10^{-9}$ of $\sum_l|w_l|\pi/a_l$, on four runs of three widths with broad, over-cap, signed and zero-weight lines.
- Against exact bin means within $10^{-6}$ of peak; $2\times10^{-5}$ with a small cap, the near/far allowance of both routes.
- Bitwise equal at 1 and many numba threads.

`test_fourier_cuda.py` checks device against host. On the #1320 flush (host, 16 threads) shared-mode runs take 20.9 s for every bin against 93.6 s for the per-run Fourier runs alone, and match the per-run route within $1.3\times10^{-9}$ of peak.

## Independent verification

Fresh-context verifier, 2026-11-14, worktree HEAD `7b216478d`. The verifier derived the transform, the Poisson identity, the envelope image sum, and both remainder bounds from the ledger row and the `sinc-bin-integration` profile and bin convention. That derivation came before the implementation body or the derivation above was read. The verifier changed only this section. Scratch scripts are outside the repository.

- **Claim**: `cxr-line-fourier-reduction` — `montecarlo/spectrum/cxr/_bin_fourier.py::fourier_bin_mean_reduce`, `::fourier_period`, `::image_residual_bounds`, `::uniform_bin_axis` — $\operatorname{sinc}^2$ triangle transform, Poisson summation, $\sum_n(x+n\pi)^{-2}=\csc^2x$, integration by parts
- **Filters**: units pass; limits pass (total mass $G_0$, delta line, $P\to\infty$); signs/conventions pass (phase $e^{-i(E_l-c_0)t_j}$ with the $e^{+2\pi ijk/N}$ synthesis, Hermitian folding)
- **Re-derivation**: `matches` for the triangle transform and its support $\lvert t\rvert<2a$, the Poisson identity, exact folding mod $N$, the envelope image closed form, the Laurent coefficients, and the pointwise bound. It `differs` in one place. The yield bound $W_l^2/(4\pi D^2)$ covers only the oscillatory remainder. It omits the band integral of the bin-centre envelope error, which the pointwise bound does carry through its $h^2/D^2$ factor. That missing term scales as $W_lh^2B/D^4$, not $W_l^2$, so it exceeds $W_l^2/(4\pi D^2)$ for lines with $W_l\lesssim h^2B/D^2$ (finding 1)
- **Verdict**: `discrepancy` (narrow). The reduction itself is rederived. The stated yield bound is unconditional, but a high-precision evaluation exceeds it by up to $4\times$, both under the code's $P\ge2U'$ guard and at the $D=3U'$ that `fourier_period` can choose. The excess is far below any physical significance, around $10^{-9}$ of the line mass
- **Write-up**: `docs/validation/radiation-physics/cxr-line-fourier-reduction.md`
- **Suggested ledger change**: `unverified` → `discrepancy` until one of two fixes lands. (a) The yield bound gains the envelope term $\pi^2W_lh^2B/(360D^4)$, with $B$ the band length, in the ledger row, this page, and `image_residual_bounds`. (b) The correction uses the exact bin-mean envelope (finding 1), which removes the $h^2$ term from both bounds. Then `rederived`. Never `signed-off` from this context.

### Independent derivation

Let $S_a(u)=\sin^2(au)/(au)^2=\operatorname{sinc}^2(au/\pi)$, which has peak $1$ and mass $\pi/a=W$. Let $\hat f(t)=\int f(u)e^{-iut}\,\mathrm du$. Since $\int_{-a}^{a}e^{iut}\,\mathrm dt=2\sin(au)/u$, inversion gives the transform of $\sin(au)/(au)$ as $(\pi/a)\mathbf 1_{\lvert t\rvert<a}$. The transform of the square is the self-convolution divided by $2\pi$:

$$
\widehat{\Bigl[\frac{\sin au}{au}\Bigr]}(t)=\frac{\pi}{a}\mathbf 1_{\lvert t\rvert<a},\qquad
\hat S_a(t)=\frac1{2\pi}\Bigl(\frac{\pi}{a}\Bigr)^2(2a-\lvert t\rvert)_+=\frac{\pi}{a}\Bigl(1-\frac{\lvert t\rvert}{2a}\Bigr)_+ .
$$

So the support is $\lvert t\rvert<2a$. A 40-digit `mpmath` quadrature at $a=0.7$ reproduces this to the quadrature accuracy, and gives zero beyond $t=2a=1.4$. The bin mean over $[c-h/2,c+h/2]$ is the convolution with $h^{-1}\mathbf 1_{\lvert u\rvert<h/2}$, whose transform is $\sin(th/2)/(th/2)=\operatorname{sinc}(th/2\pi)$. Let $m(c)=\sum_lw_l\,\overline{S}_{a_l}(c-E_l)$. Then $\hat m(t)=\operatorname{sinc}(th/2\pi)\sum_lw_l\hat S_{a_l}(t)e^{-iE_lt}$. This is continuous and compactly supported, and $m=O(c^{-2})$, so Poisson summation holds pointwise:

$$
\sum_{n\in\mathbb Z}m(c+nP)=\frac1P\sum_{j\in\mathbb Z}\hat m(t_j)e^{ict_j},\qquad t_j=\frac{2\pi j}{P}.
$$

At $c_k=c_0+kh$ with $P=Nh$, $e^{ic_kt_j}=e^{ic_0t_j}e^{2\pi ijk/N}$. Absorbing $e^{ic_0t_j}$ gives $G_j=\hat m(t_j)e^{ic_0t_j}$, which carries the phase $e^{-i(E_l-c_0)t_j}$ of the claim. The factor $e^{2\pi ijk/N}$ depends on $j$ only mod $N$, so folding is exact, including modes beyond $N$ from lines narrower than a bin. $m$ is real, so $G_{-j}=\overline{G_j}$. Grouping $\pm j$ gives $\frac1P[G_0+2\operatorname{Re}\sum_{j\ge1}G_je^{2\pi ijk/N}]$. When $j\ge1$ folds onto residue $0$, it contributes $2\operatorname{Re}G_j$ to the $k$-independent term, which is still correct.

**Images.** Write $S_a=\frac{1}{2a^2v^2}-\frac{\cos2av}{2a^2v^2}$. Let $U$ bound $\lvert c-E_l\rvert$ over band points and resonances, $\delta=h/2$, $U'=U+\delta$, and $D=P-U'$. Image $n\ne0$ of a bin centre lies at $\lvert v_c\rvert\ge\lvert n\rvert P-U=D+\delta+(\lvert n\rvert-1)P\ge\lvert n\rvert D+\delta$. That needs only $P\ge D$, which always holds, so $P\ge2U'$ is not required by either bound. It is required by the code's guard and by the Chebyshev ellipse margin. The bin mean of the envelope is exactly $1/(v_c^2-\delta^2)$. The centre form $1/v_c^2$, summed with $\sum_n(x+n\pi)^{-2}=\csc^2x$, gives $\frac{1}{2a^2}(\pi/P)^2[\csc^2(\pi u/P)-(\pi u/P)^{-2}]$, which is the claim's correction. The centre form leaves the per-bin envelope residual

$$
E_k=\frac1{2a^2}\sum_{n\ne0}\frac{\delta^2}{v_c^2(v_c^2-\delta^2)}\le\frac1{2a^2}\cdot\frac{2\zeta(4)\,\delta^2}{D^4}=w\,\frac{\pi^2W^2h^2}{360\,D^4}\quad(\text{per unit }w),
$$

using $v_c^2-\delta^2\ge n^2D^2$. This is positive in every bin, because $1/v^2$ is convex.

- *Pointwise.* The oscillatory bin mean is at most $\frac{1}{2a^2}\sum_{n\ne0}(v_c^2-\delta^2)^{-1}\le\frac{1}{2a^2}\frac{\pi^2}{3D^2}=\frac{W^2}{6D^2}$. Adding $E_k$ gives $\frac{W^2}{6D^2}(1+\frac{\pi^2h^2}{60D^2})$, which is inside the claimed $\frac{W^2}{6D^2}(1+h^2/D^2)$. **Matches** (the claim is loose in its $h^2$ term).
- *Yield, oscillatory part.* The band bins tile one interval $[X,Y]$ per image, with $0<\lvert n\rvert D\le X<Y$. One integration by parts, keeping both boundary terms, gives $\lvert\int_X^Y\cos(2av)v^{-2}\mathrm dv\rvert\le\frac1{2a}(X^{-2}+Y^{-2})+\frac1{2a}(X^{-2}-Y^{-2})=\frac{1}{aX^2}$. Summing gives $\frac{1}{2a^2}\frac{\pi^2}{3aD^2}$, which is $W^2/(6\pi D^2)$ relative to the mass $W$. The page's $3/(2a\,n^2D^2)$ is valid but loose by $3/2$.
- *Yield, envelope part.* $h\sum_kE_k\le B\cdot\max_kE_k$, with $B=n_{\rm bins}h$, gives $\pi^2W^2h^2B/(360D^4)$. Relative to the mass $W$, this is $\pi^2Wh^2B/(360D^4)$. **This term is missing from the claimed yield bound.** It is linear in $W$, so for narrow lines it dominates the $W^2$ oscillatory term.

### Filters

| filter | result |
| --- | --- |
| units | $G_j$: photons/eV × eV = photons; $G_j/P$: photons/eV; $C$: $w/a^2\cdot P^{-2}$ = photons/eV. Pass |
| total mass | $G_0=\sum_lw_l\pi/a_l$ (code: `g0`), and $\hat S_a(0)=\pi/a$. Pass |
| delta line $a\to\infty$ | $\hat S\to\pi/a$ on all $\lvert t\rvert<2a$. Folding then sums the full Fourier series of the periodised box, giving $(\pi/a)/h$ in the containing bin. A $W=10^{-4}$ eV line on a 1 eV bin edge matches the exact mean to $6\times10^{-16}$. Pass |
| $P\to\infty$ | $C\to\sum_lw_l\pi^2/(6a_l^2P^2)$, from the Laurent constant $1/3$, and both bounds go to $0$. Pass |
| sign/phase | $\hat m$ uses $e^{-iE_lt}$, and the inverse FFT ($N\cdot$`ifft`) supplies $e^{+2\pi ijk/N}$. A line at $E_l$ peaks at $k=(E_l-c_0)/h$, which was checked numerically. Pass |
| normalisation | `np.sinc(t*h/(2*pi))` $=\sin(th/2)/(th/2)$, and the triangle is $(\pi/a)(1-t/2a)$. Pass |

### Implementation comparison

- `_folded_modes`: $j=1..\lfloor 2a/\Delta t\rfloor$. A mode at exactly $t=2a$ has zero amplitude, so dropping it is exact. The amplitude, the phase $-(E_l-c_0)t$, and `j % n_fft` bincount folding match the derivation. Phases reach $2a_lU\approx2.5\times10^6$ rad in the stress test below, and the FP64 phase error stays under $10^{-12}$ of the line peak there.
- `fourier_bin_mean_reduce`: `(g0 + 2*Re(N*ifft(F))[:n])/P` matches $\frac1P[G_0+2\operatorname{Re}\sum_{j\ge1}\cdots]$, with folded residue $0$ entering as $2\operatorname{Re}$. Pass.
- `_inv_sin_sq_minus_inv_sq`: the coefficients $\frac13,\frac1{15},\frac2{189},\frac1{675},\frac2{10395}$ are the $\csc^2$ Laurent (Bernoulli) coefficients. They match. The first omitted term is $\frac{1382}{49116375}x^{10}=2.9\times10^{-12}$ at $\lvert x\rvert=0.2$, not "$<10^{-17}$" (code comment line 126; page line 71). Measured against 40-digit `mpmath` on $\lvert x\rvert\le0.2$, the relative error is $7.3\times10^{-12}$ (finding 2).
- `_envelope_image_correction`: evaluates the centre form at 24 Chebyshev nodes on $[c_0,c_{n-1}]$, then interpolates. The nearest poles of $\csc^2(\pi(c-E_l)/P)$ are at $c=E_l\pm P$, at least $D$ from the band. Pass.
- `fourier_period`: $U$ is the span of the band edges and the resonances, $U'=U+h/2$, and $N h\ge U'+\max(3U',W_{\max}/\sqrt{6\tau},h)$. So $D\ge W_{\max}/\sqrt{6\tau}$, and the pointwise bound is at most $\tau(1+h^2/D^2)\le2\tau$, with $D\ge3U'$ giving $P\ge4U'$. Pass. It does not control the yield term of finding 1.
- `image_residual_bounds`: transcribes the claimed formulas and refuses $P<2U'$. The yield formula omits the term of finding 1.

### Reproduced numbers

FP64 route against `w[:, None] * _host_bin_mean(..., exact_widths=None)` summed over lines. The ratio columns compare the measured value with the line-weighted bound; the pointwise column is relative to $\sum w$ only where marked.

| case | `residual_tol` | $N$ | pointwise / bound | yield / bound |
| --- | --- | --- | --- | --- |
| 60 random lines, $W\in[0.2,40]$ eV, 400×1 eV | $10^{-6}$ | 16800 | 0.19 | 0.026 |
| same, new draw | $10^{-10}$ | $1.58\times10^6$ | 0.13 | $8.8\times10^{-4}$ |
| one line $W=300$ eV (band 400 eV) | $10^{-6}$ | 122880 | 0.44 | 0.25 |
| one line $W=3000$ eV (wider than band) | $10^{-6}$ | $1.23\times10^6$ | 0.44 | 0.12 |
| 11 lines $W=0.3$ eV exactly on bin edges | $10^{-6}$ | 1617 | 0.0046 | 0.016 |
| $W=10^{-4}$ eV on a bin edge | $10^{-6}$ | 1617 | 0.55 (FP64 floor, $6\times10^{-16}$) | rounding ($8\times10^{-14}$ relative) |
| one line 48.6 keV above band + one in band | $10^{-6}$ | 196020 | 0.38 | $4.5\times10^{-4}$ |
| one line 990 eV below band | $10^{-6}$ | 5600 | 0.38 | 0.0066 |
| negative and positive weights | $10^{-6}$ | 2450 | 0.66 | $6.6\times10^{-5}$ |
| $W=5$ eV | $10^{-14}$ | $2.04\times10^7$ | **1.35** (FP64 floor $1.3\times10^{-14}$) | 0 |
| 299 lines $W=0.01$ eV + one $W=2$ eV, 4000 bins at 20 keV | $10^{-8}$ / $10^{-9}$ | 16038 / 30000 | 0.09 / 0.12 (of $\sum w$) | $2.5\times10^{-12}$ / $2.0\times10^{-13}$ relative |
| $W=h=0.5$ eV, lines on centres and edges | $10^{-6}$ | 810 | $1.8\times10^{-7}$ | $1.5\times10^{-11}$ relative |

FP64 rounding hides the image residual of narrow lines, so the yield bound was tested independently of the FFT. For one line with 12 bins of width $h$, the exact image residual $R_k=\sum_{n\ne0}\bar S(c_k+nP-E)-C(c_k)$ was computed at 50 digits. Images $\lvert n\rvert\le60$ used the exact $\operatorname{Si}$ antiderivative of `sinc-bin-integration`. The bin-averaged envelope tail beyond them used digamma differences.

| $W$ eV | $h$ eV | $D$ eV | $D/U'$ | pointwise / bound | yield rel. | $W^2/(4\pi D^2)$ | ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 37.5 | 3 | $7.7\times10^{-4}$ | $4.7\times10^{-9}$ | $5.7\times10^{-5}$ | $8\times10^{-5}$ |
| 0.1 | 1 | 37.5 | 3 | $4.2\times10^{-5}$ | $5.5\times10^{-9}$ | $5.7\times10^{-7}$ | 0.0097 |
| 0.01 | 1 | 37.5 | 3 | $4.2\times10^{-5}$ | $5.5\times10^{-10}$ | $5.7\times10^{-9}$ | 0.097 |
| 0.001 | 1 | 37.5 | 3 | $4.2\times10^{-5}$ | $5.5\times10^{-11}$ | $5.7\times10^{-11}$ | 0.97 |
| 0.001 | 1 | 12.5 | 1 | $1.0\times10^{-4}$ | $1.0\times10^{-9}$ | $5.1\times10^{-10}$ | **1.99** |
| 0.001 | 2 | 25 | 1 | $1.1\times10^{-4}$ | $5.1\times10^{-10}$ | $1.3\times10^{-10}$ | **4.0** |

The yield residual is linear in $W$ below $W\approx0.1$ eV, as finding 1 predicts. The corrected bound $W^2/(4\pi D^2)+\pi^2Wh^2B/(360D^4)$ holds in every row: for example, $1.4\times10^{-8}\ge1.0\times10^{-9}$ in the $D=12.5$ row. At $D/U'=3$, the ratio is 0.97 at $W=10^{-3}$ eV and grows as $1/W$ below that. So the default `fourier_period` choice does not keep the stated yield bound for very narrow lines either.

### Findings

1. **Medium (bound statement): the yield bound omits the bin-centre envelope term.** `image_residual_bounds` line 117, ledger row, and page eq-clfr-bounds and line 72. The correction $C$ uses the bin-centre form of $\sum_{n\ne0}(u+nP)^{-2}$. The band integral of its error, $h\sum_kE_k\le\pi^2W^2h^2B/(360D^4)$ (relative $\pi^2Wh^2B/(360D^4)$), is positive in every bin and not covered by $W^2/(4\pi D^2)$. The pointwise bound does include it, through $h^2/D^2$. The 50-digit evaluation exceeds the stated yield bound by $2\times$ at $P=2U'$, $h=1$, and by $4\times$ at $h=2$, both at $W=10^{-3}$ eV. The excess is around $10^{-9}$ of the line mass, so it has no practical effect on spectra. Fixes: (a) add the term to the yield bound; or (b) correct with the exact bin-mean envelope, $\sum_{n}\bigl[(u+nP)^2-\delta^2\bigr]^{-1}=\frac{\pi}{hP}\bigl[\cot\frac{\pi(u-\delta)}{P}-\cot\frac{\pi(u+\delta)}{P}\bigr]$ minus its $n=0$ term $1/(u^2-\delta^2)$. Option (b) removes the $h^2$ terms from both bounds, but the $n=0$ subtraction needs a cancellation-safe form near $u=\pm\delta$.
2. **Low (documentation): the Laurent truncation is $2.9\times10^{-12}$, not $<10^{-17}$.** `_bin_fourier.py:126` and page line 71. $C\lesssim w W^2/(6P^2)\le\tau w$, so the error in the result is below $10^{-11}\tau w$, which is negligible. Correct the comment, or add the $x^{10}$ term ($1382/49116375$) and lower the switch to $\lvert x\rvert<0.1$ if the stated precision matters.
3. **Low: the FP64 rounding floor exceeds very small `residual_tol`.** At $\tau=10^{-14}$, the measured pointwise error $1.35\times$ the bound is the rounding floor. $N$ also grows as $W_{\max}/(h\sqrt\tau)$, reaching $2\times10^7$ for a single 5 eV line. The page's error budget says rounding comes on top of the bounds. There is no lower clamp on `residual_tol`, and an $\sim10^{-12}$ floor would be prudent.
4. **Info: the claimed constants are valid and loose.** The yield oscillatory constant is $3/2$ loose ($W^2/(6\pi D^2)$ is sufficient), and the pointwise $h^2$ coefficient $1$ could be $\pi^2/60$. The measured pointwise ratios for wide lines reach 0.44–0.66, so the $W^2/(6D^2)$ term is near-sharp there.
5. **Info: $P\ge2U'$ is not needed by either bound.** $\lvert n\rvert P-U'\ge\lvert n\rvert D$ holds for any $P>U'$. The guard is harmless, and the Chebyshev margin needs $D\ge3U'$ anyway.
6. **Info: test gap.** `tests/montecarlo/spectrum/test_bin_fourier.py` never tests the yield bound in the narrow-line regime at small $D$. FP64 rounding would mask it there, so finding 1 needs an extended-precision or analytic residual check rather than an FFT comparison.

### Re-check (2026-11-14)

The same verifier re-checked the uncommitted fix (a) on HEAD `7b216478d`, against the page's "Response to verification" and the diffs to `_bin_fourier.py`, the test file and the ledger row.

- **Yield bound (finding 1): resolved.** The new term $\pi^2W_lh^2B/(270D^4)$ is valid. The re-derivation above already gives the rigorous $\pi^2/360$: $v_c^2\ge n^2D^2$ and $v_c^2-\delta^2\ge\lvert n\rvert D(\lvert n\rvert D+2\delta)\ge n^2D^2$ hold for any $P>U'$, so it is not only leading-order. The response's $\pi^2/270$ is therefore looser by $4/3$, but still correct. At $D\ge h$, the pointwise $h^2$ coefficient $1$ still covers $\pi^2/270$. `image_residual_bounds(a, P, U, h, band)` implements $W^2/(4\pi D^2)+\pi^2Wh^2B/(270D^4)$ as written. It refuses $D<h$ and accepts $D=h$. The test passes $B=nh$.
- **50-digit re-run against the new yield bound.** The method is the same as before (exact $\operatorname{Si}$ images for $\lvert n\rvert\le60$, digamma envelope tail). Every case is now inside the bound:

  | $W$ eV | $h$ eV | bins | $D$ eV | yield rel. | new bound | ratio |
  | --- | --- | --- | --- | --- | --- | --- |
  | 1 | 1 | 12 | 37.5 | $4.7\times10^{-9}$ | $5.7\times10^{-5}$ | $8.3\times10^{-5}$ |
  | 0.1 | 1 | 12 | 37.5 | $5.5\times10^{-9}$ | $5.9\times10^{-7}$ | 0.0093 |
  | 0.01 | 1 | 12 | 37.5 | $5.5\times10^{-10}$ | $7.9\times10^{-9}$ | 0.070 |
  | 0.001 | 1 | 12 | 37.5 | $5.5\times10^{-11}$ | $2.8\times10^{-10}$ | 0.20 |
  | 0.001 | 1 | 12 | 12.5 | $1.0\times10^{-9}$ | $1.8\times10^{-8}$ | 0.055 |
  | 0.001 | 2 | 12 | 25 | $5.1\times10^{-10}$ | $9.1\times10^{-9}$ | 0.056 |
  | $10^{-4}$ | 2 | 12 | 25 | $5.1\times10^{-11}$ | $9.0\times10^{-10}$ | 0.057 |
  | $10^{-6}$ | 2 | 12 | 25 | $5.1\times10^{-13}$ | $9.0\times10^{-12}$ | 0.057 |
  | $10^{-5}$ | 1 | 40 | 2.0 ($\approx h$) | $2.2\times10^{-9}$ | $8.7\times10^{-7}$ | 0.0026 |

  The ratio levels off at about $0.057$ as $W\to0$. The envelope term dominates there, and the bound is loose by its $1/v_c^4\le1/(n^4D^4)$ step.
- **`residual_tol` floor (finding 3): resolved.** `fourier_period` accepts $10^{-12}$ and refuses $9.99\times10^{-13}$.
- **Laurent branch (finding 2): not resolved, and the error came from this verifier's own report.** The original finding cited the $x^{10}$ coefficient as $1382/49116375$, and the fix copied it. Exact Bernoulli coefficients of $\csc^2x-x^{-2}$, $(2n-1)2^{2n}\lvert B_{2n}\rvert x^{2n-2}/(2n)!$, cross-checked against a 40-digit `mpmath` Taylor expansion of $x^2\csc^2x$, are:

  | power | correct | in the code now |
  | --- | --- | --- |
  | $x^{10}$ | $1382/58046625=2.3808\times10^{-5}$ | $1382/49116375=2.8137\times10^{-5}$ |
  | $x^{12}$ | $4/1403325=2.8504\times10^{-6}$ | $4/1576575=2.5371\times10^{-6}$ |
  | $x^{14}$ (first omitted) | $3617/10854718875=3.332\times10^{-7}$; $5.5\times10^{-17}$ at $\lvert x\rvert=0.2$ | $8192/37574026875$; "$<4\times10^{-17}$" |

  The measured maximum relative error on $\lvert x\rvert\le0.2$ is now $1.3\times10^{-12}$, against 40-digit `mpmath`. With the correct coefficients the truncation would be about $1.6\times10^{-16}$ relative. The new continuity test (`rel=1e-13` at $x=0.2$) passes with the wrong coefficients, so it does not catch the error. The numerical effect on the result is still negligible: $C\le\tau w$, so the error is at most about $10^{-12}\tau w$. But the code comment, the page's Derivation paragraph, and its claimed truncation are wrong.
- **Re-check verdict.** The yield-bound fix is rederived. The claim stays at `discrepancy` only for the Laurent coefficients. After the two coefficients and the omitted term are corrected ($1382/58046625$, $4/1403325$, $3617/10854718875<6\times10^{-17}$), the suggested ledger change is `discrepancy`/`unverified` → `rederived`, without another re-derivation. A $10^{-15}$-relative test of the branch against an `mpmath` or `1/sin^2 - 1/x^2` reference at about $\lvert x\rvert=0.1$ would pin it. Never `signed-off` from this context.

## Response to verification

The task owner applied fix (a) on 2026-11-14:

- The yield bound now includes the bin-centre envelope term, in the ledger row, {eq}`eq-clfr-bounds` and `image_residual_bounds`. The coefficient is $\pi^2/270$ instead of the verifier's leading-order $\pi^2/360$; the extra $4/3$ comes from $v_c^2-\delta^2\ge\tfrac34v_c^2$ at $D\ge h$, which makes the bound rigorous rather than asymptotic. `image_residual_bounds` requires $D\ge h$ instead of $P\ge2U'$ (finding 5).
- The Laurent branch now runs through $x^{12}$, with the coefficients from the re-check (checked against `sympy.series`). A test pins it to $10^{-15}$ against 40-digit mpmath (finding 2).
- `fourier_period` refuses `residual_tol` below $10^{-12}$ (finding 3).
- Finding 4 (loose constants) is kept as stated margin. Finding 6 is covered analytically: an FP64 FFT comparison cannot resolve the term.

## Independent verification: near/far over-cap route (#1320)

Fresh-context verifier, 2026-11-19, worktree HEAD `cc7a915bb`. Scope: `FOURIER_MAX_LINE_MODES`$=2^{22}$ routing, `_bin_mean_jit.host_near_far_bin_mean_reduce`, the device `_near_far_lines`, the blocked kernel-transform and the fine-grid gather batching. The near/far expressions below were derived from the ledger row and the `sinc-bin-integration` profile before `_bin_mean_jit.py` was opened. The verifier changed only this section; scratch scripts are outside the repository.

### Independent derivation

Let $S(x)=\operatorname{sinc}^2x=\sin^2(\pi x)/(\pi x)^2$ with $x=(E-E_l)/W_l$, $W_l=\pi/a_l$, so the line has peak $w_l$ and mass $w_lW_l$. With $y=\pi s$, $\int_0^xS\,\mathrm ds=\frac1\pi\int_0^{\pi x}\sin^2y\,y^{-2}\,\mathrm dy=\frac1\pi\bigl[\operatorname{Si}(2\pi x)-\sin^2(\pi x)/(\pi x)\bigr]\equiv F(x)$ (odd, $F(\infty)=\tfrac12$). The exact bin mean on $[L,H]$ is

$$
\bar\rho_k^{\rm near}=\frac{w_lW_l}{H-L}\bigl[F(x_H)-F(x_L)\bigr],\qquad x_{L,H}=\frac{L,H-E_l}{W_l}.
$$

Writing $F=R+\tfrac12\operatorname{sgn}x$, the difference is $R(x_H)-R(x_L)+\mathbf 1[x_L<0\le x_H]$, which is the form `sinc-bin-integration` uses. Beyond $K$ widths on one side ($x_L\ge K$ or $x_H\le-K$) the envelope $1/(2\pi^2x^2)$ has the exact bin mean $1/(2\pi^2x_Lx_H)$ (the Jacobian cancels; positive on both sides). The oscillatory remainder per line is bounded by `sinc-bin-far-envelope`: yield $\le1/(\pi^3K^2)$ rigorous ($1/(2\pi^3K^2)=3.9\times10^{-6}$ sharp at $K=64$), pointwise $\le1/(2\pi^2K^2)=1.2\times10^{-5}$ of the line peak. For a bin of width $h$ this pointwise term also carries a factor $\min(1,W_l/(\pi h))$, from one more integration by parts of $\cos2\pi x/x^2$ over $\Delta x=h/W_l$: the far-bin error is $\lesssim(W_l/h)/(2\pi^3K^2)=3.9\times10^{-6}\,W_l/h$.

**Routing.** The positive-mode count of line $l$ is $J_l=\lfloor2a_l/\Delta t\rfloor=\lfloor P/W_l\rfloor$, $\Delta t=2\pi/P$. The bin mean is linear in the lines, so $\sum_l=\sum_{J_l\le J_{\max}}+\sum_{J_l>J_{\max}}$ holds exactly, and the two sums can use different evaluators. The Fourier sum is evaluated with the $P$ computed from the full set. Removing lines can only shrink $U'$ and $W_{\max}$. So $D'=P-U'_{\rm rest}\ge D$ and every remaining line keeps $D'\ge W_{\max}/\sqrt{6\tau}$, hence the image bounds {eq}`eq-clfr-bounds` hold on the remaining set (looser than needed, never tighter). $G_0$ and $C$ must use only the remaining lines. A smaller $P'$ would also keep every remaining line under the cap, because $J_l\propto P$. Over-cap lines do not enter the periodised sum, so they carry no image error. Their error is the near/far one above. If every line is over cap the Fourier part is skipped.

### Comparison with the implementation

| item | derived | code | result |
| --- | --- | --- | --- |
| near mean | $w_lW_l[F(x_H)-F(x_L)]/(H-L)$ | `mass*((pi/a)*inv_width)`, `mass = R(x_hi)-R(x_lo)+1[x_lo<0<=x_hi]`, $R=F-\tfrac12\operatorname{sgn}$ | match. $R=(\operatorname{Si}(2\pi u)-\pi/2)/\pi-us^2$ for $t=2\pi u<48$ |
| far mean | $w_l/(2\pi^2x_Lx_H)$ | `1/(2pi^2 * x_lo32*x_hi32)` in float32, $x=(a/\pi)(\epsilon-E)$ from head/carry splits of edge and resonance | match, sign positive both sides |
| far test | $x_L\ge K$ or $x_H\le-K$ | `x_lo32 >= limit or x_hi32 <= -limit` | match |
| bin edges | $c_0+(k\mp\tfrac12)h$ | `edges = c0+(arange(n+1)-0.5)*h`, device likewise | match |
| mode count | $\lfloor2a_l/\Delta t\rfloor$ | host `floor(2a/(2pi/P))`, device the same, equal to `_positive_modes` (`floor(2a/dt)`) | match |
| remaining set | $G_0$, $C$, modes from rest | `E,a,w` reassigned before `_positive_modes`, `g0`, `_envelope_image_correction` | match |
| `_deconvolution` blocks | row-independent $\cos(m s z_i)\cdot\phi$ | `_DECONV_BLOCK` slices of `m`, same expression | rounding only (below) |
| gather batches | rectangles independent | `_batches(lens, fine)` splits groups only | same term set |

### Numeric checks

Scratch scripts, `numba` host function, FP64.

- **Exact branch against 30-digit `mpmath`.** `exact_widths=inf`, six lines (signed weights, $W=0.01$–$7$ eV, resonance on a bin edge, straddling, off-band) on 40 bins of 0.5 eV: max absolute error $4.2\times10^{-15}$ against a spectrum peak of 1.3.
- **Test fixture against `_host_bin_mean`.** For `exact_widths` $\in\{$default, $\infty$, 2$\}$: $4.3\times10^{-14}$, $4.2\times10^{-14}$, $4.1\times10^{-14}$ of the reference peak. The ledger says $1.2\times10^{-14}$, which I did not reproduce under this normalisation (the test bound is $10^{-12}$). The result is bitwise equal for 1 and 4 threads.
- **Near/far against its own exact branch**, one line, uniform axis $h=0.5$ eV, 6000 bins, resonance at random band positions, $K=64$:

  | $W$ eV | pointwise / peak | yield / mass |
  | --- | --- | --- | 
  | 0.02 | $3.0\times10^{-8}$ | $5.2\times10^{-7}$ |
  | 0.1 | $4.9\times10^{-8}$ | $8.0\times10^{-8}$ |
  | 1 | $7.1\times10^{-6}$ | $3.6\times10^{-6}$ |
  | 2 | $1.1\times10^{-5}$ | $2.8\times10^{-6}$ |
  | 5 | $1.2\times10^{-5}$ | $1.9\times10^{-6}$ |

  This reproduces the $W_l/h$ suppression derived above and saturates the $1.2\times10^{-5}$ pointwise and $3.9\times10^{-6}$ yield bounds for $W_l\gtrsim h$. The $W=0.5$ eV case sits at $h/W=1$ and averages $\cos2\pi x$ to zero exactly, so it is not representative.
- **Routing.** The test scene with a 0.002 eV line (3 lines over the default cap, $P=3.7\times10^5$ eV, up to $1.8\times10^8$ modes) matches exact bins to $9.6\times10^{-8}$ of the peak. For those three lines alone, near/far differs from exact by $1.6\times10^{-10}$ of the line peak and $1.1\times10^{-8}$ of the mass ($W/h=0.008$–$0.2$). With lowered caps ($2^{14}$, $2^{11}$, $2^{8}$, 10) wider lines also move to near/far and the max error rises to $1.5\times10^{-6}$ then $8.4\times10^{-6}$ of the peak, against $4.6\times10^{-7}$ uncapped. That is the near/far allowance, not the image bound, as expected. The uncapped route on this scene was not run to completion (it is the multi-GiB case).
- **Blocked kernel transform.** The old unblocked `_deconvolution` (from `origin/main`) against the new one with `_DECONV_BLOCK=4096`, run with NumPy as the array module, modes 100001, 196615, 200000, widths 10 and 13: max relative difference $\le5.1\times10^{-16}$.
- **Tests.** `test_fourier_host.py`, `test_fourier_cuda.py`, `test_bin_fourier.py`, `test_electron_blocks.py`: 54 passed, 40 skipped (device-only). No device was available, so the device over-cap route and the gather batching rest on code reading.

### Findings

1. **Medium (tolerance, device only): the device over-cap route evaluates float32 line inputs, so the claim's tolerance is not preserved there.** `_fourier_cuda._near_far_lines` calls `run_bin_mean_reduction_kernel`, which casts `E_r`, `aw` and `w` to float32 before the launch. The line position then moves by up to half an ulp, $2^{-24}E_l$ ($6\times10^{-5}$ eV at 2 keV, $3.9\times10^{-3}$ eV at 100 keV, $3.1\times10^{-2}$ eV at 1 MeV). Over-cap lines are exactly the narrow ones for which this is a large fraction of a bin: with $W=10^{-3}$–$5\times10^{-3}$ eV and $h=0.025$ eV, one line moved by the float32 rounding differs from its FP64 position by $1.9\times10^{-3}$ (2 keV) to $0.19$ (1 MeV) of its own peak, pointwise, against the Fourier image tolerance of at most $2\tau=2\times10^{-6}$ (host emulation: FP64 vs `float32`-rounded $E$ through `host_near_far_bin_mean_reduce`). The host route does not have this loss, because `_near_far_bins` splits $E$ into float32 head and carry. The existing device regression uses $E\le1100$ eV, so it cannot see it. The ledger sentence "No claim or bound changed" is therefore not supported for device lines. Both statements need qualifying. Suggested fix (verifier does not edit code): pass the kernel $E-c_0$ and edges $-c_0$ (the bin mean depends only on $E-\epsilon$, so this is exact up to FP64 rounding) so that the float32 position error becomes $2^{-24}|E_l-c_0|\le2^{-24}U$, or state the $2^{-24}E_l$ condition in the row.
2. **Low (tolerance statement): over-cap lines carry the near/far allowance, not $\tau$.** Pointwise $\le1.2\times10^{-5}$ of the line peak (sharp) and yield $\le3.9\times10^{-6}$ of the line mass (sharp), against $2\tau$ and $0.48\tau$ for the Fourier route. For $W_l/h\lesssim0.5$ the pointwise term is suppressed by $W_l/h$ and sits within $2\tau$, and over-cap lines usually have $W_l/h\ll1$ (default scene $\le0.2$). A corner exists at $n_{\rm bins}\to10^6$ with large $P/B$, where $W_l<P/2^{22}$ reaches $\gtrsim h$. The yield term is not suppressed, so it can exceed the Fourier yield bound by up to $8\times$ for the affected lines (measured $5\times10^{-7}$ at $W=0.02$ eV, about the Fourier $4.8\times10^{-7}$; up to $3.6\times10^{-6}$ at $W\ge h$). Should be stated in the ledger notes.
3. **Low (documentation): the claimed $1.2\times10^{-14}$ agreement of `host_near_far_bin_mean_reduce` with `_host_bin_mean(..., exact_widths=64)` is $4.3\times10^{-14}$ of peak on the test fixture** (test bound $10^{-12}$). The conclusion is unaffected, because it is FP64 rounding in both cases.
4. **Info: the cap uses the global $P$.** $P$ is set by the extrema of all non-broad resonances, including far out-of-band lines, and by $W_{\max}$. A far line therefore raises $P$ and sends more lines to near/far, whose cost is lines $\times$ bins. This does not change the accuracy statement above, only which allowance applies and the host/device cost.
5. **Info: batching and blocking.** `_batches(lens, fine)` only changes which rectangles share a launch, since every rectangle has its own fine grid and FFT. The blocked `_deconvolution` evaluates the same row-independent expression. Both are rounding-only.

### Verdict

`rederived` for the near/far bin mean (exact near, envelope far, units, signs, support, limits), the linearity-based routing, the image-bound inheritance, and the blocking and batching. Narrow `discrepancy` for the ledger sentence "No claim or bound changed": finding 1 (device float32 line inputs) and finding 2 (near/far allowance) are not stated. The status stays `anchored`; it is not `signed-off`.

### Resolution (task owner, 2026-11-19)

- Finding 1: `_fourier_cuda._near_far_lines` now passes the kernel $E_l-c_0$ and edges $-c_0$, so the float32 position error is $2^{-24}|E_l-c_0|\le2^{-24}U$. Regression `test_fourier_cuda.py::test_over_cap_near_far_keeps_fp64_positions_at_high_energy` (lines 1 meV from bin edges at $E\approx10^5$ eV; device-only).
- Findings 2 and 3: the ledger note states the near/far allowance for over-cap lines and the corrected $\approx4\times10^{-14}$ agreement.
- Findings 4 and 5: informational, no change.

## Independent verification: shared-mode runs (#1392)

Fresh-context verifier, 2026-11-23, worktree HEAD `252375548`. Scope: [Shared-mode runs on piecewise-uniform axes (#1392)](#shared-mode-runs-on-piecewise-uniform-axes-1392) and the #1392 ledger note. The verifier read the ledger row, the base derivation and that section, and derived the steps below before reading `_fourier_runs.py`, `_fourier_host.py`, `_fourier_spread.py`, `_fourier_cuda.py` and `_bin_quadrature.py::_run_segmented_reduction`. Scratch scripts are in the git-ignored `scratch/1392-validation/`.

### Independent derivation

**Synthesis at any centre and period.** With $\hat\rho(t)=\sum_lw_l(\pi/a_l)(1-|t|/2a_l)_+e^{-iE_lt}$ and the box multiplier $\operatorname{sinc}(th/2\pi)$, Poisson summation gives, for every real $c$ and every $P>0$,

$$
\sum_{n\in\mathbb Z}\bar\rho(c+nP)=\frac1P\sum_{m\in\mathbb Z}\hat\rho(t_m)\operatorname{sinc}\Bigl(\frac{t_mh}{2\pi}\Bigr)e^{ict_m},\qquad t_m=\frac{2\pi m}{P}.
$$

Nothing in it requires $c$ on a grid or $P=Nh$; those only make the sum an inverse FFT after folding. Writing $e^{-iE_lt}e^{ict}=e^{-i(E_l-c_0)t}e^{i(c-c_0)t}$ for any origin $c_0$ and using $\hat\rho(-t)=\overline{\hat\rho(t)}$ gives the stated form with $A_m(c_0)=\sum_lw_l(\pi/a_l)(1-t_m/2a_l)_+e^{-i(E_l-c_0)t_m}$. Changing origin, $A_m(c_0')=A_m(c_0)\,e^{it_m(c_0'-c_0)}$, while the evaluation factor changes by the inverse, $e^{it_m(c-c_0)}=e^{it_m(c-c_0')}e^{it_m(c_0'-c_0)}$, so the product $A_m(c_0)e^{it_m(c-c_0)}$ is origin-independent. The images $n\ne0$ are subtracted as before: the closed-form envelope $\mathcal E(c)$ depends only on $c-E_l$ and $P$, and the image bounds only on $D=P-U-h/2$, the line width and $h$. So the bounds hold at any $P$ with $D\ge h$, and the run's own $U_j$, $h_j$ and band $B_j=n_jh_j$ enter.

**Evaluation points.** For run $j$, $c=c_{0j}+kh_j$ and $t_m(c-c_0)=m\,x_{jk}$ with $x_{jk}=(c_{0j}-c_0+kh_j)\,2\pi/P$. The run's synthesis is $\frac1P[G_0+2\operatorname{Re}\sum_{m\ge1}\operatorname{sinc}(t_mh_j/2\pi)A_me^{imx_{jk}}]-\mathcal E_j(c)$, the type-2 sum $\sum_mB_me^{imx}$ with $B_m=\operatorname{sinc}(t_mh_j/2\pi)A_m$, $B_0=0$. $B_m$ depends on $j$ only through $h_j$, and type-2 points are independent, so evaluating all runs of one $h$ in one call is a pure regrouping.

**Common parameters.** The pointwise bound $W^2(1+h^2/D^2)/(6D^2)$ and the yield bound $W^2/(4\pi D^2)+\pi^2Wh^2B/(270D^4)$ are decreasing in $D$ for fixed $W,h,B$, so $P=\max_jP_j$ gives $D_j\ge D_j(P_j)$, which meets run $j$'s clearance. `broad_bin_mean_error_bound` decreases in its minimum width argument (both $(\pi L/2W)^{64}$ and $(\pi h/W)^8$), so with broad $\Leftrightarrow W_l\ge W_0$ ($a_l\le\pi/W_0$), $W_0=\max_jW_{0j}$ leaves every run's broad set inside its own $W\ge W_{0j}$ region and lowers its bound. A larger $W_0$ moves lines broad $\to$ Fourier, which is exact for any width but raises $W_{\max}=\pi/\min a$ of the Fourier set; $P_j$ must therefore be computed after the shared broad split, from the minimum $a$ of the remaining set. The over-cap test $\lfloor Pa_l/\pi\rfloor>$ cap is monotone in $P$, so the common-$P$ over-cap set contains every run's own over-cap set; those extra lines take near/far with the `sinc-bin-far-envelope` allowance. Removing them only shrinks $U_j$, so $D_j$ only grows.

**Type-2 as the adjoint.** The type-1 spreader computes $f_q=\psi^{-1}(q)\sum_l\sum_r\varphi(r\Delta-x_l)s_le^{-iqr\Delta}$, $\Delta=2\pi/n_{\rm fine}$, with the source modulation $e^{-is x_l}$ placing centred mode $q$ at $j=q+s$, $s=j_0+\lfloor M/2\rfloor$. As a matrix it is $T_1=D\,F\,S\,\mathrm{diag}(e^{-isx})$ with $D$ real diagonal, $F$ the forward DFT and $S$ the real spreading matrix. Its adjoint is $T_2=\mathrm{diag}(e^{isx})\,S^{\top}F^{H}D$: deconvolve by the same real factors, place at centred indices, apply $F^H=n_{\rm fine}\cdot$`ifft`, interpolate with the same real kernel, multiply by $e^{isx}$. Because $\varphi$ is real and even, $\sum_r\varphi(r\Delta-x)e^{iq(r\Delta-x)}$ approximates the same real transform as the type-1's conjugate sum, so $T_2B\approx\sum_jB_je^{ijx}$ with the same ES error, $\epsilon\sum|B_j|$ in FINUFFT's sense.

**Single run.** With one axis, $\max$ over runs is that run's $P$ and $W_0$, the origin is $c_{01}$, and the coefficients, multiplier, over-cap set and envelope are those of the uniform route. Only type-2 interpolation replaces folding plus inverse FFT.

### Comparison with the implementation

| item | derivation | code | result |
| --- | --- | --- | --- |
| broad set | $a_l\le\pi/\max_jW_{0j}$ | `broad = a <= np.pi / shared_broad_width(...)`, `max(broad_width_for_axis(h, (n-1)h, ...))` | matches; per-run `broad_reduce` on its own $(c_{0j},h_j,n_j)$ with `tolerance=residual_tol` |
| period | $\max_jP_j$ after broad split, $W_{\max}$ from $\min a$ | `extrema = (E.min(), E.max(), a.min())` of the post-split set, `shared_run_period` | matches |
| over-cap | $\lfloor2a_l/\Delta t\rfloor>$ cap at common $P$, after $P$ | `xp.floor(2.0 * a / dt) > limit` | matches; same count as the uniform route |
| origin, points | $c_0=c_{01}$, $x_{jk}=(c_{0j}-c_0+kh_j)\Delta t$ | `origin = axes[0][0]`; `((axes[j][0] - origin) + h * arange(n)) * dt` | matches |
| multiplier | $\operatorname{sinc}(t_mh_j/2\pi)$, $B_0=0$, $G_0$ separate | `positive * xp.sinc(t * (h / (2π)))`, `coeffs[0] = 0`, `g0 = sum(w π/a)` | matches (NumPy/CuPy `sinc` is normalized) |
| synthesis | $(G_0+2\operatorname{Re}T_2B)/P-\mathcal E_j$ | `(g0 + 2 evaluate(coeffs, x).real) / P`, minus `_envelope_image_correction(E, a, w, c0, h, n, P)` per run | matches; the 24-node fit spans the run, poles at distance $\ge D_j$ |
| type-2 host | $e^{isx}S^{\top}(n_{\rm fine}\,\mathrm{ifft})D$ | `host_es_mode_evaluate`: `grid[centred] = coeffs * factors`, `n_fine * sf.ifft`, `_es_interp`, `* exp(1j * shift * x)` | matches; same `es_width`, $\beta=2.30w$, `_fine_size`, `_deconvolution` ($2/(wI)$, real, even) as `host_es_mode_transform` |
| type-2 device | same | `es_mode_evaluate` + `_interp_kernel` (`fmod` with negative wrap, index wrap) | matches symbolically; not run |
| grouping | regrouping by identical $h$ | `_width_groups` keyed by `float(h)`, slices in member order | matches |
| device wiring | runs share one call | `_run_segmented_reduction` collects `axis is not None` runs into one `cuda_fourier_runs_reduce` | matches |

### Numeric checks (host, CPU)

- **Shared-mode vs exact and per-run** (`scratch/1392-validation/check.py`): 12 random piecewise-uniform axes, 2–5 runs of 64–400 bins with $h\in\{0.05,\dots,3\}$ eV and gaps; 300 lines with $W$ log-uniform in $[0.01,40]$ eV, 15 broad lines $W\in[1,8]$ keV, 10 resonances 2–20 keV above the band, signed and zero weights; cap $2^{12}$ on half the cases. Against `_host_bin_mean(exact_widths=None)`: largest $|\Delta|/\sum|w|=3.6\times10^{-7}$ (inside $2\tau$ and the broad bound, $\tau=10^{-6}$). Against `host_fourier_bin_mean_reduce` per run: $\le9.3\times10^{-10}$ of $\sum|w|$; this difference comes from the common $P$ and $W_0$, each side within its own bounds.
- **Independent quadrature:** 3 random bins per run, `scipy.integrate.quad` of the raw $\operatorname{sinc}^2$ sum (no PyRITE primitive): $\le1.7\times10^{-8}$ of $\sum|w|$.
- **Single-run limit** (`single.py`): 10 uniform axes, 64–3000 bins, $W\in[0.005,50]$ eV plus broad lines: shared vs uniform route $\le1.7\times10^{-12}$ of $\sum|w|$, the ES level.
- **Type-2:** against direct $\sum_jB_je^{ijx}$ for $M\in\{37,1000,4097,20000\}$, $j_0\in\{0,5,-300\}$, $x\in[-20,20]$: $\le4.4\times10^{-13}\sum|B|$ at $\epsilon=10^{-12}$. Adjointness $\langle T_1s,B\rangle=\langle s,T_2B\rangle$: relative $\le2.1\times10^{-15}$.
- **Bound monotonicity:** `image_residual_bounds` at the common $P$ is below that at each $P_j$ for every run (randomized axes).
- `tests/montecarlo/spectrum/test_fourier_host.py`: 30 passed.

### Findings

1. **Low (wording):** "A shift of origin is the factor $e^{it_m(c_0-c_0')}$" leaves the direction implicit. Precisely, $A_m(c_0')=A_m(c_0)e^{it_m(c_0'-c_0)}$; the stated factor is the one that converts origin $c_0'$ coefficients to origin $c_0$. The code never converts coefficients (it shifts the points), so nothing depends on it.
2. **Info (FP64 phase):** the type-2 multiplies by $e^{isx}$ with $s\approx M/2$, and $x$ carries relative rounding $\varepsilon_{64}$, so phases carry $\lesssim M|x|\varepsilon_{64}$ rad. For $M\le2^{22}$ and $|x|\le2\pi U/P$ ($\approx0.12$ on the #1320 flush) this is $\sim5\times10^{-11}$ of $\sum|B|$, above $\epsilon=10^{-12}$ but far below `residual_tol`. The type-1 phases $(E_l-c_0)\Delta t$ already carry the same order; it is "FP64 rounding on top", not a new bound.
3. **Info (cost/allowance):** the common $P$ can move a line near the cap onto near/far for every run, as the section says; accuracy remains inside the stated near/far allowance.

Not verified: device code (`es_mode_evaluate`, `_interp_kernel`, `cuda_fourier_runs_reduce`, `_run_segmented_reduction`) was not run; the #1320 timings and the $1.3\times10^{-9}$ figure and $P_j$ range were not reproduced.

### Verdict

`rederived` for the #1392 extension: the synthesis at arbitrary centres and admissible $P$, the origin shift, the evaluation points, the per-run envelope at the common $P$, the monotonicity of the image, broad and over-cap selections under $P=\max_jP_j$ and $W_0=\max_jW_{0j}$, the type-2 adjointness and its $\epsilon$ error, width grouping, and the single-run limit. Status stays `anchored`; not `signed-off`.

### Resolution (task owner, 2026-11-23)

Finding 1 fixed: the section now states $A_m(c_0')=A_m(c_0)\,e^{it_m(c_0'-c_0)}$ and that the evaluation points absorb the shift. Findings 2 and 3 need no change. Device numerics: King job 15590.

## Second Fourier pass for over-cap lines (#1500)

After the broad split, let $S$ be the Fourier candidates and $P(S)$ the
existing period from their extrema (the maximum over all runs for #1392).
Partition $S=A\cup R$, where $A$ has $\lfloor P(S)/W_l\rfloor\le M$ and
$R$ is the rejected set, with $M$ the unchanged mode cap. If both sets are
nonempty, retry $R$ at $P(R)$, splitting it into $B$ (within cap) and $F$
(still over cap). $A$ keeps $P(S)$; $B$ keeps $P(R)$; only $F$ takes near/far.
If all lines are rejected, replanning the identical set cannot help. The
retry is bounded to one additional pass; the broad split is not repeated.

For a subset, neither the span $U$ nor its largest width $W_{\max}$ can
increase. The period chosen for the parent remains admissible for the
accepted subset. The existing period selection applied to $R$ independently
enforces the same clearance for every line in $R$, including $B$. Taking
the maximum over the runs preserves every run's clearance. Linearity and
the triangle inequality give the pointwise image remainder
$2\tau\sum_{l\in A\cup B}|w_l|$, not twice the allowance for every line:
each line is synthesized exactly once. Existing yield bounds apply per line
at its own period. Broad and remaining near/far allowances, NUFFT approximation,
and floating-point errors remain separate. The band span alone sets a lower
bound on the period, so a second pass cannot necessarily rescue every line.

Regression: `test_fourier_over_cap_retry.py` compares uniform and shared-run
reductions to exact bin means and records transform periods and fallback
calls, including a mixed case with an irreducibly over-cap line and an
all-over-cap fallback case.

### Synthetic CPU replay (job 16266, 2026-11-28)

The controlled two-run replay used 2,164,550 bins and 12,889 lines (one broad
Fourier candidate and 12,888 narrow candidates). Both arms used the same
inputs and mode cap; the baseline disabled only the second Fourier pass.

| Repetition | Baseline (s) | Retry (s) | Speedup |
| --- | ---: | ---: | ---: |
| 0 | 28.075 | 8.250 | 3.403 |
| 1 | 28.101 | 7.545 | 3.724 |

The baseline sent all 12,888 narrow lines to near/far on each run. The
candidate instead synthesized them at a period of 3,869,824.6125 eV with
3,515,050 maximum positive modes; no near/far calls were observed. The
initial period was 23,631,264 eV. Both repetitions reported a maximum
absolute difference of 4.4930e-5, a maximum difference normalized by the
baseline peak of 1.84161e-5, and a band-mass difference normalized by
absolute line mass of 4.82066e-7. This is an A/B comparison, not an
independent exact-reference error measurement.

### Physical CPU replay (jobs 16277 and 16288)

Job 16267 did not reach transport or scoring: catalog resolution failed
because `thick_hiE_1395_kin` was absent. The subsequent independent probes
used the standard catalog, MoS2 at 5 MeV and 1 mm, azimuth 180 degrees,
seed 1, eight histories, and the first 20 reflections in production shell
order. Both used a 50 eV to 5 MeV scoring band, not the original #1395
50 eV to 966.2 keV band. Both arms shared the transported rows and scoring
grid within each job; the baseline disabled only the retry.

Warmed timings (repetition 1):

| Job | Tilt | Electron | Baseline (s) | Retry (s) | Speedup | Baseline near/far evaluations | Retry near/far evaluations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16277 | 57 deg | 0 | 138.148 | 39.701 | 3.480 | 347180 | 26060 |
| 16277 | 57 deg | 6 | 97.379 | 27.140 | 3.588 | 217936 | 31984 |
| 16288 | 15 deg | 0 | 69.956 | 32.339 | 2.163 | 91152 | 1076 |
| 16288 | 15 deg | 6 | 60.850 | 22.387 | 2.718 | 118928 | 14536 |

Counts are summed over near/far calls, not unique physical lines. For e6
in job 16288 the near/far wall time fell from 52.549 s to 6.740 s. All
spectra were finite; the largest peak-normalized A/B difference was
1.224e-5 and the largest absolute relative integrated difference was
1.624e-7 (widths inferred from grid-centre midpoints). These comparisons
are not independent exact-reference measurements. Both repetitions gave
identical comparison metrics per electron and job. The largest cumulative
process high-water mark was 3774.6 MiB; shared-process measurements do not
isolate per-arm peak memory. Multi-worker memory headroom still needs a
separate measurement.

At 15 degrees, e0 and e6 have 19767 and 21703 rows, respectively; e6
reaches 585.534 keV. These agree with the historical #1500 transport
summary, but do not establish exact row or reflection-list identity.
The warmed e6/e0 ratios are 0.705 -> 0.684 (57 degrees) and
0.870 -> 0.692 (15 degrees). Both baselines already satisfy the 2x ratio,
so neither reproduces the original 7.3x imbalance. They establish a real
physical scoring benefit, not the original acceptance comparison.

Job 16294 also resolved the independent 15-degree case and chose e2
(4437.665 keV minimum energy) and e6 (585.534 keV) automatically. The
subsequent completed log showed a warmed e6 time of 71.72 s without the
retry and 22.36 s with it (3.21x).

### Host type-2 FFT mesh (#1500, job 16300)

The 45-degree observation, 15-degree tilt replay uses 1,709,199 grid
points from 50 eV to 966.2 keV. It is not the original 2,164,550-point
#1395 case: the detector acceptance and original HKLs remain unconfirmed.
For e6, the 6,444 rescued lines were evaluated on two runs, giving 12,888
near/far line evaluations in the baseline. The original type-2 fine sizes
6,754,582 and 8,387,364 are poor FFT lengths. Rounding them up to
6,758,400 and 8,388,608 preserves every physical mode and period.

The ES interpolation uses the actual padded grid size, and the kernel
transform/deconvolution factors must use that same size. Increasing the
oversampling ratio does not decrease the sampling density; the ES kernel
width and beta are unchanged. The type-1 mesh is unchanged, so the two
finite-grid operators are no longer necessarily exact discrete adjoints;
both still approximate their respective analytic transforms. Direct-sum
and adjoint-within-tolerance regressions cover this distinction.

Warmed times from job 16300 (one CPU thread, seconds):

| Metric | Baseline | Retry | Padded type-2 retry |
| --- | ---: | ---: | ---: |
| e0 line scoring | 5.538 | 5.556 | 4.593 |
| e6 line scoring | 22.633 | 25.451 | 11.318 |
| e6 type-2 inverse FFT | 1.733 | 14.830 | 0.752 |
| e6/e0 | 4.087 | 4.581 | 2.464 |

The padded retry retained zero e6 near/far evaluations. Relative to the
unpadded retry, maximum peak-normalized differences were 9.603e-12 (e0)
and 1.112e-12 (e6); absolute relative integrated differences were
1.196e-11 and 9.109e-12. These are paired comparisons, not independent
exact-reference tests. The e6 sampled RSS maximum fell from 2804 to
2371 MiB relative to the unpadded retry, but shared-process allocator
history prevents an isolated per-arm memory conclusion.

This is part of the unmerged v13 numerical revision; do not reuse artifacts
produced by the earlier development version of v13. CUDA/ROCm fine-grid
sizing is unchanged. The reconstructed case still misses the 2x ratio gate.

### Bounded host ES factor cache (job 16301)

The reconstructed 1,709,199-point case used the production padded type-2
mesh in all three arms. The experimental cache reused immutable factors
keyed by mode count, fine-grid size and ES width, with a 128 MiB LRU
retention budget per arm. Warmed means (repetitions 1 and 2, seconds):

| Arm | e0 | e6 | e6/e0 | Retained MiB |
| --- | ---: | ---: | ---: | ---: |
| Smooth control | 4.470 | 11.119 | 2.487 | 0 |
| Type-1 cache | 3.935 | 9.131 | 2.321 | 31.996 |
| Both types | 3.441 | 7.480 | 2.174 | 108.382 |

All 12 paired cached-versus-control comparisons were bitwise identical;
no cache evictions occurred. The control still had its original small
entry-count LRU. These are repeated histories, so the type-2 hit rate is
not evidence for reuse between unrelated cases. Production replaces the
small LRU with a shared byte-bounded 128 MiB cache, preserving per-flush
factor reuse. Accounting is thread-safe; concurrent misses can duplicate
build work. The limit excludes active references and temporary arrays and
applies separately to each process. No model identity change is needed
for reuse of the same factors.

### Distinct-history cache replay (job 16302)

The reconstructed 1,709,199-point case scored each of eight histories
once per arm and traversal, with a second traversal in reverse order.
Both arms use the retry and padded type-2 mesh; the control emulates
the previous small cache policy. The production cache persists between
histories. All 16 paired spectra were bitwise identical.

| Metric | Control | Production |
| --- | ---: | ---: |
| First traversal (s) | 58.787 | 49.908 |
| Second traversal (s) | 57.506 | 46.472 |
| Warmed e6 (s) | 11.182 | 7.478 |
| Warmed e6/e0 | 2.479 | 1.884 |

The first production traversal gives an e6/e0 ratio of 2.008; the second
satisfies the 2x target on this reconstructed case. Warmed type-1 factor
build time across the traversal falls from 8.558 s to 0.00016 s; type-2
build time falls from 8.483 s to 5.989 s. Retained cache size stays below
128 MiB. These are isolated line-scoring traversals, not end-to-end runs.

### End-to-end joined and shard-sum CPU replay (job 16303)

The standard-catalog reconstruction uses 5 MeV electrons, 1 mm MoS2,
15-degree tilt, 180-degree azimuth, 45-degree observation, seed 1 and the
first 20 reflections in production shell order. The eight raw shard row
counts are 19767, 15926, 13490, 18783, 13935, 13351, 21703, and 23819.
The production pipeline resolves 1,599,375 points over 50--966,200 eV in
all four arms. The original detector acceptance, HKLs and 2,164,550-point
axis remain unconfirmed. The baseline emulates the pre-#1500 policy
(retry disabled, unpadded type-2 FFT and old small type-1 cache) in the
same deployed source; this is not a checkout of the historical revision.
Joined scoring reuses raw transported shards; shard-sum runs use two
Dask workers, one electron per shard, with a 6 GiB limit per worker.
One repetition per arm was recorded; startup order was not randomized.

| Metric | Baseline | Production |
| --- | ---: | ---: |
| Joined wall (s) | 84.944 | 57.044 |
| Joined spectrum phase (s) | 82.681 | 57.014 |
| Shard-sum wall (s) | 98.843 | 63.283 |
| Shard-sum score task seconds (sum) | 175.327 | 111.224 |
| Shortest score task (s) | 14.027 | 12.336 |
| Median score task (s) | 18.900 | 13.184 |
| Longest score task (s) | 37.221 | 17.627 |
| Longest/shortest score task | 2.653 | 1.429 |
| Largest sampled Dask worker RSS (MiB) | 3442.320 | 2641.594 |

Joined wall and spectrum times improve by 1.49x and 1.45x respectively;
shard-sum wall improves by 1.56x and its longest task by 2.11x. Joined
initialization is unequal (2.242 versus 0.029 s in the transport phase),
so use the spectrum-phase times for the cleaner scoring comparison.
Task UUIDs do not identify electron indices. The plan stage also warms
between arms (2.545 versus 0.191 s); this is not attributed to the reducer.
The maximum sampled joined process RSS rises from 2265.664 to 2594.785
MiB, while separate Dask worker maxima fall. Production worker retained
factor arrays are 96.478 and 127.715 MiB. Sampled RSS maxima are not
continuous peak measurements or sums of simultaneous worker residency.

| Spectral comparison | Peak-normalized max difference | Absolute relative integral difference |
| --- | ---: | ---: |
| Joined baseline vs production | 1.438e-7 | 1.362e-11 |
| Shard-sum baseline vs production | 1.449e-7 | 1.730e-11 |
| Baseline joined vs shard-sum | 3.580e-8 | 5.226e-12 |
| Production joined vs shard-sum | 2.193e-12 | 1.545e-12 |

Bremsstrahlung arrays agree exactly between policies within each route;
joined versus shard-sum differ by at most 4.235e-21 in either policy.
The paired spectra support numerical consistency, not an independent
exact-reference error measurement.

### CUDA scoring replay (job 16305)

The RTX 5080 replay (driver 610.47, CUDA runtime 13.4, CuPy 14.2.0)
used revision `45d4a36bc`, the reconstructed 45-degree observation case,
and 1,709,199 grid points over 50--966,200 eV. The same transported rows
and first 20 reflections were used in both arms. The baseline disabled
only the Fourier retry. Wall time covers line scoring with device
synchronization. Three repetitions alternated the history and arm order;
the first included startup.

| History | Baseline warm times (s) | Retry warm times (s) | Near/far line evaluations per repetition, baseline → retry |
| --- | ---: | ---: | ---: |
| e0 (19,767 rows) | 0.323, 0.312 | 0.311, 0.322 | 0 → 0 |
| e6 (21,703 rows) | 0.377, 0.364 | 0.436, 0.434 | 1,320 → 0 |

The warmed e6/e0 ratio was 1.35--1.40 with retry and 1.17 in the baseline.
Retry increased e6 scoring time by 18% on average on this GPU. The
largest peak-normalized spectral difference was $4.02\times10^{-6}$,
and the largest absolute relative integrated difference was
$1.29\times10^{-8}$ using midpoint-derived bin widths. The CuPy pool
reserved 7.11 GiB after warm-up in the shared process.

### Physical acceptance coverage

The reconstructed CPU case met the warmed 2x ratio target and improved
joined and shard-sum scoring. The reconstructed CUDA case was already
within 2x before retry. The production-scale sampled exact-reference
regression passed with slow tests enabled at `ef77ad011`.

The original #1395 profile and detector were recovered for CPU replay
16316 at `ef77ad011`. The detector uses a 45-degree observation angle,
a 2.0166-degree polar acceptance, and a 0.00123904 sr solid angle.
With seed 1 and eight histories, the replay reproduced 2,164,550 grid
points from 50 eV to 966.2 keV and the historical e0 and e6 row counts
(19,767 and 21,703). It used the first 20 reflections in production
shell order. The historical 20-reflection list remains unverified.
With the production reducer, e0 and e6 took 4.66 and 9.15 s on the first
traversal of the eight histories (1.96x). On the reverse traversal, they
took 4.09 and 7.51 s (1.83x). The cache-policy control used the same
Fourier retry and padded type-2 grid with the small type-1 cache. All
16 comparisons between cache policies were bitwise identical.
The unrestricted-reflection joined and shard-sum comparison is tracked
in [#1395](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1395).

## ROCm type-2 FFT mesh (#1541)

Shared-run synthesis on ROCm rounds the internal type-2 FFT length up to
the smallest length with prime factors drawn from 2, 3, 5 and 7. A retained
mode $m$ still denotes the same $m$th harmonic of the physical period $P$.
Changing the internal FFT length $n_f$ changes the sample locations
$2\pi k/n_f$. It also changes the ES kernel's Fourier argument
$\pi mw/n_f$, so the implementation recomputes the factors at the actual
$n_f$ and uses that length for mode placement, inverse FFT normalization,
and interpolation. The minimum oversampling is still two. The retained
modes, kernel width rule, physical period, mode cap and image bounds
follow the existing Fourier reduction. A power of two is already smooth,
so the padded length cannot exceed the next power of two above the
unpadded length.

QLMC job 16421 replayed frozen 300 keV MoS₂ and HOPG lines on a Radeon
8060S (gfx1151, CuPy 14.2.0, HIP 7.1), using two warm wall-time repetitions
and a separate synchronized phase pass. Shared-run MoS₂ used 607,754 →
612,360 fine points and took 1.116 → 0.306 s. HOPG used 3,113,514 →
3,125,000 fine points and took 3.092 → 1.057 s. Their inverse FFT phases
took 0.915 → 0.014 s and 1.894 → 0.024 s. The largest change from the
unpadded spectrum was $4.32\times10^{-9}$ of peak. The largest
candidate error at the sampled exact bin means was
$4.91\times10^{-7}$ of peak. Uniform-axis scoring uses its folded inverse
FFT directly. The type-1 device routes continue to use their baseline
mesh lengths.

Job 16429 compared the implementation against unpadded synthesis using
the five #1143 scenes, 64 histories per scene, and uniform and segmented
axes. All ten comparisons met the existing spectral margins. The largest
segmented spectrum change was $8.95\times10^{-9}$ of peak. Median warm
segmented MoS₂-on-Si scoring took 14.499 → 10.660 s, and uniform scoring
took 8.789 → 8.793 s. The over-cap replay and the direct-mode and exact-bin
checks passed on the same device.

`fourier-auto-v15` identifies the ROCm type-2 mesh change. See the
[qualification runs](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1541)
for the mesh arms and replay inputs.
