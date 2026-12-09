# fp32-escape-depth-admission

## Claim

- **ID:** `fp32-escape-depth-admission`
- **Symbols:** `montecarlo/spectrum/_brem_cuda_p0.py::{depth_cap,_attenuation_inputs,transmission}` (shared GPU kernel source); enabled by `montecarlo/spectrum/_brem_fp64_fused.py::_production_stats` for `PYRITE_BREM_FP64_FUSED=auto` (the default)
- **Consumers:** the fused FP64 BremsLib continuum scorer on CUDA and ROCm (`mc_brem_spectrum` spectrum and per-primary band calls dispatched to `_brem_fp64_fused`). CPU and portable calls use their regular escape evaluation. `PYRITE_BREM_FP64_FUSED=fp64` selects FP64 escape on both GPU backends
- **Source:** the affine-piece escape mean of `segment-escape-average`, $\bar T=e^{-\min(a,b)}(1-e^{-d})/d$ with $d=|b-a|$; IEEE-754 binary32 rounding (unit roundoff $u=2^{-24}$); no new physical law
- **Intended quantity:** a relative bound on the difference between the FP32 and the exact escape factor of one cell, for every photon node the admission test accepts

## Derivation

At photon node $E_k$ an escape piece has endpoint optical depths
$a=\sum_{i=1}^{n}\mu_i\ell_{a,i}$ and $b=\sum_{i=1}^{n}\mu_i\ell_{b,i}$ over $n$ absorber layers, with $\mu_i\ge0$ and $\ell\ge0$. The scored factor is the mean of $e^{-x}$ over $[a,b]$:

```{math}
:label: eq-fp32-escape-mean

f(a,b)=\frac{e^{-a}-e^{-b}}{b-a}=e^{-\min(a,b)}\,r(d),\qquad r(d)=\frac{1-e^{-d}}{d}.
```

**Admission.** A node is admitted when its depth bound
$D_k=\sum_i\mu_i(E_k)\max_{\text{rows, endpoints}}\ell_i\le D_{\max}(n)$, evaluated in FP64 over the whole row tile, and every path in the tile is $0$ or in $[10^{-30},10^{30}]$. Then $0\le a,b\le D_k$ for every row in the tile.

**Depth error.** Each $\ell$ and $\mu$ is rounded once to binary32, each product once, and $n-1$ additions follow. All terms are nonnegative, so to first order in $u$

```{math}
:label: eq-fp32-depth-error

|\hat a-a|\le(n+2)\,u\,a\le(n+2)\,u\,D_k,
```

and likewise for $b$ (fused multiply-add contraction only removes roundings).

**Propagation.** $\ln f$ is shift-covariant, $\ln f(a+c,b+c)=\ln f(a,b)-c$, so $\partial_a\ln f+\partial_b\ln f=-1$. Each partial lies in $[-1,0]$ because $f$ is the mean of a decreasing positive function over an interval whose endpoints move independently. Hence

```{math}
:label: eq-fp32-escape-propagation

|\delta\ln f|\le\max(|\delta a|,|\delta b|)\le(n+2)\,u\,D_k.
```

The binary32 subtraction $d=|b-a|$ adds a relative error $u$ in $d\le D_k$. Since $-\tfrac12\le d\ln r/dd\le0$, this contributes at most $u D_k/2$. For $d\le0.01$ the kernel uses the series $1-d/2+d^2/6$, whose truncation error is below $d^3/24\le4.2\times10^{-8}$. One binary32 ulp is a relative error of at most $2u$, so `expf` (2 ulp), `expm1f` (1 ulp), the division and the product contribute at most $8u$; the series branch (truncation about $0.7u$ at $d=0.01$ plus its evaluation) stays below the `expm1f` share. The final cast to binary64 is exact. Altogether

```{math}
:label: eq-fp32-escape-bound

\left|\frac{\hat f-f}{f}\right|\le(n+2.5)\,u\,D_k+8u .
```

**Cap.** Setting this bound equal to the budget $\beta=10^{-5}$ gives

```{math}
:label: eq-fp32-depth-cap

D_{\max}(n)=\min\!\left(32,\ \frac{\beta-8u}{(n+2.5)\,u}\right),
```

which is 32 for $n\le2$ ($45.6$ and $35.5$ uncapped), $29.05$ for three layers and $15.22$ for eight. FP32 admission also requires $n\le8$ and every $\mu$ of the element to be $0$ or in $[10^{-30},10^{30}]$ (`prepare_element`); otherwise the element keeps FP64. The cell value multiplies $f$ by FP64 factors that are nonnegative, and the cell sums add nonnegative terms, so every scored node and band inherits the relative bound. Unadmitted nodes use the FP64 evaluation unchanged.

## Limits and checks

- **Units:** $\mu$ [Å$^{-1}$] × $\ell$ [Å] is dimensionless.
- **$D\to0$:** the bound tends to $8u\approx4.8\times10^{-7}$, at rounding level.
- **More layers:** the cap decreases as $1/(n+2.5)$ and stays positive for every $n$, since $\beta>8u$.
- **Deep nodes:** $D_k>D_{\max}$ falls back to FP64, so opacity never reaches binary32 underflow ($e^{-46}\approx10^{-20}$).
- **Sign:** $f>0$; the bound is relative, so zero support is preserved exactly.

## Assumptions and scope

- First-order rounding analysis ($n u\ll1$); FP32 operands normal (the representability masks on paths and $\mu$). Products $\mu_i\ell_i$ may still underflow and are flushed to zero (CuPy compiles with `-ftz=true`); each costs at most $2^{-126}$ absolute in the depth, far below the bound.
- Nonnegative $\mu$ and paths, as in `segment-escape-average`.
- CUDA intrinsic accuracy as documented (`expf` ≤ 2 ulp, `expm1f` ≤ 1 ulp, IEEE division under NVRTC defaults).
- On the tested ROCm device, the intrinsic allowance is supported by the exhaustive binary32 sweep described below.
- **Out of scope:** the transmission model itself (`segment-escape-average`), the FP64 DDCS cell and CPU routes.

## Evidence

- `tests/montecarlo/spectrum/test_brem_fp64_fused_1566.py::test_p0_depth_cap_bounds_fp32_transmission_error` checks that the cap inverts {eq}`eq-fp32-escape-bound` at the budget (algebra only; the independent check below tests the rounding bound); `test_p0_depth_admission_caps_layers_and_representability_cpu` pins admission; CUDA-gated `test_gpu_cuda_p0_fusion` and `test_gpu_cuda_p0_deep_nodes_keep_fp64` compare against FP64 at `rtol=1e-5`.
- Qualification SLURM 17204 (RTX 5080, `f9dcd34df4eb`, a pre-rebase commit whose two scorer files are identical to on-branch `0d9e68ef9`; that run used the $6u$ cap, at most 1.2 % deeper than the current one for $n\ge3$): W, diamond, Si and MoS₂ cases, band and spectrum. Maximum relative error $1.6\times10^{-7}$, zero support equal, bitwise replay (`docs/repo-design/compute/bremslib-precision-profile.md`; raw evidence `~/dev/pyrite-benches/issue-1634-depth32-qualification/`).

- `checks/fp32_escape_intrinsics_1634.py` covers every binary32 input in
  $[0,32]$ for the device exponential and escape ratio, and adds one unit
  roundoff for the final product. The total stayed within the $8u$
  allowance on the CUDA RTX 5080 ($5.767u$, SLURM 17392) and ROCm
  Radeon 8060S ($4.440u$, SLURM 17398). On the latter, all six depth-32
  cases passed the band and spectrum comparisons against FP64, including
  the three-layer stack, at `rtol=1e-5` with equal zero support and bitwise
  replay.

## Optional dielectric trial (#1888 B9)

`fp64_fused_trial(p0_attenuation=True, p0_dielectric=True)` also evaluates
$r=k^2/(k^2+s^2)$ in binary32 for a shallow cell, where $k$ and $s$ are in
eV. This is an experimental execution path; production `auto`, `fp64` and
`portable` retain their existing behavior. The helper requires both rounded
square operands in $[10^{-15},10^{15}]$. Their sum is finite and normal, and
the ratio is at least approximately $10^{-30}$, also normal. Zero,
nonfinite or extreme square operands retain the original FP64 expression.
The kinematic cutoff, DDCS, escape factor returned by `transmission`, final
products and accumulations remain FP64.

For positive inputs $a=k^2$, $b=s^2$, the cast errors contribute at most
$2u+O(u^2)$ to $|\delta\ln(a/(a+b))|$: the denominator input error is a
positive weighted average of the two cast errors. Rounding the sum and
division adds at most $2u+O(u^2)$. The trial reserves $16u$, exceeding this
$<5u$ first-order bound and leaving margin for composition and FP64 rounding.
It reduces the escape cap to

$$
D_{\max,\mathrm{trial}}(n)=
\min\left(32,\frac{\ln(1+10^{-5})-8u-16u}{(n+2.5)u}\right).
$$

Thus the escape and dielectric allowances combine multiplicatively within
the existing $10^{-5}$ relative budget under the rounding assumptions above.
The limit as $s\to0$ uses the FP64 fallback, and deep cells retain the
original combined FP64 denominator. The helper is shared by the per-element
and compound kernels; compound `shared_each` still multiplies each element
before summing it. Cells also retain the FP64 expression if the proposed
mixed result, or its downstream density, quadrature or track-weighted
contribution, would be subnormal or nonfinite. These guards preserve zero
support at underflow boundaries without increasing the error allowance.

`tests/montecarlo/spectrum/test_brem_dielectric_1888.py` executes the actual
scalar source as host C++ against a long-double oracle over 26,896 ratios,
checks extreme-operand fallback and the composed cap, and supplies GPU
spectrum/band, layered, compound and replay tests. The additional
`test_brem_compound_dielectric_1888.py` exercises actual compound source at
underflow boundaries, including the combined coefficient trial. Host checks do not qualify
GPU intrinsic behavior or performance. The maintained
`checks/brem_mixed_precision.py --phase dielectric` screen compares against
current auto flags and an independent all-FP64 numerical anchor, and rejects
a timing with no shallow-node admission. Its launch count identifies the
compiled route, not the number of cells that passed the dielectric guard.
Device qualification and human sign-off remain pending.

## Independent verification (2026-12-03, CUDA implementation)

Fresh-context verifier, worktree commit `9caf86567`. The derivation below was written from the ledger row, the source quantity and binary32 arithmetic before the kernel body was read.

### Independent derivation

**Depth contraction.** Write $\hat\mu_i=\mu_i(1+\epsilon_i)$ and $\hat\ell_i=\ell_i(1+\eta_i)$ for the two casts, and $(1+\pi_i)$ for the product rounding, all with $|\cdot|\le u$. Recursive summation of $n$ terms puts at most $n-1$ addition roundings on any single term. Since every term is nonnegative,

$$
|\hat a-a|\le\bigl[3+(n-1)\bigr]u\,a+O(u^2)=(n+2)\,u\,a\le(n+2)\,u\,D_k .
$$

A fused multiply-add $\mathrm{fl}(x y+s)$ replaces two roundings with one, so the bound also holds under NVRTC's default `--fmad=true`. Two cases fall outside the relative model:

- a product $\mu_i\ell_i$ below the binary32 normal range;
- a product flushed to zero, because CuPy appends `-ftz=true` to every CUDA compile.

Each such product changes $a$ by at most $2^{-126}$ in absolute value. The propagation step below is absolute in $\delta a$, so this term is negligible ($\le n\cdot1.2\times10^{-38}$).

**Propagation.** For $a<b$, $\partial_a f=(f-e^{-a})/(b-a)$. Then

$$
\partial_a\ln f=-\frac{1}{d}\left(\frac{d}{1-e^{-d}}-1\right)\in[-1,0],
$$

because $1-e^{-d}\ge d/(1+d)$, which is $e^{-d}\le1/(1+d)$. Shift covariance gives $\partial_a\ln f+\partial_b\ln f=-1$, so $|\delta\ln f|\le\max(|\delta a|,|\delta b|)$, in agreement with {eq}`eq-fp32-escape-propagation`.

**Kernel-level terms.** The kernel does not evaluate $f(\hat a,\hat b)$ exactly. It computes:

- $\hat d=\mathrm{fl}(|\hat b-\hat a|)$, with relative error at most $u$, since the result is exact under Sterbenz. Because $r'(d)/r(d)\in[-\tfrac12,0]$, this adds at most $\tfrac12u\hat d\le\tfrac12uD_k$.
- $r(\hat d)$ by one of two branches:
  - $d>0.01$: `-expm1f(-d)/d`. The 1 ulp of `expm1f` is a relative error of at most $2u$ (1 ulp of a binary32 value $y$ lies in $(u\lvert y\rvert,2u\lvert y\rvert]$), and the IEEE division adds $u$, for $3u$.
  - $d\le0.01$: the series. Truncation is at most $d^3/24\le4.2\times10^{-8}=0.70u$. Evaluation costs $\approx2u$: `fma(-.5f,d,1.f)` plus the final add, with $d^2/6\le1.7\times10^{-5}$ contributing $O(10^{-5}u)$. The total is $\approx2.7u$.
- `expf(-fminf(a,b))`. Negation and `fminf` are exact. The documented 2 ulp is a relative error of at most $4u$.
- The final binary32 product adds $u$. The cast to binary64 is exact.

The first-order total is therefore

$$
\left|\frac{\hat f-f}{f}\right|\le(n+2.5)\,u\,D_k+\underbrace{(4+3+1)}_{8}\,u ,
$$

not $+6u$. The record's own assumption list sets `expf` at 2 ulp and `expm1f` at 1 ulp. With ulp counted as $u$, that list gives $2+1+1+1=5u\le6u$. With the rigorous ulp-to-relative factor of 2, it gives $8u$. Second-order terms, such as $(uD)^2\sim10^{-11}$ and $e^{\delta}-1-\delta$, are negligible.

**Consequence for the cap.** For $n\le2$ the 32 limit binds and leaves large margin: the bound at $D=32$ is $118u$ against $168u$ allowed. For $n\ge3$ the cap saturates {eq}`eq-fp32-escape-bound`, so the rigorous worst case at the cap is $10^{-5}+2u\approx1.012\times10^{-5}$, 1.2 % over the stated budget. Restoring $\le10^{-5}$ rigorously needs the cap with $8u$:

| Layers $n$ | Cap with $6u$ | Cap with $8u$ |
| --- | --- | --- |
| 3 | 29.41 | 29.05 |
| 4 | 24.89 | 24.58 |
| 8 | 15.41 | 15.22 |

Every other step of the record's derivation matches.

### Implementation comparison

| Check | Implementation | Result |
| --- | --- | --- |
| Escape formula | `transmission` under `P0_ATTENUATION`: `expf(-fminf(a,b))*ratio`, `ratio` = series for `d <= .01f`, else `-expm1f(-d)/d` | matches {eq}`eq-fp32-escape-mean` |
| Depth bound covers every row and both endpoints | `maximum = xp.maximum(start.max(axis=0), end.max(axis=0))` gives the per-layer max over rows and both endpoints; `bound = sum(maximum[:,None]*mu, axis=0)` gives a per-node $D_k$ in FP64 | matches; $a,b\le D_k$ for every row |
| Indexing | `start32[r*nl+l]` reads C-contiguous (rows, nl); `mu32[l*ne+e]` reads C-contiguous (nl, ne); the same `mu_by_layer` array feeds `prepare_element` and `launch_tile` | consistent |
| Cap | `limit = min(p0_depth_limit, depth_cap(n))`, with `_AUTO_DEPTH_LIMIT = 32.0`; `depth_cap` $=(\beta-6u)/((n+2.5)u)$ | matches {eq}`eq-fp32-depth-cap` as written; inherits the $6u$ constant (`_brem_cuda_p0.py:259`) |
| `mu32` formation | `prepare_element`: one cast of FP64 $\mu$, only if $n\le8$ and the whole element's $\mu$ passes the $\{0\}\cup[10^{-30},10^{30}]$ mask; otherwise `mu32=None`, the tile is refused and FP64 is used | one rounding, as derived; the $n\le8$ and $\mu$ mask conditions are not stated in the claim |
| Path representability | tile-wide `ok` over `start`, `end`; NaN or negative fails the mask | covers cast overflow/underflow of operands; products can still underflow (mask $\ge10^{-30}$ allows $\mu\ell\ge10^{-60}$) and flush to zero under `-ftz=true`; the effect is absolute $\le2^{-126}$, negligible |
| Product overflow | admitted nodes have $\mu_i\max\ell_i\le D_k\le32$ | impossible on admitted nodes |
| Deep-node fallback | same kernel, `shallow[e]==0`, then the FP64 contraction and the quotient form `{exp(-fmin)*-expm1(-d), d}` for $d>10^{-4}$, identical to `_brem_fp64_fused.py::escape_transmission` without `PYRITE_MIXED_ATTENUATION` | exact FP64 (same formula; bitwise equality also depends on compiler contraction) |
| HIP | `active()` returns False when `p0_optional` and `is_hip`, and `auto` sets `p0_optional=True` | HIP never takes FP32 |
| `fp64` / `portable` modes | `_production_stats` sets `p0_attenuation` only for `auto`; `portable` returns None | no FP32 path |
| Share-pair route | `_try_share_pair` goes to `_score_share_pair` (FP64 kernel) | no FP32 path |
| FMA | NVRTC `--fmad=true` default; contraction only removes roundings in the depth sum and the series | argument unchanged |
| Division accuracy | CuPy adds `-ftz=true` only, not `-use_fast_math`, so `-prec-div=true` remains and division is IEEE for normal results | as assumed |

### Numerical check

The script is `scratch/verify_fp32_escape_1634.py` (not committed; CPU-only numpy binary32 emulation with no PyRITE imports). The kernel is emulated with and without FMA contraction and with FTZ. The intrinsics are modelled two ways:

- **Correctly rounded** (`cr`).
- **Adversarial at the documented limit** (`adv±`): `expf` exactly 2 ulp and `expm1f` exactly 1 ulp off, both in the same direction.

The reference is binary64 with `fsum` depths, which agrees with 40-digit mpmath to $2.4\times10^{-16}$. The sample was 4000 random tiles of 64 rows per mode, with $n\in[1,8]$, $\mu\in[10^{-3},10^{3}]$, 10 % zero paths, 30 % near-equal endpoints, and $D/D_{\max}$ either 1 (40 % of tiles) or log-uniform in $[10^{-6},1]$.

| Probe | Max $\lvert\hat f/f-1\rvert/((n+2.5)uD+6u)$ |
| --- | --- |
| random tiles, FMA, `cr` | 0.385 |
| random tiles, no FMA, `cr` | 0.453 |
| random tiles, FMA, `adv+` | **1.047** (at $n=1$, $D=0.035$, rel. error $3.8\times10^{-7}$) |
| random tiles, FMA, `adv−` | 0.960 |
| tiles at the cap, all modes | 0.453 |
| float32 neighbours of $d=0.01$, branch switch, $a\in\{0,1,20\}$ | 0.864 |
| $d$ sweep $0$ to $30$ | 0.506 |
| $D\approx10^{-9}D_{\max}$, intrinsic-only regime | 0.711 |
| underflowing products ($\mu=\ell=10^{-30}$) | 0.353 |

With realistic intrinsics the ratio stays below 0.46. With intrinsic errors at the documented maximum, the ratio exceeds 1 in the small-$D$ regime, where the $6u$ term dominates, which confirms the constant analysis above. At the cap, random rounding stays well below the first-order worst case, at most 0.45. The test modules `tests/montecarlo/spectrum/test_brem_fp64_fused_1566.py` and `tests/montecarlo/spectrum/test_brem_fp64_dispatch_1566.py` gave 27 passed and 27 skipped; the skips are CUDA-gated.

### Record accuracy notes

- {eq}`eq-fp32-escape-bound`: the intrinsic allowance $6u$ is inconsistent with the record's own documented ulp bounds. 2 ulp plus 1 ulp is up to $6u$ relative before the division and product, so the total is $8u$.
- "FP32 operands normal (the representability mask)" is true for operands, but products are not guaranteed normal. This is harmless, because the bound is absolute in $\delta a$.
- The admission conditions omit $n\le8$ and the element-wide $\mu$ mask (`prepare_element`).
- Evidence: `test_p0_depth_cap_bounds_fp32_transmission_error` checks only the algebraic inverse of the cap formula, not the error bound itself. The qualification SHA `f9dcd34df4eb` is a pre-rebase commit and is not an ancestor of the branch. `_brem_cuda_p0.py` and `_brem_fp64_fused.py` are identical in `f9dcd34df4eb` and in on-branch `0d9e68ef9`, so the evidence applies, but the record should cite the reachable SHA. The observed GPU maximum of $1.6\times10^{-7}$ is consistent with this analysis.

### Verdict

`discrepancy` (minor; constant only). Depth error, propagation, admission coverage, indexing, fallback, HIP/`fp64` exclusion and FMA handling all rederive. The first divergent term is the intrinsic allowance $6u$ in {eq}`eq-fp32-escape-bound` and `depth_cap` (`src/pyrite/montecarlo/spectrum/_brem_cuda_p0.py:259`). The documented CUDA bounds give $8u$. The claim "$\le10^{-5}$" can therefore be exceeded by up to $2u$ (1.2 %) in the first-order worst case for $n\ge3$ at the cap. There are two fixes:

- replace $6u$ by $8u$ in the bound and the cap (caps 29.05 for $n=3$ and 15.22 for $n=8$), then re-verify;
- or restate the budget as $10^{-5}+2u$.

### Re-verification (2026-12-03)

This re-check covers only the uncommitted fix on top of `9caf86567`.

**Edits checked.**

- `_brem_cuda_p0.py` now defines `_INTRINSIC_ERROR = 8 * _U32`, and `depth_cap` returns $(\beta-8u)/((n+2.5)u)$.
- Evaluated from source, the caps are 45.649 and 35.505 uncapped for $n=1,2$ (so 32 applies). For $n=3$ to $8$ they are 29.049, 24.580, 21.303, 18.797, 16.818 and 15.216.
- These caps match the record's {eq}`eq-fp32-escape-bound` and {eq}`eq-fp32-depth-cap` (both now $8u$) and the stated values 45.6/35.5/29.05/15.22.
- The record now states:
  - the $n\le8$ and element-wide $\mu$ mask conditions;
  - the FTZ product-underflow note;
  - "algebra only" for `test_p0_depth_cap_bounds_fp32_transmission_error`;
  - the pre-rebase SHA note.
- The ledger row's claim and limiting case are consistent with these edits.
- The two test modules gave 27 passed and 27 skipped; the skips are CUDA-gated.

**Numerical check.** I re-ran the same emulation with denominator $(n+2.5)uD+8u$ (`scratch/verify_fp32_escape_1634_8u.py`, not committed). I added an at-cap probe for each $n=3,\dots,8$: 1500 tiles of 64 rows at $D=D_{\max}(n)$, under six modes (FMA on and off, each with documented-maximum intrinsics in both directions or correctly rounded intrinsics).

| Probe | Max ratio |
| --- | --- |
| random tiles, correctly rounded intrinsics | 0.446 |
| random tiles, documented-maximum intrinsics (`adv+` / `adv−`) | 0.789 / 0.729 |
| branch switch near $d=0.01$ | 0.649 |
| $D\approx10^{-9}D_{\max}$ | 0.534 |
| underflowing products | 0.316 |
| at cap, $n=3,4,5,6,7,8$ | 0.413, 0.408, 0.412, 0.373, 0.379, 0.286 |

Every ratio is at most 1. The earlier violation (1.047 against $6u$) drops to 0.789 against $8u$.

**Verdict:** `rederived`. The corrected bound $(n+2.5)uD_k+8u\le10^{-5}$ follows from the documented CUDA intrinsic bounds to first order, and the implementation's cap and admission match it.
