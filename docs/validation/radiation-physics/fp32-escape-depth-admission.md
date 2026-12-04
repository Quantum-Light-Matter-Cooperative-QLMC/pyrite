# fp32-escape-depth-admission

## Claim

- **ID:** `fp32-escape-depth-admission`
- **Symbols:** `montecarlo/spectrum/_brem_cuda_p0.py::{depth_cap,_attenuation_inputs,transmission}` (CUDA source string); enabled by `montecarlo/spectrum/_brem_fp64_fused.py::_production_stats` for `PYRITE_BREM_FP64_FUSED=auto` (the default)
- **Consumers:** the fused FP64 CUDA BremsLib continuum scorer (`mc_brem_spectrum` spectrum and per-primary band calls dispatched to `_brem_fp64_fused`); HIP, CPU, the portable scorer and `PYRITE_BREM_FP64_FUSED=fp64` keep the all-FP64 evaluation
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

The binary32 subtraction $d=|b-a|$ adds a relative error $u$ in $d\le D_k$. Since $-\tfrac12\le d\ln r/dd\le0$, this contributes at most $u D_k/2$. For $d\le0.01$ the kernel uses the series $1-d/2+d^2/6$, whose truncation error is below $d^3/24\le4.2\times10^{-8}$. `expf`, `expm1f`, the division, the product and the final cast contribute a few ulp, bounded here by $6u$. Altogether

```{math}
:label: eq-fp32-escape-bound

\left|\frac{\hat f-f}{f}\right|\le(n+2.5)\,u\,D_k+6u .
```

**Cap.** Setting this bound equal to the budget $\beta=10^{-5}$ gives

```{math}
:label: eq-fp32-depth-cap

D_{\max}(n)=\min\!\left(32,\ \frac{\beta-6u}{(n+2.5)\,u}\right),
```

which is 32 for $n\le2$ ($46.2$ and $35.9$ uncapped), $29.4$ for three layers and $15.4$ for eight. The cell value multiplies $f$ by FP64 factors that are nonnegative, and the cell sums add nonnegative terms, so every scored node and band inherits the relative bound. Unadmitted nodes use the FP64 evaluation unchanged.

## Limits and checks

- **Units:** $\mu$ [Å$^{-1}$] × $\ell$ [Å] is dimensionless.
- **$D\to0$:** the bound tends to $6u\approx3.6\times10^{-7}$, at rounding level.
- **More layers:** the cap decreases as $1/(n+2.5)$ and stays positive for every $n$, since $\beta>6u$.
- **Deep nodes:** $D_k>D_{\max}$ falls back to FP64, so opacity never reaches binary32 underflow ($e^{-46}\approx10^{-20}$).
- **Sign:** $f>0$; the bound is relative, so zero support is preserved exactly.

## Assumptions and scope

- First-order rounding analysis ($n u\ll1$); FP32 operands normal (the representability mask).
- Nonnegative $\mu$ and paths, as in `segment-escape-average`.
- CUDA intrinsic accuracy as documented (`expf` ≤ 2 ulp, `expm1f` ≤ 1 ulp, IEEE division under NVRTC defaults).
- **Out of scope:** the transmission model itself (`segment-escape-average`), the FP64 DDCS cell, HIP and CPU routes.

## Evidence

- `tests/montecarlo/spectrum/test_brem_fp64_fused_1566.py::test_p0_depth_cap_bounds_fp32_transmission_error` pins {eq}`eq-fp32-depth-cap`; `test_p0_depth_admission_caps_layers_and_representability_cpu` pins admission; CUDA-gated `test_gpu_cuda_p0_fusion` and `test_gpu_cuda_p0_deep_nodes_keep_fp64` compare against FP64 at `rtol=1e-5`.
- Qualification SLURM 17204 (RTX 5080, `f9dcd34df4eb`): W, diamond, Si and MoS₂ cases, band and spectrum. Maximum relative error $1.6\times10^{-7}$, zero support equal, bitwise replay (`docs/repo-design/compute/bremslib-precision-profile.md`; raw evidence `~/dev/pyrite-benches/issue-1634-depth32-qualification/`).
