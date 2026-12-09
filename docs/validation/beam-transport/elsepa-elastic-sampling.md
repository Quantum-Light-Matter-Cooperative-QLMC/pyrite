# `elsepa-elastic-sampling`

## Scope and independence

Validation: `elsepa-elastic-sampling`. Fresh-context validation on 2026-09-25 in the `issue-89-elsepa-elastic-dcs` worktree. The expressions below were derived from the ledger row, the ELSEPA definitions (Salvat, Jablonski and Powell, *Comput. Phys. Commun.* **165** (2005) 157), and the signatures and docstrings of the ledgered symbols. The implementation bodies were read only afterwards. This validates PyRITE's consumption of ELSEPA tables: flight rate, element choice and polar-angle sampling. It does not validate the ELSEPA tables themselves; those are [`elsepa-vendor-reference`](../ledger-transport-background.md#elsepa-vendor-reference) and [`elsepa-muffin-tin-inputs`](../ledger-transport-background.md#elsepa-muffin-tin-inputs). It does not authorize human `signed-off` status.

## Source quantities

ELSEPA tabulates, for each element and incident kinetic energy $E_k$, the differential cross section $d\sigma/d\Omega(\theta)$ in cm$^2$/sr. It also tabulates the total and transport cross sections

$$
\sigma=2\pi\int_0^\pi\frac{d\sigma}{d\Omega}\sin\theta\,d\theta,\qquad
\sigma_l=2\pi\int_0^\pi\left[1-P_l(\cos\theta)\right]\frac{d\sigma}{d\Omega}\sin\theta\,d\theta .
$$

For unpolarized electrons on unoriented targets, the DCS does not depend on azimuth. The azimuth is uniform on $[0,2\pi)$ and independent of $\theta$.

## Independent derivation

### Angular variable and measure

Define $\mu=(1-\cos\theta)/2\in[0,1]$. Then $d\mu=\tfrac12\sin\theta\,d\theta$ and

$$
d\Omega=2\pi\sin\theta\,d\theta=4\pi\,d\mu,
\qquad
\sigma=4\pi\int_0^1\frac{d\sigma}{d\Omega}(\mu)\,d\mu .
$$

The polar density in $\mu$ is therefore

$$
p(\mu)=\frac{(d\sigma/d\Omega)(\mu)}{\int_0^1 (d\sigma/d\Omega)(\mu')\,d\mu'},
\qquad\int_0^1p\,d\mu=1 .
$$

The constant $4\pi$ cancels in the ratio. Neither the $4\pi$ nor the absolute unit of the DCS enters the angular shape. If the stored DCS is linear in $\mu$ between grid points, the normalization integral is exactly the trapezoid sum $\sum_j\tfrac12(D_j+D_{j+1})\Delta\mu_j$. The CDF at grid points is the cumulative trapezoid sum divided by that total, so $F(1)=1$ by construction.

The moments needed for the limit checks follow from $\cos\theta=1-2\mu$:

$$
\frac{\sigma_1}{\sigma}=\langle1-\cos\theta\rangle=2\langle\mu\rangle,\qquad
\frac{\sigma_2}{\sigma}=\left\langle\tfrac32\sin^2\theta\right\rangle=6\left(\langle\mu\rangle-\langle\mu^2\rangle\right).
$$

### Exact inversion on one panel

On panel $[\mu_j,\mu_{j+1}]$, let $h=\mu_{j+1}-\mu_j$, $t=(\mu-\mu_j)/h\in[0,1]$, and $p=p_j+(p_{j+1}-p_j)t$. Then

$$
F(t)=F_j+h\int_0^t\left[p_j+(p_{j+1}-p_j)s\right]ds
=F_j+h\left(p_jt+\tfrac12(p_{j+1}-p_j)t^2\right).
$$

Set $F=\xi$ and $r=\xi-F_j\ge0$. This gives $\tfrac12h(p_{j+1}-p_j)t^2+hp_jt-r=0$. The root in $[0,1]$ is

$$
t=\frac{-b+\sqrt{b^2+2h(p_{j+1}-p_j)r}}{h(p_{j+1}-p_j)}
=\boxed{\frac{2r}{b+\sqrt{b^2+2h(p_{j+1}-p_j)r}}},\qquad b=hp_j .
$$

The right-hand form comes from rationalizing the numerator. It stays finite as $p_{j+1}\to p_j$, where it gives $t=r/b$, and it avoids cancellation. The discriminant is non-negative on the whole panel. At the largest admissible $r=\tfrac12h(p_j+p_{j+1})$ it equals $h^2p_{j+1}^2$. At $p_j=0$, the root reduces to $t=\sqrt{2r/(hp_{j+1})}$, which is the correct inverse of a triangular panel. The denominator is zero only when $r=0$ and $p_j=0$, and the limit is then $t=0$. The panel index is the largest $j$ with $F_j\le\xi$. A panel of zero probability therefore cannot be selected unless $\xi$ equals its CDF value exactly.

### Energy interpolation

Rates are stored as $\ln(n_i\sigma_i(E_k))$, where $n_i$ is the atom number density in cm$^{-3}$. One element's partial macroscopic cross section is

$$
\ln\Sigma_i(E)=(1-f)\ln\Sigma_{i,k}+f\ln\Sigma_{i,k+1},\qquad
f=\frac{\ln E-\ln E_k}{\ln E_{k+1}-\ln E_k},
$$

and $\Sigma(E)=\sum_i\Sigma_i(E)$. This interpolation is log-log per element. For a compound, the summed $\Sigma$ is a sum of power laws, not itself a power law between nodes. Each element can carry its own energy grid, so only the per-element reading is well defined.

The flight length is $s=-\ln(\xi_1)/\Sigma$ in cm, which is $10^8/\Sigma$ times $-\ln\xi_1$ in Å. The target element is $i$ with probability $P(i)=\Sigma_i(E)/\Sigma(E)$. Here $\Sigma_i$ must be the same interpolants that make up the flight rate. Then $\sum_iP(i)=1$ exactly, and the joint hazard of an element-$i$ collision is $\Sigma_i$.

Across energy, one uniform $\xi$ is inverted on both bracketing nodes. The two quantiles are then combined as

$$
\mu(\xi,E)=(1-f)\,\mu_k(\xi)+f\,\mu_{k+1}(\xi).
$$

Each $\mu_k(\xi)$ is non-decreasing in $\xi$, and the weights lie in $[0,1]$. The mixture is therefore non-decreasing in $\xi$. At $f=0$ it is exactly node $k$'s inverse CDF. At $\xi=0$, every node gives $\mu=0$, so $\cos\theta=1$. Finally $\cos\theta=1-2\mu$.

This is a weighted combination of quantiles, distinct from randomly choosing
one node. The proposed alternative's first- and second-moment comparison is
ledgered separately as
[`elsepa-energy-mixture-moments`](elsepa-energy-mixture-moments.md); that
candidate analysis does not change the production law validated here.

### Limiting case: screened-Rutherford shape

For $d\sigma/d\Omega\propto(1-\cos\theta+2a)^{-2}\propto(\mu+a)^{-2}$,

$$
\int_0^1\frac{d\mu}{(\mu+a)^2}=\frac1{a(1+a)},\qquad
\int_0^1\frac{\mu\,d\mu}{(\mu+a)^2}=\ln\!\left(1+\frac1a\right)-\frac1{1+a},
$$

so

$$
\langle1-\cos\theta\rangle=2\langle\mu\rangle=2a\left[(1+a)\ln\!\left(1+\frac1a\right)-1\right].
$$

This agrees with the ledger's limit.

## Cheap filters

| check | result |
| --- | --- |
| units | $\sigma_i$ [cm$^2$] $\times\,n_i$ [Å$^{-3}\times10^{24}$ = cm$^{-3}$] gives $\Sigma$ [cm$^{-1}$]; $\lambda=10^8/\Sigma$ [Å]; the DCS unit and $4\pi$ cancel in $p$ — pass |
| energy units | table energies in eV, transport in keV; the log argument is $E_{\rm keV}\times10^3$ and the coverage check compares $E_{\rm eV}/10^3$ with keV bounds — pass |
| limits | $\xi=0\Rightarrow\cos\theta=1$; node reproduction at $f=0$; screened-Rutherford first moment — pass |
| signs/conventions | $\mu=(1-\cos\theta)/2$ and $\cos\theta=1-2\mu$; $F$ non-decreasing; quantile mixture monotone — pass |

## Source-to-code comparison

`elsepa_angular_pdf` builds the trapezoid increments $\tfrac12(D_j+D_{j+1})\Delta\mu_j$, divides by their sum, and pins `cdf[:, -1] = 1`. That is the normalization and CDF derived above. Non-positive or non-finite norms are refused.

`pack_elsepa_tables` stores `log(n_cm3 * sigma)`, with `sigma = total_elastic_cm2`, which is ELSEPA's own total rather than the trapezoid integral. It also stores `log(energy_eV)` and the normalized pdf/CDF rows. It refuses mismatched angular grids, fewer than two nodes, non-increasing energies and non-positive $\sigma$. `n_cm3` is `n_i * 1e24` from the Å$^{-3}$ layer density (`layer_tables.py`).

`_elsepa_bracket` returns the largest node with $\ln E_k\le\ln E$ and $f$ as defined above. An exact node therefore gives $f=0$, and the top node is returned as $(k_{\max}-1,1)$. Out-of-range energies are clamped, but they cannot occur. `check_elsepa_coverage` refuses any run whose $[\min E_{\rm cut},\max E_0]$ lies outside any element's table, and the core terminates electrons at $E_{\rm cut}$.

`_elsepa_rate_scalar` evaluates $\exp[\ln\Sigma_{i,k}+f(\ln\Sigma_{i,k+1}-\ln\Sigma_{i,k})]$, which is the per-element log-log interpolant.

`_elsepa_invert_row` uses the same bisection on `cdf[row, mid] <= xi`, the same $b=hp_j$, $r=\xi-F_j$ and discriminant, and the root $t=2r/(b+\sqrt{\rm disc})$. It adds three round-off guards: $\max(\text{disc},0)$, $t=0$ when the denominator is $0$, and clipping $t$ to $[0,1]$. None of them changes the result in exact arithmetic.

`_sample_cos_theta_elsepa` returns `1 - 2*((1-f)*mu0 + f*mu1)`, which is the quantile mixture above.

In `make_cpu_transport_core`, both cores compute `total_rate` as $\sum_i\Sigma_i(E_j)$ at the substep's starting energy `E_j`, and `lam_ang = 1e8 / total_rate`. Element choice draws `u * total_rate` and walks the cumulative $\Sigma_i(E_j)$. The lockstep core reuses `rate_arr`. The per-electron core recomputes each rate with the identical scalar call at `E_j`. Both use the same interpolants as the flight rate, which gives $P(i)=\Sigma_i/\Sigma$. The polar angle is sampled at the post-step energy `E_keV[e]`, i.e. the energy at the collision point. The `"mott"` and `"sr"` angular branches use the same convention. The element is chosen at the substep-start energy, the same convention every elastic model uses. The difference is $O(\Delta E)$ in the element ratio and is not specific to ELSEPA.

The CUDA kernel (`_jit_kernel.py`) evaluates the same per-element $\exp$ of the log-rate interpolant at `log(E_j*1e3)` for the flight. It recomputes the element CDF with the same expression. The grid helpers `_log_grid_lower` and `_log_grid_fraction` clamp exactly as `_elsepa_bracket` does. The kernel then uses the device `_elsepa_invert_row` (`_jit_device.py`), which is a line-for-line port on C-order flattened rows, at `log(E_keV[e]*1e3)`. The draw order on each electron's counter stream is: element uniform (only if $n_{\rm el}>1$), polar uniform, azimuth uniform. This is the same order as the per-electron CPU core. The launch passes `el_start`/`el_len` reshaped from `(n_layers, max_el)` with `max_el = L_Zs.shape[1]`, which is the same padding as the packer.

No divergent factor, sign, exponent, unit, interpolation order or draw order was found in the code.

## Numerical checks (independent of implementation helpers)

The following were run on 2026-09-25 with scratch scripts that do not use the implementation's inversion or moment code.

- **Inversion exactness:** on a screened-Rutherford table ($a=10^{-4}$, 801-point geometric $\mu$ grid), 20000 samples $\mu(\xi)$ inserted into an independently coded piecewise-linear CDF gave $\max|F(\mu(\xi))-\xi|=2.8\times10^{-17}$. The samples are monotone in $\xi$. $\xi=0$ gives $\cos\theta=1$.
- **Screened-Rutherford first moment:** the exact moment of the piecewise-linear density is $1.64258\times10^{-3}$, against the analytic $2a[(1+a)\ln(1+1/a)-1]=1.64227\times10^{-3}$, a difference of $1.9\times10^{-4}$ relative. With $2\times10^5$ draws the sampled mean is $1.606(42)\times10^{-3}$, within $0.9\,\sigma$.
- **Rate and mean free path:** with $n=0.05$ Å$^{-3}$ and $\sigma=2\times10^{-16}$ cm$^2$, the node rate is $10^7$ cm$^{-1}$ and $\lambda=10.000$ Å, both as expected. At the log midpoint of a two-node table the rate equals $n\sqrt{\sigma_k\sigma_{k+1}}$ to machine precision. For released Si and C tables in a SiC layer at 0.3, 5 and 31.4 keV, the per-element rates agree with an independent `np.interp` of $\ln\sigma$ versus $\ln E$ to $3\times10^{-15}$.
- **Quantile interpolation between nodes:** $\cos\theta$ is non-increasing in sorted $\xi$ at the log midpoint.
- **Node reproduction (released Si table, 10 keV node):** a Kolmogorov–Smirnov test of $2\times10^5$ samples against the independently evaluated node CDF gives $D=1.04\times10^{-3}$. The 99 % critical value is $3.64\times10^{-3}$. The $\ln(E_{\rm keV}\times10^3)$ round trip hits the stored node exactly.
- **Table conventions:** stored $\mu$ matches $(1-\cos\theta)/2$ from `theta_deg` to $5\times10^{-7}$, which is table rounding. `dcs_cm2_sr` matches `dcs_a0_2_sr` $\times\,a_0^2$ to $7\times10^{-6}$. The recomputed CDF matches the stored `angular_cdf` to $2.6\times10^{-15}$.
- **All 28 released tables:** exact moments of the normalized piecewise-linear density against ELSEPA's own ratios give the following maximum deviations. These reproduce the ledger's stated 0.56 % / 0.89 % / 0.59 %.

| band | $\max\lvert 2\langle\mu\rangle/(\sigma_1/\sigma)-1\rvert$ | $\max\lvert 6(\langle\mu\rangle-\langle\mu^2\rangle)/(\sigma_2/\sigma)-1\rvert$ | $4\pi\int D\,d\mu/\sigma-1$ (min, max) |
| --- | --- | --- | --- |
| $E\le1$ MeV | 0.56 % | 0.55 % | $+0.003$ %, $+0.77$ % |
| $1<E\le10$ MeV | 0.89 % | 0.87 % | $+0.45$ %, $+1.37$ % |
| $E>10$ MeV | 0.57 % | 0.59 % | $+0.72$ %, $+1.42$ % |

For the 4 muffin-tin tables, the largest $\lvert4\pi\int D\,d\mu/\sigma-1\rvert$ is 0.39 %.

- **Anchors:** `tests/montecarlo/collisions/test_elsepa_elastic.py`: 11 passed, 2 skipped. The skips are the CUDA-gated tests; no GPU was used here.

## Finding in the ledger prose (not the code)

The row's **Stated tolerance** says that above about 10 MeV "the trapezoid `4*pi*integral(DCS dmu)` falls 1.0-1.4 % short of ELSEPA's total". The measured sign is the opposite. On every released table and at every energy, the trapezoid integral **exceeds** `total_elastic_cm2`: by $+0.72$ % to $+1.42$ % above 10 MeV, and by up to $+1.37$ % at 1–10 MeV. An overestimate is also what the trapezoid rule gives when a convex forward peak is under-resolved. The magnitude, the muffin-tin bound (0.39 %) and the conclusion are correct. Only the angular shape carries this error, because the flight rate uses ELSEPA's total. The word "short" should read "over".

A second, minor wording point: "the rate is exact at nodes and geometric at the log midpoint" and "$\Sigma(E)$ interpolated log-log" hold per element, $\Sigma_i=n_i\sigma_i$. For a multi-element layer, the summed $\Sigma$ is a sum of per-element geometric interpolants. It is still exact at shared nodes. This is the only consistent definition when element grids differ, and it is exactly what element choice uses.

## Evidence and verdict

- **Filters:** units pass; limits pass; signs and conventions pass.
- **Re-derivation:** matches. There is no divergent term in the code. The ledger's stated-tolerance sign ("short" should be "over") is a documentation error.
- **Verdict:** `rederived`.
- **Human sign-off:** pending.

## Adjudication

Accepted 2026-09-25. The ledger row now states that the trapezoid integral exceeds ELSEPA's total by 0.7–1.4 % above 10 MeV (the sign was reversed), and that a compound's rate is the sum of per-element log-log interpolants. The status moved to `rederived`; no code changed.

## #1426 re-verification: geometric quantile mix (2026-12-09)

Fresh context (Claude Opus 5.5) at `9cbb52a88`, issue #1426; the verifier did not write the implementation. Verdict: `rederived`. CUDA paths were checked by reading; the CUDA hardware run of the merged kernel is recorded in the ledger row. Probe scripts and the original report are archived in `~/dev/pyrite-benches/issue-1426/validation-probes/`.


- **Claim**: `elsepa-elastic-sampling`, at `montecarlo/transport/scattering.py::{_geometric_quantile_mix,_sample_cos_theta_elsepa}`, `_jit_device.py::_elsepa_quantile_mu`, `cone_split.py::_mu_of_xi`, `_jit_cone_split.py`, Ferrite `elsepa.rs::{Angles::cosine,geometric_mix}` and `cone_split.rs::mu_of_xi`. Source: the node quantile laws of the row and the #1426 interpolation $\mu(\xi,E)=\mu_k(\xi)^{1-f}\mu_{k+1}(\xi)^f$.
- **Filters**: units pass ($\mu$, $f$ and $\xi$ are dimensionless, and $\mu\in[0,1]$ is preserved); limits pass (nodes, $\xi=0$, screened Rutherford); signs/conventions pass ($\cos\theta=1-2\mu$; the screened-Rutherford bias has the stated sign).
- **Re-derivation**: `matches`.
- **Verdict**: `rederived`.

### Independent derivation

Let $Q_k(\xi)$ be the quantile of the normalized piecewise-linear node law $p_k(\mu)$ on $[0,1]$. It is
nondecreasing, with $Q_k(0)=0$ and $Q_k(1)=1$. With $f=(\ln E-\ln E_k)/(\ln E_{k+1}-\ln E_k)\in[0,1]$, define

$$
\mu(\xi,E)=Q_k(\xi)^{1-f}\,Q_{k+1}(\xi)^{f}=Q_k\exp\!\big(f\ln(Q_{k+1}/Q_k)\big).
$$

1. **Valid quantile.** For fixed $f$, both factors $Q^{a}$ with $a\in[0,1]$ are nonnegative and
   nondecreasing in $\xi$. A product of nonnegative nondecreasing functions is nondecreasing, so
   $\mu(\cdot,E)$ is the quantile of a probability law on $[0,1]$. Drawing $\mu(U,E)$ with
   $U\sim\mathcal U(0,1)$ samples that law exactly.
2. **Nodes.** At $f=0$ the mix is $Q_k$; at $f=1$ it is $Q_{k+1}$. The node law is reproduced
   exactly.
3. **Zero quantile.** For $f\in(0,1)$, $0^{a}=0$ when $a>0$, so the mix is $0$ when either quantile
   is $0$. This only happens at $\xi=0$, because $F_k$ is strictly increasing from $0$ whenever the
   first panel has positive mass. At the ends, $0^0=1$ means the end node must be returned first.
   The code does this by testing $f$ before testing for a zero quantile.
4. **Between the nodes.** A weighted geometric mean satisfies
   $\min(Q_k,Q_{k+1})\le\mu\le\max(Q_k,Q_{k+1})$. Item 6 depends on this.
5. **Screened-Rutherford limit.** Take $p(\mu)\propto(\mu+A)^{-2}$. Then
   $F(\mu)=(1+A)\mu/(\mu+A)$, $Q(\xi)=A\xi/(1+A-\xi)$ and
   $\langle\mu\rangle=A[(1+A)\ln(1+1/A)-1]$, so
   $\langle1-\cos\theta\rangle=2A[(1+A)\ln(1+1/A)-1]$, as in the row.
   - With $A\propto E^{-n}$ ($n=1$ non-relativistic, $n=2$ ultra-relativistic), $\ln A$ is linear in
     $\ln E$. The geometric mix then gives $Q=A_m\xi/[(c+A_0)^{1-f}(c+A_1)^f]$ with $c=1-\xi$ and
     $A_m=A_0^{1-f}A_1^f=A(E)$. This is exact wherever $c\gg A$.
   - **Sign.** By AM–GM, at $f=\tfrac12$ we have $(c+A_0)(c+A_1)\ge(c+\sqrt{A_0A_1})^2$, so the
     geometric quantile lies below the exact one. The mean is biased **low**, and only from the tail
     $c\lesssim A$.
   - **Size.** Scale $c=A_m s$ with $A_0=2A_m$ and $A_1=A_m/2$ (a 4x interval in $A$). Then
     $\Delta\langle\mu\rangle\simeq A_m\int_0^\infty\big[((s+2)(s+\tfrac12))^{-1/2}-(s+1)^{-1}\big]ds
     =A_m\big[2\ln2-2\ln(3/\sqrt2)\big]=-0.118\,A_m$. Since
     $\langle\mu\rangle\simeq A_m(\ln(1/A_m)-1)$, the relative bias is $-0.118/(\ln(1/A_m)-1)$.
   - **Linear mix.** The linear mix is linear in the mean. Its bias is
     $(2.5\,\ell_m-1.5\ln2)/(2\ell_m)-1=0.25-0.52/\ell_m$, with $\ell_m=\ln(1/A_m)-1$. The arithmetic
     mean of $A$ exceeds the geometric mean by 25 %, less a log correction. The sign is **high**.
   - **Numbers.** At $A_0=10^{-3}$ ($\ell_m\approx6.6$): geometric $-1.8\,\%$, linear $+17\,\%$. The
     row states $-1.7\,\%$ and $+18\,\%$, which is consistent. The size depends on $A$ (see the
     numeric table below), so the row should name the $A$ it used.
6. **Cone-splitting band bound.** Write $B=\{\xi:\mu_{\rm lo}\le\mu(\xi)\le\mu_{\rm hi}\}$.
   - From item 4, $\mu(\xi)\ge\mu_{\rm lo}$ implies $\max_kQ_k(\xi)\ge\mu_{\rm lo}$, which implies
     $\xi\ge\min_kF_k(\mu_{\rm lo})$.
   - Likewise, $\mu(\xi)\le\mu_{\rm hi}$ implies $\xi\le\max_kF_k(\mu_{\rm hi})$.
   - So $|B|\le\max_kF_k(\mu_{\rm hi})-\min_kF_k(\mu_{\rm lo})$, the code's `band_bound`. The bound
     holds for any mix that lies between the node quantiles, including the geometric one and its
     zero branch ($0\le\min$). Monotonicity (item 1) keeps the bisection for $[\xi_a,\xi_b]$ valid.

### Source-to-code comparison

| Implementation | Form | Ends / zero | Agrees |
|---|---|---|---|
| CPU `scattering.py::_geometric_quantile_mix` | `mu0 * exp(f * log(mu1 / mu0))` | `f <= 0` → `mu0`; `f >= 1` → `mu1`; then `mu0 <= 0 or mu1 <= 0` → `0` | yes |
| CPU `_sample_cos_theta_elsepa` | `1 - 2 * mix(invert(row), invert(row+1), f)`, same `xi`, same bracket | — | yes |
| CUDA `_elsepa_quantile_mu`, FP64 branch | `_elsepa_invert_row` on both rows, then the same three-way branch | same order | yes (inspected) |
| CUDA `_elsepa_quantile_mu`, FP32 twin (`ELSEPA_TAIL_INVERSION == 1`) | `_elsepa_invert_tail` on `t = 1 - xi` for both rows, then the same mix | same order | yes (inspected) |
| CPU `cone_split.py::_mu_of_xi` | `_geometric_quantile_mix(invert(row), invert(row+1), f)` | via the helper | yes |
| CPU/CUDA `cone_split_event` `band_bound` | `max(F0(mu_hi), F1(mu_hi)) - min(F0(mu_lo), F1(mu_lo))` | — | holds (item 6) |
| CUDA `_jit_cone_split.py` | calls `_elsepa_quantile_mu` | — | yes |
| Ferrite `elsepa.rs::geometric_mix`, `Angles::cosine` | `mu0 * (fraction * (mu1 / mu0).ln()).exp()` | same order | yes |
| Ferrite `cone_split.rs::mu_of_xi` | `geometric_mix(invert(row), invert(row+1), f)` | — | yes |

**Draw order and RNG.** The commit diff of `cores.py`, `_jit_kernel.py` and `host_pass.py` removes only
the study switch (elastic code 3). The deviates `cos_u`/`R_ang`, their counters, the azimuth draw and
the mixed hard remap $\xi\mapsto1-h_f(1-u)$ are unchanged. The only change is the mix applied to the two
inversions, which are themselves unchanged.

**Call sites.** Every call site of the node inversions in `src/` and `native/ferrite` goes through one of
the functions in the table (`rg` over `_elsepa_invert_row|_elsepa_quantile_mu|_mu_of_xi|invert_row|cosine`).
No linear mix remains.

### Numeric checks

**Analytic screened-Rutherford midpoint** (continuous quantiles, 4x in $A$, $f=\tfrac12$;
`scipy.integrate.quad`):

```text
pixi run --locked python $SCRATCH/sr.py
A0=0.1   geo -0.0395 lin +0.0649
A0=0.01  geo -0.0258 lin +0.1348
A0=0.001 geo -0.0177 lin +0.1718
A0=1e-4  geo -0.0132 lin +0.1917
A0=1e-5  geo -0.0105 lin +0.2036
```

These reproduce the asymptotic forms $-0.118/\ell_m$ and $0.25-0.52/\ell_m$ derived above.

**Released tables** (Z=6, Si, Z=79 and W muffin-tin). For every third panel, $f\in\{0,0.3,0.5,0.8,1\}$ and
24 001 values of $\xi$ (dense grid plus uniforms), I compared against my own normalization and
quadratic inversion written from the row:

- node laws: exact (relative difference 0);
- interior mix: within $5\times10^{-15}$ relative;
- no decreasing step in $\xi$;
- every interior sample lies within $[\min,\max]$ of the node quantiles;
- the CPU sampler cosine equals $1-2\,\mu$ of `cone_split._mu_of_xi` bit for bit.

Script: `sampler_probe.py`. My first version recovered $\mu=(1-\cos\theta)/2$, which loses precision
by cancellation at $\mu\sim10^{-12}$ (an artifact of the probe), so it now compares at the $\mu$ level.

**Ferrite.** `cargo test -p ferrite-transport -- geometric_mix soft_moment mu_of_xi`: 2 passed. The
Python extension `_pyrite_ferrite` is not built in this environment, so the CPU↔Ferrite bitwise test
(`tests/montecarlo/transport/test_ferrite_cone_split.py`) was skipped.

**CPU anchors.** `pyrite-dev test tests/montecarlo/collisions/test_elsepa_elastic.py
tests/montecarlo/collisions/test_mixed_elastic.py tests/montecarlo/transport/test_ferrite_cone_split.py`:
95 passed, 11 skipped (CUDA- and Ferrite-gated), 2 slow skipped.

### Findings (not discrepancies)

- **CUDA (FP64 and the FP32 tail twin) was checked by source inspection only.**
  - The merged body is the same as the former study arm `_elsepa_quantile_mu_geometric`.
  - The row cites FP64 CUDA paired transport (job 22214), which ran the study arm.
  - Neither the row nor the issue records a hardware run of the merged FP32 twin, or of the CUDA
    anchors listed in the row, at this revision.
  - In the twin, `mixed` is first bound to a binary32 `mu1` and may then be assigned an expression
    involving the FP64 `fraction`. cupyx.jit typing of that reassignment is only proven by a compile.
  - Recommendation: record the job ID of a hardware run of `test_elsepa_elastic.py` CUDA anchors and
    the mixed-precision tests.
- **Screened-Rutherford numbers depend on $A$.** The row's $-1.7\,\%$ / $+18\,\%$ hold at
  $A\approx10^{-3}$ (−1.0 to −4.0 % and +6.5 to +20 % over $A_0=10^{-5}$ to $10^{-1}$). The row
  should name the $A$ of its test table. It should also say "$A\propto E^{-n}$" rather than
  "$a\sim1/E$", since exactness needs only a power law.


### Commands

```text
SCRATCH=~/dev/pyrite-benches/issue-1426/validation-probes   # probe scripts, archived outside the repository
pixi run --locked python $SCRATCH/sr.py
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 pixi run --locked python $SCRATCH/soft_probe.py
pixi run --locked python $SCRATCH/conv.py Z=1 57
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 pixi run --locked python $SCRATCH/sampler_probe.py
(cd native/ferrite && cargo test -q -p ferrite-transport -- geometric_mix soft_moment mu_of_xi)
pixi run --locked pyrite-dev test tests/montecarlo/collisions/test_elsepa_elastic.py \
  tests/montecarlo/collisions/test_mixed_elastic.py tests/montecarlo/transport/test_ferrite_cone_split.py
```

(elsepa-grid-convergence)=
## Native energy-grid convergence with geometric interpolation

Six Si and W scenes spanning 0.3–3 MeV compared the native geometric sampler
with L3 linear interpolation, which uses eight times as many energy
intervals. CUDA FP64 job 22214 used 20 paired seeds with 20,000 primaries per
arm and seed. All 12 electron-score replays agreed bitwise across launch
layouts. The reduction and per-score hashes are retained in
[`checks/elsepa_interp_pair_1426_results.json`](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/58e2f99f5/checks/elsepa_interp_pair_1426_results.json).

| Observable per primary | Largest absolute mean shift vs L3 | Upper bound across the six scenes |
| --- | ---: | ---: |
| Transmission probability | 0.095 percentage points | 0.31 percentage points |
| Backscatter probability | 0.055 percentage points | 0.21 percentage points |
| Transmitted energy | 1.09 keV | 3.0 keV |
| Path length | 0.34 µm | 1.4 µm |

The bounds round up the maximum of $|\bar d| + 3.56145\,\mathrm{SE}(\bar d)$
for each observable. The critical value is from a two-sided Bonferroni
Student-$t$ interval with 19 degrees of freedom and 95% simultaneous coverage
over 24 scene–observable contrasts. The bounds use seed-to-seed variation
of mean paired differences and are measured relative to L3. The largest
standardized residuals were transmitted energy in the 1 and 3 MeV W scenes
(2.04 and 2.07 standard errors). The earlier linear sampler reached 12.5
standard errors. These results support keeping the native grid with
geometric interpolation for the four electron observables in these scenes.

## CUDA hardware checks for #1426

RTX 5080 job 22243 tested the production implementation at pinned revision
`346d7a610eae`. The elastic, mixed-elastic, precision, and cone-split kernel
modules had zero failures. The full selection gave 289 passed, 35 skipped,
and ten failures, all in `test_cone_split_option.py` with the CUDA backend
forced across the runner suite. Job 22252 reproduced the same ten failures on
the main-branch control `4c3157410258`. Job 22253 on the production revision
passed all 12 selected slow checks, including mixed-elastic CPU/CUDA parity
and CUDA cone splitting. The logs and hashes are tracked in
[issue #1426](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1426).
