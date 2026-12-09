# `mixed-elastic-soft-moments`

## Scope and independence

Validation: `mixed-elastic-soft-moments`. Fresh-context verification on 2026-11-05, same state as [`mixed-elastic-split`](mixed-elastic-split.md). Source: PENELOPE-2024 Eqs. 4.15–4.16 and 4.38–4.39, and the quantile law of `elsepa-elastic-sampling`. Derived before reading the implementation.

Verdict: **`rederived`**.

## Independent derivation

With $\cos\theta=1-2\mu$,

$$
1-P_1=2\mu,\qquad
1-P_2=1-\tfrac12\left[3(1-2\mu)^2-1\right]=6\mu(1-\mu).
$$

Inserting these in Eq. 4.16a with $p(\mu)$ normalized to 1 gives Eq. 4.38, including its factors 2 and 6:

$$
\frac{1}{\lambda^{(s)}_{\rm el,1}}=2\Sigma T_1,\qquad
\frac{1}{\lambda^{(s)}_{\rm el,2}}=6\Sigma(T_1-T_2),\qquad
T_n=\int_0^{\mu_c}\mu^n p(\mu)\,d\mu=\int_0^{\xi_c}\mu(\xi)^n\,d\xi .
$$

The last equality is the substitution $d\xi=p\,d\mu$. For the sampler's law at log-energy fraction $f$, with $g=1-f$ and a frozen $\xi_c$,

$$
T_1=gQ_k+fQ_{k+1},\qquad
T_2=g^2Q^{(2)}_k+2fg\,Q^{(\times)}+f^2Q^{(2)}_{k+1},\qquad
Q^{(\times)}=\int_0^{\xi_c}\mu_k\mu_{k+1}\,d\xi .
$$

The cross term is required: $\int\mu_k\mu_{k+1}\,d\xi\neq\sqrt{Q^{(2)}_kQ^{(2)}_{k+1}}$ in general, and interpolating node $T_2$ values linearly would not reproduce this law.

## Source-to-code comparison

| Item | Derivation | Code | Result |
|---|---|---|---|
| Soft rates | $2\Sigma T_1$, $6\Sigma(T_1-T_2)$ | `_mixed_soft_rates_scalar` returns `2*rate*t1`, `6*rate*(t1-t2)` | matches, [1/cm] |
| Interpolation | $g,f$ linear; $g^2,2fg,f^2$ | same function | matches |
| Column order | $Q_k,Q_{k+1},Q^{(2)}_k,Q^{(\times)},Q^{(2)}_{k+1}$ | `_panel_moments` return and table unpack | consistent |
| Compound | rates add | `_layer_soft_rates` | matches |
| Atomic-electron scaling | carried by $\Sigma$ | `rate_scales` in `pack_elsepa_tables` | matches, angular density unchanged |
| $\xi_c=0$ | zero moments | early return | matches |

### Quadrature

`_panel_moments` uses 6-point Gauss–Legendre on the union of both rows' CDF knots. An independent exact polynomial integration of $\int_0^{\mu_c}\mu^np\,d\mu$ on each piecewise-linear node density, across all 42 elements and $C_1\in\{0.01,0.05,0.2\}$, gives maximum relative errors of $1.1\times10^{-9}$ on $Q$ and $1.7\times10^{-9}$ on $Q^{(2)}$. This is far below the $\sigma_l/\sigma$ table tolerance of `elsepa-elastic-sampling`. The cross term shares the same abscissae and was checked by the existing dense-quantile test.

### Positivity

On the released tables $T_2/T_1\le0.0103$ (H, $C_1=0.2$), so $T_2\le\tfrac23T_1$ holds with a wide margin and $\lambda^{-1}_{s,2}\ge\lambda^{-1}_{s,1}$ everywhere. See `mixed-elastic-hinge` for why this matters.

## Filters

Units pass: $T_n$ is dimensionless and the rate is [1/cm]. Limits pass: $\xi_c\to0$ gives zero rates, and $\mu\to0$ gives $\lambda^{-1}_{s,2}/\lambda^{-1}_{s,1}\to3$, the small-angle Eq. 4.25. Signs pass.

## Limits of this check

Reference data are the released ELSEPA tables as resolved locally. $Q^{(\times)}$ has no independent polynomial check, because $\mu_k\mu_{k+1}$ in $\xi$ is not a polynomial; it rests on the existing 2e6-point quantile test at $f=0$, $0.3$ and $1$, and the Lewis $P_2$ reference in `mixed-elastic-split` is consistent with it for the no-crossing case.

## #1426 re-verification: soft moments of the geometric quantile law (2026-12-09)

Fresh context (Claude Opus 5.5) at `9cbb52a88`, issue #1426; the verifier did not write the implementation. Verdict: `rederived`. CUDA paths were checked by reading; the CUDA hardware run of the merged kernel is recorded in the ledger row. Probe scripts and the original report are archived in `~/dev/pyrite-benches/issue-1426/validation-probes/`.


- **Claim**: `mixed-elastic-soft-moments`, at `montecarlo/transport/mixed_elastic.py::{_hermite_power_basis,_log_hermite,_panel_moments,mixed_elastic_tables,_soft_moment,_mixed_soft_rates_scalar,_layer_soft_rates}`, `_jit_mixed_device.py::_mixed_hinge_mu`, Ferrite `mixed_elastic.rs::{Tables::layer,soft_moment}`. Source: PENELOPE-2024 Eqs. 4.38–4.39 with the geometric quantile law of claim 1.
- **Filters**: units pass ($T$ is dimensionless; rates are $[\Sigma]=$ cm⁻¹); limits pass ($\xi_c=0$, nodes, constant $L$); signs/conventions pass ($1-P_2=6\mu(1-\mu)$, $T_1-T_2\ge0$).
- **Re-derivation**: `matches`. One wording correction to the stated tolerance (see below).
- **Verdict**: `rederived`.

### Independent derivation

**Rates.** Write $\mu=(1-\cos\theta)/2$. Then $1-\cos\theta=2\mu$ and
$1-P_2(\cos\theta)=\tfrac32\sin^2\theta=\tfrac32(2\mu)(2-2\mu)=6\mu(1-\mu)$. Restricting the
transport cross sections to the soft quantile interval $\xi<\xi_c$ of the law at $E$ gives

$$
\lambda_{s1}^{-1}=\Sigma\int_0^{\xi_c}2\mu\,d\xi=2\Sigma T_1,\qquad
\lambda_{s2}^{-1}=\Sigma\int_0^{\xi_c}6\mu(1-\mu)\,d\xi=6\Sigma(T_1-T_2),
$$

with $T_n(f)=\int_0^{\xi_c}\mu_f^n\,d\xi$. Element rates add, so a compound sums them per element.

**Slopes.** With $\mu_f=\mu_k e^{fL}$ and $L=\ln(\mu_{k+1}/\mu_k)$:

$$
\partial_f\mu_f=L\mu_f,\qquad \partial_f\mu_f^2=2L\mu_f^2.
$$

Hence $T_1'=\int L\mu_f$ and $T_2'=\int2L\mu_f^2$. At $f=0$ these use $\mu_k$; at $f=1$ they use
$\mu_{k+1}$. The slope of $\ln T$ is $T'/T$.

**Hermite interpolation in power basis.** On $[0,1]$, let $y_0,y_1$ be the end values and $m_0,m_1$
the end slopes. Collecting $h_{00}y_0+h_{10}m_0+h_{01}y_1+h_{11}m_1$ by powers of $f$ gives

$$
c_0=y_0,\quad c_1=m_0,\quad c_2=3(y_1-y_0)-2m_0-m_1,\quad c_3=-2(y_1-y_0)+m_0+m_1 .
$$

**Constant $L$.** Then $T_n(f)=T_n(0)e^{nfL}$, so $\ln T_n$ is linear in $f$. A cubic Hermite
interpolant reproduces any polynomial of degree at most 3, so the result is exact for all $f$.

**No soft part.** If $\xi_c=0$ then $T\equiv0$, $\ln T=-\infty$, and the slope $T'/T$ is $0/0$. It
must be special-cased. Storing $(-\infty,0,0,0)$ gives $-\infty+f\cdot0=-\infty$ for finite $f$, so
$\exp$ returns $0$ with no NaN, and $T_1-T_2=0$. If $\xi_c>0$ then $T(0),T(1)>0$, because
$Q(\xi)>0$ for $\xi>0$.

**Partition.** Hard events draw $\xi=1-h_f(1-u)\in(\xi_c,1]$, with $\xi_c=1-h_f$ and $h_f$ frozen from
the panel's lower node, through the same geometric sampler. The hard rate is $\Sigma h_f$. So
soft $\int_0^{\xi_c}$ plus hard $\int_{\xi_c}^1$ add up to the full detailed geometric law at every
$E$ in the panel.

### Source-to-code comparison

| Item | Code | Agrees |
|---|---|---|
| Power basis | `_hermite_power_basis`: `(y0, m0, 3J - 2m0 - m1, -2J + m0 + m1)` | yes |
| Log values, slopes, $-\infty$ | `_log_hermite`: `(log T0, log T1, T0'/T0, T1'/T1)`; any `T <= 0` gives `(-inf, 0, 0, 0)` | yes |
| $T$, $T'$ quadrature | `_panel_moments`: 6-point Gauss–Legendre on the union of both rows' CDF knots below $\xi_c$; `log_ratio` set to 0 where a quantile is 0 (never at interior Gauss nodes); $T_1'=\sum w\mu L$, $T_2'=\sum w\,2L\mu^2$ at each end | yes |
| Cutoff | `mixed_elastic_tables`: `xi_cut = 1 - hard_fraction[row]` (lower node); default rows `-inf` | yes |
| Evaluation | `_soft_moment`: `exp(c0 + f(c1 + f(c2 + f c3)))` at `4*row` | yes |
| Rates | `_mixed_soft_rates_scalar`: `2 rate T1`, `6 rate (T1 - T2)`; rate log-linear in `ln E`, same bracket | yes |
| Layer | `_layer_soft_rates`: sum over elements | yes |
| CUDA | `_mixed_hinge_mu`: same Horner form at `I32_SOFT_COEFFICIENTS * panel`, same rates | yes (inspected) |
| Ferrite | `soft_moment` (same Horner form), `Tables::layer` (`2 rate t1`, `6 rate (t1 - t2)`); `Tables::new` checks the coefficient column length is `4 * nodes` | yes; the Rust unit test covers `-inf` → 0 |
| Hard draw | CPU `_mixed_hard_quantile_scalar` and CUDA `R_ang = 1 - mix_hf[...] (1 - R_ang)`, then the geometric sampler | yes |

### Numeric spot check: all 55 released electron tables at $C_1=0.05$

Script: `soft_probe.py`, run in a `systemd-run` scope with `MemoryMax=8G` (about 9 s).

- I wrote my own normalization, inversion and exact piecewise-linear $\langle\mu\rangle$.
- My $h_f$ matches the code's to $10^{-12}$ relative.
- Rows with $\xi_c=0$ store $-\infty$ and evaluate to 0.
- $T_1$ and $T_2$ were evaluated at $f\in\{0,0.1,0.25,0.5,0.75,0.9,1\}$ against two references:
  1. **The same 6-point Gauss–Legendre rule as the code.** This isolates the Hermite-in-$\ln T$ error:
     at most $3.0\times10^{-11}$ ($T_1$), $3.6\times10^{-11}$ ($T_2$) and $3.0\times10^{-11}$
     ($T_1-T_2$). This reproduces the stated "≤ 4e-11".
  2. **Converged quadrature** (24-point Gauss–Legendre on knot intervals bisected once; stable to
     $10^{-15}$ under 12/24/48/96 points with 1–8 subdivisions): at most $9.3\times10^{-10}$ ($T_1$,
     $T_1-T_2$) and $3.6\times10^{-11}$ ($T_2$). The maximum is at $f=1$ on Z=1, panel 57
     (50→60 MeV, $\xi_c=1-1.7\times10^{-6}$). At a node the Hermite interpolant is exact, so this is
     the code's 6-point node quadrature error, not interpolation error.

```text
pixi run --locked python $SCRATCH/soft_probe.py
tables 55 ['Z=1', 'Z=3', 'Z=5'] [... 'silicon', 'tungsten']
max rel err T1, T2, T1-T2: [9.25e-10 3.61e-11 9.25e-10]   (vs converged quadrature)
Hermite-only (vs same GL6 rule) max rel err: [2.98e-11 3.61e-11 2.98e-11]
```

**Why the quadrature error.** On a 50 MeV forward peak the pdf spans $1.7\times10^{-3}$ to
$4.5\times10^{8}$. A panel where
the pdf collapses brings the discriminant $b^2+2\,\Delta\mu\,\Delta p\,r$ close to zero. That puts a
square-root-like corner in the quantile at a knot, and 6-point Gauss–Legendre resolves the corner only
to about $10^{-9}$.

**Assessment.** A $10^{-9}$ relative error in a soft rate is far below Monte Carlo and table
uncertainty. It is not a physics discrepancy, but the stated tolerance mixes up interpolation error and
total error.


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
