# absorption-pruning-escape-bound

## Claim

- **ID:** `absorption-pruning-escape-bound`
- **Symbols:** `montecarlo/spectrum/_escape_pruning.py::{piece_keep,prune_brem_pieces,brem_admission_refusal,brem_admission_scope}`; `_absorption_pruning.py::AbsorptionPruning`; `montecarlo/runner/absorption_pruning.py::final_continuum_pruning`
- **Consumers:** the final continuum call of the live case driver (`montecarlo/runner/case_driver.py::_spectrum_case_impl`), the streamed block scorer (`montecarlo/runner/streamed_scoring.py::BlockSpectrumScorer._add`) and brem repair/recompute (`montecarlo/runner/emission.py::_brem_for_case`). The scorer is `montecarlo/spectrum/brem.py::mc_brem_spectrum` through `_brem_block_setup.py::staged_escape_rows`.
- **Source:** Beer--Lambert escape (`self-absorption`) on the affine escape pieces of `segment-escape-average`; no new physical law
- **Intended quantity:** a one-sided absolute bound on the continuum yield that opt-in absorption pruning omits, at every scored photon node

## Derivation

The continuum track-length estimator at photon node $E_k$ is a sum over escape pieces $p$ (segment pieces on which the escape optical depth is affine, `segment-escape-average`):

```{math}
:label: eq-pruning-yield

Y(E_k)=\sum_p S_p(E_k)\,T_p(E_k),
\qquad
T_p(E)=\frac{1}{s_b-s_a}\int_{s_a}^{s_b}e^{-\tau_p(E,s)}\,ds,
\qquad
\tau_p(E,s)=\sum_i\mu_i(E)\,\ell_{p,i}(s).
```

$S_p(E_k)\ge0$ is the piece's **unattenuated** source: density, piece length, the BremsLib DDCS toward $\hat{\mathbf n}$ and the energy normalization. It stays nonnegative under the multiplicative dielectric suppression factor in $[0,1]$ and under the lattice-share correction, whose DDCS is clamped at zero (`brem_lattice_share.py`).

**Block-minimum attenuation.** Let $\mathcal B$ be the photon nodes scored in one call: one photon block of at most 512 nodes (`_absorption_pruning.PHOTON_BLOCK`, part of the `bremslib-final-continuum-pruning-v1` contract), or a smaller memory-budget block. A whole-grid minimum would reach the near-transparent high-energy nodes and drop nothing; production job 16785 measured exactly that before the block was fixed. Define $m_i=\min_{E_k\in\mathcal B}\mu_i(E_k)$ per layer $i$, taken over the tabulated nodes themselves. Because $\ell_{p,i}(s)\ge0$ and $\mu_i(E_k)\ge m_i$,

```{math}
:label: eq-pruning-depth-lower

\tau_p(E_k,s)\ge\sum_i m_i\,\ell_{p,i}(s)\equiv\underline\tau_p(s)
\quad\text{for every } E_k\in\mathcal B .
```

$\underline\tau_p$ is affine in $s$ on the piece, so its minimum is at an endpoint: $\underline\tau_p\ge\min(\underline\tau_p(s_a),\underline\tau_p(s_b))\equiv\lambda_p$. Hence $T_p(E_k)\le e^{-\lambda_p}$ at every node of the block. No monotonicity of $\mu$ in $E$ is used, so absorption edges between or at nodes are covered: the minimum is over the nodes actually scored.

**Pruning rule.** `piece_keep` drops piece $p$ only when $\lambda_p>-\ln\epsilon\,(1+10^{-5})+10^{-8}$, so a dropped piece has $T_p(E_k)<\epsilon$ at every node of the block. Pieces with non-finite or negative path lengths, and calls with non-finite or negative $\mu$, are all kept.

**Bound.** The omitted yield is $\Delta Y(E_k)=\sum_{p\in\text{dropped}}S_p(E_k)T_p(E_k)$, so

```{math}
:label: eq-pruning-bound

0\le\Delta Y(E_k)\le\epsilon\sum_{p\in\text{dropped}}S_p(E_k).
```

The error is one-sided: pruning can only lower the continuum. For any nonnegative weight $w_k$ (an energy band, the quadrature weights), $0\le\sum_k w_k\Delta Y(E_k)\le\epsilon\sum_k w_k\sum_{p\in\text{dropped}}S_p(E_k)$. The right-hand side is the omitted **unattenuated** source. It is not the escaping spectrum, so this is not a relative or per-energy bound on $Y$.

**Admission.** Workload admission (`brem_admission_refusal`) is decided once per top-level continuum call, independently of $\epsilon$. A refused call (non-CuPy backend, non-FP64 precision, a non-BremsLib model, or fewer than $10^6$ row-node cells) scores the analog estimator and omits nothing. Admission changes execution, never the bound. Because a memory-budget block below 512 nodes tightens the minimum, the dropped set, and so the pruned output, can depend on the realized photon blocking; every realization obeys {eq}`eq-pruning-bound`.

## Audit certificates (#1570)

The bound {eq}`eq-pruning-bound` is valid but loose: qualification measured $\epsilon\sum S_p$ at $10^3$–$10^4$ times the observed omission, because thick targets drop far more unattenuated source than they let escape. Two sharper certificates follow from the same derivation. Both are audit quantities, not production pruning rules.

**Depth-weighted certificate.** The derivation already gives $T_p(E_k)\le e^{-\lambda_p}$ per node of the piece's photon block, not just $<\epsilon$. Hence, at every node $E_k$ of block $\mathcal B$,

```{math}
:label: eq-pruning-depth-certificate

0\le\Delta Y(E_k)\le W(E_k)\equiv\sum_{p\in\text{dropped}(\mathcal B)}S_p(E_k)\,e^{-\lambda_{p,\mathcal B}}\le\epsilon\sum_{p\in\text{dropped}(\mathcal B)}S_p(E_k).
```

$\lambda_{p,\mathcal B}$ belongs to the block in which $p$ was dropped. $W$ is evaluated by rescoring the dropped pieces at zero escape path with their fraction scaled by $e^{-\lambda_{p,\mathcal B}}$ (`checks/absorption_pruning_budget_1570.py`). That costs about one analog score (0.71–1.12× in jobs 16913/16914), so it serves audits, not acceleration.

**Table-cell envelope.** For the atomic BremsLib DDCS route, the unattenuated piece source factorizes as $S_p(E_k)=\sum_{e}w_{p,e}\,\sigma_e(T_p,\theta_p,E_k)$. Here $w_{p,e}\ge0$ is the element row weight (number density, path, piece fraction, electron-band weight), and

$$
\sigma_e(T,\theta,k)=\frac{4\pi\,10^{-27}Z_e^2}{k}\,F(T,k)\,\tilde\sigma_e(T,\theta,k/T)\,\mathbb 1[0<k\le T],
\qquad 0\le F\le1,
$$

where $F$ is the Ter-Mikaelian factor (or 1). The scaled DDCS $\tilde\sigma_e$ is a convex combination of staged node values $v_e[r,a,j]$:

- linear in $\ln T$ between incident rows $r$ and $r+1$, with fraction clipped to $[0,1]$ (`_incident_bracket`);
- linear in $\theta$ between angle cells $a$ and $a+1$, weight clipped to $[0,1]$ (`_angular_brackets`);
- linear in $x=k/T$ between nodes $j$ and $j+1$, with $j=L(x)$ the monotone bracket index (`searchsorted(inner, x, side="right")`), fraction clipped and the top node held up to $x=1$ (`_along_reduced_energy`).

Group the dropped pieces of block $\mathcal B$ into cells $c=(r,a)$, and let $T^-_c\le T_p\le T^+_c$ bound the incident energies of the cell's pieces. For $k$ in the block, $x_p=k/T_p\in[k/T^+_c,\,k/T^-_c]$. Since $L$ is monotone, every bracket used lies in $J_c(k)=[L(k/T^+_c),\,L(k/T^-_c)+1]$, so

```{math}
:label: eq-pruning-cell-envelope

\tilde\sigma_e(T_p,\theta_p,x_p)\le\bar v_{e,c}(k)\equiv\max_{r'\in\{r,r+1\},\,a'\in\{a,a+1\},\,j\in J_c(k)}v_e[r',a',j],
```

with the held top node included when $J_c(k)$ reaches it. Combining with {eq}`eq-pruning-depth-certificate`,

```{math}
:label: eq-pruning-cell-certificate

\Delta Y(E_k)\le W(E_k)\le\sum_c\mathbb 1[k\le T^+_c]\sum_e\frac{4\pi\,10^{-27}Z_e^2}{k}\,\bar v_{e,c}(k)\sum_{p\in c}w_{p,e}\,e^{-\lambda_{p,\mathcal B}}.
```

The inner sum is one pass over the dropped pieces. The certificate then costs $O(\text{cells}\times\text{elements}\times\text{nodes}\times|J_c|)$ instead of $O(\text{pieces}\times\text{nodes})$.

**Assumptions specific to the envelope:**

- node values $v_e\ge0$ (as the escape bound already requires), so the maximum also bounds every convex combination;
- the cell bounds $T^\pm_c$ are taken from the pieces themselves, not the row grid, so out-of-grid clipping of $\ln T$ cannot place a piece outside its cell's $x$ range;
- each piece's emission angle lies in its cell, as clipping guarantees.

Routes whose source is not this factorized atomic DDCS are outside the envelope and need $W$ or the ledger bound. That covers lattice-share corrections, coupled soft–hard continua, and the EEDL or Bethe–Heitler fallbacks. Implementing and costing the envelope is open in #1570.

## Limits and checks

- **Units:** $\mu$ [Å$^{-1}$] × $\ell$ [Å] gives dimensionless $\lambda_p$; $\epsilon$ is a dimensionless transmission.
- **$\epsilon\to0$:** $-\ln\epsilon\to\infty$; nothing is dropped and the analog estimator is recovered.
- **$\mu\to0$ in any node:** $m_i\to0$ for that layer; with one layer $\lambda_p=0$ and every piece is kept.
- **Single layer:** $\lambda_p=m\,\min(\ell_a,\ell_b)$, the scalar branch of `_piece_depth_lower`.
- **Sign:** $\Delta Y\ge0$, so the pruned continuum never exceeds the analog one at any node.

## Assumptions and scope

- Escape pieces are affine in optical depth (`segment-escape-average` cut set, including layered stacks, finite boxes and grooves); photons travel straight without re-entry or build-up.
- The source of each piece is nonnegative and additive across pieces and histories.
- Attenuation is evaluated at the same nodes the call scores; the block minimum is per layer.
- Coverage of BremsLib tables and of the dielectric incident-energy range is staged on **all** pieces before pruning, so opaque pieces cannot hide missing data.
- **Out of scope:** coherent and temporal line fields, flight-grouped reductions, channeling zones and photon transport (refused by `AbsorptionPruning.validate_case` or never in the scope); per-history band-weighted continuum scoring used by adaptive monitors (bypassed); CXR line and characteristic pruning (implemented as experimental qualification scopes only, not in this production claim).

## Evidence

- `tests/montecarlo/spectrum/test_escape_pruning.py` and `test_escape_pruning_dielectric.py` pin `piece_keep`, the dielectric route and workload admission.
- `tests/montecarlo/spectrum/test_absorption_pruning_policy.py` pins the bound {eq}`eq-pruning-bound` against unpruned scoring, the public record, case validation and the production scope wiring.
- Retained GPU qualification (#1568): `docs/validation/check-records/absorption-pruning-1568.json` and the admission requalification (CUDA 16726, ROCm 16727) at threshold $10^{-8}$ show peak-normalized errors at most $4.96\times10^{-9}$ where admitted.

## Independent verification (2026-12-01)

Fresh-context verifier. The derivation below was written from the ledger row, Beer--Lambert and the `segment-escape-average` piece model before the implementation body was read.

### Independent derivation

Let piece $p$ span $s\in[0,1]$, with a nonnegative affine path $\ell_{p,i}(s)=(1-s)\,a_{p,i}+s\,b_{p,i}$ through absorber layer $i$, and let $\mathcal B=\{E_k\}$ be the photon nodes of one scoring call. The scorer's escape optical depth at node $E_k$ is $\tau_p(E_k,s)=\sum_i\mu_i(E_k)\,\ell_{p,i}(s)$, and the piece contributes $S_p(E_k)\,\bar T_p(E_k)$ with $\bar T_p=\int_0^1e^{-\tau_p}\,ds$.

1. With $m_i=\min_{k}\mu_i(E_k)$ and $\ell_{p,i}\ge0$, the inequality $\tau_p(E_k,s)\ge\sum_i m_i\ell_{p,i}(s)$ holds termwise. A per-layer minimum is required. Taking $\min_k\sum_i\mu_i(E_k)\ell_{p,i}$ would be tighter but depends on the piece; the per-layer form needs no monotonicity of $\mu$ in $E$.
2. $\sum_i m_i\ell_{p,i}(s)$ is affine in $s$, so its minimum on $[0,1]$ is $\lambda_p=\min\left(\sum_i m_ia_{p,i},\sum_i m_ib_{p,i}\right)$.
3. Therefore $0\le\bar T_p(E_k)\le e^{-\lambda_p}$ for every $E_k\in\mathcal B$, and $\lambda_p>-\ln\epsilon$ gives $\bar T_p(E_k)<\epsilon$.
4. For $S_p(E_k)\ge0$, the omitted yield $\Delta Y(E_k)=\sum_{p\,\text{dropped}}S_p\bar T_p$ satisfies $0\le\Delta Y(E_k)\le\epsilon\sum_{p\,\text{dropped}}S_p(E_k)$.

Three requirements follow: (i) $\mu_i(E_k)$ must be exactly the per-layer, per-node coefficient the scorer applies, with the minimum taken over exactly the nodes that call scores; (ii) every multiplicative source factor must be nonnegative; (iii) a non-finite or negative $\mu$ or path invalidates step 1, so such pieces must be kept.

### Comparison with the implementation

| Item | Independent | Code | Result |
|---|---|---|---|
| lower depth | $\min(a\cdot m,\,b\cdot m)$, $m_i=\min_k\mu_i(E_k)$ | `piece_keep`: `xp.min(mu, axis=1)`, `_piece_depth_lower` (`start @ minimum`, `end @ minimum`; scalar branch for one layer) | matches |
| drop rule | $\lambda_p>-\ln\epsilon$ | keep iff `lower <= limit * 1.00001 + 1e-8` | matches, conservative: dropped $\bar T\le\epsilon^{1+10^{-5}}e^{-10^{-8}}<\epsilon$ |
| invalid inputs | keep | non-2-D, empty, non-finite or negative $\mu$ keeps all; non-finite or negative path, or non-finite `lower`, keeps the row | matches |
| $\mu$ identity | scorer's per-node, per-layer $\mu$ | `prune_brem_pieces` stacks `layer_mu` else `mu[None, :]`; the portable scorer (`mu[None,:] if layers is None else stack(layer_mu)`), FP64 fused `_score` (`mu[None,:] if not layer_mu else stack(layer_mu)`) and the JIT path use the same arrays, from `_mu_total_inv_ang` on the call's `E_grid` | matches |
| node set | nodes of the call | a photon block re-enters `mc_brem_spectrum` with its sub-grid and recomputes `mu` on it, so the minimum is per block; admission is decided once at the top level (`_ADMITTED`) | matches |
| path identity | scorer's endpoints | the same `path_start`/`path_end` from `segment_escape_paths` (groove and layered stacks included) feed both `piece_keep` and `mean_transmission`/`_layer_depth` | matches |
| source sign | $S_p\ge0$ | BremsLib DDCS: clipped linear interpolation (convex) of staged nodes; dielectric factor $k^2/(k^2+(\gamma E_p)^2)\in(0,1]$; lattice-share tables clamped (`_finish_table`) and isotropic share clamped (`without_isotropic_share`); Bethe--Heitler fallback positive (log argument $>1$, Elwert ratio $>0$); piece `fraction` $\ge0$; channeling flux weights unreachable (`validate_case` refuses channeling) | matches; see the caveat below |
| sign of error | $\Delta Y\ge0$ | the pruned subset of nonnegative terms | matches |

**Caveat (not a discrepancy).** The loader (`_bremslib_table.py::prepare_bremslib_table`) rejects negative **SDCS** but does not check DDCS angular nodes for negativity. Nonnegativity of the raw staged DDCS is therefore an empirical property of the installed release, not an enforced invariant. A scan of every installed table (H, B, C, N, O, Al, Si, Ti, Fe, Ni, Cu, Ge, Mo, Ta, W, Pt, Au, Pb) found no negative node; the minimum staged DDCS was $2.2\times10^{-12}$ mb/sr (H). The ledger assumption should name it.

**Scope.** `final_continuum_pruning` wraps only the final `continuum.evaluate(..., "brem_wide")` calls in `case_driver._spectrum_case_impl`, `BlockSpectrumScorer._add` (both branches) and `_brem_for_case`, after transport. No production code nests `suspend_escape_pruning`, so exclusion relies on placement. Adaptive monitors (`adaptive.py`, `adaptive_batch_means.py`), grid certification (`energy_grid/convergence_case.py`, which calls `_brem_wide_from_segments` directly), reflection and fiber selection (`SelectionContinuum`), diffracted brem, Kossel, lines and characteristic are all outside every scoped call. Per-history band scoring bypasses pruning (`electron_band_weights`). Coupled radiative cases are in scope: `mc_coupled_brem_spectrum` drops the `radiative` record (`_uncoupled_view`) and scores through `mc_brem_spectrum` with BremsLib and the transport dielectric plasma energy, so they are pruned and recorded like uncoupled cases (CPU probe: one `prune_brem_pieces` call per layer view; production admission refuses on the host and records `brem:unadmitted_backend`). The interpolation of `brem_wide` onto the line grid uses nonnegative weights and carries the bound.

**Precision and admission.** Production sets `admission=True`. `brem_admission_refusal` admits only CuPy FP64 BremsLib with at least $10^6$ row-node cells; a refusal suspends the policy, so the analog estimator runs. The margin of $10^{-5}$ relative plus $10^{-8}$ absolute in optical depth (about $1.8\times10^{-4}$ at $\epsilon=10^{-8}$) exceeds the summation-order difference between the pruning and scoring depth sums in FP64 by many orders of magnitude, and in FP32 qualification runs as well.

### Independent numerical check

The script (verifier scratch, not committed) uses no implementation helper for the reference values:

- **Random pieces:** 1200 cases, 1–5 layers, 1–40 nodes, with non-monotone $\mu$ carrying random edge jumps, at $\epsilon\in\{10^{-1},10^{-3},10^{-8},10^{-12}\}$. $\bar T$ is computed by 256-point Gauss--Legendre quadrature over the affine depth, with exponential random sources. 30105 of 480000 pieces were dropped. All satisfied $0\le\Delta Y\le\epsilon\sum S_{\rm dropped}$ at every node, and the largest dropped $\bar T/\epsilon$ was $0.981$.
- **Threshold boundary:** at $\epsilon=10^{-3}$ and $10^{-8}$, depths of exactly $-\ln\epsilon$, $-\ln\epsilon(1+5\times10^{-6})$ and just below the cut are kept; just above it they are dropped with $\bar T/\epsilon=0.99993$ and $0.99982$. A zero-$\mu$ node in a single layer keeps every piece.
- **Invalid inputs:** NaN, negative and infinite $\mu$; NaN, negative ($-10^{-12}$) and infinite paths; empty and 1-D $\mu$ are all retained.
- **End to end:** `mc_brem_spectrum` (CPU, Bethe--Heitler, policy without admission) on a 2000 Å W film over Cu, with 400 oblique segments, at $30^\circ$ exit, on a grid crossing the Cu K and W L edges. The kept count matches an analytic escape-path prediction: 187 of 400 at $\epsilon=10^{-3}$ and 397 at $10^{-6}$. The deficit stays within $[-2\times10^{-28},\,0.15\,\epsilon S_{\rm dropped}]$ and $[0,\,0.89\,\epsilon S_{\rm dropped}]$ respectively. With `photon_block=3`, per-block dropped sets give at most $0.15\,\epsilon S_{\rm dropped}$, and the deficit exceeds $\epsilon$ times the analog peak ($1.2\times10^{-3}$), as the non-relative bound permits.
- **Anchors:** `test_absorption_pruning_policy.py` and `test_escape_pruning.py` pass (36 tests).

### Verdict

`rederived`. The implementation matches the independent derivation; no factor, sign, unit or convention diverges. The non-blocking caveat is that the nonnegativity of raw BremsLib DDCS is assumed, not enforced; it holds for the installed release.
