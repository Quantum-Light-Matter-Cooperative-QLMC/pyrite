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

**Block-minimum attenuation.** Let $\mathcal B$ be the photon nodes scored in one call (the whole grid under admission, or one photon block). Define $m_i=\min_{E_k\in\mathcal B}\mu_i(E_k)$ per layer $i$, taken over the tabulated nodes themselves. Because $\ell_{p,i}(s)\ge0$ and $\mu_i(E_k)\ge m_i$,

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

**Admission.** Workload admission (`brem_admission_refusal`) is decided once per top-level continuum call, independently of $\epsilon$. A refused call (non-CuPy backend, non-FP64 precision, a non-BremsLib model, or fewer than $10^6$ row-node cells) scores the analog estimator and omits nothing. Admission changes execution, never the bound.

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
