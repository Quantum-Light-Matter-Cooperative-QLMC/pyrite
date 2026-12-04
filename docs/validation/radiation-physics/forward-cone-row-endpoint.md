# `forward-cone-row-endpoint`

## Scope and independence

Validation: `forward-cone-row-endpoint`. Fresh-context verification on 2026-12-04 (issue #1664) at commit `a4761b026`. The test-only commit `583077aa3` on top of it does not change the implementation. The expressions below were derived from the ledger row and from the signatures and docstrings of `perf/_endpoint_rule.py::{endpoint_panels,row_endpoint_rule,shared_bin_mask,add_endpoint_moments}`, `perf/_source_cone.py::_source_endpoint_moments`, `perf/_escape_relative.py::_relative_endpoint` and `perf/detector_scoring.py::{_spectral_bands,replay_cone_spectrum}`. The function bodies were read afterwards. The rows `forward-cone-relative-source`, `forward-cone-relative-escape` and `bremslib-angular-model` are taken as given. The claim introduces no new physical law. It changes only the photon-energy quadrature and the routing of each row's endpoint-bin moments. This verification does not establish experimental accuracy and does not grant human `signed-off` status.

## Quantity

For a row with kinetic energy $T$, column density $n_ZL$ and electron-frame angular contraction $\sigma^{\rm cone}_Z(T,k)$ (C) or $\sum_mG_{Z,m}(k)\bar S(\theta_m,k)$ (D), the per-primary moment of output bin $b=[\ell_b,h_b]$ is

$$
M^{(p)}_{b}=\sum_{\text{rows of }p}\sum_Z n_ZL\int_{\ell'_b}^{h'_b}k^{p}\,f_Z(T,k)\,dk,
\qquad p\in\{0,1\},
$$

with $\ell'_b=\max(\ell_b,k_{\rm floor})$ and $h'_b=\min(h_b,E_0)$. The integrand has the factor $\Theta(T-k)$ from the BremsLib physical mask, $0<k/T\le1$. Therefore

$$
\int_{\ell'_b}^{h'_b}k^pf\,dk=
\begin{cases}
\text{full-band integral (no jump inside)}, & T\ge h'_b,\\[2pt]
\displaystyle\int_{\ell'_b}^{T}k^pf\,dk, & \ell'_b<T<h'_b,\\[2pt]
0, & T\le\ell'_b.
\end{cases}
$$

Only the middle case puts a jump of $f$ inside the band. A Gauss rule on a panel that contains the jump has an $O(1)$ panel error. That error does not fall as the order increases.

## Independent derivation

**Clipped composite rule.** Let the band's panels be $[a_j,b_j]$, $j=1..J$. They are contiguous from $\ell'_b$ to $h'_b$ and split at photoelectric edges, and each is at most 100 keV wide. With unit Gauss nodes $u_i=(1+x_i)/2$ and weights $v_i=w_i/2$ on $[0,1]$, define $a'_j=\min(a_j,T)$ and $b'_j=\min(b_j,T)$, and

$$
k_{ji}=a'_j+(b'_j-a'_j)u_i,\qquad q_{ji}=(b'_j-a'_j)v_i .
$$

For $\ell'_b<T<h'_b$, let $j^*$ be the panel with $a_{j^*}<T\le b_{j^*}$. Panels $j<j^*$ are unchanged. Panel $j^*$ becomes $[a_{j^*},T]$, and panels $j>j^*$ have $a'_j=b'_j=T$, which gives zero width and zero weight. The rule is therefore the composite Gauss rule on $[\ell'_b,T]$ with every edge split below $T$ kept. It is exact to degree $2n-1$ on each smooth piece, and every node satisfies $k_{ji}\le T$. Padding panels set to $a=b=h'_b$ map to $[T,T]$ and contribute nothing.

**Classification.** With ascending band lows $\ell'$, the band is $\beta=\#\{\ell'_c<T\}-1$, and the row is clipped iff $\beta\ge0$ and $T<h'_\beta$. A row with $T=\ell'_c$ belongs to band $c-1$, where $T=h'_{c-1}$, so it is not clipped. Rows in the gap between bands, below the first band or at or above the top band are also not clipped. In every unclipped case the shared rule is already exact by the case table above. A row below the floor but inside an output bin is unclipped, and the shared nodes of its bin lie above $T$, so its contribution is $0$.

**No double counting.** The shared pass multiplies row $r$'s contribution to column $c$ by $1-\delta_{c,c_r}$, where $c_r$ is the row's clipped column or $-1$. The endpoint pass adds the clipped moments at $(p_r,c_r)$ only when $c_r\ge0$. Each (row, bin) pair is therefore counted exactly once.

**D at per-row nodes.** The node grid is now per row, $k_{ri}$. Attenuation is $\mu(k_{ri})$, and every survival direction owned by row $r$ must use row $r$'s vector $\mu(k_{r\cdot})$. The angular-basis state of `_integrated_bremslib_segment_state` repeats each row $n_{\rm basis}$ times in row-major order (row, basis). The node grid must therefore be repeated with the same layout, and the Ter-Mikaelian factor must use the same $(r\cdot n_{\rm basis}+m,\,i)$ grid together with that row's $\gamma(T_r)$.

**Reduction.** On a tally `tally[moment, primary, col]`, flattened to `(2, P*C)`, the key $p\,C+c$ addresses $(p,c)$. The same key from several rows must be summed, in row order, to match the shared bins' ordered device reduction.

## Comparison with the implementation

| Item | Expected | Code | Result |
|---|---|---|---|
| Band edges | $[\max(\ell,k_{\rm floor}),\min(h,E_0)]$, split at edges, width cap | `_spectral_bands` → `band_panels` | match |
| Band lookup | strict $\ell'<T<h'$ | `searchsorted(low_eV, T, "left") - 1`, `T < high_eV[band]` | match |
| Panel map | $[\min(a,T),\min(b,T)]$, unit rule | `start = min(panel_start, T)`, `width = min(panel_stop, T) - start`, zeroed if not inside | match |
| Padding | zero width | padding at band top, so `min(top, T) = T` for both bounds | match |
| Physical mask | nodes $\le T$ | `_evaluate`: `reduced <= 1`; $T$ is the same unclamped `energy[tile]` (`_incident_bracket` does not clamp $T$) | match |
| Shared mask | $1-\delta_{c,c_r}$ | `shared_bin_mask`: `columns != col`, applied in C and D shared passes | match |
| C endpoint | $n_ZL\sum q\,\sigma^{\rm cone}$ | `_source_endpoint_moments`: `_evaluate(table, state, nodes)` with 2-D per-row nodes; weights multiplied by `column_density` | match |
| D $\mu$ broadcast | row $r$'s $\mu$ for its directions | `_arc_survival`: `mu[live]` reshaped `(n_live,1,1,E)` and broadcast to `weight.shape`; directions are `(live, m, p)` C-order, matching `owner_row = repeat(live, m*p)` | match |
| D basis layout | `repeat(nodes, n_basis, axis=0)` | `_relative_yield`; state uses `xp.repeat(T, n_basis)`, the same row-major layout | match |
| Dielectric factor | per-row grid | `dielectric_scoring_factor(..., grid)` with 2-D `photon_eV` path | match |
| Keys | $p\,C+c$ | `ids[valid] * cols + columns[valid]`; `np.unique` and `bincount` on host | match |
| Device order | row order within key | stable `argsort(inverse)`, `searchsorted` bounds, gather `valid[order]` into the full-row value array | match |

Admission: `_admit_photon_endpoint` rejects `row-clipped` unless every requested stage uses the electron-relative frame. This matches the ledger statement that "lab routes refuse the rule".

## Numerical checks

The checks use a scratch script (git-ignored `scratch/fcre_endpoint/ref.py`, run with `pixi run --locked python` on the CPU backend). The fixture is `_relative_escape_rows`: synthetic W table, six tilted rows in a finite box, three primaries with two rows each, bins $[20,50,65,72,100,120]$ keV, W K edge 69.529 keV. Settings are angular order 4, survival order 3, photon tile 5 and chunk 4, so each D row tile holds 4 rows and the per-row $\mu$ broadcast is exercised.

The independent references integrate each row over $[\ell'_b,\min(h'_b,T)]$ separately. They take the angular factor from the already-verified contractions: `_ring_basis_weights` for C, and for D `_basis_weights`, `_arc_geometry` and `_arc_survival` on the shared 1-D $\mu$ path, evaluated one photon energy at a time. Two references are used:

1. **Adaptive quadrature** (`scipy.integrate.quad`, breakpoints at the DDCS reduced-energy knots $x_iT$, at absorption edges, `epsrel=1e-13`). The maximum relative bin error over all four moments:

| Endpoints (keV) | order | row-clipped C | row-clipped D | shared C | shared D |
|---|---|---|---|---|---|
| 110, 68, 85, 72, 15, 69.9 | 3 | 2.4e-4 | 5.3e-4 | 4.2e-1 | 4.2e-1 |
| | 6 | 6.6e-6 | 1.5e-5 | 7.3e-2 | 7.3e-2 |
| | 12 | 2.2e-6 | 1.2e-5 | 7.1e-2 | 7.2e-2 |
| | 24 | 4.3e-7 | 1.8e-6 | 5.7e-2 | 5.7e-2 |
| 50, 120, 69.525, 100.0001, 20, 64 | 24 | 7.3e-7 | 2.4e-6 | 1.0 | 1.0 |
| 52, 60, 119, 66, 71, 99 (floor 55 keV) | 24 | 5.1e-7 | 3.8e-6 | 7.3e-3 | 7.5e-3 |

   The row-clipped rule converges toward the exact integral, while the shared rule stalls at the percent level. Convergence is algebraic rather than spectral, because the DDCS reduced-energy knots $x_iT$ fall inside panels. This holds equally for any $T$-independent panelling. Bins whose reference is zero (above $T$, below the floor) are exactly zero in the production output.

2. **Independent composite Gauss rule** written separately (my own panel split at the K edge and 100 keV cap on $[\ell'_b,\min(h'_b,T)]$, same order). It agrees with `replay_cone_spectrum(..., photon_endpoint="row-clipped")` to at most $4.4\times10^{-16}$ relative at orders 5 and 8 for C and D in these cases: endpoints inside bins on both sides of the K edge, on a bin edge (50, 20 keV), at the beam top (120 keV), just above a bin edge (100.0001 keV), below the floor (15 keV; 52 keV with floor 55 keV), two rows of the same primary in the same endpoint bin (110/115, 68/69, 85/90 keV), and with Ter-Mikaelian suppression on ($\hbar\omega_p=80.2$ eV, strict staging).

The ledgered CPU anchors pass (6 selected tests in `tests/performance/test_detector_scoring.py`). The CUDA path (`_sum_prepared_bins` ordered reduction) was checked by reading the code only. It was not executed here. Its parity test, `test_relative_cone_cuda_matches_cpu_across_edge_and_endpoints[row-clipped]`, needs a CUDA host.

## Findings

- No divergent factor, sign, unit, convention or routing.
- The limiting cases hold. With $T\ge$ every band top, the result is the shared rule. The clipped rule equals a rule capped at $T$, to round-off. Edge splits below $T$ survive.
- Unclipped rows still evaluate $\mu$ and the DDCS at zero-weight placeholder nodes ($\le T$) in the endpoint pass. This is wasted work, but it does not change the result. A row whose $T$ lies below the photon-attenuation table range would make `_finite_mu_or_raise` raise on these placeholder nodes, even though their weight is zero. This cannot happen for rows above the transport cutoff in practice.

## Changes after verification

Implementer note, 2026-12-04; not part of the fresh-context verification above, which was made at `a4761b026`.

- Unclipped rows no longer park their zero-weight nodes at or below T. `row_endpoint_rule` puts them at the panel starts of a scored band, which may lie above T and are inside the photon tables, so the attenuation-range hazard noted under Findings no longer applies.
- `_admit_photon_endpoint` was replaced by `effective_photon_endpoint`. It still refuses `row-clipped` for lab routes, and an unset rule now means `row-clipped` when every requested stage is electron-relative. The default selection was not part of the verification.
- The CUDA parity test later ran in job 17441 (4 passed).
