# forward-cone-relative-escape

## Claim

- **ID:** `forward-cone-relative-escape`
- **Symbols:** `perf/_escape_relative.py::{_box_escape_pieces,_lagrange,_region_coordinate,_survival_nodes,_directions,_arc_geometry,_arc_survival,_basis_weights,score_escape_relative}`; reuses `perf/_source_cone.py::{_ring_azimuth,_ring_regions,_ring_nodes,_ring_basis_weights}` (`forward-cone-relative-source`)
- **Source:** `forward-cone-relative-source` (electron-frame cone integral of the BremsLib DDCS); Beer--Lambert segment mean on affine pieces (`segment-escape-average`); EPDL total $\mu$ (`self-absorption`). No new physical law.
- **Intended quantity:** the uncollided forward-cone escape yield $D$ of one straight bremsstrahlung-emitting segment in a homogeneous box, per photon energy, for the Geant4 forward-cone benchmark harness.
- **Verifier context:** fresh context; the derivation below was written from the ledger row and the docstrings before the function bodies were read.

## Independent derivation

### Electron-frame cone integral with escape

Let the segment run from $\mathbf r_0$ to $\mathbf r_1$, length $L$, tangent $\hat{\mathbf v}$. The detector cone has axis $\hat{\mathbf n}$ and half-angle $\alpha$, and the tilt is $\beta=\arccos(\hat{\mathbf v}\cdot\hat{\mathbf n})\in[0,\pi]$. Photons are emitted uniformly along the segment with DDCS $\sigma(k,\theta)=d^2\sigma/dk\,d\Omega$ depending only on the angle $\theta$ to $\hat{\mathbf v}$. A photon emitted at $\mathbf r(s)$ in direction $\hat{\boldsymbol\Omega}$ escapes uncollided with probability $e^{-\mu(k)\ell(\mathbf r(s),\hat{\boldsymbol\Omega})}$, where $\ell$ is the distance to the box exit. Averaging over the segment (`segment-escape-average`) defines

$$
\bar S(\hat{\boldsymbol\Omega},k)=\frac1L\int_0^L e^{-\mu(k)\,\ell(\mathbf r(s),\hat{\boldsymbol\Omega})}\,ds ,
$$

and the per-segment cone yield (the factor $n_ZL$ and the photon-energy bin integral are those of `forward-cone-relative-source`) is

$$
D(k)=\int_{\text{cone}}\sigma(k,\theta)\,\bar S(\hat{\boldsymbol\Omega},k)\,d\Omega ,
\qquad
C(k)=\int_{\text{cone}}\sigma(k,\theta)\,d\Omega .
$$

Electron-frame coordinates: put $\hat{\mathbf e}_1=(\hat{\mathbf n}-\cos\beta\,\hat{\mathbf v})/\sin\beta$ (the in-plane direction toward the axis) and $\hat{\mathbf e}_2=\hat{\mathbf v}\times\hat{\mathbf e}_1$. Then

$$
\hat{\boldsymbol\Omega}(\theta,\phi)=\cos\theta\,\hat{\mathbf v}+\sin\theta\,(\cos\phi\,\hat{\mathbf e}_1+\sin\phi\,\hat{\mathbf e}_2),
\qquad
\hat{\boldsymbol\Omega}\cdot\hat{\mathbf n}=\cos\beta\cos\theta+\sin\beta\sin\theta\cos\phi .
$$

The cone condition $\hat{\boldsymbol\Omega}\cdot\hat{\mathbf n}\ge\cos\alpha$ is $\cos\phi\ge c(\theta)$ with $c=(\cos\alpha-\cos\beta\cos\theta)/(\sin\beta\sin\theta)$. Because only $\cos\phi$ enters, the accepted arc is $\lvert\phi\rvert\le\phi_0(\theta)=\arccos\operatorname{clip}(c,-1,1)$, symmetric about $\phi=0$ (the $\hat{\mathbf v}$--$\hat{\mathbf n}$ plane, on the axis side), with width $\Delta\phi=2\phi_0$. $\bar S$ itself is not symmetric in $\phi$ (the box breaks the symmetry), so the whole arc must be sampled.

Writing $d\Omega=\sin\theta\,d\theta\,d\phi$,

$$
D(k)=\int_0^\pi\sin\theta\,\Delta\phi(\theta)\,\sigma(k,\theta)\,\bar S_{\rm arc}(\theta,k)\,d\theta,
\qquad
\bar S_{\rm arc}(\theta,k)=\frac{1}{\Delta\phi}\int_{-\phi_0}^{\phi_0}\bar S(\hat{\boldsymbol\Omega}(\theta,\phi),k)\,d\phi .
$$

### Ring regions

$c(\theta)=1$ at $\theta=\lvert\beta-\alpha\rvert$ and $c=-1$ at $\theta=\pi-\lvert\pi-\beta-\alpha\rvert$ (the forward and backward tangencies). Hence:

- $0\le\theta<\lvert\beta-\alpha\rvert$: full ring ($\Delta\phi=2\pi$) if $\beta<\alpha$, empty if $\beta>\alpha$;
- between the tangencies: cut ring, $0<\Delta\phi<2\pi$, with $\Delta\phi\propto\sqrt{\theta-\theta_t}$ at each tangency $\theta_t$;
- $\pi-\lvert\pi-\beta-\alpha\rvert<\theta\le\pi$: full ring if $\beta+\alpha>\pi$, empty otherwise.

These are exactly the three regions of `forward-cone-relative-source`; empty regions carry zero measure.

### Survival interpolation and product integration

On each region $[\theta_a,\theta_b]$ choose a coordinate $x(\theta)\in[-1,1]$ and interpolate $\bar S_{\rm arc}(\theta)\approx\sum_{m=1}^{M}\ell_m(x(\theta))\,\bar S_{\rm arc}(\theta_m)$ with $\ell_m$ the Lagrange basis on the $M$ Gauss--Legendre nodes $x_m$ and $\theta_m=x^{-1}(x_m)$. Then

$$
D(k)\approx\sum_{\text{regions}}\sum_m G_m(k)\,\bar S_{\rm arc}(\theta_m,k),
\qquad
G_m(k)=\int_{\theta_a}^{\theta_b}\sin\theta\,\Delta\phi(\theta)\,\sigma(k,\theta)\,\ell_m(x(\theta))\,d\theta .
$$

With $\sigma=\sum_a\sigma_a h_a(\theta)$ (hat functions on the DDCS knots), $G_m=\sum_a\sigma_a W_{am}$ with $W_{am}=\int\sin\theta\,\Delta\phi\,h_a\,\ell_m\,d\theta$, a purely geometric weight. "Exact" here means that the piecewise-linear DDCS enters without further approximation; $W_{am}$ itself is evaluated by the Gauss panels of `forward-cone-relative-source` (split at knots and tangencies, cosine substitution on cut panels), so its error is that panel rule's error on the smooth integrand $\sin\theta\,\Delta\phi\,h_a\,\ell_m$.

**Partition of unity.** $\sum_m\ell_m(x)\equiv1$ for any node set, so with $\bar S\equiv1$ (i.e. $\mu=0$) $\sum_mG_m=\int\sin\theta\,\Delta\phi\,\sigma\,d\theta=C$ identically, provided $W_{am}$ uses the same panels, nodes and weights as the C route. The residual is rounding only.

**Cut-ring coordinate.** With $u=(\theta-\theta_a)/(\theta_b-\theta_a)$ set $u=(1-\cos\psi)/2$, $\psi\in[0,\pi]$; then $\psi=\arccos(1-2u)$ and

$$
x=\frac{2\psi}{\pi}-1=\frac{2}{\pi}\arccos(1-2u)-1 ,
$$

which is the ledger's map: $x$ is linear in the cosine-substitution angle $\psi$. The nodes are $\theta_m=\theta_a+(\theta_b-\theta_a)\,\bigl(1-\cos(\tfrac{\pi}{2}(x_m+1))\bigr)/2$, clustered at both tangencies. Consistency requires only that $\ell_m$ in $G_m$ be evaluated at $x(\theta)$ computed with this same map at every panel node, and that $\theta_m$ be its inverse at $x_m$. Near a tangency $\psi\propto\sqrt{\theta-\theta_t}$; a panel adjacent to the tangency uses its own substitution $\theta-\theta_t\propto\psi'^2$, so $\psi$ is analytic in $\psi'$ and $\ell_m(x(\theta))$ stays smooth in the panel variable. (Smoothness of the target: near a tangency the arc mean of a smooth even-in-$\phi$ expansion is a series in $\phi_0^2$, and $\phi_0^2$ is analytic in $\theta-\theta_t$, so $\bar S_{\rm arc}$ is smooth in $\theta$ and hence in $\psi$; the coordinate changes node placement but not the convergence class.)

### Arc means

On a cut ring, $\bar S_{\rm arc}=\frac{1}{2\phi_0}\int_{-\phi_0}^{\phi_0}\bar S\,d\phi\approx\sum_j\tfrac{w_j}{2}\,\bar S(\theta,\phi_0t_j)$ with Gauss--Legendre $(t_j,w_j)$ on $[-1,1]$ (weights summing to 1). On a full ring, $\bar S$ is $2\pi$-periodic in $\phi$, and $N$ uniform nodes with weights $1/N$ are the periodic trapezoid rule (exponentially convergent for analytic integrands, algebraic when face switches make $\bar S$ only piecewise smooth). The azimuth origin on full rings is immaterial to the limit.

### Per-direction box escape pieces

For an axis-aligned box $[\mathbf a,\mathbf b]$ and direction $\hat{\boldsymbol\Omega}$, the exit distance from interior $\mathbf r$ is $\ell(\mathbf r)=\min_{j:\Omega_j\ne0}d_j(\mathbf r)$ with $d_j=(b_j-r_j)/\Omega_j$ for $\Omega_j>0$ and $(a_j-r_j)/\Omega_j$ for $\Omega_j<0$ (infinite extents of a slab simply drop those faces). Along $\mathbf r(s)=\mathbf r_0+s(\mathbf r_1-\mathbf r_0)$, $s\in[0,1]$, each $d_j$ is affine in $s$, so $\ell$ is the concave minimum of affine functions; it is affine between the values $s^\ast$ where two face distances are equal and the argmin changes. Cutting at all $s^\ast\in(0,1)$ gives pieces with fractions $f_p=s_{p+1}-s_p$, $\sum_pf_p=1$. On each piece the endpoint paths follow from the quarter samples, $\ell_a=\tfrac32\ell(\tfrac14)-\tfrac12\ell(\tfrac34)$ and $\ell_b=\tfrac32\ell(\tfrac34)-\tfrac12\ell(\tfrac14)$ (exact for affine $\ell$, and one-sided at faces), and

$$
\bar S(\hat{\boldsymbol\Omega},k)=\sum_pf_p\,e^{-\mu\min(\ell_a,\ell_b)}\,\frac{1-e^{-\mu\lvert\ell_b-\ell_a\rvert}}{\mu\lvert\ell_b-\ell_a\rvert},
$$

which is `segment-escape-average` restricted to one homogeneous layer. Cutting at every pairwise equality (not only the true argmin switches) is harmless: extra cuts leave the piecewise integral exact.

### Units

$\mu$ [length$^{-1}$] times $\ell$ [same length] is dimensionless; $\bar S$, $\bar S_{\rm arc}$ and $\ell_m$ are dimensionless, so $G_m$ and $D$ carry the units of $C$ (cross section per energy, per $n_ZL$ factor). The only unit hazard is the length unit pairing of $\mu$ and $\ell$ (cm$^{-1}$ vs Å).

### Limits

- $\mu=0$: $\bar S=1$, $D=C$ exactly (partition of unity).
- One direction per row: $\bar S$ reduces to the production `segment_escape_paths` mean for that direction.
- $M\to\infty$ and azimuth nodes $\to\infty$: converges to the exact cone integral, algebraically where face switches put kinks in $\bar S_{\rm arc}(\theta)$.
- $\alpha=\pi$: one full ring region over $[0,\pi]$; $D=\int\sigma\bar S\,d\Omega$ over the sphere.

## Comparison with the implementation

Read after the derivation above, on branch `issue-1664-forward-cone-scoring` (head `5db9232fc` plus the uncommitted working-tree edits of `_escape_relative.py` and `_source_cone.py` present on 2026-12-04).

| Derivation element | Implementation | Result |
|---|---|---|
| Frame $\hat{\mathbf e}_1=(\hat{\mathbf n}-\cos\beta\,\hat{\mathbf v})/\sin\beta$, $\hat{\mathbf e}_2=\hat{\mathbf v}\times\hat{\mathbf e}_1$, $\phi=0$ toward the axis | `_directions`: `across = axis - cos_tilt*tangent`, `e2 = cross(tangent, e1)`; arbitrary perpendicular fallback when $\sin\beta<10^{-12}$ (cut region then has zero width) | matches |
| Regions and $\Delta\phi=2\arccos\operatorname{clip}(c)$ | reused `_ring_regions`, `_ring_azimuth` (`forward-cone-relative-source`) | matches |
| Cut-ring nodes $\theta_m=\theta_a+(\theta_b-\theta_a)(1-\cos\tfrac{\pi}{2}(x_m+1))/2$ | `_survival_nodes`, partial branch | matches |
| Cut-ring coordinate $x=\tfrac{2}{\pi}\arccos(1-2u)-1$, the exact inverse of the node map | `_region_coordinate`, partial branch | matches; nodes and basis evaluation use the same map |
| Full-ring coordinate $x=2u-1$, nodes $\theta_a+(\theta_b-\theta_a)(x_m+1)/2$ | `_region_coordinate`, `_survival_nodes` full branch | matches |
| Cut-arc mean $\sum_j\tfrac{w_j}{2}\bar S(\theta,\phi_0t_j)$ | `phi = 0.5*arc*x`, `weight = 0.5*w` | matches ($\tfrac12\Delta\phi=\phi_0$) |
| Full-ring mean, periodic trapezoid | $N=2M$ nodes at $\phi_j=2\pi(j+\tfrac12)/N$, weights $1/N$ | matches |
| $W_{am}=\int\sin\theta\,\Delta\phi\,h_a\,\ell_m\,d\theta$ on the C panels | `_basis_weights`: `_ring_nodes` measure times `_lagrange(unit, x(t))`, split onto knots by `alpha` exactly as `_ring_basis_weights` | matches; $\sum_mW_{am}$ equals the C weights to rounding |
| $D=\sum_mG_m\bar S_{\rm arc}(\theta_m)$ with $G_m$ from the DDCS state | `score_escape_relative`: one `_integrated_bremslib_segment_state` per basis column, `evaluate_bremslib` times `survival[:, m]`; dielectric factor and $n_ZL\cdot10^{16}$ as in C | matches |
| Box pieces: cuts at all pairwise face-distance equalities, quarter-sample extrapolation, $f_p$ | `_box_escape_pieces`: `_cut_at_zero` on the three face pairs, `first_prism_exit` at $\tfrac14,\tfrac34$, `1.5*q - 0.5*tq`, clipped at 0; slab (no width/height) gets the single piece $[0,1]$ | matches `segment-escape-average` |
| Segment endpoints | $\mathbf r_{\rm mid}\mp\tfrac{L}{2}\hat{\mathbf v}$ of the same row whose $L$ enters $n_ZL$ | consistent |
| Units | $\mu$ from `_mu_total_inv_ang` [Å$^{-1}$], paths [Å] | dimensionless $\tau$; matches |

Remarks (not discrepancies):

- The cut set contains every pairwise face equality, not only true argmin switches; extra cuts are harmless, and at most three cuts give the four pieces of `_MAX_PIECES`.
- `_box_escape_pieces` treats $\lvert\Omega_j\rvert\le10^{-12}$ as a non-nominating axis for cuts while `first_prism_exit` uses an exact zero test; this only affects cut placement for near-grazing directions, and the path values come from `first_prism_exit` itself.
- "Exact" DDCS integration means the piecewise-linear DDCS enters the weights without further approximation. The weights themselves carry the C route's Gauss panel error on $\sin\theta\,\Delta\phi\,h_a\,\ell_m$; angular order 8 versus 16 changed $D$ by at most $10^{-7}$ relative in the probes below.
- The azimuth rules are tied to `order` ($M$ Gauss nodes on cut arcs, $2M$ on full rings), so `order` controls both the polar interpolation and the azimuth quadrature. Both converge only algebraically when a face switch crosses a ring.

## Numerical comparison

Independent oracle (verifier scratch `scratch/fcre/oracle.py`, `scratch/fcre/probe2.py`; not committed): synthetic piecewise-linear forward-peaked DDCS on 21 non-uniform knots, box $20000\times15000\times10000$ Å, $\mu\in\{0,2\times10^{-5},10^{-4},4\times10^{-4}\}$ Å$^{-1}$ (optical depths up to about 4). The oracle integrates in the cone-axis frame (Gauss in $\cos\chi$, uniform in azimuth about $\hat{\mathbf n}$, $800\times1600$ directions; self-convergence against $400\times800$ at $\le1.6\times10^{-6}$), with its own ray-box exit distance and exact piecewise Beer--Lambert segment mean. Only the code's `_basis_weights`, `_arc_geometry`, `_arc_survival` and `_ring_basis_weights` are called from the implementation.

1. **Box pieces.** 13,355 random segments and directions (a quarter starting on the entrance face $z=0$): code pieces plus `mean_transmission` versus the oracle's exact segment mean, max absolute difference $3.8\times10^{-14}$, up to 4 pieces per row. Slab geometry versus the closed-form slab mean: $5.3\times10^{-16}$.
2. **Transparent limit.** $\lvert D-C\rvert/C\le7\times10^{-16}$ and $\lvert\sum_mW_{am}-W^{(C)}_a\rvert/\max W^{(C)}\le7\times10^{-16}$ in every case and order. $C$ itself agrees with the lab-frame oracle to $\le2\times10^{-7}$ (angular order 8) or $\le2\times10^{-9}$ (order 16).
3. **Arc means.** At order 6 every code survival direction lies inside the cone, and the code arc mean agrees with a 40,000-point azimuth integration at the same $\theta_m$ to $\le10^{-14}$ on smooth full rings and $4\times10^{-6}$ to $2\times10^{-3}$ where face switches cross the ring (algebraic quadrature error, decreasing with order).
4. **Convergence of $D$** (relative to oracle, worst over the three absorbing $\mu$, angular order 16):

| Case ($\beta$, $\alpha$) | order 4 | order 8 | order 16 | order 32 | order 48 |
|---|---|---|---|---|---|
| forward full + cut ($21.9^\circ$, $34.4^\circ$) | $1.3\times10^{-3}$ | $6.7\times10^{-5}$ | $1.3\times10^{-6}$ | | |
| cut only ($81.5^\circ$, $25.8^\circ$) | $6.2\times10^{-3}$ | $2.6\times10^{-5}$ | $2.8\times10^{-6}$ | | |
| cut + backward full ($143.6^\circ$, $40.1^\circ$) | $2.1\times10^{-2}$ | $6.1\times10^{-4}$ | $3.9\times10^{-5}$ | $4.5\times10^{-6}$ | $3.5\times10^{-7}$ |
| wide cone, many face switches ($125.0^\circ$, $68.8^\circ$) | $5.8\times10^{-2}$ | $3.9\times10^{-3}$ | $3.3\times10^{-4}$ | $2.1\times10^{-4}$ | $7.8\times10^{-5}$ |

The error falls toward zero with `order` in every case, with no plateau that would indicate a systematic factor. Convergence is fast where survival is smooth over the cone and algebraic and non-monotone (sign changes between orders 16, 24 and 32) where face switches put kinks in $\bar S$, as the ledger's assumptions state.

## Adjudication

The implementation matches the independent derivation term by term: electron-frame cone integral with segment-mean survival, three-region split, Gauss arc means on symmetric cut arcs and uniform means on full rings, Lagrange interpolation with the cut-ring coordinate being the exact inverse of the cosine node map, product weights on the C panels, partition of unity giving $D=C$ at $\mu=0$, and box escape pieces identical to `segment-escape-average` for one homogeneous layer. No divergent factor, sign, unit or convention was found. The independent brute-force oracle converges to the code's result as `order` grows, algebraically when face switches cross the cone.

**Verdict:** `rederived` (fresh context, 2026-12-04). Not `signed-off`; that transition is reserved for a human.

## Changes after verification

Implementer note, 2026-12-04; not part of the fresh-context verification above, whose implementation comparison describes the earlier CPU code.

- `score_escape_relative` now runs on CPU or FP64 CUDA through `_relative_tiles`, `_accumulate_relative_tile` and `_relative_yield`. Adjacent bins share packed photon tiles (`_relative_photon_packets`).
- Ring regions with zero width for every row of a tile are dropped from the survival directions and the angular basis.
- `_arc_survival` sums padded exit pieces (`_stage_arc_geometry`) in place of the scatter-add, and one segment state per element holds all active basis columns.
- The photon tile shrinks when one row would exceed the cell budget.

The equation is intended to be unchanged. The rewritten comparison rows have not been rechecked in a fresh context.
