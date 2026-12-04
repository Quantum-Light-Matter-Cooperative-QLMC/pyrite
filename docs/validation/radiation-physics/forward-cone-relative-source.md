# `forward-cone-relative-source`

## Scope and independence

Validation: `forward-cone-relative-source`. Fresh-context verification on 2026-12-04 (issue #1664). The expressions below were derived from the ledger row, the docstrings and the signatures of `perf/_source_cone.py::{_ring_azimuth,_ring_regions,_ring_nodes,_ring_basis_weights,score_source_cone}` before the function bodies were read. The upstream DDCS evaluator (`bremslib-angular-model`, already `rederived`) is taken as given. This checks the electron-frame geometry, the angular contraction, the units and the bin rule of a benchmark-only C source route. It does not establish experimental accuracy and does not grant human `signed-off` status.

## Quantity

A straight transport segment of length $L$ with unit tangent $\hat{\mathbf v}$ and incident energy $T$ moves through atoms of element $Z$ at number density $n_Z$. The expected number of bremsstrahlung photons it emits into the lab cone

$$
\mathcal C=\{\hat{\mathbf u}:\hat{\mathbf u}\cdot\hat{\mathbf n}\ge\cos\alpha\},\qquad 0\le\alpha\le\pi,
$$

with energies in bin $b$ is the track-length estimate

$$
C_b=\sum_Z n_Z L\int_{\text{bin }b}dk\int_{\mathcal C}\frac{d^2\sigma_Z}{dk\,d\Omega}\big(T,k,\theta(\hat{\mathbf u})\big)\,d\Omega,
\qquad \cos\theta=\hat{\mathbf u}\cdot\hat{\mathbf v}.
$$

For an unpolarized beam on an unoriented atom the DDCS depends only on the emission angle $\theta$ from $\hat{\mathbf v}$. This makes the electron frame natural.

## Independent derivation

### Accepted azimuth of a ring

Let $\beta=\arccos(\hat{\mathbf v}\cdot\hat{\mathbf n})$ be the tilt. Choose $\hat{\mathbf e}_1\perp\hat{\mathbf v}$ in the plane of $\hat{\mathbf v}$ and $\hat{\mathbf n}$, so that $\hat{\mathbf n}=\cos\beta\,\hat{\mathbf v}+\sin\beta\,\hat{\mathbf e}_1$, and complete the basis with $\hat{\mathbf e}_2=\hat{\mathbf v}\times\hat{\mathbf e}_1$. A direction at polar angle $\theta$ and azimuth $\phi$ about $\hat{\mathbf v}$ is

$$
\hat{\mathbf u}=\cos\theta\,\hat{\mathbf v}+\sin\theta(\cos\phi\,\hat{\mathbf e}_1+\sin\phi\,\hat{\mathbf e}_2),
\qquad
\hat{\mathbf u}\cdot\hat{\mathbf n}=\cos\beta\cos\theta+\sin\beta\sin\theta\cos\phi.
$$

For $\sin\beta\sin\theta>0$ the cone condition is $\cos\phi\ge c(\theta)$ with

$$
c(\theta)=\frac{\cos\alpha-\cos\beta\cos\theta}{\sin\beta\sin\theta}.
$$

The set of accepted $\phi\in(-\pi,\pi]$ is the symmetric arc $|\phi|\le\arccos c$, so

$$
\boxed{\Delta\phi(\theta)=2\arccos\big(\operatorname{clip}(c(\theta),-1,1)\big)}
$$

The value is $2\pi$ for $c\le-1$ (the whole ring is inside) and $0$ for $c\ge1$ (the whole ring is outside). When $\sin\beta\sin\theta=0$ the ring is a point or $\hat{\mathbf n}$ lies on the axis $\pm\hat{\mathbf v}$, and the condition reduces to $\cos\beta\cos\theta\ge\cos\alpha$. The width is then $2\pi$ if $\cos\alpha-\cos\beta\cos\theta\le0$ and $0$ otherwise.

### Tangencies and ring regions

The ring at $\theta$ spans lab angles from $\hat{\mathbf n}$ in $[\,|\theta-\beta|,\ \min(\theta+\beta,\,2\pi-\theta-\beta)\,]$. Hence:

- the ring is empty iff $|\theta-\beta|\ge\alpha$;
- the ring is full iff $\theta+\beta\le\alpha$ (needs $\beta<\alpha$) or $2\pi-\theta-\beta\le\alpha$ (needs $\beta+\alpha>\pi$).

With $\theta\in[0,\pi]$ this gives three regions separated by the two tangencies

$$
\theta_-=|\beta-\alpha|,\qquad \theta_+=\min(\beta+\alpha,\,2\pi-\beta-\alpha)=\pi-|\pi-\beta-\alpha|.
$$

| region | $\theta$ range | $\Delta\phi$ |
|---|---|---|
| forward | $[0,\theta_-]$ | $2\pi$ if $\beta<\alpha$, otherwise $0$ (empty) |
| cut | $[\theta_-,\theta_+]$ | $2\arccos c(\theta)$ |
| backward | $[\theta_+,\pi]$ | $2\pi$ if $\beta+\alpha>\pi$, otherwise $0$ (empty) |

The ordering $0\le\theta_-\le\theta_+\le\pi$ always holds: $|\beta-\alpha|\le\beta+\alpha$, and $|\beta-\alpha|\le2\pi-\beta-\alpha$ is equivalent to $\max(\beta,\alpha)\le\pi$.

### Contraction against the piecewise-linear DDCS

With $d\Omega=\sin\theta\,d\theta\,d\phi$ about $\hat{\mathbf v}$ and a DDCS independent of $\phi$,

$$
\int_{\mathcal C}\sigma(\theta)\,d\Omega=\int_0^\pi\sigma(\theta)\,\Delta\phi(\theta)\sin\theta\,d\theta.
$$

The staged table interpolates the DDCS linearly in $\theta$ between knots $\theta_0=0<\dots<\theta_{N-1}=\pi$: $\sigma(\theta)=\sum_a\sigma_a h_a(\theta)$, with $h_a$ the hat functions. Because the incident-energy ($\ln T$) and reduced-energy ($k/T$) interpolations are linear in the node values, the angular contraction commutes with them. Therefore

$$
\int_{\mathcal C}\sigma\,d\Omega=\sum_a w_a\sigma_a,\qquad
w_a=\int_0^\pi h_a(\theta)\,\Delta\phi(\theta)\sin\theta\,d\theta,
$$

which is exact for the table's interpolant. Within the knot panel $[\theta_a,\theta_{a+1}]$ with $t=(\theta-\theta_a)/(\theta_{a+1}-\theta_a)$, the hats are $h_a=1-t$ and $h_{a+1}=t$.

### Quadrature of the weights

The integrand of $w_a$ has kinks at every knot (from $h_a$) and at $\theta_\pm$ (region changes), so panels must be split at all of them. On full panels the integrand $h_a\sin\theta$ is analytic, and Gauss–Legendre converges exponentially. On cut panels, near a tangency $\theta_t$, $c(\theta)\to\pm1$ linearly, and

$$
\arccos(1-\epsilon)\simeq\sqrt{2\epsilon},\qquad \arccos(-1+\epsilon)\simeq\pi-\sqrt{2\epsilon}.
$$

The width $\Delta\phi$ therefore has a $\sqrt{|\theta-\theta_t|}$ endpoint singularity. Plain Gauss–Legendre converges only algebraically there. The substitution

$$
\theta=a+\frac{h}{2}(1-\cos s),\quad s\in[0,\pi],\qquad d\theta=\frac{h}{2}\sin s\,ds,
$$

on a panel $[a,a+h]$ gives $\theta-a=h\sin^2(s/2)$ and $a+h-\theta=h\cos^2(s/2)$. Each square root then becomes a smooth $\sin(s/2)$ or $\cos(s/2)$, and the integrand is smooth in $s$. Mapping $s=\tfrac{\pi}{2}(x+1)$ with $x\in[-1,1]$ gives the Gauss weight factor $\tfrac{\pi h}{4}\sin s$. A panel that ends at a knot rather than a tangency is also smooth under the map, so applying it to every cut panel is harmless. The case $\beta\to0$ is a narrow cut region of width $2\beta$ with square roots at both ends. The map handles both ends.

### Units and bins

The DDCS evaluated with the knot weights $w_a$ (in sr) is $d\sigma/dk$ restricted to the cone, in cm$^2$/eV. $n_Z$ in Å$^{-3}$ times $L$ in Å is a column density in Å$^{-2}$, and $1\,\text{Å}^{-2}=10^{16}\,\text{cm}^{-2}$. The product $10^{16}n_ZL\,(d\sigma/dk)$ is photons per eV per segment. A positive-weight energy rule $\{k_q,\omega_q\}$ (eV) over the bin gives counts $\sum_q\omega_q(\cdot)$ and energy $\sum_q\omega_qk_q(\cdot)$. The rule covers the bin clipped to $[\max(k_{\rm low},k_{\rm floor}),\min(k_{\rm high},T_0)]$ and split at absorption edges. Ter-Mikaelian suppression depends only on $(T,k)$, so it may multiply after the angular contraction.

### Limiting cases (derived)

- $\alpha=\pi$: $\cos\alpha=-1$ and $-1-\cos\beta\cos\theta+\sin\beta\sin\theta=-1-\cos(\beta+\theta)\le0$, so $c\le-1$ and $\Delta\phi=2\pi$ everywhere. Then $\theta_-=\theta_+=\pi-\beta$ and both full regions tile $[0,\pi]$, so $\sum_aw_a\sigma_a=2\pi\int\sigma\sin\theta\,d\theta=d\sigma/dk$.
- Isotropic $\sigma$: $\sum_aw_a=\Omega_{\rm cone}=2\pi(1-\cos\alpha)$ for every $\beta$, because the map $\hat{\mathbf u}\mapsto(\theta,\phi)$ is a measure-preserving rotation.
- $\beta=0$: $\theta_-=\theta_+=\alpha$, giving full rings for $\theta<\alpha$ and nothing beyond.
- $\beta=\pi$: $\theta_-=\theta_+=\pi-\alpha$, giving full backward rings only.
- $\beta+\alpha>\pi$: a full backward cap $[2\pi-\beta-\alpha,\pi]$ appears.

## Comparison with the implementation

| derived | code | result |
|---|---|---|
| $\Delta\phi=2\arccos\operatorname{clip}(c,-1,1)$ | `_ring_azimuth`: `offset/span`, clip, `2 arccos` | match |
| degenerate $\sin\beta\sin\theta=0$: $2\pi$ iff $\cos\alpha-\cos\beta\cos\theta\le0$ | `np.divide(..., out=where(offset<=0, -inf, inf), where=span>0)` | match |
| $\theta_-=\lvert\beta-\alpha\rvert$, $\theta_+=\pi-\lvert\pi-\beta-\alpha\rvert$ | `near`, `far` | match |
| forward full to $\theta_-$ iff $\beta<\alpha$ | `full_stop = where(tilt < half_angle, near, 0)` | match |
| backward full from $\theta_+$ iff $\beta+\alpha>\pi$ | `full_start = where(tilt + half_angle > pi, far, pi)` | match |
| panels split at knots and tangencies | regions clipped per knot panel `[left, right]` | match |
| cut map $\theta=a+\tfrac h2(1-\cos s)$, Jacobian $\tfrac{\pi h}{4}\sin s$ | `phase=(xi+1)π/2`, `t=a+width(0.5-0.5cos phase)`, `jacobian=width·π/4·sin phase` | match |
| full panels: linear map, Jacobian $h/2$, $\Delta\phi=2\pi$ | `0.5*width`, `azimuth = 2π` | match |
| $h_a=1-t$, $h_{a+1}=t$ | `alpha=(t-left)/(right-left)`; `out[:, :-1] += (1-alpha)·m`, `out[:, 1:] += alpha·m` | match |
| contraction before $\ln T$ / $k/T$ interpolation | `_integrated_bremslib_segment_state`: `einsum("ra,rak->rk", w, ddcs[row])`, same for `row+1` | match (linear) |
| $10^{16}n_ZL$ | `density * length[tile] * 1e16` | match |
| counts $\sum\omega_q$, energy $\sum\omega_qk_q$ | `cells @ quadrature`, `cells @ (nodes*quadrature)` | match |
| suppression after contraction | `cells *= dielectric_scoring_factor(T, nodes, plasma)` | match ($\theta$-independent factor) |
| bin clip and edge split | `detector_scoring._spectral_rules`, `band_panels`, `band_rule` | match |

The row bookkeeping is consistent: `ids` is the full `elec_id` array indexed by the global row `source = rows[tile]`, while `length` and `energy` are already row-subset arrays indexed by `tile`. The tilt uses `v_hat · axis`, and `detector_axis` returns a unit vector. The BremsLib angular grid spans exactly $0$ to $180^\circ$ (`_bremslib_table.py` refuses anything else), so clipping the regions to the knot range loses no solid angle.

## Numerical verification

Scripts are in `scratch/fcrs/` (ignored), run with `pixi run --locked python`.

**Electron-frame weights against independent references** (`verify.py`). The test uses 25 knots on $[0,\pi]$ (BremsLib-like forward clustering plus 5 random interior knots) and random knot values. The first reference is an adaptive `scipy.integrate.quad` of $\sin\theta\,\Delta\phi\,\sigma$, using an independently coded $\Delta\phi$ and breakpoints at all knots and tangencies. The second is a 1500×1500 lab-frame quadrature about $\hat{\mathbf n}$ (Gauss in $\cos\psi$, midpoint in azimuth), with $\theta=\arccos(\hat{\mathbf u}\cdot\hat{\mathbf v})$:

| $\beta$ | $\alpha$ | lab vs adaptive | order 4 | order 8 | order 16 | isotropic $\Omega$ (o16) |
|---|---|---|---|---|---|---|
| 0 | 0.3 | 3.8e-7 | 1.1e-15 | 1.2e-15 | 1.4e-15 | 2.2e-15 |
| 1e-9 | 0.3 | 3.8e-7 | 2.2e-15 | 2.3e-15 | 2.6e-15 | 2.2e-15 |
| 1e-4 | 0.3 | 3.4e-8 | 7.2e-9 | 5.6e-16 | 3.3e-16 | 4.4e-16 |
| 0.2 | 0.5 | 1.2e-6 | 1.1e-4 | 2.3e-9 | 2.6e-15 | 3.3e-15 |
| 0.5 | 0.2 | 6.4e-10 | 4.6e-4 | 3.5e-9 | 3.8e-15 | 7.8e-15 |
| 0.4 | 0.4 | 2.9e-6 | 1.3e-4 | 1.5e-7 | 1.0e-11 | 2.3e-11 |
| 2.5 | 1.2 | 3.7e-8 | 6.5e-5 | 1.8e-9 | 6.7e-16 | 3.3e-15 |
| 1.0 | 2.5 | 1.4e-6 | 1.0e-4 | 1.7e-9 | 2.2e-16 | 2.2e-16 |
| 2.9 | 0.4 | 1.3e-8 | 3.8e-4 | 2.3e-8 | 4.2e-15 | 4.2e-15 |
| $\pi-10^{-6}$ | 0.3 | 5.5e-8 | 5.2e-11 | 6.7e-16 | 2.2e-16 | 4.4e-16 |
| $\pi$ | 0.3 | 5.5e-8 | 5.5e-14 | 3.3e-16 | 0 | 1.2e-15 |
| 1.7 | $\pi$ | 4.1e-7 | 4.0e-12 | 2.2e-16 | 2.2e-16 | 0 |
| 2.0 | 1e-3 | 5.6e-11 | 1.1e-3 | 1.1e-10 | 3.2e-12 | 6.0e-11 |
| $\pi/2$ | $\pi/2$ | 3.8e-7 | 2.6e-5 | 9.9e-10 | 6.7e-16 | 6.7e-16 |
| 3.0 | 3.0 | 1.6e-8 | 4.5e-6 | 7.6e-11 | 1.1e-16 | 1.1e-16 |

The table lists relative errors. The "lab vs adaptive" column checks the two independent references against each other, and its scatter is the lab grid's own discretization. The cases cover $\beta<\alpha$, $\beta>\alpha$, $\beta=\alpha$, $\beta+\alpha>\pi$, $\beta\approx0$, $\beta\approx\pi$ and $\alpha=\pi$. Over 300 random $(\beta,\alpha)$ the largest relative error is $1.0\times10^{-6}$ at order 8 and $6.5\times10^{-10}$ at order 16. For $\alpha=\pi$ at order 4 and $\beta\in\{0,0.8,2.2,\pi\}$, $\sum_aw_a\sigma_a$ equals the closed-form `solid_angle_integral` $d\sigma/dk$ to $4\times10^{-12}$. For $\beta=0$, $\alpha=0.3$, only knots up to the first knot at or above $0.3$ receive weight.

**End-to-end units and bins** (`e2e.py`). One Si row ($n=0.05$ Å$^{-3}$, $L=7$ Å, $T=105$ keV, $\beta=0.9$, $\alpha=35^\circ$, synthetic test table, two bins) was scored by `score_source_cone` at angular order 12. The independent reference is $10^{16}nL\sum_q\omega_q\sum_d\Delta\Omega_d\,\sigma(k_q,\theta_d)$ on a 400×400 lab-frame grid with the upstream point evaluator (`bremslib_segment_state(..., cos_theta)`, `evaluate_bremslib`). Counts and energies agree to $9.6\times10^{-8}$ in both bins. That is the lab grid's angular error, the same in every bin.

The ledgered anchors pass (7 selected tests in `tests/performance/test_detector_scoring.py`).

## Findings

- No divergent factor, sign, unit or convention.
- The ledger says "exactly": the azimuth and the DDCS contraction are exact for the table interpolant, but the knot weights $w_a$ are Gauss quadratures. They converge spectrally on full panels and, through the cosine map, on cut panels. On single synthetic rows the worst order-4 error was $1.1\times10^{-3}$ (at $\alpha=10^{-3}$) and the typical error was $10^{-4}$. The capture-level order-4 convergence in the Notes is an aggregate over 189,421 rows, not a per-row bound.
- Minor robustness gap (no effect on the benchmark use): `replay_cone_spectrum` does not check $0\le\alpha\le\pi$. A half angle above $180^\circ$ would give inverted regions.
- This file is not yet listed in the `radiation-physics/index.md` toctree. The task owner should add it, because the verifier may write only this file.
