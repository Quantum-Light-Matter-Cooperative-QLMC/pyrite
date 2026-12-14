# Courant–Snyder transverse beam injection

> Ownership refresh (2026-10-20, #599): current entry points replace retired
> monolithic module paths below. Dated source excerpts, line numbers, numerical
> evidence and verdicts describe their original revision; this reference repair
> does not independently revalidate those equations or extend their evidence.

**Validation id:** `beam-phase-space-injection` **Code:** `montecarlo/transverse.py::resolve_transverse_distribution`; `::sample_transverse`; `montecarlo/transport/api.py::_simulate_trajectories`; `montecarlo/geometry.py::beam_frame_basis` **Source:** Courant & Snyder, *Ann. Phys.* **3**, 1–48 (1958); standard normalized-emittance convention (e.g. Wiedemann, *Particle Accelerator Physics*). **Status:** rederived in fresh context on 2026-08-07.

## 1. What the code claims to compute

From the ledger row and docstrings, before touching the implementation body, the intended quantity is:

- A stored policy carries **normalized** emittance `ε_n` [mm·mrad], Twiss `β_T` [m] and signed `α` per transverse plane, because geometric emittance is not invariant across the swept `energy_keV` axis.
- Per case energy, resolve the **geometric** emittance `ε_g = ε_n / (βγ)_rel`, with `(βγ)_rel = sqrt(γ_rel² − 1)`, `γ_rel = 1 + E/(m_e c²)`.
- Per-plane second moments follow Courant–Snyder: `σ_x = sqrt(ε_g β_T)`, `σ_x' = sqrt(ε_g γ_T)`, `γ_T = (1+α²)/β_T`, correlation `⟨x x'⟩ = −α ε_g`.
- Per-electron draw: `u1, u2 ~ N(0,1)` i.i.d., `x = sqrt(ε_g β_T) u1`, `x' = sqrt(ε_g/β_T)(u2 − α u1)`.
- `beam_frame_basis(beam_dir)` supplies the rotation whose transverse columns the slopes `(x', y')` are measured against, and is claimed to be exactly the identity when `beam_dir = +z`.
- Units: input emittance is mm·mrad, input `β_T` is m; internal/diagnostic units are mm·rad (emittance) and mm/rad (`β_T`), matching `beam_metrics.PlaneMetrics`.

## 2. Independent derivation

### 2.1 Normalized → geometric emittance

Liouville's theorem makes the *normalized* emittance `ε_n = β_rel γ_rel · ε_g` an adiabatic invariant under longitudinal acceleration (no space charge, no nonlinear forces — exactly the assumptions stated in the docstring). Hence

```
ε_g(E) = ε_n / (β_rel γ_rel)(E),  (β_rel γ_rel) = sqrt(γ_rel² − 1),  γ_rel = 1 + T/(m_e c²).
```

This is the textbook definition (Wiedemann §8.2 / Courant & Snyder framework extended to acceleration). At fixed `ε_n`, `ε_g` is monotonically decreasing in `(βγ)_rel`, i.e. in the inverse ratio of `βγ` between two energies — matches the stated limiting case.

### 2.2 Courant–Snyder second moments and the per-plane draw

Define the Twiss/Courant-Snyder invariant `βγ_T − α² = 1` (standard convention, `γ_T` here is the *Twiss* gamma, distinct from the relativistic `γ_rel` above — the two symbols collide notationally in the literature but not in the code, which spells them `beta_twiss`/`gamma_twiss` vs `beta_gamma`). The single-particle invariant is

```
ε_g = γ_T x² + 2 α x x' + β_T x'².
```

The Gaussian-equivalent beam matrix (second moments matched to this invariant, standard result) is

```
Σ = ε_g [[ β_T   −α  ]
         [ −α    γ_T ]]  ,  i.e.  ⟨x²⟩ = ε_g β_T,  ⟨x'²⟩ = ε_g γ_T,  ⟨x x'⟩ = −α ε_g.
```

Take `u1, u2` i.i.d. `N(0,1)` and set

```
x  = sqrt(ε_g β_T) u1
x' = sqrt(ε_g/β_T) (u2 − α u1).
```

Then, since `⟨u1²⟩ = ⟨u2²⟩ = 1` and `⟨u1 u2⟩ = 0`:

```
⟨x²⟩  = ε_g β_T ⟨u1²⟩                                   = ε_g β_T
⟨x'²⟩ = (ε_g/β_T) ⟨(u2−α u1)²⟩ = (ε_g/β_T)(1+α²)        = ε_g (1+α²)/β_T = ε_g γ_T
⟨x x'⟩ = ε_g ⟨u1(u2−α u1)⟩ = ε_g(⟨u1u2⟩ − α⟨u1²⟩)        = −α ε_g.
```

All three moments match the target `Σ` exactly (not just to leading order): this is the standard Courant–Snyder / Cholesky-style sampler, confirmed numerically below to machine-precision Monte Carlo agreement (N=2×10⁷, arbitrary `ε_g=3.7×10⁻³` mm·rad, `β_T=1.8` mm/rad, `α=−0.6`):

```
target <x^2>   = 6.660000e-3   sample = 6.664188e-3
target <x'^2>  = 2.795556e-3   sample = 2.796073e-3
target <x x'>  = 2.220000e-3   sample = 2.221557e-3
```

### 2.3 Sign convention on `α`

With `Σ_{12} = −α ε_g`, positive `α` gives negative `⟨x x'⟩` (converging, pre-waist beam — position and slope anti-correlated, shrinking spot), and negative `α` gives positive `⟨x x'⟩` (diverging, post-waist — matches the physical picture explicitly claimed in the `TransverseDistribution` docstring: "negative describes a diverging beam past its waist"). At the waist `α = 0` the correlation vanishes and `β_T = σ_x²/ε_g`, recovering a bare spot-size specification. This is the Courant & Snyder (1958) sign convention as used in, e.g., Wiedemann.

### 2.4 Units

Standard accelerator convention: normalized emittance is quoted in mm·mrad, `β_T` in m (treating the "per-radian" implicit in `β_T`'s definition as the base, undivided radian — only the emittance's angle factor is expressed in the smaller mrad). Converting to a fully internally consistent `(mm·rad, mm/rad, rad/mm)` system:

```
ε_g[mm·rad] = ε_n[mm·mrad] × 10⁻³ / (βγ)_rel        (mrad → rad, on the angle factor only)
β_T[mm/rad] = β_T[m] × 10³                          (m → mm; the radian denominator is untouched
                                                       because 1 rad is the unconverted reference angle)
```

Dimensional consistency check: `ε_g[mm·rad] × β_T[mm/rad] = mm²` ⇒ `x = sqrt(εβ)` is in mm. `ε_g[mm·rad] / β_T[mm/rad] = rad²` ⇒ `x' = sqrt(ε/β)` is in rad. `⟨x x'⟩ = ε_g α` is `mm·rad × (dimensionless) = mm·rad`, consistent with `x[mm] × x'[rad]`. All three are self-consistent and match the units `beam_metrics.PlaneMetrics` expects for a round-trip.

### 2.5 `beam_frame_basis`: slopes referred to the beam axis

The claim is that `beam_frame_basis(d)` is the shortest-arc rotation `R` taking `ẑ` to unit vector `d = (d_x, d_y, d_z)`, so that column 2 is `d` itself and columns 0/1 are an orthonormal transverse pair the slopes are measured against, with `R = I` exactly when `d = ẑ`.

Standard Rodrigues construction: rotation axis `k = (ẑ × d)/|ẑ × d| = (−d_y, d_x, 0)/s`, `s = sqrt(d_x²+d_y²) = sinθ`, angle `θ = atan2(s, d_z) = arccos(d_z)` (valid since `d_z = cosθ` for a unit vector and `θ∈[0,π]`). Rodrigues' rotation formula, `R = I + sinθ K + (1−cosθ)K²` with `K` the skew matrix of `k`, gives (by direct expansion, using `k_x²+k_y²=1`, `k_z=0`):

```
R ẑ = (sinθ k_y, −sinθ k_x, cosθ) = (d_x, d_y, d_z) = d     exactly.
```

This confirms column 2 = `beam_dir` exactly for any `d`, and, since `R` is a proper rotation (orthogonal, det = 1) by construction, columns 0/1 are an orthonormal transverse basis for any `d`. As `θ → 0` (`d → ẑ`), `s → 0` and the axis direction `k` becomes ill-defined (0/0), which is exactly why the implementation needs — and has — the explicit `sin_theta < 1e-15 → return I` branch rather than relying on floating-point continuity through that removable singularity; away from that branch the formula is the standard shortest-arc rotation used throughout rigid-body kinematics.

The per-electron direction assembly `dir ∝ x' ê1 + y' ê2 + ê3` (`ê1,ê2,ê3` = columns of `R`, i.e. `(x',y',1)` resolved in the beam frame, then renormalized) is the standard paraxial slope-to-unit-vector map (`x'≈dx/dz`, `y'≈dy/dz`), valid for the same small-angle regime the Courant–Snyder formalism itself assumes. On axis (`beam_dir=+z`, `R=I`) this reduces to `dir ∝ (x', y', 1)` directly in the lab frame, so the phase-space and legacy-spot descriptions agree axis for axis, as claimed.

### 2.6 Limiting case: `ε_n → 0`

`ε_g = 0` makes `x = 0·β_T^{1/2}·u1 = 0` and `x' = 0` **identically**, independent of the drawn `u1,u2` (exact multiplication by zero, not a cancellation of finite terms), so the sampler is bit-for-bit the collimated point source in position and direction — matches the claimed limiting case.

## 3. Diff against the implementation

Read after the derivation above (`montecarlo/transverse.py` lines 101–219; `montecarlo/geometry.py::beam_frame_basis` lines 523–545; `montecarlo/transport/api.py::_simulate_trajectories` transverse-injection block, ~lines 1500–1570):

- `_resolve_plane`: `geometric = normalized_emittance_mm_mrad * _MM_MRAD_TO_MM_RAD / beta_gamma` with `_MM_MRAD_TO_MM_RAD = 1e-3` and `beta_twiss = beta_twiss_m * _M_TO_MM_PER_RAD` with `_M_TO_MM_PER_RAD = 1e3` — matches §2.4 exactly, both factor and direction.
- `gamma_twiss = (1 + alpha_twiss**2) / beta_twiss` — matches §2.2's `γ_T = (1+α²)/β_T` exactly.
- `sigma_position_mm = sqrt(geometric*beta_twiss)`, `sigma_slope_rad = sqrt(geometric*gamma_twiss)` — matches `σ_x = sqrt(ε_gβ_T)`, `σ_x' = sqrt(ε_gγ_T)` exactly.
- `resolve_transverse_distribution`: `beta_gamma = sqrt(gamma_rel**2 - 1)`, `gamma_rel = 1 + energy_keV/_ELECTRON_REST_KEV` with `_ELECTRON_REST_KEV ≈ 510.999` keV — matches §2.1 exactly (standard relativistic identity and standard rest mass).
- `_sample_plane`: `position = sqrt(emittance*beta_twiss) * u1`, `slope = sqrt(emittance/beta_twiss) * (u2 - alpha_twiss*u1)` — matches §2.2's draw term for term, including the sign on `α` inside the slope expression (`u2 − α u1`, not `u2 + α u1`), which is what produces `⟨x x'⟩ = −α ε_g` and the sign convention checked in §2.3.
- `beam_frame_basis`: axis components passed to `_small_tilt_R` are `(-d[1]*theta/sin_theta, d[0]*theta/sin_theta)`, and `_small_tilt_R` builds the skew matrix of `(kx, ky, 0) = (dx_rad, dy_rad)/|(dx_rad,dy_rad)|` fed into `R = I + sinθ K + (1−cosθ)K²`. Substituting `dx_rad = −d_y θ/s`, `dy_rad = d_x θ/s` gives `ang = θ` and `(kx,ky) = (−d_y/s, d_x/s)`, exactly the axis derived in §2.5. The `sin_theta < 1e-15` branch returns `np.eye(3)` directly, matching the identity limit.
- `simulate_trajectories`: `dirs = x_prime[:,None]*basis[:,0] + y_prime[:,None]*basis[:,1] + beam_dir`, then row-normalized — matches §2.5's `(x',y',1)`-in-beam-frame construction exactly, including using `beam_dir` itself (not `basis[:,2]` recomputed) for the longitudinal term, which is the same vector by the §2.5 proof (`R ẑ = d`) so this is not a second, independent convention.
- Positions: `offsets = stack(x_mm*MM_TO_ANG, y_mm*MM_TO_ANG)` then `project_beam_entry` — an Å unit conversion and the (separately ledgered) `grazing-beam-projection` tilt handling, both outside this claim's scope.
- No divergence found between the independent derivation and the implementation at any of the checked terms (unit factors, `βγ` identity, Twiss algebra, correlation sign, rotation construction, direction assembly, or the `ε_n→0`/on-axis limiting cases).

## 4. Numeric spot-check

Independent NumPy Monte Carlo (N=2×10⁷, arbitrary `ε_g, β_T, α` — not values drawn from the code or its tests) reproduces the three target second moments to Monte-Carlo precision (§2.2), and `tests/montecarlo/transport/test_transverse.py` (23 parametrized cases, including `test_geometric_emittance_scales_inversely_with_beta_gamma`, `test_sampled_correlation_sign_follows_alpha`, `test_sampled_moments_round_trip_through_beam_metrics`, `test_zero_emittance_transport_converges_to_the_collimated_run`, `test_beam_frame_basis_is_identity_on_axis_and_maps_z_onto_the_beam`) all pass against the current worktree (`feature/beam-phase-space`).

## 5. Result

Independent derivation matches the implementation term for term: the `mm·mrad→mm·rad` / `m→mm/rad` unit factors, the `ε_g=ε_n/(βγ)_rel` scaling with `(βγ)_rel=sqrt(γ_rel²−1)`, the Courant–Snyder per-plane draw and its exact second moments `⟨x²⟩=ε_gβ_T`, `⟨x'²⟩=ε_g(1+α²)/β_T`, `⟨xx'⟩=−αε_g`, the signed-`α` convention, and the `beam_frame_basis` shortest-arc rotation (exact identity on-axis, exact `Rẑ=beam_dir` off-axis). No unresolved discrepancy found.

**Verdict:** `rederived`.

## 6. Counter-addressed draws (#361 re-verification, 2026-10-07)

Fresh-context check of the stream change on branch `issue-361-adaptive-electron-count` (commit `df221caf`). The Courant–Snyder sampler of §2.2 is unchanged; only the source of $u_1, u_2$ changed. The derivation below was written from `docs/computation/random-streams.md` and the ledger row before reading `montecarlo/transport/kinematics.py::counter_uniforms` / `::counter_normals`. It also serves the spot (`finite-beam-size`), energy-spread (`beam-energy-spread-injection`) and bunch (`longitudinal-bunch-sampling`) rows, which use the same construction.

### 6.1 Uniform law

Let $s$ be the 64-bit root of a child namespace (first state word of `SeedSequence(seed).spawn(n)[i]`), $\Phi_g = \texttt{0x9E3779B97F4A7C15}$, and $h$ the SplitMix64 finalizer, a bijection on $\mathbb Z_{2^{64}}$. Electron $e$ has key $k_e = h(s + \Phi_g(e+1))$, and draw $c$ is

$$
z_{e,c} = h\bigl(k_e + \Phi_g(c+1)\bigr),\qquad
m_{e,c} = \lfloor z_{e,c}/2^{12}\rfloor,\qquad
u_{e,c} = \bigl(m_{e,c} + \tfrac12\bigr)\,2^{-52}.
$$

Under the counter-mode hypothesis that $z$ is uniform on $\{0,\dots,2^{64}-1\}$, $m$ is uniform on $\{0,\dots,2^{52}-1\}$ (each value has exactly $2^{12}$ preimages). Hence $u$ is uniform on the midpoint grid $\{(2j+1)\,2^{-53}\}$:

$$
u \in \bigl[2^{-53},\,1-2^{-53}\bigr]\subset(0,1),\qquad
\mathbb E[u]=\tfrac12,\qquad
\operatorname{Var}(u)=\tfrac{1}{12}\bigl(1-2^{-104}\bigr).
$$

There is no mass at $0$ or $1$. Since $2j+1<2^{53}$, the value $u$ is an exact double. The map $j\mapsto 2^{52}-1-j$ sends $u\mapsto 1-u$, so the law is exactly symmetric about $\tfrac12$.

### 6.2 Normal law by inverse CDF

$Z=\Phi^{-1}(u)$ is exactly $\mathcal N(0,1)$ conditioned on $|Z|\le z_{\max}$, up to $2^{-52}$ grid discreteness, where

$$
z_{\max} = -\Phi^{-1}\bigl(2^{-53}\bigr) = 8.2095,\qquad
P_{\mathcal N}\bigl(|Z|>z_{\max}\bigr)=2^{-52}\approx 2.2\times10^{-16}.
$$

The symmetry of §6.1 makes $\mathbb E[Z]=0$ exactly. The truncation lowers the variance by $O(z_{\max}\,\varphi(z_{\max}))\sim10^{-14}$, which is negligible. Each normal uses one uniform, so draw $c$ of electron $e$ maps one-to-one onto $Z_{e,c}$.

### 6.3 Independence and namespaces

Distinct $(e,c)$ pairs give distinct finalizer inputs $k_e+\Phi_g(c+1)$ except with probability $O(N^2C/2^{64})$ for $N$ electrons and $C$ counters. Distinct children have independent 64-bit roots $s$. Transport keys use the run seed itself, $h(\text{seed}+\Phi_g(e+1))$, which is not a `SeedSequence` child. Any pair of streams can therefore coincide only through a 64-bit additive collision of keys, with expected count $\approx N^2(C_1+C_2)/2^{64}$. For $N=10^6$ and $C=10^3$ transport counters this is $\sim5\times10^{-5}$. Even then, the effect would be one shared uniform between unrelated electrons. The guarantee is probabilistic, not structural, and has the same class as the existing inter-electron overlap of the transport core.

### 6.4 Courant–Snyder with counter normals

$u_1=Z_{e,0}$ and $u_2=Z_{e,1}$ (x plane) and $Z_{e,2}$, $Z_{e,3}$ (y plane) are i.i.d. $\mathcal N(0,1)$ by §6.2–6.3, so §2.2 holds verbatim: $\langle x^2\rangle=\varepsilon\beta_T$, $\langle x'^2\rangle=\varepsilon\gamma_T$, $\langle xx'\rangle=-\alpha\varepsilon$, and $\langle xy\rangle=0$. Because the draw is a pure function of $(\text{seed},e,c)$, a block $[a,b)$ reproduces rows $[a,b)$ of any larger draw. The $\varepsilon_n\to0$ limit is unchanged, since offsets scale as $\sqrt{\varepsilon_n}$ for fixed draws.

### 6.5 Implementation diff

```text
x = keys + GOLDEN * (counters + 1); splitmix64 finalizer
u = ((x >> 12).astype(float64) + 0.5) * 2**-52
normals = ndtri(u)
sample_transverse: z = counter_normals(child_stream_root(seed, 5, 4), n, 4, start=start)
                   x <- z[:,0], z[:,1];  y <- z[:,2], z[:,3]
```

This matches §6.1–6.4 term for term, including the 52-bit shift, half-offset, and draw roles. `child_stream_root` is `SeedSequence(seed).spawn(n)[i].generate_state(1, uint64)[0]`, matching the documented spawn table. The docstring bound "$|z|<8.3$" is true; the exact bound is $8.2095$, as `random-streams.md` states with $\approx 8.2$.

### 6.6 Numeric evidence (independent, CPU)

- A pure-Python SplitMix64 reference written for this check, with roots taken directly from `SeedSequence`, reproduces `counter_uniforms` bit for bit for all four children (`spawn(2)[1]`, `(4)[3]`, `(5)[4]`, `(6)[5]`) at $e\in[1000,1050)$, $c<5$. The four roots are distinct from each other and from the seed.
- Uniforms, $N=2\times10^6$ per counter, $c=0..4$: minimum $8.2\times10^{-8}$ and maximum $1-4.8\times10^{-7}$, with no value at $0$ or $1$. Means are $0.49965$–$0.50020$, $12\operatorname{Var}$ is $0.99896$–$1.00041$, and KS $p$ is $0.055$–$0.999$. The maximum within-electron cross-counter $\lvert\rho\rvert$ is $1.2\times10^{-3}$, against $1/\sqrt N=7.1\times10^{-4}$ over 10 pairs. Across-electron lag correlations at lags 1, 2, 7 and 64 are all $\le 8.8\times10^{-4}$. The $32\times32$ two-dimensional $\chi^2$ test gives $p=0.26$ for $(c_0,c_1)$ and $p=0.19$ for $(e,e+1)$. The maximum $\lvert\rho\rvert$ across children for the same electron is $1.6\times10^{-3}$, over 96 pairs. The maximum $\lvert\rho\rvert$ against the main transport counter stream (`_stream_uniform_scalar`, $c<4$) is $5.5\times10^{-3}$ at $N=2\times10^5$ over 80 pairs, about $2.4\sigma$, which is consistent with the maximum of 80 draws. Exact SplitMix state collisions between child ($c<5$) and main ($c<64$) streams at $5\times10^4$ electrons: 0.
- Normals, $N=10^7$: mean $4.1\times10^{-4}$ ($1.3\sigma$), variance $0.99969$ ($0.7\sigma$), skew $1.2\times10^{-4}$, excess kurtosis $-3.6\times10^{-3}$, and KS $D=2.8\times10^{-4}$ ($p=0.41$). For $\lvert Z\rvert>2,3,4$ the ratios to the exact tail are $0.999$, $0.993\pm0.006$ and $0.954\pm0.040$. Computed $\Phi^{-1}(2^{-53})=-8.2095$, and $\Phi^{-1}(u)+\Phi^{-1}(1-u)=0$ exactly on grid points.
- Courant–Snyder at $3000$ keV, with independent targets from CODATA $m_ec^2$ ($\beta\gamma$ agrees to $1.2\times10^{-9}$). For the x plane, $(\varepsilon_n,\beta_T,\alpha)=(2.3,1.7,-0.8)$; for the y plane, $(0.9,0.4,1.3)$. At $N=5\times10^6$, the ratios $\langle x^2\rangle/\varepsilon\beta_T$, $\langle x'^2\rangle/\varepsilon\gamma_T$ and $\langle xx'\rangle/(-\alpha\varepsilon)$ are $1.00028$, $0.99960$ and $1.00006$ (x) and $1.00066$, $1.00104$ and $1.00107$ (y). The RMS-emittance ratios are $0.99987$ and $1.00047$. Inter-plane $\rho(x,y)=9.8\times10^{-5}$. For three electrons, per-electron rows equal $\sqrt{\varepsilon\beta_T}\,\Phi^{-1}(u_{e,0})$ and the matching slope formulas built from reference $u_{e,c}$ for $c=0..3$.
- Prefix stability: `sample_transverse(n=1000)` equals the first 1000 rows of `n=1700`, and `start=600, n=400` equals rows $[600,1000)$, bit for bit. `counter_normals` blocks $[0,1)$, $[1000,1777)$, $[2999,3000)$ and $[17,3000)$ equal the slice of $[0,3000)$ for every child, and fewer draws give the leading columns.
- $\varepsilon_n\to0$: the policy rejects $\varepsilon_n=0$, so the limit is approached through scaling. At $\varepsilon_n=10^{-12}$ the offsets equal $10^{-6}\times$ those at $\varepsilon_n=1$ to $2.2\times10^{-16}$ relative, for all four arrays. An unset policy draws nothing.
- Point beam against `main` (`9af246f4`): `runner._transport_case` + `_spectrum_case` for hopg, 30 keV, 30° tilt, 40+10 electrons, both spot widths `None`. All 48 segment fields and 6 spectrum arrays are bit-identical on both the `per-electron` and `lockstep` cores. The default `Sweep` carries a 1 mm FWHM spot, and with it only `initial_r_ang` and `r_mid` differ from `main`. That is the documented one-time finite-spot realization change, not the point-beam path.
- Anchors listed in the row pass, along with `tests/dev/test_validation_ledger.py`; `pyrite-dev validation-ledger --check` exits 0.

### 6.7 Result (#361)

The counter construction yields an open-interval uniform law, an exactly symmetric $\mathcal N(0,1)$ truncated only at $8.21\sigma$, and draws that are independent across counters, electrons, and children up to 64-bit collision probability. Courant–Snyder moments are reproduced, the zero-emittance and point-beam limits hold, and blocks equal slices. No discrepancy. Verdict for the stream change: `rederived`; the anchored status is supported.

## 7. Conditioning on aligned rectangular entrance acceptance (#1898)

### 7.1 Independent derivation

Take the entrance reference-plane intersection to depend only on displacements from the nominal beam axis. The rectangular acceptance is centered and aligned with the independent Gaussian position axes. Write the accepted event as $A=\{\lvert q_j\rvert\le b_j\text{ for }j=1,2\}$, where $q_j$ and $b_j$ are in the same length units. For an axis-aligned collimated tilt, a face displacement $g_j q_j$ maps the face half-width $w_j$ to $b_j=w_j/g_j$. The magnification $g_j$ is $1/\cos\theta$ on the tilted axis and $1$ on the perpendicular axis. At normal incidence both magnifications are $1$. The event depends on position alone and represents a test at one plane.

The quadratic invariant in [Courant and Snyder, Eq. (3.22)](https://www.cern.ch/ab-abp-rlc/AP-literature/Courant-Snyder-1958.pdf#page=12) completes the square as

$$
\gamma_{T,j}q_j^2+2\alpha_j q_j q'_j+\beta_{T,j}(q'_j)^2
=\frac{q_j^2}{\beta_{T,j}}
+\beta_{T,j}\left(q'_j+\frac{\alpha_j}{\beta_{T,j}}q_j\right)^2.
$$

Using the Gaussian model with this invariant divided by $2\varepsilon_{g,j}$ in the negative exponent, the two normalized coordinates are independent standard normals. Denote them by $Z_j$ for position and $R_j$ for the slope residual. The transform at nominal kinetic energy is

$$
q_j=\sigma_j Z_j,\qquad
q'_j=-\frac{\alpha_j}{\beta_{T,j}}q_j
+\sqrt{\frac{\varepsilon_{g,j}}{\beta_{T,j}}}\,R_j,\qquad
\sigma_j^2=\varepsilon_{g,j}\beta_{T,j},\qquad
\varepsilon_{g,j}=\frac{\varepsilon_{n,j}}{\beta_{\rm rel}\gamma_{\rm rel}}.
$$

Here $\beta_{T,j}$ has units of length per radian, $\varepsilon_{g,j}$ of length times radians, and $q'_j$ of radians. For an uncoupled Gaussian spot specified by its full width at half maximum, $\sigma_j=\mathrm{FWHM}_j/\sqrt{8\ln 2}$.

Let $a_j=b_j/\sigma_j>0$ and let $\Phi$ and $\phi$ denote the standard normal distribution and density. The single-axis mass is $p_j=\Phi(a_j)-\Phi(-a_j)=\operatorname{erf}(a_j/\sqrt{2})$. The two-axis mass is $p_A=p_1p_2$. For $-a_j\le z\le a_j$ the conditional cumulative distribution is $(\Phi(z)-\Phi(-a_j))/p_j$, so an independent uniform $U_j$ on the unit interval gives

$$
Z_j^A=\Phi^{-1}\!\left(\Phi(-a_j)+p_jU_j\right).
$$

With $Z_j^A$ substituted for $Z_j$ in both the position and slope, the joint conditional law factors into the two truncated position densities, the two full slope-residual densities, and the original energy measure. In particular

$$
\begin{aligned}
\mathbb E[q'_j\mid q_j,A]&=-\frac{\alpha_j}{\beta_{T,j}}q_j,\\
\operatorname{Var}(q'_j\mid q_j,A)&=\varepsilon_{g,j}/\beta_{T,j},\\
\operatorname{Cov}(q_j,q'_j\mid A)&=
-\alpha_j\varepsilon_{g,j}\left(1-\frac{2a_j\phi(a_j)}{p_j}\right).
\end{aligned}
$$

The energy remains $E_0[1+f\min(6,\max(-6,Z_E))]$ for independent standard normal $Z_E$ and fractional spread $f$. At positive $f$ it has its Gaussian density on the open interval between $E_0(1-6f)$ and $E_0(1+6f)$, with mass $\Phi(-6)$ at each endpoint. The conditioning leaves this measure, including its endpoint masses, unchanged. The zero-spread energy is the point mass at $E_0$. The source-law statement applies to the model's valid positive-energy range and preserves rejection of nonpositive drawn energies.

For an additive response $Y$ per accepted incident electron, including any subsequent transport loss, the unconditioned per-incident result is

$$
\mathbb E[\mathbf 1_A Y]=p_A\,\mathbb E[Y\mid A].
$$

Thus, for $N$ conditional histories, each history has weight $p_A/N$ in the per-incident mean. This includes an acceptance factor exactly once. A constant unit response gives $p_A$.

The mass and quantile arguments are dimensionless, and the weight carries no response units. Reflection symmetry makes both conditional means zero, while the conditional position–slope covariance has sign opposite $\alpha_j$. With $a_j\to\infty$ the unconditioned transform and unit hit mass are recovered. With $a_j\to0^+$ the position collapses to the center, the residual slope variance survives, and the hit mass vanishes as $\sqrt{2/\pi}\,a_j$ on that axis. An exactly zero-width continuous acceptance has zero mass and no conditional law specified by the event. With $\varepsilon_{n,j}\to0$ at fixed $b_j>0$ both Twiss displacements and slopes shrink to zero while that axis's hit mass tends to one.

### 7.2 Comparison with the implementation

At revision 364a26b4d, `condition_rectangular_positions` returns the product of the two error-function masses and retains the original uniform rows. `entry_position_normals` uses the equivalent centered inverse $\sqrt{2}\operatorname{erf}^{-1}[p_j(2U_j-1)]$. This form avoids cancellation around the center of the unit interval for narrow acceptance. The implementation clamps input probabilities to its open 52-bit probability range, bounds the result to the requested window for roundoff, and refuses nonpositive half-widths and masses smaller than the smallest normal floating-point number. The comparison to the continuous law is subject to those finite-precision conventions.

In `initial_beam_positions`, columns 0 and 1 supply the conditional position coordinates, and columns 2 and 3 supply the ordinary slope residuals. The same position normal enters the displacement and the signed Twiss slope term through `transverse_from_normals`. It converts mm to Å before `project_beam_entry` applies the nominal-ray projection. The Gaussian spot path uses the same position quantiles with the FWHM conversion. Column 4 supplies the energy quantile, and `initial_energies_keV` applies the existing $6\sigma$ clamp and positive-energy check. The new step is the position conditioning. The alternate uniforms exercise the existing energy law, including its endpoint masses.

In the grazing fixture, `run_replicate` uses half the full footprint width and height, the isotropic beam RMS width, and the tilt cosine on the first axis. It requires zero realized footprint misses after conditioning. For the fixed-family calculation it multiplies the mean incoherent line, characteristic, and wide bremsstrahlung spectra by the same hit mass exactly once. The identity applies to fixed additive response functions. A reflection selector fed by realized trajectories can change which response is scored, so the selector-enabled diagnostic requires separate empirical qualification. The generic private entry hook accepts caller-supplied limits. The match here requires a nominal projection with the rectangle aligned to the two independent source axes, and gives no bound on how uniform the approximation is for a slope-dependent intersection. The conditioned design metadata retains the parent Gaussian spot covariance. That covariance cannot describe the truncated spot for analytic coherent pair scoring. The optional paired-continuation diagnostic operates on the unconditioned IID arm.

### 7.3 Independent evidence and result

An unequal-width Twiss beam at 83 keV with 3.2% fractional energy spread and a 78° axis-aligned tilt gives dimensionless half-widths of 0.17265829 and 0.62498924. Independent quadrature of the standard normal density over both windows and the code each give a hit mass of 0.0641564250239. For a mixed position, slope and energy response, let $S_j=\beta_{T,j}q'_j/\sigma_j$ and $Z_{\rm c}$ be the clamped energy normal. Direct integration of $1+0.7S_2^2+0.3Z_1S_1+0.2Z_{\rm c}^2$ against the incident measure restricted to the windows gives a per-incident mean of 0.132187649297. Across four independent scrambled Sobol designs with $2^{17}$ rows each, the weighted means range from 0.132186522929 to 0.132188782634. This is a numerical cross-check at one point, with no fitted tolerance.

The 12 focused cases in `tests/montecarlo/transport/test_entry_design.py` passed, together with both explicitly selected slow block and retry cases. The focused checks cover independent Gaussian rejection for the joint source moments, integration of narrow-window quantiles, deterministic energy clamp probes on either side of the $6\sigma$ tail, and a Sobol grazing acceptance check. For the IID rejection comparison, the moment differences are bounded in units of independently estimated sampling errors. No transcribed reference data enter the model. The checks are CPU-based and give no hardware parity result.

The centered hit mass, inverse CDF, signed Twiss slope residual and per-incident normalization match the supported fixed-family additive pilot. Verdict for the conditional source extension: `rederived`.

## 8. Opt-in scrambled Sobol entrance sequence (#1898)

This section first records the claim and its implementation as written by the implementer. Sections 8.1–8.4 hold the fresh-context check.

`EntrySampling(scramble_size=P)` uses the unconditioned rows of Section 7 for every primary of a fixed-budget run. Primary $i$ reads row $i \bmod P$ of scramble $k=\lfloor i/P\rfloor$. Scramble $k$ is `make_entry_design("sobol", P, seed, k)`, seeded by `SeedSequence(seed, spawn_key=(0x189800, k))` from the case seed. Its rows are the 52-bit cell midpoints of a randomly scrambled Sobol set (SciPy linear matrix scrambling plus a random digital shift). The random digital shift makes each row marginally uniform on the $2^{52}$ midpoint cells, which is the open-interval resolution of the IID entrance. The transforms of Section 7 with unit acceptance therefore give each primary the ordinary Gaussian or Twiss position and slope law and the clamped energy measure, including its endpoint masses. For an additive per-primary response $Y_i$, each scramble mean $\bar Y_k=P^{-1}\sum_{i\in k}Y_i$ is unbiased for the per-incident mean, and independent seeds make the $\bar Y_k$ independent and identically distributed.

Rows inside one scramble are dependent, so the per-electron sample variance does not estimate the error of the run mean. With $K$ batches of whole scrambles of sizes $n_b$, the reported error is the weighted batch-means estimate $\mathrm{se}^2=\sum_b n_b(S_b-S)^2/((K-1)n)$, in which each batch mean $S_b$ averages independent scramble means. Batches hold equal numbers of scrambles when $K$ divides the scramble count, and then the estimator is the usual replicate estimate with $K-1$ degrees of freedom. Otherwise batch sizes differ by one scramble.

At this revision, `ScrambledEntrySequence.rows` concatenates the needed scrambles and slices the global range, so any block, shard, retry or resume of $[a,b)$ reads the same rows. `entry_transport_kwargs` builds the sequence from the case seed and passes it as `_entry_design`. The transport streams after entry are the case's ordinary counter-addressed streams, which are separate from the scramble seed sequences. `attach_entry_sampling` scores up to 20 contiguous whole-scramble batches of the `Ne` prefix (lines) and the `Ne_brem` prefix (continuum and characteristic lines) with the production emission adapters. Since 2026-12-14 the batches also score the diffracted bremsstrahlung added to `spec` and the Kossel term added to `spec_characteristic`, both on the `Ne_brem` prefix. The Kossel batches share the characteristic spans and add per batch. Diffracted brem adds per batch when the line and brem spans coincide (`Ne == Ne_brem`); otherwise its batch mean and standard error add to those of the line batches, and the recorded `degrees_of_freedom` becomes $\min(K,K_{\rm brem})-1$. Both diffracted terms score the unselected case, as the reported arrays do. Coherent emission is refused because its cross-electron terms are not additive per primary. Adaptive stopping is refused because its rule assumes independent per-electron values.

`tests/montecarlo/transport/test_entry_sampling.py` checks the global-row mapping against per-scramble designs, the one-point-per-stratum balance of each scramble in every coordinate, transport identity across blocks and resumes that cross scramble boundaries, and that the batch means reproduce the reported `spec`, `brem_wide` and `spec_characteristic` to rounding, including additive stand-in diffracted terms for equal and unequal line and brem populations.

### 8.1 Independent derivation (fresh context, 2026-12-10)

**Law of one row.** A scrambled Sobol point in coordinate $c$ is $x_c=(y_c\oplus\Delta_c)\,2^{-52}+2^{-53}$, where $y_c$ is the 52-digit output of the linear matrix scramble and $\Delta_c$ is the random digital shift. When the 52 bits of each $\Delta_c$ are independent fair bits, independent of the matrix scramble, then for every fixed $y$ the map $\Delta\mapsto y\oplus\Delta$ is a bijection of $\{0,\dots,2^{52}-1\}^6$. Hence each row is *jointly* uniform on the six-dimensional midpoint grid, with independent coordinates. This is stronger than marginal uniformity per coordinate. The IID entrance draws $((h\gg 12)+1/2)\,2^{-52}$, which has the same grid and the same law. Each primary's entrance six-vector therefore has the IID law exactly, apart from the pseudo-random generator. Through the unchanged inverse transforms it has the ordinary Gaussian or Courant–Snyder position and slope law of Sections 6–7, and the energy normal $Z_E=\Phi^{-1}(U_4)$ clamped to $\lvert Z_E\rvert\le 6$. The mass clamped onto each endpoint is $2^{-52}$ times the number of grid cells whose midpoint quantile lies beyond $6$, which is $\Phi(-6)\approx 9.87\times10^{-10}$ to within $2^{-52}$. The clamp is applied after the transform, so the endpoint masses do not depend on how the uniform was produced.

**Unbiased, independent scramble means.** Write the additive per-incident response of primary $i$ as $Y_i=h(U_i,W_i)$. Here $W_i$ is the transport randomness of primary $i$: counter streams keyed by the case seed and the global index $i$, whose namespaces are disjoint from the scramble seed sequences `SeedSequence(seed, spawn_key=(0x189800, k))`. Then $\mathbb E[Y_i]=\mu$, the IID per-incident mean, and $\bar Y_k=P^{-1}\sum_{i\in k}Y_i$ is unbiased. The scramble mean $\bar Y_k$ depends only on scramble $k$'s randomness and the disjoint set $\{W_i\}_{i\in k}$, so $\bar Y_0,\bar Y_1,\dots$ are i.i.d. with some variance $\sigma_P^2$. Within one scramble the rows are dependent; for example, a $(0,m,1)$ stratification fixes each one-dimensional projection to one point per stratum.

**Batch-means error with unequal batches.** Let batch $b$ hold $m_b$ whole scrambles, so $n_b=m_bP$, $M=\sum_b m_b$, $n=MP$, and let $S_b$ be the batch's per-incident mean. Then $\operatorname{Var}S_b=\sigma_P^2/m_b$, and the pooled mean $S=\sum_b n_bS_b/n$ is the plain mean of all $n$ primaries, with $\operatorname{Var}S=\sigma_P^2/M$. With weights $w_b=m_b$, which are proportional to $1/\operatorname{Var}S_b$,

$$
\mathbb E\Bigl[\sum_b m_b(S_b-S)^2\Bigr]
=\sum_b m_b\operatorname{Var}S_b-M\operatorname{Var}S
=(K-1)\,\sigma_P^2 .
$$

Therefore

$$
\widehat{\mathrm{se}}^2=\frac{\sum_b n_b(S_b-S)^2}{(K-1)\,n}
=\frac{\sum_b m_b(S_b-S)^2}{(K-1)\,M},\qquad
\mathbb E\bigl[\widehat{\mathrm{se}}^2\bigr]=\frac{\sigma_P^2}{M}=\operatorname{Var}S,
$$

exactly, for unequal batch sizes too. The weights are inverse variances, so if the $S_b$ are normal then $\sum_b m_b(S_b-S)^2/\sigma_P^2\sim\chi^2_{K-1}$ and $(S-\mu)/\widehat{\mathrm{se}}\sim t_{K-1}$. This holds for unequal sizes as well; it is not limited to the equal-size case. Two conditions are load-bearing. Batches must contain whole scrambles, because a partial scramble has a different variance and breaks $\operatorname{Var}S_b\propto 1/m_b$. All scrambles must have the same size $P$. The square root $\widehat{\mathrm{se}}$ is biased low by the factor $c_4(K)$, which is $0.798$ at $K=2$ and $0.987$ at $K=20$. Intervals need $t_{K-1}$ quantiles: the two-sided 95% quantile is $12.71$ at $K=2$ and $2.09$ at $K=20$.

**Limits.** If the response does not depend on the entrance ($h$ independent of $U$), then $\sigma_P^2=\operatorname{Var}(Y)/P$ and the estimator is the ordinary batch-means estimator of the IID run. If every batch holds one scramble ($M\le 20$, so $K=M$), it is the textbook replicate estimator $s^2(\bar Y_k)/M$. In the integrated per-incident normalization every incident primary, including any footprint miss, stays in $n$, and there is no ratio estimator.

### 8.2 Comparison with the implementation (revision 3fc5bb0be)

- `make_entry_design("sobol", …)` builds `qmc.Sobol(d=6, scramble=True, bits=52, rng=default_rng(SeedSequence(seed, spawn_key=(0x189800, k))))`. SciPy's scrambling is linear matrix scrambling plus a random digital shift. It takes the first $P=2^m$ points with `random_base2` and adds $2^{-53}$. The construction matches the derivation, and the addition is exact in binary64 for all $j\,2^{-52}+2^{-53}<1$. `entry_normals` clips to $[2^{-53},1-2^{-53}]$, which is a no-op on this grid.
- `ScrambledEntrySequence._rows` reads scramble $\lfloor i/P\rfloor$, row $i\bmod P$, by concatenating and slicing. It is a pure function of $(s,P,i)$. The `_last` memo and the `lru_cache` of `_scramble_points` return read-only arrays and do not change values.
- `initial_beam_positions` and `initial_energies_keV` use columns 0–1 for positions (Gaussian spot through `_spot_offsets_ang`, or Twiss through `transverse_from_normals`), columns 2–3 for slope residuals and column 4 for the energy normal, followed by the unchanged clamp and the positivity refusal. Column 5 is the groove phase and is used only for a grooved point source, which `EntrySampling` refuses. All other draws keep the case's counter streams. `_simulate_trajectories` refuses the design with GDF, secondaries, cone splitting, pair production or positrons, and `run_transport_pass` refuses it with lockstep. The brem repair path in `_brem_for_case` receives the same `_entry_design` through `split_transport_kwargs`.
- `scramble_spans` uses bounds $\lfloor bM/K\rfloor P$ with $K=\min(20,M)$. These partition $[0,n)$ exactly into whole scrambles of $\lfloor M/K\rfloor$ or $\lceil M/K\rceil$ scrambles each, and it raises on a partial scramble. `EntrySampling.validate_case` requires both `Ne` and `Ne_brem` to be multiples of $P$ with $M\ge2$, so $K\ge2$ and $\widehat{\mathrm{se}}$ is finite. `attach_entry_sampling` partitions the `Ne` prefix for `spec` and the `Ne_brem` prefix for `brem_wide` and `spec_characteristic`. `scored_batches` rescales each span's spectrum, normalized by the population, by $n/n_b$ to the batch's own per-incident mean. `_batch_summary` computes exactly $S=\sum n_bS_b/n$ and $\widehat{\mathrm{se}}^2$ above. **Matches.**
- **Finding: the batch spectra omit diffracted bremsstrahlung and Kossel terms.** `case_driver.py:1182` adds `spec_dbr` into the reported `spec`, and `case_driver.py:1140` adds the Kossel term into `spec_characteristic`. Both terms are on by default for every perfect single-slab crystal case, which is the main crystal route. `scored_batches` scores neither, so in Bragg-support windows `batch_means.spec.mean` and `batch_means.spec_characteristic.mean` differ from the reported arrays, and `standard_error` omits those terms' variance. The gap is documented in `docs/computation/statistical-methods.md` but is not flagged in the result record. Both terms are additive over per-electron segments, so the scrambled design remains valid for them; only the error report is incomplete. The slow test `test_fixed_run_reports_whole_scramble_batch_means` asserts equality to $10^{-12}$, so its fixture has zero diffracted terms and does not exercise the gap.
- **Caveat: reflection selection.** After a measured reflection selection, the batches score the set selected from the whole population. The error is then conditional on that selection, as in the existing IID batch-means path of `adaptive-sample-size-stopping`.
- **Caveat: few batches.** The record reports `n_batches` but not degrees of freedom or a $t$ quantile. With the admitted minimum of two scrambles, a $\pm1.96\,\widehat{\mathrm{se}}$ interval covers about 70%.
- **Refusals.** `_REFUSED_KEYS` covers every route found where cross-electron terms or a non-design entrance draw would invalidate the per-scramble i.i.d. model: adaptive stopping, coherent emission, temporal profile (arrival-time draw), channeling, GDF, grooves, cascades, photon transport, transition radiation, cone splitting and line roulette. Live streaming is refused in `streaming_refusal`. No missing refusal was identified.
- **Minor.** The comment at `tests/montecarlo/transport/test_entry_sampling.py:106` calls each scramble a "(0, m, 6)-net". A six-dimensional Sobol net has $t>0$. The assertion checks one-dimensional $(0,m,1)$ stratification, which does hold. The `beam-phase-space-injection` ledger row's **Code** field and claim do not yet list `ScrambledEntrySequence`, `EntrySampling`, `scramble_spans`, `attach_entry_sampling` or `entry_transport_kwargs`, although each carries a `Validation:` marker. With $P=2^{20}$, the 16-entry `lru_cache` can retain about 768 MiB of rows; this concerns performance, not correctness.

### 8.3 Independent evidence (CPU, disposable probes)

The probes call only `ScrambledEntrySequence`, `entry_normals`, `scramble_spans` and `_batch_summary`, and compare them with laws derived above.

- **Row law.** For $P=16$ and $20\,000$ scrambles (seed 12345), every value lies on the midpoint grid. The smallest Kolmogorov–Smirnov $p$-value over the 96 (row, coordinate) marginals is $2.3\times10^{-3}$, against a Bonferroni floor of $10^{-4}$. The smallest $4\times4$ $\chi^2$ $p$-value over the 45 coordinate pairs of rows 0, 7 and 15 is $6.5\times10^{-3}$, against a floor of $2.2\times10^{-4}$. The same coordinate has correlation $-0.75$ between rows 0 and 1 of one scramble, as stratification predicts, and $-0.006$ between row 0 of adjacent scrambles.
- **Block invariance.** Two hundred random partitions of $[0,1280)$ for $P=32$ were read in random order from fresh sequences, and each was bit-identical to one whole read.
- **Energy normal.** Over $3.2\times10^5$ rows the clamped normal has mean $-0.0004$ and variance $0.9994$.
- **Estimator.** The synthetic response $e^{-(0.7Z_x+R_x)^2/2}+0.4\,\mathbf 1[Z_E>0.8]+0.3Z_yR_y+0.2\cos 2\pi U_5+\epsilon$, with $\epsilon\sim N(0,0.25)$, has the analytic mean $1/\sqrt{2.49}+0.4\,\Phi(-0.8)=0.718466$. The table gives results over $R$ independent seeds.

| $P$ | $M$ | $K$ | batch sizes | $R$ | $\mathbb E[\widehat{\mathrm{se}}^2]/\mathrm{MSE}$ | bias $z$ | cover at $1.96$ | cover at $t_{K-1}$ |
|---|---|---|---|---|---|---|---|---|
| 256 | 50 | 20 | 512, 768 | 1500 | 0.931 | −0.70 | 0.923 | 0.947 |
| 1024 | 23 | 20 | 1024, 2048 | 1000 | 1.009 | −0.21 | 0.934 | 0.947 |
| 256 | 7 | 7 | 256 | 2000 | 1.039 | −1.54 | 0.905 | 0.956 |
| 64 | 2 | 2 | 64 | 4000 | 0.960 | +0.01 | 0.695 | 0.948 |
| 16 | 41 | 20 | 32, 48 | 3000 | 0.942 | +0.92 | 0.925 | 0.944 |

  The variance ratios agree with one within about $2\sigma$ of their own sampling error, which is roughly 3–4%. The $t_{K-1}$ coverage is nominal for both equal and unequal batch sizes. At $P=256$, $M=50$ the IID-to-Sobol variance ratio at equal $n$ is $2.19$ for this response.
- The 16 cases of `tests/montecarlo/transport/test_entry_sampling.py` (run with `--slow`) pass. The GPU calibration cited for job 22433 was not re-inspected here.

### 8.4 Result

The entrance source law is the IID law per primary, exactly on the shared 52-bit grid. Scramble means are unbiased and independent across scrambles. Block, shard and resume reads are invariant. The whole-scramble weighted batch-means estimator is unbiased for the variance of the pooled mean with unequal batch sizes, with $t_{K-1}$ calibration. All of these match the implementation. Verdict: `rederived`, with caveats. The reported batch-means error does not cover the diffracted bremsstrahlung and Kossel terms that the reported `spec` and `spec_characteristic` include for perfect single-slab crystals. Intervals at small $K$ need $t_{K-1}$ quantiles. With measured reflection selection the error is conditional on the selection.

### 8.5 Diffracted terms in the batch means (fresh context, 2026-12-14)

This check covers revision `87bb5592a`. That revision adds the diffracted bremsstrahlung (DBR) and Kossel terms to the whole-scramble batches. The derivation below was written from §8.1 and the commit statement before reading `scored_batches`, `attach_entry_sampling` and `_line_summary`.

**Shared spans.** Let $A_i$ and $D_i$ be two per-incident responses of primary $i$ that are additive over its segments. Here $A$ is the line or native characteristic density and $D$ is the DBR or Kossel density. Both are functions of $(U_i,W_i)$ alone. On one span partition, the batch mean of the sum is $S_b^{A+D}=S_b^A+S_b^D$. The pooled mean is linear, so $\sum_b n_bS_b^{A+D}/n=S^A+S^D$. The response $Y_i=A_i+D_i$ satisfies every hypothesis of §8.1. Its scramble means are i.i.d. across scrambles, the batches hold whole scrambles of one size $P$, and the weights are $m_b$. Therefore $\mathbb E[\widehat{\mathrm{se}}^2_{A+D}]=\operatorname{Var}(S^A+S^D)$ exactly, including the cross-covariance, with $K-1$ degrees of freedom and $t_{K-1}$ calibration under normality. Summing per batch before the estimator is exact. Adding two standard errors would not be.

**Unequal populations.** Let the line term use $M_L$ scrambles and the DBR term the $M_D$-scramble prefix, with $M_c=\min(M_L,M_D)$. Let $v_L$, $v_D$ and $c$ be the per-scramble variances and covariance. Only the first $M_c$ scrambles carry both terms, so

$$
\operatorname{Var}S^L=\frac{v_L}{M_L},\qquad
\operatorname{Var}S^D=\frac{v_D}{M_D},\qquad
\operatorname{Cov}(S^L,S^D)=\frac{M_c\,c}{M_LM_D}
=\rho\,\sigma_L\sigma_D\sqrt{\frac{M_c}{\max(M_L,M_D)}},
$$

where $\rho=c/\sqrt{v_Lv_D}$ and $\sigma_X^2=\operatorname{Var}S^X$. The reported array is $S^L+S^D$, and each mean is unbiased, so the sum is unbiased. By Cauchy–Schwarz, $\operatorname{Var}(S^L+S^D)\le(\sigma_L+\sigma_D)^2$, with equality only for $\rho=1$ and $M_L=M_D$. What is and is not guaranteed for the estimate $\widehat{\mathrm{se}}_L+\widehat{\mathrm{se}}_D$:

- **True-error bound.** $\sigma_L+\sigma_D$ bounds the true standard error for any correlation. This is a statement about the targets, not about the estimates.
- **Square in expectation.** We have $\mathbb E[(\widehat{\mathrm{se}}_L+\widehat{\mathrm{se}}_D)^2]=\sigma_L^2+\sigma_D^2+2\,\mathbb E[\widehat{\mathrm{se}}_L\widehat{\mathrm{se}}_D]$. This is at least $\operatorname{Var}(S^L+S^D)$ whenever $\mathbb E[\widehat{\mathrm{se}}_L\widehat{\mathrm{se}}_D]\ge\operatorname{Cov}(S^L,S^D)$. That holds trivially for $\rho\le0$. It also holds on a common partition, because Cauchy–Schwarz on the weighted deviation vectors gives $\widehat{\mathrm{se}}_L\widehat{\mathrm{se}}_D\ge\lvert\widehat{\mathrm{cov}}\rvert$, and $\widehat{\mathrm{cov}}$ is unbiased for the covariance. For distinct partitions with $\rho>0$ there is no general proof here; the probes below show the margin. The effective correlation $\rho\sqrt{M_c/\max M}$ is reduced by the unequal populations.
- **Not guaranteed.** $\mathbb E[\widehat{\mathrm{se}}_L+\widehat{\mathrm{se}}_D]$ can fall below the true standard error at small $K$. Each square root carries the $c_4(K)$ bias of §8.1. A single realization carries no bound at all.
- **Studentization.** $(\widehat{\mathrm{se}}_L+\widehat{\mathrm{se}}_D)^2$ is not a scaled $\chi^2$ with known degrees of freedom. With $\nu=\min(K_L,K_D)-1$ the $t_\nu$ quantile is conservative in every probe. Using the line value $K_L-1$ is anti-conservative when $K_D<K_L$ and the DBR term dominates the noise.

An exact alternative exists: score each scramble once and use $Z_k=\bar L_k/M_L+\mathbf 1[k<M_D]\,\bar D_k/M_D$. The $Z_k$ are independent, and they are identically distributed within the two strata $k<M_c$ and $k\ge M_c$. A two-stratum variance estimate is then unbiased for $\operatorname{Var}S$.

**Limits.** If $D\equiv0$, the result is §8.1 unchanged (`_line_summary` returns the line summary). If $M_L=M_D$, the spans coincide and the exact per-batch sum applies. If $\rho=1$ with equal spans, the linear sum equals the exact estimate.

**Source-to-code comparison.**

- `case_driver.py:1171,1175` adds `case_diffracted_brem(case, segs_dev, E_grid, n_hat, Ne_brem)` to `spec`, and `case_driver.py:1136` adds `case_diffracted_characteristic(..., Ne_brem)` to `spec_characteristic`. Both scorers keep only rows with `elec_id < Ne` (`spectrum/diffracted_brem.py:261`, `spectrum/diffracted_characteristic.py:102`) and divide by that `Ne` (`:299`, `:127`). Both are linear in per-segment depth weights, followed by a fixed two-beam solve (`_DeviceBlocks`), so they are additive over electrons. `bragg_reflections` depends on the case and $\hat{\mathbf n}$, not on the segments, so each span sees the same reflection set as the whole population.
- `scored_batches` (`adaptive_batch_means.py:125-130`) scores both terms on `_electron_rows(segs, a, b)` with `Ne=n_brem` over `brem_spans`, and multiplies by `n_brem/(b-a)`. The value is $\sum_{i\in[a,b)}D_i/N_{\rm brem}$, so the product is $\sum_{i\in[a,b)}D_i/n_b$, the batch's own per-incident mean. The filter `elec_id < n_brem` is inactive inside a brem span. This normalization matches production. **Matches.**
- `attach_entry_sampling` sums `spec_characteristic` and Kossel per batch on the shared brem spans. This is the exact case above. `_line_summary` (`entry_sampling.py:86-106`) sums per batch when `cxr_spans == brem_spans`, which happens exactly when `Ne == Ne_brem`. Otherwise it adds the means and the standard errors. **Matches** the derivation. The pre-existing IID `batch_means` computes the same quantities through the dict-returning `scored_batches`.
- **Finding (case used).** The batches score `selected_case(case, output["reflection_selection"])` (`entry_sampling.py:53,55`). `selected_case` replaces `hkl_list` with the measured scored set. Production DBR and Kossel use the unselected `case` and its build-time `hkl_list` (`case_driver.py:1136,1171`). `bragg_reflections` iterates over `case["hkl_list"]`. After a measured reflection selection, the batch DBR and Kossel can therefore cover a different reflection set from the reported arrays. Their means and errors would then differ in the Bragg windows of the symmetric difference. `unscored_max_relative` would expose this, and the updated comment names the case, but it is not refused. The IID path has the same pattern (`adaptive.py:1205-1206`). This was established by reading the code and not reproduced numerically, because no cheap measured-selection fixture with nonzero DBR was built. A consistent fix scores the two diffracted terms with the unselected `case`, or changes production to the selected set (a model change).
- **Finding (degrees of freedom).** The record's `degrees_of_freedom` is `len(cxr_spans) - 1` (`entry_sampling.py:65`). For `spec` with `Ne != Ne_brem` and nonzero DBR, $\nu=\min(K,K_{\rm brem})-1$ is the defensible value. `docs/computation/statistical-methods.md` advises studentizing with the recorded value.

**Evidence (CPU, disposable probes in `scratch/`).**

- `pixi run --locked test --slow tests/montecarlo/transport/test_entry_sampling.py`: 18 passed, including both parameters of `test_batch_means_include_diffracted_brem_and_kossel`.
- Real (not stand-in) terms. The Ge Kossel fixture of `tests/montecarlo/spectrum/test_diffracted_characteristic.py` is used: 100 keV, 2 µm, $\hat{\mathbf n}$ on the $(\bar4 00)$ Ge K$\alpha_1$ cone, grid 9–11.5 keV. It runs with `entry_sampling={"scramble_size": 16}` and $(N_e,N_{\rm brem})=(64,64)$, $(64,32)$ and $(32,64)$, through `_transport_case` and `_spectrum_case` (8 s, 0.67 GB). The diffracted terms are large. The ratio of the DBR maximum to the `spec` maximum is $1.0$, so DBR sets the peak of `spec`. The ratio of the largest Kossel magnitude to the `spec_characteristic` maximum is $2.2$. Omitting either term would therefore move the batch mean by $O(1)$. The batch means equal the reported arrays to a maximum relative difference of $2.2\times10^{-16}$ (`spec`), $4.1\times10^{-15}$ (`spec_characteristic`) and $4.9\times10^{-15}$ (`brem_wide`), in all three population pairs. Every standard error is finite.
- Bound probe. In a scramble-level bivariate-normal model, $(\bar L_k,\bar D_k)$ has correlation $\rho$. The probe uses the production `scramble_spans` and `_batch_summary`, with $2\times10^4$ replicates per row. The analytic $\operatorname{Var}(S^L+S^D)$ above matches the empirical MSE to within 1.6% in every row.

| $(M_L,M_D)$ | $\rho$ | $v_D/v_L$ | $\mathbb E[\widehat{\mathrm{se}}^2]/\mathrm{MSE}$ | $\mathbb E[\widehat{\mathrm{se}}]/\sqrt{\mathrm{MSE}}$ | cover $1.96$ | cover $t_{\min K-1}$ | cover $t_{K_L-1}$ |
|---|---|---|---|---|---|---|---|
| (40, 20) | 0 | 1 | 1.94 | 1.38 | 0.992 | 0.995 | 0.995 |
| (40, 20) | 0.9 | 1 | 1.21 | 1.09 | 0.960 | 0.972 | 0.972 |
| (40, 20) | 1 | 1 | 1.16 | 1.07 | 0.958 | 0.970 | 0.970 |
| (40, 20) | −0.9 | 1 | 4.84 | 2.18 | 1.000 | 1.000 | 1.000 |
| (4, 2) | 0.9 | 1 | 1.12 | 0.93 | 0.836 | 1.000 | 0.938 |
| (4, 2) | 0 | 25 | 1.21 | 0.92 | 0.780 | 0.994 | 0.885 |
| (2, 4) | 0.9 | 1 | 1.12 | 0.94 | 0.834 | 0.999 | 0.999 |

  In every row the squared linear sum is conservative in expectation. The expected standard error falls below the true error at small $K$, as derived. The $t$ quantile on $\min(K_L,K_D)-1$ covers at or above nominal. The line value $K_L-1$ under-covers (0.885) when the DBR population has fewer batches and dominates the noise.

**Result.** The mean of each batch-means summary equals the reported `spec` and `spec_characteristic`, now including DBR and Kossel. This was shown symbolically and to rounding with real nonzero terms. The Kossel sum and the equal-population DBR sum are exact applications of §8.1 with $K-1$ degrees of freedom. With unequal populations, the linear error sum bounds the true standard error at the level of the targets. It is conservative for the variance in expectation in every case tested and is proven for $\rho\le0$ or a common partition. It is not a per-realization bound, and its degrees of freedom are $\min(K,K_{\rm brem})-1$, not the recorded $K-1$. Verdict: `rederived`, with two findings: the reflection set used after a measured selection, and the recorded degrees of freedom for `spec` when `Ne != Ne_brem`. The reflection-selection caveat of §8.2 now also applies to the diffracted terms.

**Resolution (implementer, 2026-12-14).** Both findings are addressed in the commit after `87bb5592a`. `scored_batches` takes a `diffracted_case`; `attach_entry_sampling` and the IID `batch_means` path (`adaptive.py`) pass the unselected case, so the batch DBR and Kossel use the same reflections as the reported arrays. `_line_summary` returns the degrees of freedom, and the record's `degrees_of_freedom` is $\min(K,K_{\rm brem})-1$ whenever the `spec` standard errors were added linearly. `test_batch_means_include_diffracted_brem_and_kossel` checks that the diffracted scorers never see the selected case and checks the recorded degrees of freedom.
