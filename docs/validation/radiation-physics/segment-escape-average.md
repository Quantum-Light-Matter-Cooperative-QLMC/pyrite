# segment-escape-average

> Ownership refresh (2026-10-20, #599): module paths below point to current
> owners. Dated implementation excerpts, line numbers and measurements retain
> their original revision and evidence scope; this does not revalidate physics.

## Claim

- **ID:** `segment-escape-average`
- **Symbols:** `montecarlo/spectrum/segment_escape.py::{segment_escape_paths,mean_transmission,segment_escape_pieces,piece_mean_transmission}`; `montecarlo/spectrum/brem_jit_kernel.py::_transmission_scalar`
- **Consumers:** `montecarlo/spectrum/characteristic.py::mc_characteristic_spectrum`, `montecarlo/spectrum/brem.py::mc_brem_spectrum` (CPU and fused CUDA reductions); since issue #181 the incoherent PXR/CBS line route, `montecarlo/spectrum/cxr/_batched.py::_batched_incoherent_block` and `montecarlo/spectrum/cxr/_per_hkl.py::_accumulate_reflection` (CPU, and CUDA through the same array code)
- **Source:** Beer--Lambert law (`self-absorption`) integrated over a uniform line source; no new physical law
- **Intended quantity:** the escaping fraction of photons emitted uniformly along one straight transport segment, for incoherent emitters (characteristic lines, bremsstrahlung)

## Derivation

A track-length estimator scores an incoherent emitter as $n\,\sigma(T)\,L$ photons per segment of length $L$, spread uniformly along
$\mathbf r(s)=\mathbf r_0+s\hat{\mathbf v}$, $0\le s\le L$. The cross section is held at the segment's representative energy (`substep-radiation-invariance`); only escape varies along the segment. The escaping yield is therefore

```{math}
:label: eq-segment-escape-yield

Y = n\,\sigma(T)\int_0^L e^{-\tau(s)}\,ds = n\,\sigma(T)\,L\,\langle e^{-\tau}\rangle,
\qquad
\tau(s)=\sum_i \mu_i(E)\,\ell_i(\mathbf r(s)),
```

with $\ell_i$ the photon's path in layer $i$ along the observation direction $\hat{\mathbf n}$ (`self-absorption`). The previous code used $e^{-\tau(L/2)}$. Because $e^{-\tau}$ is convex, Jensen's inequality makes that an undercount whenever $\tau$ varies along the segment. The size of the undercount depends on segment length, so it moves with anything that changes free paths (issue #176).

**Linear pieces.** Suppose $\tau$ is affine on $s\in[s_a,s_b]$, with endpoint values $\tau_a,\tau_b$ and $\Delta=|\tau_b-\tau_a|$. Then

```{math}
:label: eq-segment-escape-mean

\frac{1}{s_b-s_a}\int_{s_a}^{s_b}e^{-\tau(s)}\,ds
= e^{-\min(\tau_a,\tau_b)}\,\frac{1-e^{-\Delta}}{\Delta}
= e^{-\bar\tau}\,\frac{\sinh(\Delta/2)}{\Delta/2},
```

where $\bar\tau$ is the midpoint value. The first form is the one implemented: both of its factors are at most 1, so it cannot overflow however opaque the layer. The second is the issue's closed form. Expanding the first gives the second: $e^{-\tau_{\min}}(1-e^{-\Delta})/\Delta = e^{-\tau_{\min}-\Delta/2}\,(e^{\Delta/2}-e^{-\Delta/2})/\Delta$.

**Where $\tau$ is affine.** Along a straight segment:

1. *Laterally infinite planar stack.* Inside the emitting layer, that layer's path $(z-z_\text{top})/|n_z|$ or $(z_\text{bot}-z)/|n_z|$ is affine in $s$. Every other traversed layer contributes a constant $\Delta z_i/|n_z|$. So $\tau$ is affine between the points where the segment crosses a layer boundary. The code cuts there.
2. *Finite rectangular footprint.* The exit distance $D(\mathbf r)=\min_a (f_a-r_a)/n_a$, taken over the faces the ray approaches, is the minimum of affine functions. It is affine between the points where two face distances are equal. Each layer path is the ray length between clipped planes, which is affine in $(z, D)$ except where the exit point $z+n_zD$ crosses a layer boundary. The code cuts at source-layer crossings, face-distance equalities, and exit-point layer crossings. After these cuts every $\ell_i$, and therefore $\tau$, is affine on each piece.
3. *Blazed groove.* `escape_distance_ang` is affine in position inside one sawtooth cell and one valley band. It jumps at relief planes (cell boundaries in the $d=x\cos\theta-z\sin\theta$ coordinate) and at valley-depth band edges. The code cuts at both families of planes. It evaluates each piece's endpoints with the cell and band of that piece's open interval (one-sided values), not with `floor()` on the shared boundary.

**Piece endpoints.** A piece endpoint can lie on a crystal face. Every track starts on the entrance plane $z=0$. When $\hat{\mathbf n}$ leaves through that face, the exit distance there is 0, and the face-switch geometry is degenerate: before #298 the compiled `first_prism_exit` skipped a face at distance 0 and returned the next one, millimetres away, putting the first segment of every electron behind the whole footprint. The paths are affine on each piece, so the code samples them at $1/4$ and $3/4$ of the piece and extrapolates, $\ell(0)=\tfrac32\ell(\tfrac14)-\tfrac12\ell(\tfrac34)$ and $\ell(1)=\tfrac32\ell(\tfrac34)-\tfrac12\ell(\tfrac14)$. This is exact for an affine function and gives the one-sided limit from inside the piece. The laterally infinite single slab evaluates its closed-form depth path at the endpoints directly, because that path is continuous at the faces.

Summing {eq}`eq-segment-escape-mean` over the pieces, each weighted by its length fraction, reproduces the integral in {eq}`eq-segment-escape-yield` exactly. The estimator becomes $\sum_p n\,\sigma\,(f_pL)\,\langle e^{-\tau}\rangle_p$ with $\sum_p f_p=1$.

## Limits and checks

- **Units:** $\mu$ [Å$^{-1}$] × $\ell$ [Å] gives a dimensionless $\tau$. $\langle e^{-\tau}\rangle$ is dimensionless, and $f_pL$ keeps the estimator's length units.
- **$\mu\to0$ or $\Delta\to0$:** the ratio tends to 1 and the mean tends to $e^{-\bar\tau}$, which is the midpoint rule. The correction is second order: $\langle e^{-\tau}\rangle=e^{-\bar\tau}(1+\Delta^2/24+O(\Delta^4))$.
- **$\Delta\to\infty$:** the mean tends to $e^{-\tau_{\min}}/\Delta$, which is the exact integral dominated by the near-surface end.
- **Bounds:** $e^{-\bar\tau}\le\langle e^{-\tau}\rangle\le e^{-\tau_{\min}}$ (Jensen above; monotonicity below).
- **Symmetry:** the mean is invariant under swapping $\tau_a$ and $\tau_b$.
- **Additivity:** splitting a segment into collinear pieces leaves $\int e^{-\tau}\,ds$ unchanged. This is the split-invariance acceptance test.
- **Numerics:** below $\Delta=10^{-4}$ (CPU, float64) the series $1-\Delta/2+\Delta^2/6$ replaces $-\operatorname{expm1}(-\Delta)/\Delta$. Its truncation error $\Delta^3/24<5\times10^{-14}$ is below the cancellation it avoids. The float32 CUDA twin switches at $\Delta=10^{-3}$, with error $4\times10^{-11}$, far below float32 resolution.

## Assumptions and scope

- Emission is uniform along the segment. The cross section and line energy are evaluated once per segment, as before.
- Photons travel in a straight line with no refraction and no re-entry. The groove's no-re-entry proof is in `blazed-groove-geometry`.
- Attenuation is constant inside each layer.
- **Out of scope:**
  - The coherent PXR/CBS route and the flight-grouped incoherent reduction (a coherent sum per physical flight). A coherent emitter needs absorption inside the formation integral, a complex exponent per linear piece, not a plain average of the intensity; that treatment is `coherent-formation-absorption` (issue #181, second slice). Its Parseval integral is this mean.
  - Hard radiative events (`brem_events.py`) emit at a point, the segment endpoint, so they need no average.

## Incoherent PXR/CBS line route (issue #181)

One segment's line intensity is the squared formation integral. With absorption damping the amplitude by $e^{-\tau(s)/2}$ along the segment and $q$ the detuning phase rate,

```{math}
:label: eq-segment-escape-line

\frac{d^2N}{dE\,d\Omega}\propto\Bigl|\int_0^{t_L}e^{iqt-\tau(t)/2}\,dt\Bigr|^2,
\qquad
\int_{-\infty}^{\infty}\Bigl|\int_0^{t_L}e^{iqt-\tau(t)/2}\,dt\Bigr|^2 dq
=2\pi\int_0^{t_L}e^{-\tau(t)}\,dt=2\pi\,t_L\,\langle e^{-\tau}\rangle
```

by Parseval. The route's lineshape $t_L^2\,\mathrm{sinc}^2(\cdot)\,T$ integrates to $2\pi t_L T$ over $q$, so taking $T=\langle e^{-\tau}\rangle$ from {eq}`eq-segment-escape-mean` gives the exact integrated line yield; $T=e^{-\bar\tau}$ was the Jensen undercount. The escape paths are $g$-independent and are cut once per call (`segment_escape_pieces`, padded to one row per segment); $\mu(E_\text{res})$ varies per (segment, reflection) and is applied per piece (`piece_mean_transmission`). Layered stacks use each layer's $\mu$, the groove the absorber $\mu$, as the midpoint code did.

**Line-shape decision.** The route keeps the undamped $\mathrm{sinc}^2$ shape at $E_\text{res}$. The exact single-segment shape, $|(e^{zt_L}-1)/z|^2$ with $z=iq-\kappa$, is a damped, $\kappa$-broadened sinc; relative to the kept shape its pointwise error is $O(\Delta)$ within one segment while its integral is unchanged. The ensemble line width is set by the resonance spread across segments, mosaic and detector response, far above a single segment's $1/t_L$, so carrying the damped shape through the incoherent lineshape kernels (node, bin-mean, fused CUDA) is not worth its cost.

**Consequence.** The dataset and case-content identities hash the constant `line_escape_model` marker, orphaning midpoint-era line spectra once (`segment-mean-incoherent-v1`, then `segment-mean-v2-coherent-formation` with the coherent slice). Since that slice one segment's coherent self-term integrates to exactly this yield too, so single-segment coherent and incoherent spectra agree in integral and differ only in shape and in the $O(\delta)$ line-centre offset described under `coherent-formation-absorption`.

## Evidence

- `tests/montecarlo/spectrum/test_segment_escape.py`:
  - quadrature agreement to $10^{-9}$ across the series/direct switch and at $\tau$ up to 800;
  - endpoint symmetry;
  - split invariance at $10^{-6}$ for characteristic slab, layered-stack and bremsstrahlung yields;
  - exact finite-box side exit through a thin W layer, independent of splitting;
  - a track starting on the entrance face of a finite box (single slab and layered), escaping back through it, against quadrature at $10^{-10}$;
  - groove split invariance at $10^{-10}$ and agreement with dense midpoint quadrature at $2\times10^{-4}$;
  - an absorbed-to-transparent ratio equal to the segment mean, which exceeds twice the midpoint factor in the issue's regime.
- `tests/montecarlo/spectrum/test_spectrum_cuda_cheap_hoists.py` pins the float32 CUDA reduction against the NumPy `mean_transmission` reference for distinct endpoint paths. This is CUDA-gated.
- Model markers fork on the change: characteristic `l-shell-ck-lorentzian-segment-escape-v6`, bremsstrahlung `...-v3-unit-base-segment-escape`.
- `tests/montecarlo/spectrum/test_line_segment_escape.py` (issue #181): the incoherent line spectrum's absorbed-to-transparent ratio is split invariant to $10^{-9}$ (measured $\sim10^{-15}$) on the batched slab (ratio 0.56), the batched finite box whose exit face switches along the segment (0.72) and the per-hkl Cu-film-on-crystal stack crossing the interface (0.23); absorption rescales the single line without reshaping it; the padded piece layout reproduces the flat `owner` sum.

## Fresh-context re-derivation

A separate context that did not write the implementation re-derived the claim (2026-09-25). It started from the ledger row and Beer--Lambert, derived the results below, and only then read `segment_escape.py`, the `_transmission_scalar` twin and the two consumers.

**Segment mean.** Put $\tau(t)=\tau_a+(\tau_b-\tau_a)t$ for $t\in[0,1]$. Then

$$
\int_0^1 e^{-\tau(t)}\,dt=\frac{e^{-\tau_a}-e^{-\tau_b}}{\tau_b-\tau_a}.
$$

If $\tau_b\ge\tau_a$, factoring out $e^{-\tau_a}$ gives $e^{-\tau_a}(1-e^{-\Delta})/\Delta$. If $\tau_b<\tau_a$, factoring out $e^{-\tau_b}$ gives $e^{-\tau_b}(1-e^{-\Delta})/\Delta$. Both cases equal $e^{-\tau_{\min}}\,g(\Delta)$, with $g(\Delta)=(1-e^{-\Delta})/\Delta$ and $\Delta=\lvert\tau_b-\tau_a\rvert$. This matches {eq}`eq-segment-escape-mean`. The Taylor series is $g(\Delta)=1-\Delta/2+\Delta^2/6-\Delta^3/24+O(\Delta^4)$. Truncating after $\Delta^2/6$ leaves a relative error of $\Delta^3/24$: $4.17\times10^{-14}$ at the CPU switch $\Delta=10^{-4}$ and $4.17\times10^{-11}$ at the CUDA switch $\Delta=10^{-3}$. Writing the result about the midpoint gives $e^{-\bar\tau}\sinh(\Delta/2)/(\Delta/2)=e^{-\bar\tau}(1+\Delta^2/24+\Delta^4/1920+\dots)$.

**Cut set.** In the sample-frame box $[-W/2,W/2]\times[-H/2,H/2]\times[0,T]$, the exit distance is $D(\mathbf r)=\min_a(f_a-r_a)/n_a$, taken over the faces with $n_a\ne0$ that the ray approaches. This includes the $z$ face. Along $\mathbf r(s)$ each term is affine, so $D$ can change slope only where two terms are equal. The layer-$i$ path is

$$
\ell_i=\max\!\left(0,\;\min(D,t^{i}_{\max})-\max(0,t^{i}_{\min})\right),
\qquad t^{i}=\frac{z_{i}-z}{n_z}.
$$

It has kinks only where

- $t^i_{\min}$ or $t^i_{\max}$ is 0, meaning the source crosses an interior boundary;
- $D$ equals $t^i_{\min}$ or $t^i_{\max}$, meaning the exit point $z+n_zD$ crosses an interior boundary;
- $D$ itself kinks.

The stack's outer boundaries are $z=0$ and $z=T$. On a piece where the $z$ face attains $D$, the exit point stays on that face, so the outer boundaries add no breakpoint. The implementation cuts at all three families. For the exit-point crossings it cuts at the crossing of every candidate face's exit point, not only the minimizing face's. Because the face-equality cuts fix the minimizing face on each piece, this is a superset and is still exact. For the groove, `escape_distance_ang` is $L=(k+1)c-d+\max(m,0)\,c$ with $k=\lfloor d/c\rfloor$ and $m=\lfloor z_1/h\rfloor$. Here $z_1=z-\sin\theta_t\,((k+1)c-d)$ is affine for fixed $k$. So $L$ is affine for fixed $(k,m)$, and it jumps only on the relief planes $d=kc$ and the band planes $z_1=mh$. `_groove_segment_paths` cuts at both families. It takes $k$ and $m$ from the midpoint of each open piece, and it extends the plane range far enough to cover $\lvert\Delta d\rvert$ and $\lvert\Delta z_1\rvert$. **No missing breakpoint was found** for a contiguous stack spanning $[0,T]$.

**Endpoint extrapolation.** For affine $\ell$ on $[0,1]$, $\tfrac32\ell(\tfrac14)-\tfrac12\ell(\tfrac34)=\ell(0)$ and $\tfrac32\ell(\tfrac34)-\tfrac12\ell(\tfrac14)=\ell(1)$ exactly. The samples lie strictly inside the open piece, so the extrapolated values are the one-sided limits, whatever `first_prism_exit` does on a face. The clamp to $\ge0$ only absorbs rounding.

**Float32 twin.** `_transmission_scalar` accumulates $\tau_0$ and $\tau_1$ over the layers with the same $\mu$ per layer. It then applies the same $\min$ and $\lvert\cdot\rvert$ forms, the series below $10^{-3}$, and `expm1` above it. Its layout `(n_seg, 2, n_layers)` matches `xp.stack((path_start, path_end), axis=1)` in `mc_brem_spectrum`, and `n_abs_layers = shape[2]`. The consumers reindex `seg_L` (times `fraction`), `seg_E` and the BremsLib `v_hat` by `owner`.

**Independent numeric checks** (scratch scripts, CPU backend):

| check | result |
| --- | --- |
| `mean_transmission` against an mpmath (40-digit) closed form, $\tau_a\in\{0,\dots,700\}$, $\Delta\in[10^{-9},10^3]$, including $\Delta=10^{-4}\pm10^{-9}$ | max relative error $4.2\times10^{-14}$, the series truncation just below the switch |
| $(\langle e^{-\tau}\rangle/e^{-\bar\tau}-1)/(\Delta^2/24)$ at $\Delta=10^{-3},10^{-2},10^{-1}$ | $1.000000008$, $1.0000012$, $1.000125$ |
| $\langle e^{-\tau}\rangle\,\Delta\,e^{\tau_{\min}}$ at $\Delta=50,200,600$ | $1.0$ |
| bounds, symmetry and split additivity over $10^4$ random pairs | bounds hold; symmetry exact; additivity $3\times10^{-15}$ |
| float32 emulation of `_transmission_scalar` against the exact value | max relative error $1.4\times10^{-7}$ (float32 rounding); a naive `1-exp` form would give $1.1\times10^{-5}$ at $\Delta=1.1\times10^{-3}$ |
| 60 random box and layer cases (1 to 3 layers, random $\hat{\mathbf n}$, every third case starting on $z=0$) against a separately written box/layer ray oracle integrated with a $2\times10^6$-point midpoint rule | worst relative difference $5.9\times10^{-10}$ |
| entrance-face start exiting through $z=0$; grazing side exit; segment ending on the exit face | $8\times10^{-13}$, $4\times10^{-11}$, $3\times10^{-13}$ |
| laterally infinite layered and single slab, 40 cases | $3.7\times10^{-9}$ |
| groove (12 cases) against a dense midpoint rule over `escape_distance_ang`, with $N=10^5,10^6,10^7$ | $1.1\times10^{-4}$, $5.8\times10^{-6}$, $4.6\times10^{-7}$, converging as $1/N$ as the jumps require |

`pyrite-dev test tests/montecarlo/spectrum/test_segment_escape.py tests/montecarlo/spectrum/test_spectrum_cuda_cheap_hoists.py` gives 15 passed and 1 skipped (CUDA).

**Observations (not discrepancies).**

- `_cut_at_zero` returns `start` itself when `start == end`. A constant quantity whose value in Å falls in $(0,1)$ therefore adds a spurious cut. One example is the $z$-face exit-point term $f_z-z_b$ when a layer boundary lies within 1 Å of the exit face. An extra collinear cut leaves the result exact by split additivity, so this costs only a piece.
- The cut set relies on the documented precondition that the layers are contiguous and span $[0,T]$ with $T=$ `thickness_ang` (`_stack_tau` docstring). `segment_escape_paths` does not enforce it. A stack ending above $T$ would need an extra exit-point cut at its last $z_{\rm bot}$.
- The groove oracle `escape_distance_ang` is the separately ledgered `blazed-groove-geometry` claim. This check covers only the averaging over it.

**Verdict:** `rederived`. The derivation matches the implementation symbolically, and it matches numerically to the brute-force resolution. The CUDA hardware parity run, the #176 split ladder and the line-route quantification are still pending. They do not affect this verdict.

## Fresh-context verification of the issue #181 incoherent-line extension (2026-09-26)

A separate context that did not write the implementation verified the extension. It read the ledger row and the section above, derived the result below, and only then read `segment_escape.py::{segment_escape_pieces,piece_mean_transmission}`, `montecarlo/spectrum/cxr/_batched.py::_batched_incoherent_block`, `montecarlo/spectrum/cxr/_per_hkl.py::_accumulate_reflection` and `montecarlo/spectrum/cxr/_setup.py::_prepare_spectrum`.

**Parseval.** With $h(t)=e^{-\tau(t)/2}$ on $[0,t_L]$ and zero elsewhere, Plancherel gives $\int\lvert\hat h(q)\rvert^2dq=2\pi\int_0^{t_L}e^{-\tau}dt=2\pi t_L\langle e^{-\tau}\rangle$. The kept shape integrates to $\int t_L^2\operatorname{sinc}^2(qt_L/2)\,dq=2\pi t_L$. So $T=\langle e^{-\tau}\rangle$ reproduces the exact integrated yield and $T=e^{-\bar\tau}$ undercounts it (Jensen). This matches {eq}`eq-segment-escape-line`. The same identity is the coherent route's $\int\lvert F\rvert^2dv=\pi\langle e^{-\tau}\rangle$ (`coherent-formation-absorption`, verified the same day).

**Padded layout.**

- `segment_escape_pieces` scatters the flat `segment_escape_paths` rows to slot `arange - (cumsum(counts) - counts)[owner]`. That is correct because `owner` ascends. Padding slots hold zero fraction and zero paths, so they add $0\cdot\langle e^{-0}\rangle=0$.
- `piece_mean_transmission` returns $\sum_pf_p\,\langle e^{-\tau}\rangle_p$ with $\tau=\sum_K\mu_K\ell_K$, and its broadcasts are $(N,1,K)\times(N,M,K)$.
- In the batched block, $\mu$ is `mu[..., None]`, shape $(n_b,N_g,1)$, on the single slab (the batched route has no layers).
- In the per-hkl route, $\mu$ is stacked per layer in the order of `layers`, the same order the paths use. The groove takes the absorber $\mu$ and the single slab the tabulated `mu_i`, as the midpoint code did.
- Rows align with `idx`, because the incoherent route does not expand pieces and the pieces are cut after `_clip_segments_to_cutoff`.
- `_cxr_weight_core` now takes $T$ directly.
- No incoherent line path still evaluates a midpoint $e^{-\mu L}$.

**Independent oracle** (scratch script, CPU backend). The absorbed-to-transparent ratio of `mc_cxr_spectrum` (incoherent; transparent means the piece paths are zeroed) is compared with a separately written $2\times10^6$-point midpoint mean of $e^{-\tau}$ along the segment. The oracle uses its own geometry: slab exit through $z=0$; box minimum over the $z=0$ and $+x$ faces; layered overlap of the exit ray with each layer. $\mu$ is captured from the run.

| case | code ratio | brute-force mean | relative difference | shape residual |
| --- | --- | --- | --- | --- |
| slab, batched, 1 and 5 pieces | 0.5590590948 | 0.5590590948 | $1\times10^{-14}$ | $8\times10^{-16}$ |
| finite box with face switch, batched, 1 and 5 pieces | 0.7208540402 | 0.7208540402 | $3\times10^{-15}$ | $4\times10^{-16}$ |
| Cu film on hopg, crossing the interface, per-hkl, 1 and 5 pieces | 0.2262001498 | 0.2262001498 | $2\times10^{-13}$ | $4\times10^{-16}$ |

`tests/montecarlo/spectrum/test_line_segment_escape.py` and `test_segment_escape.py` pass.

**Observation.** With the coherent slice, single-segment coherent and incoherent spectra agree in $v$-integral but not in energy integral: they differ by $1-O(\delta)$ through the two routes' different $dv/dE$ (measured $0.99977$ at hopg 002, 100 keV). They also differ by the $O(\delta)$ line-centre offset. See `coherent-formation-absorption`.

**Verdict for the extension:** `rederived`. It matches symbolically and numerically to the oracle's resolution. The #176 verdict above is unchanged.

## Status

`rederived` (fresh-context re-derivation above, 2026-09-25; issue #181 incoherent-line extension verified 2026-09-26). Human sign-off pending.

Hardware follow-up (2026-09-26, RTX 5080):

- CUDA parity: `test_spectrum_cuda_cheap_hoists.py`, `test_segment_escape.py`
  and `test_characteristic.py` pass under `PYRITE_MC_BACKEND=cuda
  PYRITE_TEST_BACKEND=cuda`. The box/layer oracle tests now bound the
  endpoint-path rounding at REAL (`tau eps`); CUDA misses of the old fixed
  `1e-10` were 1.2e-9 and 7e-9 relative.
- hopg split ladder (100 keV, 2 um, 30 deg, 20000 e x 3 seeds): C K and
  bremsstrahlung yields are flat in k (ratio 1.0000 at k = 8 and 32, Mott
  and ELSEPA); ELSEPA - Mott C K is -0.02 % at every k (was -15.7 % under
  the midpoint rule).
- PXR/CBS `spec_escape_only`, k = 32 over k = 1: +2.0 % (Mott) and +2.8 %
  (ELSEPA) on the midpoint escape (#176 tree); +1.0 % and +0.25 % with #181.
  The 3509 eV peak (-5.2 % / -3.1 %) does not move with #181: the
  transparent control grows there while raw `spec` is flat, so it is
  formation-time broadening leaving the peak window. The residual ~1 % Mott
  drift is accepted.

## Separated planar layers in a finite prism (issue #2112)

The earlier contiguity caveat can be removed if the cut set includes both
ends of every material interval. Let $u$ be the fractional distance along a
straight source segment inside the prism, $z(u)$ its depth, and
$w(u)=z(u)+n_z D(u)$ the photon exit depth. Between switches of the first
exit face, both depths are affine. For a disjoint layer $[a_i,b_i]$ and a
fixed unit observation direction with $n_z\ne0$, changing the integration
variable in the Beer–Lambert path integral from distance to depth gives

$$
\ell_i(u)=\frac{\max\{0,\min(b_i,\max(z,w))-\max(a_i,\min(z,w))\}}{\lvert n_z\rvert}.
$$

For $n_z=0$ the full distance $D$ belongs to the layer containing the
source, with zero path in every other layer. Vacuum contributes zero optical
depth. Paths in Å times attenuation coefficients in inverse Å give a
nonnegative, dimensionless $\tau=\sum_i\mu_i\ell_i$ for either ray direction.

The depth ordering can change only where $z$ or $w$ meets a layer edge,
since $w-z$ has fixed sign. At a gap, the preceding upper edge and the next
lower edge are distinct. A side exit crossing either edge can change the
slope even for a source confined to one layer. Cutting at both gives affine
paths on each open piece, so its fractional length weights
{eq}`eq-segment-escape-mean`. Closing a gap merges the two cuts. Setting
all attenuation coefficients to zero restores unit transmission.

**Comparison.** `_segment_escape_paths` takes the union of all interior
layer endpoints and tests each against the source and every candidate
exit. The outer prism planes add no interior crossing while a face is
active. `_layer_path_length` clips in ray distance, equivalent to the depth
overlap above, and assigns lateral rays to half-open layers. The existing
direction and piece-fraction thresholds still apply.

For a CPU check, take coordinates in Å, layers from 0 to 5 and 6 to 10,
and a source at depth 1 moving from $x=-2$ to $x=2$. With
$\hat{\mathbf{n}}=(1,0,1)/\sqrt{2}$ the side at $x=4$ gives $w=5-x$.
The predicted fractions are $1/4,1/4,1/2$. In source-layer-first order
the paths at the four successive endpoints, in units of $\sqrt{2}$ Å, are
$(4,1),(4,0),(4,0),(2,0)$. The routine reproduced these values within
$10^{-14}$ Å (roundoff at this scale), including after reflecting the entire
geometry and ray about depth 5. **Verdict** `rederived`.

## Disjoint oriented boxes on the host

Validation: `segment-escape-average`. The independent derivation covers
the shared escape pieces and their expansion for coherent formation.
The inputs are prevalidated straight material segments in Å and one
unit observation direction in the assembly frame. There is no device,
curved surface or full coherent spectrum qualification here.

Parameterize the segment by $u$ from zero to one. In each box frame
the ray starts at $q_j(u)=a_j+b_j u$ and has direction $d_j$.
For $d_j\ne0$ the two face distances $(\pm h_j-q_j)/d_j$ are affine.
Take the largest near distance including zero and the smallest far
distance. Their positive difference gives the forward chord. A parallel
axis requires $-h_j\le q_j<h_j$.

Cut at changes of ordering within each box and at parallel band edges.
On an open piece the active faces and the hit decision are fixed.
Select them at the midpoint and extend that affine chord to **both**
ends from inside the piece. This preserves jump limits even if a
near-parallel pair of roots rounds to one cut. Combine lengths in
occurrence order with inverse Å coefficients for dimensionless optical
depth. The earlier Beer–Lambert mean applies on each piece. Weighting
by the original length fractions gives unity in the transparent limit.

Two analytic checks in `test_segment_escape.py` use a source spanning
$-2\le x\le2$ Å, observed along positive z.

* A plate shadow over the middle half gives transmission
  $e^{-1/2}(1+e^{-1})/2$ with source depth $1/2$ and plate depth one.
  Exact parallel and signed $10^{-40}$ transverse directions agree.
  The formation expansion retains start offsets 0, 1 and 3 Å along the
  parent flight, with the original clock advanced by offset over $\beta$.
* Rotating a box to give $|x|+|z-4|\le1$ gives a chord
  $2\max(0,1-|x|)$ Å. At $\mu=1/2$ inverse Å with transparent source,
  direct integration gives $1-1/(2e)$ in either direction of travel.

### Boolean combinations of oriented boxes

For each occurrence, compare the affine face distances across all its
leaves, including the zero distance. Between successive cuts their order
is fixed. Parallel faces use the same half-open bands as above. Each
open interval between consecutive ray crossings has a fixed set of
containing leaves. Evaluate the Boolean expression on that set and add
the interval length exactly once when true. Coincident faces contribute
zero intervening length. The result is an affine sum per occurrence,
including both skins of a hollow body. Evaluate both ends from inside
the piece before applying the same transmission or complex field integral.

An independent check uses a slab and a diamond with common midplane and
chords $2$ and $4-2|x|$ in Å over $-2\le x\le2$. Union and intersection
select the maximum and minimum. Subtracting the diamond from the slab
leaves $\max(0,2|x|-2)$. The mean lengths are 2.5, 1.5 and 0.5 Å in
either direction. A second check cuts a rectangular cavity and compares
the complex field to the weighted sum of two constant optical depths.
These checks cover CPU escape paths for planar box leaves only.

### Convex STL shells on CPU

Each reviewed outward triangle supplies a supporting plane through $a$
with normal $p=(b-a)\times(c-a)$ in the assembly frame. For an origin
$r(u)$ in Å and unit ray $n$, impose $p\cdot(r(u)+tn-a)\le0$.
When $p\cdot n$ is positive the upper bound on $t$ is
$p\cdot(a-r(u))/(p\cdot n)$. A negative denominator gives a lower bound.
Clamp entry at zero. A parallel plane gates the ray by the sign of its
numerator. Reject a segment lying in that plane. The same ordering cuts
and one-sided affine chords as for boxes now apply. This uses floating
point plane intersections for scoring, distinct from exact mesh predicates
in the flight navigator. Coplanar triangles impose the same inequality.
Keep one triangle per exact local plane before rotating the normals, so
a triangulation diagonal never introduces a second exit normal. The
triangulated box cap reproduces planar coherent and incoherent spectra.

Independent review rederived the downstream chord for the shifted test
tetrahedron, $1.5\times10^7-3x-1.5y-z$ Å for coordinates in Å. Upstream
escape through the base reproduces the planar line spectrum in both modes.

### Reconstructing a surface endpoint

A stored midpoint plus half the displacement can reconstruct an endpoint
one binary64 step outside a box. For a validated single emitting box,
check the local coordinates against the same roundoff scale used by the
flight validator. Per axis this is 16 machine epsilons times the sum of
the half size and absolute projected coordinate terms for the endpoint
and center. Clamp only exterior coordinates within that allowance to
the face. Convexity then guarantees zero forward entry throughout the
open flight. This box correction leaves passive screens, Boolean leaves,
mesh planes and charged flight clocks unchanged.

### Finite cylinders on the host

In local transverse coordinates let $p$ be the source point in Å,
$d$ the transverse observation direction and $s=|d|$. For $s>0$ the
signed impact parameter is $b=(d_x p_y-d_y p_x)/s$. At constant $b$
the side distances $(-p\cdot d/s \pm \sqrt{R^2-b^2})/s$ are affine
in flight fraction. Clip them against the cap distances and zero.
When $b$ varies, put $C=d_x p_y-d_y p_x$. This is affine in flight
fraction. If its endpoints have the same strict sign, its smallest
absolute value occurs at an endpoint. Therefore

$$
C_0 C_1 > 0,\qquad \min(C_0^2,C_1^2) \ge R^2(d_x^2+d_y^2)
$$

certifies zero radial chord everywhere. The squared comparison uses
exact ratios of the represented local coordinates before division.
Equality allows a tangent at one endpoint with zero one-sided length.
Opposite signs can hide a central crossing. In the remaining cases
a sufficient condition for affine paths is that both cap tracks
stay strictly inside the disk. For a source between the caps,
only the forward cap $c$ is needed. Write $(u,v,w)$ for the local
unit observation direction with $w\ne0$. Check the source radius
and its forward projection at each flight endpoint in local Å,

$$
x^2+y^2<R^2,\qquad
(wx+u(c-z))^2+(wy+v(c-z))^2 < w^2 R^2.
$$

The comparison uses exact ratios of the represented local inputs.
Both tracks are affine, so disk convexity covers every intermediate
point and the entire chord connecting it to the forward cap.
At axial incidence the tests coincide. For a source outside the
axial band, the forward projection alone cannot certify entry.

For $s=0$, clip the source line to the open disk instead. A diameter
parallel to x at y = 3 in a disk of radius 5 has width 8, covering
half the flight from x = −8 to x = 8. A stationary projection at the
rim has zero length. Computing the squared residual before rounding
preserves a point just inside the rim and excludes an exact tangent
with transverse direction proportional to (3, 4).

Independent re-derivation found that rounding a norm to the radius
erased a 2 Å axial chord and that normalizing a tangent direction
created a spurious chord. After the exact predicate repair the verifier
confirmed the interior and exterior limits, 13 tangencies, the moving
shadow and the cap reconstruction bound in both directions.

The [CPU field reference](coherent-formation-absorption.md#transverse-cylinder-in-the-cpu-field-reference)
also treats cylinder shadows with varying impact. Apply the
[forward clamp](coherent-formation-absorption.md#forward-clipping-from-arbitrary-source-positions)
before integrating, including for a source inside the cylinder. For an
oblique view, split at the [cap rims](coherent-formation-absorption.md#oblique-finite-cylinder-shadows)
and divide the clipped transverse chord by $s$.
For rays parallel to the caps, $s=1$. Split the source at both cap
heights and use the lower-inclusive, upper-exclusive height test on
each open interval. Outside the height range the chord vanishes. For an upstream source, subtracting the two positive
side distances gives $2\sqrt{R^2-b^2}$ between the tangencies.
Translating either endpoint along the ray leaves the cross product
unchanged. The diagonal regression compares offsets of 10 and
$10^{12}$ Å per coordinate. Computing the determinant before rounding
prevents the large offset from contaminating the shadow.

The CPU [characteristic scorer](characteristic-radiation.md#assembly-escape)
uses the joint field integral with zero phase and doubled attenuation
coefficients for overlapping cylinder shadows and the analytic
mean on affine intervals. Endpoint-only pruning is bypassed for assembly
flights because the largest transmission can occur between the endpoints.

## Nonconvex mesh escape

A [partitioned shell](../beam-transport/general-csg-navigation.md#embedded-stl-partitions)
has one optical column. Transform each cell's anchors from mm to Å and
rotate its outward normals. For a fixed observation direction each
plane distance is affine along the source. Split at ordering changes,
zero crossings and parallel gates. Intersect inside each cell and union
the forward spans before taking one-sided endpoint lengths.

For a hexagonal annulus of circumradii 1 and 2 mm, a ray parallel to
positive $y$ at $|x|<0.5$ mm crosses two walls of thickness $\sqrt{3}/2$ mm
each. With $\mu/2=\delta E/(\hbar c)=10^{-7}$ per Å and zero vacuum phase,
the mean field is $\exp[-(1+i)\sqrt{3}]$. The fixture has 69 plane uses
before sharing and 19 after. Allow two parts in ten million for binary32
STL vertex rounding.

For the square frame and its shear $x'=x+sy$ with $s=1/2$, follow
$x'=-1+sy$ mm across $-1<y<1$ mm and observe along positive $x'$.
The remaining path is 1.5 mm inside the bore band and 2.5 mm outside.
Each occupies half the source. With intensity coefficient $4\times10^{-8}$
per Å, mean transmission is $(e^{-0.6}+e^{-1})/2$. Setting $s=0$ gives
the same lengths. Persistent coplanarity and edge ties can still cause
refusal even on extensions of internal cuts.

### Face-ending mesh flights

A reconstructed endpoint can lie just outside a supporting plane even
after the original midpoint and both half-flights pass the contiguous
mesh check. For an emitting shell, use only supports shared by all
cells up to their first branch. Their negative sides contain the entire
union. Never adjust a passive plane or an internal cut.

Let $p$ be the outward normal, $a$ a common anchor in Å, $q=p\cdot(r-a)$
the residual at one endpoint and $q'$ its value at the other. A repair
requires $q>0>q'$. For displacement $d$ between endpoints and
componentwise scale $s=\max(|r_0|,|r_1|)+|d|$, impose

$$
q\le 16\epsilon |p|\cdot(s+|a|),\qquad
\frac{q}{q-q'}\,d\cdot d\le16\epsilon |d|\cdot s,\qquad
\frac{q}{q-q'}\le\sqrt{\epsilon}.
$$

The first allowance covers binary64 endpoint reconstruction and plane
subtraction, using the same 16-operation margin as the box check.
The second projects position uncertainty onto the flight. A large
fixed transverse coordinate cannot hide a long grazing excursion.
The last requires at least half the binary64 significand in the retained
fraction. Set only the exterior residual to zero before clipping.
The limit checks retain resolved overshoots, short ambiguous flights
and passive shadows. No charged trajectory or phase clock changes.

At seed 19 the saved HOPG histories exposed a roughly
$1.8\times10^{-12}$ Å overrun at a 10000 Å cap. A dent on the distant
side leaves the measured chords unchanged. The test compares each
reflection against the slab for 48 histories and for adaptive replay
in blocks of 7 and 13.

## Cylinder wall endpoints

For axial photon observation, project the emitting flight onto the
transverse disk. Let $v$ be its projected displacement in Å, $u=v/|v|$,
$b$ the signed impact parameter and $h=\sqrt{R^2-b^2}$ the half chord.
The permitted interval in $s=u\cdot x$ is bounded by $\pm h$.
For an endpoint beyond this interval the exterior fraction is
$f=(|s|-h)/|v|$. This measures distance along the flight even at grazing
incidence, where a small radial error alone provides no such bound.

For a prevalidated emitting cylinder require a positive chord and
nonzero projected displacement. Bound the excess by the componentwise
box reconstruction allowance projected onto $|u|$. Apply the same
flight-length and fractional limits as for mesh endpoints above, with
$f$ in place of $q/(q-q')$. Clamp only the disk coordinate to the nearest
wall. Passive shadows, tangencies and stationary projections retain
their original gate. The cap distance, velocity and phase clock are
unchanged.

The 30 keV HOPG test uses a 4000 Å radius, 10000 Å height and a 1000 Å
FWHM incident spot. Some electrons exit through the side. Along the
positive cylinder axis the escape length from every interior point
equals the distance to the top cap. The planar reference uses these
same finite-cylinder electron tracks. At seed 19 the live 002 line
masses, stopping prefix, mean and relative standard error match the
fixed population prefix for blocks of 7 and 13 histories.

## Cylinder panels for dispersive lines

Let $q>0$ be the transverse speed of the unit observation ray.
Along the source flight, the transverse coordinates $p,b$ parallel
and perpendicular to that projection vary affinely. The radial
intersections in Å are $(-p\pm s)/q$ with $s=\sqrt{R^2-b^2}$.
Clip to the forward ray and both caps. Split at every change of
active bound before interpolating. On each interval the path is
affine plus $m s/q$ for $m=0,1,2$ active walls. The axial case
uses disk membership and caps alone.

Since $d^2s/db^2=-R^2/s^3$, the minimum half chord at an endpoint
sets a curvature bound $M=mR^2/(q s_{\min}^3)$. By the linear
interpolation remainder the secant underestimates the path by at
most $M(\Delta b)^2/8$. The slope changes by at most $M|\Delta b|$.
{source}`src/pyrite/montecarlo/spectrum/_curved_lines.py::_panel_count`
limits these to 0.01 Å and 0.001 per cylinder. The first bound
multiplied by each linear attenuation coefficient and summed bounds
absolute error in mean Beer transmission at fixed energy, since
$|\partial_\tau e^{-\tau}|\le1$ for nonnegative depth. Constant
impact and cap-only paths are exact. An active tangent has no finite
slope bound. The reference refuses that case and limits a curved
flight to 4096 panels.

Independent review used radius and half-height 10000 Å, endpoints
$(0,-3000,0)$ and $(0,3000,6000)$ Å and ray $(0.8,0,0.6)$.
The 363 panels gave a maximum midpoint defect below 0.000865 Å
against the smaller of the forward cap and wall distances.

When a uniform grid would exhaust more than the remaining flight
budget, the CPU bisects the interval and recomputes $M$ on each half.
It repeats until each run needs at most 32 uniform panels. Each run
takes the largest count required by any cylinder. The open interval
has fixed contacts, so the same curvature proof applies separately to
each run. Every pending run needs at least one panel. The algorithm
refuses a split if that lower bound exceeds the remaining budget or
the midpoint cannot be represented strictly between its endpoints.

For a transverse ray from impact 0 to 9000 Å with radius 10000 Å,
the worst curvature over the whole interval would require over 10000
panels. Independent review found 2140 panels in either direction.
The maximum path defect was below 0.001212 Å at the points where
the derivative equals the secant slope. A tangent remains excluded.

## Continuum from one assembly occurrence

For a prepared CPU assembly the attenuation rows follow the occurrence
order, including passive filters. The emitting composition supplies the
cross section. Multiply each piece's mean transmission by its fraction
of the original row length. Sum the contributions before normalizing
by the original primary count.
A validated source can use endpoint roundoff
repair without computing the line dispersion gradient.

For the oblique foil regression the normal component is 0.8, so the
10000 Å aluminium column gives 12500 Å of path. Reordering the
occurrences leaves that column unchanged. A source-local stopping
table still uses row zero even if the emitting occurrence is second.
For a constant stopping magnitude of 0.2 keV/Å, a frozen 16 keV row
reaches a 15 keV cutoff after 5 Å. Retain the initial point and move
the midpoint back by 7.5 Å along a 20 Å flight. The test compares
against this explicitly shortened stack and checks a grazing endpoint
one binary64 spacing outside a box face.

For a varying side chord use the same secant panels as for dispersive
lines, without computing a dispersion gradient. Each secant underestimates
the path by at most $\epsilon=0.01$ Å per cylinder. For nonnegative
attenuation coefficients in inverse Å, the relative excess of the mean
transmission is bounded by $\exp(\epsilon\sum_j\mu_j)-1$ over the
curved occurrences. This follows pointwise and survives averaging
with positive weights.

The CPU regression compares a carbon cylinder of radius 10000 Å with
a box whose forward column is that radius. For a flight along $y$
from 0 to 4000 Å viewed along $+x$, the ratio of the spectra is the
uniform mean of $\exp[\mu(R-\sqrt{R^2-y^2})]$. A 32-node Gauss–Legendre
integral checks this ratio independently of the panel partition.

## Direct triangle projection

For each [projected triangle](../beam-transport/general-mesh-navigation.md#triangle-shadows)
with outward normal $n$ through $a$, write $t=n\cdot(a-p)/(n\cdot d)$
in Å and $s=\operatorname{sign}(n\cdot d)$. The length $L=\sum s t$
adds exits and subtracts entries. For a convex source this leaves
one exit. Evaluate the affine sum at each one-sided endpoint before
rounding and use the same Beer integral as for planes. Independent
review recovered a mean 1.5 mm for the 33-sided annulus near-wall
flight. Transverse pieces match direct midpoint queries.
