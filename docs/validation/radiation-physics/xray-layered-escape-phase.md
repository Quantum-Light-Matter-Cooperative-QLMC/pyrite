(validation-xray-layered-escape-phase)=
# xray-layered-escape-phase

## Claim (from the ledger row, before reading implementation bodies)

- **ID:** `xray-layered-escape-phase` (issue #1180, commit `76feb0a90`)
- **Quantity:** through a $K$-layer absorber stack, the escape-leg phase of a flight-grouped CXR row is $-\omega(E)\sum_l\delta_l(E)L_l$, with $\delta_l=1-\operatorname{Re}\sqrt{1+\chi_{0,l}}$, $\chi_{0,l}=-(r_e\lambda^2/\pi)\sum_i n_i(f_{1,i}+if_{2,i})$ from layer $l$'s composition, and $L_l$ the straight escape path along $\hat{\mathbf n}$ inside layer $l$. On each linear escape piece every $L_l$ is affine, so the formation argument becomes $v=a_{\rm vac}(E-E_{\rm vac})-\sum_l\delta_l\omega\,\Delta L_l/2$ and the attenuation $\tau=\sum_l\mu_lL_l$.
- **Builds on:** `xray-in-medium-propagation-phase`, `xray-chi-zero`, `self-absorption`, `coherent-formation-absorption`.
- **Units:** lengths in Å, photon energy $E$ in eV, $\omega=E/\hbar c$ in Å$^{-1}$, $n_i$ in atoms/Å$^3$, $r_e$ and $\lambda$ in Å; $\delta_l$, $v$, $\tau$ dimensionless.
- **Stated assumptions:** kinematic emission; straight, refraction-free escape along $\hat{\mathbf n}$; sharp planar interfaces; no interface reflection or transmission loss; the in-medium resonance root keeps the emitting crystal's $\delta$.

## Independent derivation

### Per-layer index

For a medium of atomic number densities $n_i$ (Å$^{-3}$), the forward-scattering susceptibility is the $\mathbf g=0$ term of `xray-chi-zero` with the unit-cell sum $\sum_{\rm cell}f_i/V_{\rm cell}$ replaced by $\sum_i n_if_i$:

$$
\chi_{0,l}=-\frac{4\pi r_e}{k^2}\sum_in_if_i(E)
=-\frac{r_e\lambda^2}{\pi}\sum_in_i\bigl(f_{1,i}+if_{2,i}\bigr),
\qquad k=\frac{2\pi}{\lambda}=\omega .
$$

Then $n_l=\sqrt{1+\chi_{0,l}}$ and $\delta_l=1-\operatorname{Re}n_l\approx(r_e\lambda^2/2\pi)\sum_in_if_{1,i}>0$. With $\lambda=2\pi\hbar c/E$, $\lambda^2\propto E^{-2}$; $\delta_l$ is dimensionless (Å $\cdot$ Å$^2\cdot$ Å$^{-3}$). If the layer has the crystal's basis composition at the crystal's density, $\sum_in_if_i=\sum_{\rm cell}f_i/V_{\rm cell}$ (forward, so no Debye–Waller or structure phase), and $\delta_l$ equals the crystal's $\delta$ exactly.

### Escape-leg phase through $K$ layers

Use $c=1$, so $t$ and lengths share Å and $\omega$ is in Å$^{-1}$. A row (point emitter) at $(t_j,\mathbf r_j)$ radiates toward a far detector at $R\hat{\mathbf n}$. Along the straight escape ray, the photon crosses layer $l$ over a geometric length $L_l(\mathbf r_j)\ge0$ (zero for layers the ray does not cross) and then the vacuum leg $L_{\rm vac}$. The Fourier phase of the observation-time kernel $e^{i\omega t_{\rm obs}}$ is

$$
\Phi_j=\omega\Bigl(t_j+\sum_l\operatorname{Re}n_l\,L_l+L_{\rm vac}\Bigr)-\mathbf g\cdot\mathbf r_j .
$$

The straight path is $\sum_lL_l+L_{\rm vac}=\lvert R\hat{\mathbf n}-\mathbf r_j\rvert=R-\hat{\mathbf n}\cdot\mathbf r_j+O(1/R)$. Substituting $\operatorname{Re}n_l=1-\delta_l$,

$$
\Phi_j=\omega R+\omega\bigl(t_j-\hat{\mathbf n}\cdot\mathbf r_j\bigr)-\mathbf g\cdot\mathbf r_j
\;\boxed{-\;\omega\sum_l\delta_lL_l(\mathbf r_j)} .
$$

$\omega R$ is common to all rows of a reflection and drops from $\lvert\sum\rvert^2$. The imaginary part of each $n_l$ multiplies the amplitude by $e^{-\omega\operatorname{Im}(n_l)L_l}$ (sign set by the absorbing branch), i.e. $e^{-\mu_lL_l/2}$ with $\mu_l=2\omega\lvert\operatorname{Im}n_l\rvert$. Over the stack the amplitude is $e^{-\tau/2}$ with $\tau=\sum_l\mu_lL_l$, which is the Beer–Lambert stack attenuation of `self-absorption`. Phase and attenuation act on the same per-layer paths. Taking the real part of $n_l$ only in the phase avoids double counting the absorption already in $\tau$.

### Affine pieces and the formation argument

Let a row be a straight piece $\mathbf r(t')=\mathbf r_c+\mathbf v\,t'$, $t'\in[-T/2,T/2]$. For a planar stack, each $L_l(\mathbf r)$ is piecewise affine in $\mathbf r$. Its kinks are where the emitter crosses an interface, or where the exit face changes for a finite lateral extent. Between kinks, every $L_l$ is affine in $t'$: $L_l=L_{l,c}+(\Delta L_l/T)t'$, with $\Delta L_l=L_l(\text{end})-L_l(\text{start})$ ordered along travel. As in `coherent-formation-absorption`, with $s=2t'/T$,

$$
\frac{d\Phi}{ds}=\frac T2\bigl[\omega(1-\mathbf v\cdot\hat{\mathbf n})-\mathbf v\cdot\mathbf g\bigr]-\omega\sum_l\delta_l\frac{\Delta L_l}{2}
=a_{\rm vac}(E-E_{\rm vac})-\sum_l\delta_l(E)\,\omega(E)\,\frac{\Delta L_l}{2}\equiv v,
$$

$$
\frac{\tau}{2}=\frac{\tau_c}{2}+qs,\qquad q=\frac{\tau_{\rm end}-\tau_{\rm start}}{4}=\frac14\sum_l\mu_l\Delta L_l .
$$

The formation factor $F=e^{-\tau_c/2}\sinh w/w$ with $w=iv-q$ is otherwise unchanged. The inter-piece phase uses the midpoint value $-\omega\sum_l\delta_lL_{l,c}$, where $L_{l,c}=(L_l^{\rm start}+L_l^{\rm end})/2$ is exact because each $L_l$ is affine. Pieces must be cut at every emitter interface crossing. Otherwise the slope of the emitter's own layer (and of layers it leaves) changes inside the piece, and neither $v$ nor $q$ is constant.

### Planar front-escape geometry (closed form for the checks)

Take layers $0\le z<z_1$ (layer 1), $z_1\le z<z_2$ (layer 2), …, and escape through the entrance face $z=0$ with $n_z<0$. For an emitter at depth $z$,

$$
L_l(z)=\frac{\max\bigl(0,\min(z,z_l)-z_{l-1}\bigr)}{\lvert n_z\rvert}.
$$

For $K=2$, this gives $L_1=\min(z,z_1)/\lvert n_z\rvert$ and $L_2=\max(z-z_1,0)/\lvert n_z\rvert$. For escape through the back face of a finite stack, the same expression applies with depths measured from that face. Two rows at depths $z_a,z_b$ in a C film ($0<z<d$) on a Si substrate, at a common emission time-and-transverse geometry, differ in escape phase by

$$
\Delta\Phi_{ab}=-\frac{\omega}{\lvert n_z\rvert}\Bigl[\delta_{\rm C}\bigl(\min(z_a,d)-\min(z_b,d)\bigr)+\delta_{\rm Si}\bigl(\max(z_a-d,0)-\max(z_b-d,0)\bigr)\Bigr].
$$

### Limiting cases (derived)

1. **$K=1$:** $-\omega\delta L_{\rm esc}$, $v=a_{\rm vac}(E-E_{\rm vac})-\delta\omega\Delta L/2$, $\tau=\mu L$. This is exactly `xray-in-medium-propagation-phase` plus `coherent-formation-absorption`.
2. **Identical adjacent layers ($\delta_1=\delta_2$, $\mu_1=\mu_2$):** $\sum_l\delta_lL_l=\delta(L_1+L_2)$. The internal interface only adds a piece cut, and since the grouped sum is split invariant the pieces reassemble the uncut result.
3. **Transparent, non-refracting overlayer ($\delta_l,\mu_l\to0$):** the layer contributes nothing to $v$, $\tau$ or the phase, so it acts as vacuum.
4. **Normal exit ($\hat{\mathbf n}=-\hat{\mathbf z}$):** $\Delta L_l=-\hat{\mathbf n}\cdot\Delta\mathbf r$ inside the emitter's layer, so the refractive slope is $\delta_{\rm emit}\omega\,\mathbf v\cdot\hat{\mathbf z}$. Only the emitter's own layer contributes to the slope, and the layers above add a constant phase per piece.
5. **Sign:** $\delta_l>0$ lowers the optical path's phase relative to vacuum. A deeper row (larger $L$) lags by $-\delta\omega\,\Delta L$, the same sign as the single-slab claim.

## Cheap filters

| Filter | Result |
|---|---|
| Units | pass: $r_e\lambda^2n_i$ is dimensionless (Å$\cdot$Å$^2\cdot$Å$^{-3}$); $\delta_l\omega L_l$ is Å$^{-1}\cdot$Å; $a_{\rm vac}(E-E_{\rm vac})$ is eV$^{-1}\cdot$eV; $\mu_lL_l$ is Å$^{-1}\cdot$Å |
| $K=1$ | pass: reduces to `xray-in-medium-propagation-phase` and `coherent-formation-absorption` |
| Identical layers | pass: $\delta(L_1+L_2)=\delta L$ |
| Sign | pass: the refractive term has the sign of the vacuum retardation, because both come from one optical path; $\tau$ and the phase run over the same $L_l$ |
| Notation | pass: ledger row, `composition_refractive_decrement` docstring, `_layer_delta_omega` docstring and the grouped-kernel docstrings state the same $-\omega\sum_l\delta_lL_l$, $\tau=\sum_l\mu_lL_l$ |

## Implementation comparison (read after the derivation)

Commit `76feb0a90`.

**Per-layer decrement.** `materials/crystal.py::composition_refractive_decrement` computes

```text
S = sum_i n_i * ((Z + f') + 1j*f'')        # use_henke=True
lam = HC_EV_ANG / E
chi = -R_E_ANG * lam**2 / pi * S
delta = 1 - sqrt(1 + chi).real
```

This is the derived $\chi_{0,l}$ and $\delta_l$ term for term, with $\lambda$ in Å from `HC_EV_ANG` $=12398.4198$ eV Å and $r_e=2.8179403\times10^{-5}$ Å. It uses the same Henke convention ($f_1=Z+f'$) and the same exact square root as `chi_0`/`refractive_index`, with the per-cell sum $\sum_{\rm cell}f/V_{\rm cell}$ replaced by $\sum_in_if_i$. With `use_henke=False` it keeps only $Z$, matching `chi_0(use_henke=False)`.

**Tabulation.** `cxr/_setup.py::_layer_delta_omega` stacks $\delta_l(E)$ over the layers (`for *_, comp in layers`, the `(z_top, z_bot, comp)` format of `_stack_tau`). It forms them in float64, casts to `REAL`, and multiplies by `omega_grid` $=E/\hbar c$ (Å$^{-1}$), giving a $(K,n_E)$ grid. It uses the same `use_henke` as the crystal's `delta_omega_grid`.

**Per-layer paths.** `expand_escape_pieces` now returns `segment_escape_paths`' $(n,K)$ piece-end paths when `layers` is given (scalar $(n,)$ otherwise). `segment_escape._escape_paths_at` builds them from `materials.attenuation::_layer_dz` (slab) or `_layer_path_length` (finite footprint), each times $1/\lvert n_z\rvert$ or capped at the prism exit distance. These are the same two helpers `_stack_tau` sums for $\tau$, so the phase and the attenuation run over identical $L_l$. `_layer_dz` for $n_z<0$ is $\max(\min(z,z_{\rm bot})-z_{\rm top},0)$, which is the derived $L_l(z)\lvert n_z\rvert$. For $n_z>0$ it is the mirror (back-face) form. `_segment_escape_paths` cuts every row at each internal interface $z$ (`boundaries = layers[1:]`). For a finite footprint it also cuts where an exit-ray point crosses a layer boundary and at face switches. Ends are extrapolated from the 1/4 and 3/4 samples, so each $L_l$ is affine on every piece, as the derivation requires.

**Formation lines.** `cxr/_formation.py::_formation_cxr`, layered branch:

```text
mu = stack(mu_layers, axis=1)                  # (n, K), mu_l at E_r (_per_hkl)
tau_start = (mu * L_start).sum(axis=1); tau_end = (mu * L_end).sum(axis=1)
half_dL = 0.5 * (L_end - L_start)              # (n, K)
L_esc_mid = 0.5 * (L_start + L_end)            # (n, K)
```

`_per_hkl` passes `mu_layers = [_mu_total_inv_ang(comp, E_r) for _, _, comp in layers]`, the same per-layer $\mu$ as the incoherent route and `_stack_tau`. This gives $\tau=\sum_l\mu_lL_l$, $q=\sum_l\mu_l\Delta L_l/4$, the per-layer $\Delta L_l/2$, and the exact midpoint $L_{l,c}$.

**Host reduction.** `cxr/_cpu_reduce.py::_grouped_formation_reduce` ($K>1$):

```text
h_j = sum_k half_dL[j,k] * delta_omega_grid[k,e]
l_j = sum_k L_esc[j,k]   * delta_omega_grid[k,e]
v   = a_vac[j]*(E - E_vac[j]) - h_j * 1.0
arg = d[j]*om - g_phase[j] - l_j * 1.0
```

This is $v=a_{\rm vac}(E-E_{\rm vac})-\sum_l\delta_l\omega\,\Delta L_l/2$ and $\phi=d\omega-\mathbf g\cdot\mathbf r-\omega\sum_l\delta_lL_l$, the derived expressions with the derived signs. For $K=1$ it takes `half_dL[j,0] * delta_omega_grid[0,e]`, the identical floating-point products of the slab code, so slab output is bit-identical. `accumulate_grouped_formation` reshapes the inputs to $(n,K)$ and $(K,n_E)$ and refuses mismatched $K$. `cxr/_grouped.py::_referenced_phases` subtracts each flight's first-row $L_l$ per layer. That term is $-\omega\sum_l\delta_lL_{l,\rm first}$, common to the flight, so it cancels in $\lvert\cdot\rvert^2$ exactly.

**CUDA (algebraic review only; no device run here).** `_device_grouped` transposes `L_rel` and `half_dL` to $(K,n)$ before `ascontiguousarray`, so element $(l,j)$ sits at `l*n_seg + j`. The $(K,n_E)$ C-order grid has element $(l,e)$ at `l*n_E + e`. `coherent_grouped_jit_kernel.py::_escape_weight` reads exactly `values[layer*n_segments + segment] * delta_omega[layer*n_energies + energy]`, and `n_segments = n_seg = E_vac.size` (`n_g = 1`, so `line_offset = 0`). For $K>1$, `_medium_shift` returns $1$, so the kernel's `escape_distance * medium_shift` and `half_path_change * medium_shift` equal the host's `l_j`, `h_j`. For $K=1$ (including a one-layer `layers` list, whose $(n,1)$ arrays flatten to $(n,)$), both helpers return the old `values[segment]` and `delta_omega[e]`. The unused second-energy read is clamped into the grid. Layer-major indexing is correct.

## Independent numerical check

Script: a scratch file outside the repository (not committed); the recipe below reproduces it. Two rows of one flight, identical except depth ($z_1=900$ Å, $z_2=2600$ Å), $L=10^{-3}$ Å so $F$ is real and constant, in a stack with interface $d=1500$ Å (hopg 002, 25 keV, $119^\circ$, `use_henke=False`, $n_z=-0.4848$). The test runs end to end through `mc_cxr_spectrum`. The interference term $(S_{\rm pair}-S_1-S_2)/(2\sqrt{S_1S_2})=\cos\theta(E)$ was compared with $\cos(\omega\,\Delta d+C+\Delta\Phi_{\rm esc})$. Here $\Delta d=-\hat{\mathbf n}\cdot(\mathbf r_1-\mathbf r_2)$, $\Delta\Phi_{\rm esc}$ is the closed form above, and $\delta$ is computed independently ($f_1=Z$, exact root). The single constant $C$ ($-\mathbf g\cdot\Delta\mathbf r$ plus coefficient phases) was fitted once on an all-carbon stack and held fixed:

| Stack (film / substrate) | max $\lvert\cos_{\rm pred}-\cos_{\rm code}\rvert$ | if film used the crystal $\delta$ | if layered term had flipped sign |
|---|---|---|---|
| C / C (fit) | $3.8\times10^{-10}$ | — | — |
| Si / C | $3.8\times10^{-10}$ | $8.5\times10^{-3}$ | $1.7\times10^{-2}$ |
| C / Si | $3.8\times10^{-10}$ | $1.6\times10^{-2}$ | $3.1\times10^{-2}$ |
| Si / Si | $3.8\times10^{-10}$ | $2.4\times10^{-2}$ | $4.8\times10^{-2}$ |

The code reproduces the per-layer closed form, including which layer's $\delta$ multiplies which path segment, with seven orders of margin over the nearest wrong alternatives.

Project anchors (`pyrite-dev test`, host, 2026-11-14): `tests/materials/test_crystallography.py -k composition_decrement` 6 passed; `tests/montecarlo/spectrum/test_grouped_formation_reduce.py` 18 passed; `tests/montecarlo/spectrum/test_substep_invariance.py -k stack` 2 passed.

## Adjudication

**Matches.** No factor, sign, unit, index or convention divergence was found between the independent derivation and the host or CUDA code. $K=1$ keeps the slab arithmetic, and the per-layer paths are those of `_stack_tau`.

Findings (none change the physics):

1. **Stated approximation:** the stationary root that freezes the amplitudes ($\chi_g$, $\mu_l$ at $E_r$) uses the crystal's $\delta$ and $\nabla L_{\rm esc}$ (`segment_escape_gradient`, layer-blind). This is not the emitter layer's own $\delta$. For a planar stack, $\nabla L_{\rm total}$ equals the emitter layer's gradient, so the only difference is $\delta_{\rm crystal}$ vs $\delta_{\rm emit}$: an $O(\delta)$ shift of the amplitude-evaluation energy. The formation factor's own centre ($v=0$) does use the correct $\delta_{\rm emit}$. The ledger states this assumption.
2. $\delta_l$ comes from Henke $f_1$ while $\mu_l$ comes from EPDL (`_mu_total_inv_ang`). This split is inherited from the single-slab claim, not new.
3. Traceability: the ledger `Code` field omits `cxr/_cpu_reduce.py::_grouped_formation_reduce`, `cxr/_grouped.py::{accumulate_flight_grouped,_device_grouped}` and `coherent_grouped_jit_kernel.py::{_escape_weight,_medium_shift}`. The two device helpers carry the marker in comments, not docstrings. The `cxr/_grouped.py` module docstring still states the single-$\delta$ phase and only `coherent-formation-absorption`.
4. CUDA: this verification covers the code algebraically only. Device parity rests on the CUDA-gated `test_grouped_reduction_cuda.py::test_device_grouped_matches_host_kernel`, which was not run here.
5. The ledger row does not yet link this write-up (left to the task owner). The `radiation-physics/index.md` toctree entry is present in the working tree, where it was added outside this verification.

## Assumptions and scope

Kinematic emission; straight, refraction-free escape along $\hat{\mathbf n}$; sharp planar interfaces with no Fresnel reflection or transmission loss; amplitudes frozen at the crystal-$\delta$ root. Flight-grouped incoherent route only; `coherent=True` through a stack remains refused (`_refuse_incompatible_request`).

## Coherent scoring extension (#1184)

Independent review started from the observation-time phase in Jackson (3rd
ed., §14.5, Eqs. 14.61–14.65). Replacing each vacuum subleg by its optical
length gives the same midpoint phase and formation argument derived above.
The intensity attenuation coefficient $\mu_l$ enters the field as
$\exp(-\sum_l\mu_l L_l/2)$. Reversing the piece coordinate flips both
formation slopes and leaves the integral invariant. The limit of equal
materials across an artificial interface preserves the unwindowed integral.

For a cap $v_{\rm cut}$ on the absolute formation argument, every retained
energy node satisfies

$$
|E-E_{\rm vac}| \le
\frac{v_{\rm cut} + \tfrac12\sum_l |\Delta L_l|\max_E |\delta_l(E)\omega(E)|}
     {|a_{\rm vac}|}.
$$

This follows by the triangle inequality. The maxima are taken separately
per layer over the scored axis. The host uses the bound to select candidate
bins before applying the exact per-piece cutoff. Applying a finite cutoff
to each piece can change the support when a flight is subdivided. The
temporal estimator integrates the unwindowed formation field on its own
Fourier grid and interpolates the dispersion of each layer separately.

At checkpoint `d84045d22`, the verifier evaluated the field integral by
64-node Gauss–Legendre quadrature on each half of an 8000 Å HOPG trajectory
crossing a planar interface at depth 5000 Å. The upstream view was 119° and
251 nodes covered the line near 1.594 keV. The reference used captured frozen
amplitudes and vacuum line parameters, material $\mu_l$ and $\delta_l$, and
independently computed layer lengths along the trajectory. The largest absolute
intensity discrepancy divided by peak intensity was $1.82\times10^{-11}$
(C/Si), $1.52\times10^{-11}$ (Si/C), and $1.91\times10^{-11}$ (C/C) against
the per-reflection reducer. The batched and per-reflection intensities
agreed to $7.59\times10^{-13}$ on the same scale. Flipping the phase sign
raised the error to 0.935–0.968. Using the first layer's dispersion over the
entire path raised it to 0.0582–0.0584 in the mixed stacks.

The static review checked the layer-major CUDA indices for the midpoint
and formation phase in the per-reflection, streaming, and FP64 fused
reducers, and the two attenuation endpoints in the streaming prologue.
Its verdict was `rederived`. Atomic tabulations and the frozen coupling
root were taken as model inputs.

NVIDIA hardware checks used revision `d84045d22`. T400 job `22267` passed
13 kernel checks, including the layered reduction against a NumPy
reference and the existing grouped-device checks. RTX 5080 job `22268`
passed the FP32 streaming and row-reduction comparisons to eager CuPy,
the one-layer/slab comparison, the temporal/capture check, and both FP64
batched/per-reflection comparisons. The same-material interface check
needed an absolute error allowance near dark bins, based on float32
roundoff of the absolute phases. RTX 5080 job `22269` verified both
same-material checks with that allowance and compared the mixed C/Si
spectrum directly with the CPU. Maximum peak-normalized error was
$8.34\times10^{-6}$ at FP32 and $5.80\times10^{-16}$ at FP64.

## Passive boxes in the CPU line spectrum

For a passive box traversed through opposite faces $p\cdot r=b_\pm$,
the chord $(b_+-b_-)/|p\cdot n|$ is constant on each open piece.
Its gradient vanishes and the emitting face alone sets the Snell
correction. Nonparallel entry and exit faces generally leave a nonzero
gradient and require the [complementary screen check](#complementary-screens).
A shadow edge can still change the phase.
Use the interior limit at each end of every piece and retain all columns
in $-E\sum_j\delta_j L_j/(\hbar c)$ and $\exp(-\sum_j\mu_j L_j/2)$.
A missed box has zero length. Vacuum contributes neither term.

The HOPG and aluminium test translates an equivalent stack and compares
each energy bin with the prepared boxes for coherent and incoherent
scoring. Translating all points adds only a common phase to the field.
The test also compares batched and individual reflection scoring.

### Boolean screens

Evaluate occupancy immediately before and after each positive crossing.
An exit adds its distance to total length and an entry subtracts it.
The derivative of either distance is $-p/(p\cdot n)$ for face normal $p$.
Group parallel faces up to sign and sum the signed counts in each group.
The single-decrement reduction applies when every passive group cancels
across the occurrences of that composition.
Normals can differ between groups. A partially overlapping tilted cutter
can leave an unmatched face, which still invalidates this reduction.
Persistent ties with ambiguous normals are refused.

Independent review confirmed this sufficient condition. Subtracting a
central 1 μm foil from a 2 μm screen leaves two skins with the same
optical column as one 1 μm foil. Both coherent and incoherent checks use
an oblique ray. The separate screen-edge interference check tests the
sign of the passive phase.

### One Boolean crystal

The source owns the initial forward interval in the emitting occurrence.
Count only positive distances. Evaluate the
Boolean expression at the forward clamp to check the initial owner.
Later intervals in the same crystal contribute their full attenuation
and phase to the same optical column. A gap changes the charged clock
and position while leaving the common lattice origin unchanged.

For HOPG with a 400 Å internal gap normal to z, an upstream ray from
depth $z$ beyond the gap crosses $(z-400\,\mathrm{Å})/|n_z|$ of crystal.
Translating a single flight 400 Å toward the surface of a solid box
therefore gives the same intensity. Independent review checked both
the sign and the remaining face gradient.

### Cylinder replay

The [cylinder chords](segment-escape-average.md#finite-cylinders-on-the-host)
enter the same phase sum in Å. Parallel passive caps give constant
thickness divided by the absolute axial direction cosine, so their
phase gradient vanishes. A cylinder missed by every ray has zero
phase and attenuation contributions. With transverse electron direction
component $10^{-5}$, a screen offset by 0.03 mm and radius 0.01 mm
reproduces the missed box spectrum exactly in both coherence modes.
For an interior source the rear cap contributes no forward distance.
With the detector at 119 degrees and the flight tilted toward y,
the 30000 Å radius emitter in `test_emitter_forward_cap_and_side` has
the same front exit as a box. Both coherent and incoherent spectra
agree. Reducing the radius to 10000 Å exposes a varying side exit
and both spectra agree with fourfold slope refinement within $10^{-5}$ of peak.

A wide cylinder reproduces the box spectrum
for coherent and incoherent emission in
`test_assembly_cylinder_cap_spectrum`. For 48 saved HOPG histories
(seed 19), the cylinder and one-layer stack agree on per-reflection
line masses and the 3% stopping rule with blocks of 7 and 13 histories.
This comparison covers rescoring saved tracks only.

### Complementary screens

For all occurrences with exactly the same ordered elements and
number densities, the decrement $\delta(E)$ is identical at every
energy. On each open piece, the sum of their phase gradients is
proportional to

$$
\delta(E) \sum_f (N_{\rm exit,f}-N_{\rm entry,f})
\frac{-p_f}{p_f\cdot n}.
$$

Here $f$ identifies an exactly equal normal up to sign. If each count difference
vanishes, the emitter alone sets the resonance. The separate path columns
still enter attenuation and phase. Different compositions cannot use this cancellation.

Independent review rederived the cancellation.
In `test_assembly_complementary_screens`, splitting aluminium at
$x=0.0045$ mm and moving one piece 0.01 mm along the observation ray
leaves every total path unchanged. Rays crossing the split have a side
exit in one part and a side entry in the other. Both line estimators
reproduce the unsplit spectrum. Substituting silicon for one half
uses the [mixed material root](xray-in-medium-resonance.md#mixed-material-escape).

The starting clamp has zero derivative. After summing by composition,
the emitting material must retain one net exit. This sufficient condition
also covers Boolean solids. In `test_assembly_translated_crystal_extension`,
cut HOPG at $z=0$ and displace the lower part by 0.01 mm along the ray.
The exit and entry at the cut have opposite signs. Independent review
found $H_x=-1/\sin(119^\circ)$ and total length
$20000/\sin(119^\circ)$ Å to the side. Both spectra match the intact
crystal. The displacement adds vacuum without changing the material phase.

In `test_assembly_crystal_wedge` a ray exits at $z=0$, enters a second
HOPG box at $x=0.020 n_x$ and exits at $z=0.023 n_z$ (mm). Summing
the two material intervals gives $L=0.003+x/n_x-2z/n_z$ in mm.
Independent review at 119° obtained a dimensionless gradient of
$(1.143354,0,4.125331)$ and endpoint paths of 34,125.33 and 67,127.98 Å.
A single tilted plane with the same affine path reproduces the coherent
and incoherent spectra. Both use the
[residual face bound](xray-in-medium-resonance.md#shared-composition-across-occurrences).

### Axial mesh normals in live stopping

A triangle supplies a normal proportional to its area. For any nonzero
scale $s$, the dimensionless slope $-sp/(sp\cdot n)$ equals
$-p/(p\cdot n)$. Represent a normal with exactly one nonzero component
by the corresponding positive unit axis. Entry and exit signs still
come from the crossing order. No angular tolerance merges distinct faces.

At seed 19 a HOPG source and a downstream triangulated HOPG screen
share a decrement. The origin ray enters the screen through its x face
and exits through z. Other starting points can change the active faces.
A separate test uses aluminium for both bodies and selects a z entry
and x exit. The source exit and screen entry cancel on parallel planes.
The screen exit sets the remaining slope. For a HOPG source and an
aluminium screen the two material columns stay separate. For both screens,
blocks of 7 and 13 histories reproduce the analytic screen's fixed
48-history reference up to the stopping prefix, including per-history
mass, mean and relative standard error. Only the escape leg uses the mesh.

### Concave mesh visits

For the [sheared frame](segment-escape-average.md#nonconvex-mesh-escape)
the two arms share one decrement. Add their lengths before evaluating
the phase. At zero vacuum phase and $\omega\delta=7\times10^{-8}$ per Å
the average field is
$(\exp[(-0.2-0.7i)1.5]+\exp[(-0.2-0.7i)2.5])/2$.
The real term uses half the intensity coefficient. The absolute tolerance
of $2\times10^{-14}$ allows binary64 summation over the bounded cuts.
No vacuum gap restarts the field.

The seed 19 adaptive comparison above also passes for HOPG and aluminium
screens with a pyramidal indentation on the distant positive $y$ face.
The indentation leaves the observed wedge unchanged. With blocks of
7 and 13 histories the live prefix, mean and relative standard error
match the analytic reference. Primary transport still uses the slab.

### Secant formation on a cylinder

For a [curved path](segment-escape-average.md#cylinder-panels-for-dispersive-lines),
put $C_l=\mu_l/2+i E\delta_l/(\hbar c)$ in inverse Å. The half
accounts for field amplitude and the imaginary sign follows from
$\mathrm{Re}\,n_l-1=-\delta_l$. For panel fraction $h$ interpolate
$L_l=\bar L_l+x\Delta L_l/2$ on $-1\le x\le1$. With vacuum phase
$\Phi_c+xv_{\rm vac}$ the normalized field contribution becomes

$$
h\exp\left(i\Phi_c-\sum_l C_l\bar L_l\right)\frac{\sinh z}{z},
\qquad z=i v_{\rm vac}-\sum_l C_l\Delta L_l/2.
$$

Retain the panel clock and sum complex fields before squaring.
Zero optical coefficients give the vacuum sinc. Interpolating
between actual and secant lengths keeps the exponential modulus
at most one, so at fixed coefficients the absolute panel error is
bounded by $h\sum_l |C_l|\sup |L_l-L_{l,\rm sec}|$. This does
not bound relative error at a zero or the effect of freezing
amplitudes at the [panel root](xray-in-medium-resonance.md#curved-cylinder-panels).
Independent review found agreement between projected mean gradients
and endpoint differences within $1.77\times10^{-12}$ Å.
The live HOPG 002 check uses seed 19, radius 16000 Å, 48 fixed
histories and a 3% relative standard error target. Blocks of 7 and
13 histories reproduced the stopping prefix and its statistics.

For [locally subdivided runs](segment-escape-average.md#cylinder-panels-for-dispersive-lines)
the weights $h$ are successive endpoint differences. They telescope to
the original interval fraction. Each material uses the same edges and
the same clock. Independent review found agreement of projected
gradients with length changes within $1.82\times10^{-12}$ Å across
2140 nonuniform panels in both directions.

## Direct mesh phase

Use the [signed length](segment-escape-average.md#direct-triangle-projection)
once per occurrence in $-\omega\sum_j\delta_j L_j$ with $\omega$ in
inverse Å. Repeated crossings change the length of that column.
A triangulation seam adds no phase. Independent review recovered the
single forward exit limit and the signed derivative on each open piece.
The upstream cap of a 33-sided annulus reproduces the planar reference
for coherent and incoherent spectra.
