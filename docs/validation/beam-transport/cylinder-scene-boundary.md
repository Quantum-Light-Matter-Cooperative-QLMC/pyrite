# Beam-aligned cylinder scene boundary: independent verification

Validation: `cylinder-scene-boundary`.

## Scope, independence and sources

The verifier did not implement this claim. It wrote the derivation below
from the ledger row, owner signatures and docstrings, and from the cited
sources, before reading any implementation body. Commit verified:
`def915d5a` on `issue-2089-pb-cylinder`.

The scope covers four things:

- photon/charged ray intervals through a z-aligned cylinder
  (`PhotonCylinder`, `_cylinder_intervals`, `_box_intervals`);
- the scalar charged-core exit distance (`_first_cylinder_exit_scalar`,
  `_first_footprint_exit_scalar` at the `cores.py` call site);
- footprint code selection, refusals and entry admission (`footprint_code`,
  `footprint_alive`);
- scene feedback lowering (`_body_specs`, `scene_feedback_stage`) and the
  radial entry clip (`_Region.local_rows`).

Charged transport physics, photon sampling, and the energy and lineage
substitution identity keep their own claims: `photon-scene-navigation`,
`photon-charged-reentry` and `photon-charged-coupling`.

Sources:

- Analytic ray/quadric intersection with the cancellation-free quadratic roots
  (Press et al., *Numerical Recipes*, 3rd ed., §5.6, $q=-\tfrac12[b+\operatorname{sgn}(b)\sqrt{b^2-4ac}]$,
  $x_1=q/a$, $x_2=c/q$). The ledger uses the half-coefficient form. This
  standard result was rederived below rather than transcribed.
- PENELOPE-2024 §1.4.4: interface continuation using the next medium. It is
  inherited through `photon-charged-reentry`.

Assumptions taken from the row:

- The cylinder axis is parallel to sample z, and the material is homogeneous.
- Bodies are disjoint. Two cylinders can also use the
  [projected clearance check](#projected-cylinder-clearance) below.
- Tangent rays carry zero path.
- Charged transport runs only on the CPU lockstep and per-electron cores.
  CUDA, Ferrite, grooves and in-stack pair conversion refuse the cylinder.
- Lengths are in Å. The private transport API boundary is the only place that
  uses mm.

## Projected cylinder clearance

Independent verification rederived this clearance test.
For a unit direction $n$ in the common frame, write $u_i=n\cdot e_i$
for the components in a cylinder's local orthonormal frame. The support
radius of a disk of radius $R$ times the interval $[-h,h]$ is

$$
s(n) = R\sqrt{u_x^2+u_y^2} + h |u_z|.
$$

Cauchy–Schwarz bounds the transverse term, attained at the rim in
the transverse direction. The sign of $u_z$ selects the cap. An axial
projection returns $h$ and a transverse projection returns $R$.
The support radius and centre projection are lengths, both in mm
during assembly compilation or both in Å during queue validation.

For a box with half lengths $a_i$, independent choice of the sign of
each local coordinate gives $s(n)=\sum_i a_i |n\cdot e_i|$. The
two bodies can use different support functions on the same axis.
A transverse unit direction $(0.6,0.8,0)$ gives 0.5 mm for box half
lengths $(0.3,0.4,2)$ mm. A parallel cylinder of radius 1 mm with
its centre 1.52 mm away along that direction leaves a 0.02 mm gap.
Swapping the two bodies reverses the direction and preserves both
absolute projections.

Try the centre difference and its projections onto both local xy planes.
Normalize each nonzero candidate. A gap on any one direction exceeding
the [frame and cancellation margin](photon-charged-reentry.md#separated-union-components)
proves separation. The finite set can miss other separating directions.
For two parallel unit-radius rods at relative offset $(1.26,1.68,1)$ Å,
the transverse distance is 2.1 Å. Turning the second axis along
$(0.6,0.8,0)$ puts the centre of its near cap at $(0.06,0.08,1)$ Å,
inside the first rod of half-length 2 Å. The rotated pair must fail.

## Independent derivation (before implementation inspection)

### Photon interval

Let $\mathbf c$ be the axis midpoint, $R$ the radius and $h$ the half length.
For the ray $\mathbf r(t)=\mathbf o+t\hat{\mathbf d}$, write
$\mathbf p=\mathbf o-\mathbf c$. The material set is
$\{\rho<R\}\cap\{-h\le p_z+t d_z<h\}$. The axial band is half-open so that two
bodies sharing a cap plane have one owner. The side condition is open; a
measure-zero boundary choice does not change the path length.

The side condition $|\mathbf p_\perp+t\hat{\mathbf d}_\perp|^2<R^2$ is the
quadratic $at^2+2bt+c<0$ with

$$
a=d_x^2+d_y^2,\qquad b=p_xd_x+p_yd_y,\qquad c=p_x^2+p_y^2-R^2 .
$$

Its reduced discriminant is $\Delta=b^2-ac$. For $a>0$ and $\Delta>0$ the
roots are $t_\pm=(-b\pm\sqrt\Delta)/a$, and the open interval between them is
inside. Subtracting $b$ from $\sqrt\Delta$ cancels when $|b|\approx\sqrt\Delta$.
Vieta's relation $t_+t_-=c/a$ gives a stable pair: set

$$
q=-\bigl(b+\sigma\sqrt\Delta\bigr),\qquad \sigma=\begin{cases}+1,&b\ge0\\-1,&b<0\end{cases},
\qquad t_1=\frac{q}{a},\quad t_2=\frac{c}{q}.
$$

Here $|q|=|b|+\sqrt\Delta$, so no subtraction occurs. Also $q\ne0$ whenever
$\Delta>0$, including $b=0$, because $\sigma(0)$ must be $+1$, not $0$.
The side interval is $[\min(t_1,t_2),\max(t_1,t_2)]$.

Degenerate cases:

- Tangency, $\Delta=0$, gives $t_1=t_2$ and zero length.
- $\Delta<0$ is a miss.
- An axis-parallel ray ($a=0$) has constant $\rho$. It lies inside for every
  $t$ when $c<0$ and never otherwise. A ray running along the side ($c=0$)
  carries no material.

Note that $a>0$ with $c<0$ forces $\Delta\ge-ac>0$. An interior non-axial row
always has two real roots, one on each side of $t=0$.

For $d_z>0$ the axial band is $t\in[(-h-p_z)/d_z,(h-p_z)/d_z)$, with the
inequalities reversed for $d_z<0$. For $d_z=0$ the band is all $t$ if
$-h\le p_z<h$ and empty otherwise. The forward material interval is

$$
[\,s,e)=\bigl[\max(0,t_-,z_-),\ \min(t_+,z_+)\bigr),\qquad \text{hit iff } e>s .
$$

### Charged exit distance from an interior row

For a row at local $\mathbf p$ with $c\le0$ (inside or on the side), the
side exit is the far root:

$$
t_{\rm side}=\frac{-b+\sqrt\Delta}{a}.
$$

For $b\le0$ both terms in the numerator are nonnegative. For $b>0$,
rationalising gives

$$
t_{\rm side}=\frac{\Delta-b^2}{a(b+\sqrt\Delta)}=\frac{-c}{b+\sqrt\Delta},
$$

which also avoids cancellation. On the surface ($c=0$) this gives
$t_{\rm side}=0$ for $b\ge0$ (outward or tangent) and the full chord $-2b/a$ for
$b<0$ (inward). That is the PENELOPE interface convention: a boundary point
belongs to the body its direction enters.

A row with $c>0$ is outside. If it is not entering ($b\ge0$ or $\Delta\le0$),
its correct exit distance is $0$. Interior transport never creates such a row
except by roundoff of order $\epsilon R^2$ in $c$. Cap distances are
$(z_{\max}-p_z)/d_z$ for $d_z>0$ and $(z_{\min}-p_z)/d_z$ for $d_z<0$. The exit
is the minimum, and the ledger convention assigns a rim tie to the side. An
axial row ($a=0$) never reaches the side.

### Admission and scene lowering (contract)

The charged core admits entry rows inside the closed disc
$\rho\le R_{\rm k}$, where $R_{\rm k}$ is the radius the kernel actually uses.
For the scene stage to keep the energy identity of `photon-charged-reentry`,
every row whose navigator interval is positive must be admitted. The local
entry position must therefore satisfy $\rho\le R_{\rm k}$ in binary64, not
merely in exact arithmetic. Any clip must be idempotent with respect to that
same test.

Limiting cases:

- If $R$ exceeds every reachable chord, the side never wins, and the result
  equals a wide prism exactly.
- A transverse ray at offset $y$ has chord $2\sqrt{R^2-y^2}$.
- An axial ray crosses both caps, with length $2h$.

## Cheap filters

- **Units: pass.** Positions, $R$, $h$ and distances are Å; $a$ is
  dimensionless; $b$ is Å; $c$ and $\Delta/a$ are Å². The mm values appear
  only as `crystal_width_mm`/`crystal_height_mm` at the transport API boundary
  (`width_mm * 1.0e7`). This boundary is the source of discrepancy D1 below.
- **Limits: pass.**
  - The wide cylinder is bitwise equal to the prism on both cores, per the
    anchor test, which ran green.
  - The chord at offset $y$ matches $2\sqrt{R^2-y^2}$.
  - The axial chord is $2h$.
  - A narrow cylinder ends side exits on $\rho=R$; the probes below confirm
    this.
- **Signs/conventions: pass** for geometry:
  - $\sigma(0)=+1$;
  - the root order does not depend on the sign of $q$, because the code takes
    the min and max of the two roots;
  - a rim tie goes to the side through a strict `<` on the caps;
  - a surface row is inside only when entering.
- **Convention: failure** for the refusal list (D2 below).

## Implementation comparison

The implementation was read after the derivation above.

`_cylinder_intervals` matches the derivation term by term. It uses
$q=-(b+\sigma\sqrt\Delta)$ with `where(b >= 0, 1, -1)` and roots `q/a`, `c/q`
under `crossing = (a > 0) & (disc > 0)`. The axis-parallel case gives
$(-\infty,\infty)$ for $c<0$ and an empty interval otherwise. The axial band
comes from the half-open `_clip_axes` rule. The two intervals are intersected
and require `hi > lo`. NaN values from masked `0/0` lanes are discarded by
`where`. `_box_intervals` dispatches `PhotonCylinder` before the oriented-box
transform, so the cylinder axes are never applied twice.

`_first_cylinder_exit_scalar` matches:

- `c >= 0 and (b >= 0 or disc <= 0)` gives $t=0$;
- otherwise $b>0$ uses $-c/(b+\sqrt\Delta)$, and $b\le0$ uses
  $(\sqrt\Delta-b)/a$;
- caps replace the side only on a strict `<`;
- an axial row skips the side;
- the side reports `X_MIN`, and the call site maps
  `X_MIN <= face <= Y_MAX` to a side exit;
- `_first_footprint_exit_scalar` passes $R=\tfrac12$`width`.

One convention goes beyond the derivation. An outside row that is entering
($c>0$, $b<0$, $\Delta>0$) returns the far root, so the core would treat the
vacuum segment before the near root as material. This branch is reachable only
from rows $O(\epsilon)$ outside. Admission rejects every row with
$\rho>R_{\rm k}$, and the core then stops every row at the exit surface. It is
a precondition, not an error.

`footprint_code` checks the shape name and pairs, enforces width = height, and
refuses any core other than lockstep or per-electron. It also refuses
`p.groove` and `p.pair_production_model`. `footprint_alive` uses the closed
`hypot(x, y) <= width/2`. `_ferrite_electron.selected_core` falls back for
`FOOTPRINT_CYLINDER` and raises when Ferrite is forced. CUDA `_jit_launch`
casts any nonzero code to 1, which is the prism. That path is unreachable,
because `footprint_code` and `_admit_scene_backend` refuse CUDA first.
`_groove_reentry_scalar` is prism-only, which is safe because grooves are
refused. The CPU LUT variant shares the same `cores.py` call site; the
default `sr` + `uncoupled` probes below ran on it.

`_Region.local_rows` changes only `position_ang`. It does this with the box
`np.clip` and then the radial rescale $\mathbf p_\perp\leftarrow\mathbf p_\perp R/\rho$
for $\rho>R$. Kinetic energy, species, key, `time_ang` and the root owner are
passed through unchanged. Energy and lineage bookkeeping are therefore
untouched *when the row is admitted*.

## Probes

All scripts are in the ignored `scratch/cyl/` directory. The probes were run
from the worktree with `PYRITE_HOME=/home/alex/dev/pyrite`. Charged runs were
capped with
`systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0`, one at a time.
The independent reference is the naive quadratic in 60-digit `mpmath`.

| Probe | Command | Result |
|---|---|---|
| Anchor tests | `pixi run --locked pyrite-dev test tests/montecarlo/transport/test_cylinder_boundary.py` | 14 passed, 2 slow skipped |
| Slow Pb scene | `pixi run --locked pyrite-dev test --slow tests/montecarlo/transport/test_cylinder_boundary.py -k faddegon` | 2 passed |
| Random photon intervals: 3000 rays each at $R=4$, $1.583\times10^8$ and $10^{-3}$ Å, off-origin centres | `pixi run --locked python scratch/cyl/probe_geometry.py` | worst $\lvert\Delta t\rvert/\max(R,h)=4.6\times10^{-15}$; 0 hit/miss disagreements |
| Special rays: $b=0$ inside and outside, tangent, axis-parallel on/just inside/just outside the side, both cap planes, on-side inward/outward, rim corner | same | all match the reference and the analytic values; the $z=+h$ plane is outside and $z=-h$ is inside (half-open) |
| Charged exit, 20000 interior rows each: uniform, within $10^{-6}R$ and within $10^{-12}R$ of the side | same | worst relative error $4.4\times10^{-16}$, $7.3\times10^{-14}$, $1.1\times10^{-13}$; 0 face mismatches; 0 negative distances |
| Side-exit endpoints, $R=1.583\times10^8$ Å | same | $\max\lvert\rho/R-1\rvert=8.9\times10^{-16}$; 15.5 % land 1 ulp outside |
| Restart on the surface, 20000 rows | same | all 7642 outward rows exit at 0; all 10117 inward rows positive; 1 inward near-tangent row differs from $-2b/a$ by $>10^{-12}R$, which is conditioning, $\delta t\sim\delta c/\lvert b\rvert$ |
| Rim tie at $p_z=6$, direction $(\sqrt{.5},0,\sqrt{.5})$, $R=4$, caps $[0,10]$ | same | $(4\sqrt2,$ `X_MIN`$)$: the side owns the tie |
| Charged transport: lockstep and per-electron × diameters $0.02/0.004/0.0004$ mm, plus a two-layer stack, Ne = 512 | `pixi run --locked python scratch/cyl/probe_transport.py` | every segment endpoint $\rho/R-1\le2.2\times10^{-16}$ and $0\le z\le z_{\rm tot}$; side endpoints equal `n_side_exited` in all 8 runs; back + trans + side = Ne |
| Shell cascade (exact cores, coupled BremsLib, threshold 50 keV) | `pixi run --locked python scratch/cyl/probe_cascade.py` | all 7184 rows inside ($\rho/R-1\le2.2\times10^{-16}$) |
| CUDA refusal | same | refused |
| Pair-production refusal | same, and `scratch/cyl/probe_pair.py` | **not refused** (D2) |
| Scene side entries, $R=10$ Å, 4000 transverse rays (`_Region.local_rows` + `footprint_alive`) | `scratch/cyl/probe_stage.py` | 76 clipped rows remain at $\rho-R=1.78\times10^{-15}$ (1 ulp) and are rejected; the stage raises (D1) |
| Rejection rate over isotropic side entries | `scratch/cyl/probe_faddegon_clip.py` | 0.11 % at the Faddegon $R=1.583\times10^8$ Å; 0.15 % at $R=10$ Å; **62.7 %** at $R=62366291.09026564$ Å |
| Bounding-box disjointness | inspection | bounding box $\supseteq$ cylinder, and separating-axis tests on convex boxes are exact, so the test admits no actual overlap beyond the inherited $32\epsilon$ contact tolerance |
| Far-origin conditioning: ray from $10^8$ Å toward $R=1$ Å | `probe_geometry.py` | chord lost entirely ($c$ carries absolute error $\epsilon\lvert\mathbf p_\perp\rvert^2$). The cancellation-free roots cannot fix the rounding of $c$; this is a limitation, not a contract violation |

## Discrepancies

### D1: radial entry clip and kernel radius disagree with closed admission

The first divergent convention is in `_Region.local_rows` together with the
Å/mm round trip. The admission contract above requires the local entry to
satisfy $\rho\le R_{\rm k}$ in binary64. Two things break it.

1. **The rescale is not idempotent with `hypot`.** After
   $x'=xR/\rho$, $y'=yR/\rho$, `hypot(x', y')` exceeds $R$ by 1 ulp for about
   11 % of clipped rows. This was measured at both $R=10$ and
   $R=1.583\times10^8$ Å.
2. **The clip radius is not the kernel radius.** The clip uses
   `box.radius_ang` $=R$. The charged kernel uses
   $R_{\rm k}=\tfrac12\,\mathrm{fl}(\mathrm{fl}(2R/10^7)\cdot10^7)$, because the
   stage width goes through `crystal_width_mm` and back via
   `width_mm * 1.0e7`. For about 6 % of radii, $R_{\rm k}<R$ by 1 ulp. For
   such radii, even an unclipped entry at $\rho\in(R_{\rm k},R]$ is rejected.

A rejected launch produces no rows. The stage does not lose energy silently;
it fails closed. `_check_visit_balance` raises
`RuntimeError("charged material visit failed energy closure")` for electrons,
and positrons raise `every launched positron track must have rows`. A whole
scene run therefore aborts on one unlucky side re-entry. That contradicts the
claim that charges "cross … side boundaries, vacuum gaps and re-entry".

Witness 1: $R=10$ Å, using the existing Si `silicon_stage` construction.

- Cylinder: `PhotonCylinder((0, 0, 30), 10.0, 5.0, Si)`, built by
  `scene_feedback_stage([], boxes=[cyl], photon_cutoff_eV=1e3, **transport)`.
- Row: one 300000 eV electron, key 100, seed 5,
  `position_ang = [-29.99323188328515, -3.9078767889560924, 30.0]`,
  `direction = [0.9999984799579372, 0.0017435830393019449, 0.0]`.
- Expected: a positive chord of about 18.5 Å. Admitted neighbouring rays
  deposit about 0.2 eV each, and energy closes.
- Actual: the local entry is at $\rho-R=+1.776\times10^{-15}$ Å, and the call
  raises `RuntimeError: charged material visit failed energy closure`.

Witness 2: $R=62366291.09026564$ Å, where the kernel radius is
$R_{\rm k}-R=-7.45\times10^{-9}$ Å.

- Cylinder: centre $(0,0,10^6)$, half length $10^6$ Å, same stage setup.
- Row: a 300000 eV electron at
  `[107102701.33737367, 63931435.33239596, 1000000.0]`, moving along
  `[-0.7785169299932757, -0.6276236051279821, 0.0]`.
- Expected: full deposition inside, like the admitted control, which
  deposits 61932 eV.
- Actual: the same `RuntimeError`. Of 200 such transverse rays, 108 are
  rejected.

The repair belongs to the implementation owner. One option is to clip with
the kernel's own $R_{\rm k}$ and step inward with `nextafter` until
`hypot <= R_k`. Another is to pass the radius to the kernel without the mm
round trip. Neither option changes the chord by more than 1 ulp.

### D2: in-stack pair conversion is not refused for a cylinder

The ledger and `footprint_code` state that in-stack pair conversion refuses
the cylinder. However, `transport_secondary_cascade` removes
`pair_production_model` (and `positron_transport`) from `base` before calling
the core. `footprint_code` therefore always sees `None`.

Pair photons are then navigated by
`convert_hard_photons → photon_first_interactions` using `_stack_geometry`'s
`width_ang × height_ang`. That is the circumscribing **square prism**. The
result is that `finite_footprint == 2` acts as a prism on this path, silently.

Witness: `scratch/cyl/probe_pair.py`, which calls
`_simulate_trajectories(..., pair_production_model="penelope-2024", crystal_width_mm=0.2, crystal_height_mm=0.2, _crystal_shape="cylinder", transport_core="per-electron")`
on Pb at 8 MeV.

- Expected: a `ValueError` ("supports neither grooves nor in-stack pairs").
- Actual: the run completes and returns `crystal_shape == "cylinder"`; 38
  pair-eligible photons were navigated.
- Pair-path geometry: a photon from the axis toward $(1,1,0)/\sqrt2$ in a
  cylinder with $R=10^6$ Å is given $1.4142\times10^6$ Å of material by the
  pair navigator. The true cylinder chord is $10^6$ Å, a ratio of $\sqrt2$.

Pair vertices can therefore be sampled in the square's corners, outside the
cylinder. This run happened to produce no conversions, so the corner vertices
themselves were not observed. The refusal gap and the square path length were
observed directly.

### Minor: cascade_charged_stage accepts _crystal_shape

`cascade_charged_stage` accepts `_crystal_shape="cylinder"` in `**transport`
without a scene. Its photon-side `_in_stack` and `photon_first_interactions`
then use the rectangular or unbounded footprint while the charged side uses
the circle. The argument is private, so this is a guard gap rather than a
reachable production path.

## Limitations

- The geometry checks use binary64 inputs against a 60-digit reference. They
  are not exhaustive over adversarial near-tangent inputs.
- Far-origin conditioning ($\lvert\mathbf p_\perp\rvert\gg R$) degrades as
  $\epsilon\lvert\mathbf p_\perp\rvert^2/(R\,\ell)$; the box degrades only as
  $\epsilon\lvert\mathbf p\rvert/\ell$. This is acceptable for the Faddegon
  scene, where the scales are comparable.
- The Ferrite forced-refusal path and groove refusal were checked by
  inspection, not executed. CUDA was checked only through the refusal message;
  no GPU was used.
- No benchmark accuracy is implied, and inherited transport models were not
  re-examined.

## Re-check after repair (`0ce7c1f20`)

This section re-checks the repairs at commit `0ce7c1f20`. The probes and
tests were rerun, and the source diff `def915d5a..0ce7c1f20` was reviewed.
The diff touches `photon_reentry.py`, `api.py` and `photon_coupling.py`.
`photon_navigation.py`, `core_geometry.py`, `cores.py` and `_footprint.py`
are unchanged, so the geometry and core probes above still apply.

### D1 repair

The repair adds `_clip_radially`. It first rescales rows with $\rho>R_{\rm k}$
onto $R_{\rm k}$. It then applies `nextafter(·, 0)` to both transverse
components until `hypot <= R_k`, with at most 64 iterations; if that limit is
reached, it raises an assertion instead of returning.

$R_{\rm k}$ is `half[0]` $=\mathrm{fl}(w_{\rm mm}\cdot10^7)/2$. This is the same
binary64 value as the kernel's
$\tfrac12\,\mathrm{fl}(w_{\rm mm}\cdot10^7)$ and as `footprint_alive`'s
`width / 2.0`, because halving is exact.

Each `nextafter` step reduces both $\lvert x\rvert$ and $\lvert y\rvert$, so
`hypot` never increases. Only `position_ang[:, :2]` changes.

`scene_feedback_stage` now sets `_crystal_shape="cylinder"` on the built
stage's transport. It does this after `cascade_charged_stage`, which now
refuses the private argument. The `test_side_entry_crosses_the_chord_and_replays`
regression ends at the circular chord ($x=8$, not the prism's $10$), which
confirms that the cylinder kernel is still selected.

| Probe (`scratch/cyl/probe_recheck.py`, real repaired stages) | Result |
|---|---|
| Isotropic side entries at $R=1.583\times10^8$ Å ($R_{\rm k}=R$) | 28259 entries, **0 rejected** (before the repair: 32) |
| Isotropic side entries at $R=62366291.09026564$ Å ($R_{\rm k}-R=-7.45\times10^{-9}$ Å) | 3828 entries, **0 rejected** (before the repair: 62.7 %) |
| Isotropic side entries at $R=10$ Å | 39801 entries, 0 rejected |
| Clip displacement from the raw local entry | at most $2.6\times10^{-7}$ Å at $R=1.583\times10^8$ and $1.3\times10^{-14}$ Å at $R=10$. That is $\le 11$ ulp($R$), purely radial; $z$ is unchanged |
| Clipped entry still entering (local $b<0$) | all side entries; 0 with $b\ge0$. The clip cannot turn an entry into a zero-length visit |
| $\max(\rho-R_{\rm k})$ after the clip | $0$ at every radius |
| `kinetic_eV`, `species`, `key`, `time_ang` through `local_rows` | bitwise unchanged |
| 64 isotropic side entries at $R=10$ Å through the full stage, electrons and positrons | every row deposits energy; energy closure residuals 0 and $2.3\times10^{-10}$ eV |
| Witness 1 and witness 2 from D1 | both complete and deposit energy; closure residuals 0 and $5.8\times10^{-11}$ eV (before the repair, both raised `RuntimeError`) |

The navigator still uses `box.radius_ang` $=R$, while charged transport uses
$R_{\rm k}$. The two differ by at most 1 ulp. A charged side exit at
$\rho\approx R_{\rm k}$ may therefore sit up to 1 ulp inside the navigator's
radius. `_next` excludes the departed body, so this cannot cause a spurious
re-entry. The convexity argument of `photon-charged-reentry` continues to
apply. The only effect is a geometry difference of at most 1 ulp in the
chord.

### D2 repair

- `_simulate_trajectories` now refuses `_crystal_shape="cylinder"` together
  with a non-`None` `pair_production_model`, before the cascade can remove the
  model.
  - `scratch/cyl/probe_pair.py`, the same 8 MeV Pb input as before, now raises
    `ValueError: a cylindrical footprint supports neither grooves nor in-stack pairs`.
  - `scratch/cyl/probe_cascade.py` gives the same refusal. Exact lockstep
    still runs, CUDA is still refused, and all 7184 shell-cascade rows stay
    inside $R$ ($\rho/R-1\le2.2\times10^{-16}$).
- `cascade_charged_stage(..., _crystal_shape="cylinder")` now raises
  `_crystal_shape is owned by the photon coupling, not the charged stage`.
  This closes the minor guard gap.

### Tests

`pixi run --locked pyrite-dev test --slow tests/montecarlo/transport/test_cylinder_boundary.py`
gives 20 passed, including the slow Faddegon Pb scene for electrons and
positrons and the new witness, isotropic and refusal regressions.

## Verdict

`rederived` at `0ce7c1f20`. The geometry derivation agrees with the
implementation: the side-chord roots, the cancellation-free far-root exit,
tangency, axis-parallel rays, the half-open caps, the rim tie going to the
side, the surface-ownership convention, and core containment on both CPU
cores.

The two discrepancies found at `def915d5a` are repaired, and their witnesses
are now regressions:

- D1: side re-entries were rejected at entry admission and aborted the run.
- D2: the cylinder refusal for in-stack pair conversion was bypassed.

The repair changes only positions, by at most 11 ulp, and leaves energy and
lineage bookkeeping untouched. The limitations above still apply:

- far-origin conditioning of $c$;
- the outside-entering-row precondition of the core;
- the inherited bounding-box contact tolerance;
- Ferrite and groove refusals checked by inspection only.

## Distant origins and grazing restarts

For a nonaxial ray, the perpendicular distance to the axis in the
transverse plane is $|p_xd_y-p_yd_x|/\sqrt a$. Subtracting its square
from $R^2$ gives the squared half-chord in that plane. Equivalently,

$$
\Delta=aR^2-(p_xd_y-p_yd_x)^2.
$$

This avoids subtracting two terms of order $|p|^2$ just to recover
$R^2$ for a distant radial approach. The host computes the transverse
terms in NumPy extended precision where available, then uses the same
conjugate roots. The axial band retains binary64 arithmetic to match
cap identification in the assembly preview.

The squared radius residual and determinant can themselves lose digits.
The refinement threshold compares $|c|$ to $|p_\perp|^2+R^2$ and
$|\Delta|$ to $aR^2+(|p_xd_y|+|p_yd_x|)^2$. Use a relative guard of
eight times the working epsilon divided by binary64 epsilon, capped at
0.01. This is a trigger for recalculation, never a geometric tolerance.
Recompute $b,c,\Delta$ as fractions of the original binary64 inputs
before rounding. Independent review identified a nearly tangent inward
ray from $(3,4)\times10^6$ Å where refining only the latter two changed
the small exit distance. The corrected exit is
$4.440892098500626\times10^{-10}$ Å.

At a distance of $10^{10}$ Å, a ray through the axis of a cylinder of
radius 10 Å has endpoints $10^{10}\pm10$ Å. At offset 6 Å the half-chord
is 8 Å. Optical depth 0.5 at a rate of 0.1 per Å places the first
collision 5 Å after entry. Electron and positron re-entry traverse
that same chord and close the ledger. Tests compare both directions,
ordinary and distant rays, near-side starts and grazing rays against
100-digit direct quadratic roots. The two-unit-in-the-last-place
allowance covers endpoint rounding on these fixtures. Endpoints closer
than binary64 can resolve are outside this check.

Independent verdict for the radial equation and sign conventions
was `rederived`. This change affects explicitly selected host cylinders.
It does not alter a default slab model or admit a device route.

## Prepared assembly placement

For a cylinder of radius $r$ and length $L$ at composed centre $t$ in mm,
`_placed_cylinder` gives the CPU navigator centre $10^7 t$, radius $10^7 r$
and half-length $5 × 10^6 L$ in Å. Rotation about +z preserves the squared
transverse distance. Reversing the axis swaps the included and excluded
caps for rays in a cap plane. A tilted axis changes the side equation.
For an orthonormal matrix $Q$ with the local axes as rows, the ray in
the cylinder frame is $Q(x-c)+s Qv$. This preserves the distance $s$ in Å.
The radial quadratic and half-open cap test then use local coordinates.
The reversed cylinder includes the upper sample cap in the transverse
ray test. At a local offset of 6 mm a 10 mm radius gives a 16 mm chord.
See the [prepared queue comparison](photon-charged-reentry.md#prepared-cylinders).

After the shared projection repair, the independent verifier rederived
both frame changes and confirmed that both axial side contacts give
zero path and that the charged lower-cap direction has exactly zero
axial component.

### Common-frame Boolean cylinders

Sort the distinct radii $R_i$ and half-lengths $h_j$ in increasing order.
For cylindrical radius $\rho$, take the first index with $\rho<R_i$
and the first with $-h_j\le z<h_j$. If either index is absent, every
leaf is outside. A leaf with indices $(k,l)$ owns precisely the bands
$i\le k$ and $j\le l$. This includes the lower cap and excludes the
upper one for cap-parallel rays. An axial rim ray is outside.

Evaluate the Boolean expression on these band pairs. A nonempty rectangle
starting at the smallest indices describes a single filled cylinder.
All other patterns fail admission. Comparing full lengths preserves their
order without rounding half-lengths. A one-ulp step in radius leaves a
distinct band. The test also covers a shell with its core restored and
a reversed axis. The compiled leaves must have identical poses.

### Scene filter replay

For a lab centre $c$ in mm and local axes in the columns of $B$, let $R$
map sample vectors into the lab. The local ray in Å is
$B^T(Ro-10^7c+sRd)$ with sample origin $o$ in Å, unit direction $d$
and forward distance $s$ in Å. Rotation preserves the radius and half
length. The checkpoint stores the rows of $B^T R$ and the centre
$10^7 R^T c$ separately from the authored manifest.

Independent review of `test_scene_round_filter_replay` gives the axial
interval [49,950,000, 50,050,000] Å after a 5° sample rotation. The
parallel ray at (0.4, 0.4) mm misses the 0.5 mm radius despite crossing
the enclosing square. Changing only the saved radius invalidates replay.
The same geometry reloads from the intersection of two coaxial rods
when their [membership bands](#common-frame-boolean-cylinders) fill one rod.

## Adaptive source frame

The prepared source uses the same circular exit root as a fixed CPU
run. With a centred axial cylinder, convert half width $R$ in Å to
diameter $R/(5\times10^6)$ in mm. The sample front is zero and its
back is twice the axial half length. At the origin with $R=5$ Å and
direction $(3/5,0,4/5)$, the side is $25/3$ Å away, before a cap
at $z=10$ Å. At $y=4$ Å a positive x ray travels 3 Å to the side
versus 5 Å to the bounding square. Independent review confirmed the
same dimensions and outgoing root across retained transport blocks.

## Contiguous coaxial layers

For common radius $R$ the radial inequality $x^2+y^2<R^2$ is independent
of the axial layer. Compare the positive radial exit with the next
interface or cap. Each homogeneous band owns its own tables. The
single-band limit recovers the finite rod. Independent review checked
this reduction. The seeded [stack replay](adaptive-sample-size-stopping.md#prepared-contiguous-stacks)
compares a circular film and backing against explicit layers.
