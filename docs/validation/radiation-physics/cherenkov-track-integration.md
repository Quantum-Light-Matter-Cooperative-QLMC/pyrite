# `cherenkov-track-integration`

## Scope and source

Validation: `cherenkov-track-integration` (issue #692, stage 2). This is a fresh-context verification at revision `a3cb6b301`. Before reading any implementation body it used only the ledger row, the section [integration along transported tracks](../../physics/radiation-physics/cherenkov-radiation.md#integration-along-transported-tracks), the [row-event contract](../../physics/beam-transport/transport-outputs.md#row-events-and-physical-segments) and its fields added by secondary transport, the module docstring of `src/pyrite/montecarlo/spectrum/cherenkov_tracks.py`, and standard sources: J. D. Jackson, *Classical Electrodynamics*, 3rd ed., §13.5, and the PDG review *Passage of Particles Through Matter*. The local Frank–Tamm law is anchored separately (`frank-tamm-homogeneous-dielectric`) and is taken as given:

$$
\frac{d^2N}{dx\,dE}=\frac{\alpha z^2}{\hbar c}\left(1-\frac{1}{\beta^2n^2(E)}\right)\Theta\bigl(\beta n(E)-1\bigr).
$$

The claim covers `row_cherenkov_yield`, `cherenkov_track_rows`, `cherenkov_track_source` and `CherenkovTrackSource`, plus their use of `gated_refractive_index` from `cherenkov.py`. It states that the internal Cherenkov source of electron and positron histories in one homogeneous weak-loss dielectric layer is the sum over midpoint transport rows of the Frank–Tamm law integrated exactly along each row. Kinetic energy $T$, and hence $\gamma=1+T/m_ec^2$, is taken linear in path length between the stored continuous-loss endpoints `E_start_keV` and `E_end_keV`. The threshold is resolved inside the row separately at each photon energy. The result is normalized per incident primary, zero-yield primaries included, with transported secondaries and positrons added as analog $z^2=1$ tracks of their primary history. Interface radiation, absorption, escape and detection are out of scope.

## Cheap filters

| Check | Result |
|---|---|
| Units | $\alpha z^2/\hbar c$ is in eV$^{-1}$ m$^{-1}$. Multiplying by $L/\lvert\gamma_1-\gamma_0\rvert$ (m) and by a $d\gamma$ integral (dimensionless) gives photons eV$^{-1}$ per row. Dividing by the integer incident count gives photons eV$^{-1}$ per primary. Pass. |
| Threshold | $\beta^2n^2>1$ with $\beta^2=(\gamma^2-1)/\gamma^2$ gives $\gamma^2(n^2-1)>n^2$, i.e. $\gamma>\gamma_t$ with $\gamma_t^2=n^2/(n^2-1)$ for $n>1$. There is no real solution for $n\le1$. Pass. |
| Constant speed | $\gamma_0=\gamma_1$: the mean-value limit of the $d\gamma$ integral returns the integrand, so the row yield is the constant-speed Frank–Tamm yield times $L$. Pass. |
| Zero length / subthreshold | $L=0$ or $\gamma_{\rm hi}\le\gamma_t$ gives zero. Pass. |
| Charge | $z^2$: electrons and positrons radiate identically at equal $T$. Pass. |
| Order of endpoints | The integral over $s$ of a function of $s$ does not depend on the direction of traversal, so only $\lvert\gamma_1-\gamma_0\rvert$ enters. Pass. |
| Feedback gate magnitude | In-band (1.5–3.5 eV) energy at $\beta\to1$ in silica ($n\approx1.46$): $36981\times0.531\times(3.5^2-1.5^2)/2\approx9.8\times10^4$ eV m$^{-1}\approx1$ keV cm$^{-1}$. Minimum collision stopping is about $1.7$ MeV cm$^2$ g$^{-1}\times2.2$ g cm$^{-3}=3.7$ MeV cm$^{-1}$. The ratio, about $2.6\times10^{-4}$, agrees with the documented $2\times10^{-4}$. Pass. |
| Recoil gate magnitude | $E_{\max}/T_t(n_{\max})=3.5\ {\rm eV}/184\ {\rm keV}\approx1.9\times10^{-5}$, consistent with "about $10^{-5}$". Pass. |

## Independent derivation

### Row integral

A midpoint row is a straight piece of track of length $L$, path coordinate $s\in[0,L]$. Taking $T$ linear in $s$ gives

$$
\gamma(s)=\gamma_0+(\gamma_1-\gamma_0)\frac{s}{L},\qquad
d s=\frac{L}{\gamma_1-\gamma_0}\,d\gamma .
$$

With $1/\beta^2=\gamma^2/(\gamma^2-1)$ and $f(\gamma)=1-\gamma^2/[(\gamma^2-1)n^2]$,

$$
\frac{dN_r}{dE}=\frac{\alpha z^2}{\hbar c}\int_0^L f\bigl(\gamma(s)\bigr)\Theta\bigl(\gamma(s)-\gamma_t\bigr)\,ds
=\frac{\alpha z^2}{\hbar c}\,\frac{L}{\lvert\gamma_1-\gamma_0\rvert}
\int_{\max(\gamma_{\rm lo},\gamma_t)}^{\gamma_{\rm hi}} f(\gamma)\,d\gamma ,
$$

where $\gamma_{\rm lo}$ and $\gamma_{\rm hi}$ are the smaller and larger endpoint values. The sign of $\gamma_1-\gamma_0$ cancels against the reversal of the limits. Because $\gamma^2/(\gamma^2-1)=1+1/(\gamma^2-1)$ and $\frac{d}{d\gamma}\tfrac12\ln\frac{\gamma-1}{\gamma+1}=\frac{1}{\gamma^2-1}$,

$$
\boxed{\int f(\gamma)\,d\gamma=\gamma-\frac{1}{n^2}\left(\gamma+\frac12\ln\frac{\gamma-1}{\gamma+1}\right)}
$$

which is the primitive on the physics page and in the docstring. Writing $a=\max(\gamma_{\rm lo},\gamma_t)$ and $w=\gamma_{\rm hi}-a\ge0$, the mean of $f$ over $[a,a+w]$ is

$$
\bar f=\left(1-\frac{1}{n^2}\right)-\frac{1}{2n^2}\left[\frac{\ln(1+x_-)}{x_-}\frac{1}{a-1}-\frac{\ln(1+x_+)}{x_+}\frac{1}{a+1}\right],
\qquad x_\mp=\frac{w}{a\mp1},
$$

and the row yield is $(\alpha z^2/\hbar c)\,L\,(w/\lvert\gamma_1-\gamma_0\rvert)\,\bar f$. At $w\to0$, $\ln(1+x)/x\to1$ and $\bar f\to1-\frac{1}{n^2}\frac{a^2}{a^2-1}=1-1/(\beta^2n^2)$. With $w/\lvert\gamma_1-\gamma_0\rvert\to\Theta(\gamma_{\rm lo}-\gamma_t)$ this is the constant-speed yield times $L$. The $\log1p$ form avoids cancellation in short or nearly constant-speed rows.

### Additivity

The row yield is $\int_0^L g(s)\,ds$ of a fixed function $g$ of $s$. If a row is split at an interior point $s_*$ whose stored energy is the linear interpolant $T(s_*)$, both pieces carry the same linear $T(s)$, so the sum equals the whole exactly, whatever $s_*$ is and whether the threshold falls inside a piece. Summation is commutative, so row order and batching cannot change the sum.

Transport `SUBSTEP` and `DELTA` rows have their own RK2 endpoints, so they are not linear-interpolant splits of their flight. They partition the path, though, and the per-flight result is the integral of the piecewise-linear interpolant of $T(s)$ through the RK2 nodes. There is no overlap, so there is no double counting. Refinement changes the result only through the interpolation error below.

### Population normalization

Per the row contract, every row carries its primary history `electron_id`, transported secondaries carry `generation > 0`, `track_id` and `parent_id`, and transported positrons are marked `launch_kind = 3` in `secondary_tracks`. All yields in PyRITE are per incident electron, with $N_e$ including missed entries. A secondary or positron is a physical consequence of its primary's history and is transported with unit weight (no variance reduction in transport). Its Cherenkov light therefore adds to that history's emission, with $z^2=1$ for both signs. Dividing the sum over all rows by the incident primary count, including primaries that never radiate, gives the expected photons per eV per incident primary. Dividing by the number of tracks instead would be wrong, because secondaries are not independent trials.

The primary's continuous track loses energy only by its soft loss. A hard collision ends the primary row and starts the secondary as a separate track, so the secondary's path is never part of the primary's rows: no double count. Deposited delta rays (below the secondary threshold, or in any run without secondary transport) have no rows. Their Cherenkov light is therefore *absent*, not approximated (finding 3).

### CSDA limit

Under purely continuous slowing down, $dT/ds=-S(T)$. A history that stops in the medium has $ds=dT/S(T)$ along its whole path, whatever its direction changes, so

$$
N=\int_{T_{\rm cut}}^{T_0}\frac{Y(T)}{S(T)}\,dT,\qquad
Y(T)=\int_{\rm band}\frac{d^2N}{dx\,dE}\bigl(\beta(T),E\bigr)\,dE .
$$

$Y=0$ below the smallest in-band threshold, so the lower limit is irrelevant when $T_{\rm cut}$ is below it. Histories that exit early, or that lose energy discretely (straggling, hard events), do not satisfy this identity. A valid test must restrict itself to continuous loss and fully stopped histories.

### Interpolation error and consistency with RK2 rows

The stored endpoints of a midpoint row are the RK2 state at $s=0$ and $s=L$. They carry no interior information, so the linear interpolant is the natural, and lowest-order consistent, choice. Its error relative to the true $T(s)$ is $T_{\rm lin}-T\approx\tfrac12T''\,s(L-s)$, with $T''=S\,S'$. The per-row error of the integral is therefore

$$
\Delta N_r\approx\frac{1}{12}\,\frac{dY}{dT}\,S\,S'\,L^3,
\qquad
\frac{\Delta N_r}{N_r}\sim\frac{1}{12}\left(\frac{\Delta T}{T}\right)^2\frac{T\,Y'}{Y}\frac{T\,S'}{S},
\qquad \Delta T=SL .
$$

It is third order in $L$ per row and second order globally (the sum of $L^3$ terms over $\propto1/L$ rows). Relative to the row yield it is *second* order in the row's fractional loss. Near threshold $TY'/Y$ is large, but the absolute error remains bounded by $\max Y'\,S\,S'\,L^3/12$. The transport's own RK2 endpoint error is also $O(L^3)$ per row, so the two errors are of the same global order, $O(L^2)$. The interpolation does not reduce the order of the scheme.

A numerical check of this order, independent of PyRITE's transport, used a synthetic Bethe-like $S(T)\propto\beta^{-2}[\ln(T/{\rm keV})+3]$, $n=1.46$ and a history from 1 MeV to 50 keV in $N$ equal path steps. Endpoints were either exact (path inverted by quadrature) or explicit-midpoint RK2. Row yields were then summed with the linear-$\gamma$ formula and compared with an adaptive-quadrature $\int Y/S\,dT$:

| $N$ | rel. error, exact endpoints | rel. error, RK2 endpoints |
|---:|---:|---:|
| 8 | $-2.83\times10^{-3}$ | $-7.37\times10^{-4}$ |
| 16 | $-6.78\times10^{-4}$ | $-2.36\times10^{-4}$ |
| 32 | $-1.44\times10^{-4}$ | $-3.41\times10^{-5}$ |
| 64 | $-3.82\times10^{-5}$ | $-1.04\times10^{-5}$ |
| 128 | $-9.25\times10^{-6}$ | $-2.25\times10^{-6}$ |

The halving ratio is about 4: second-order convergence, as derived. The documented sentence "the interpolation error of a row scales with its fractional energy loss" is true but loose (finding 2).

### Double counting

- *Substeps:* covered above. Rows partition the flight.
- *Hard events:* the row contract places every hard event at a row's far end. The row carries the pre-event state and the next row the post-event state. No row spans the energy jump, and each side is integrated with its own continuous endpoints.
- *Layers:* a `LAYER_BOUNDARY` event ends the row, so every row lies in exactly one layer. Selecting `layer == L` scores each piece of path once.
- *Grooves and vacuum legs:* vacuum legs are separate arrays, never rows. Grooved results are refused, which also excludes groove-surface rows.
- *Other radiation terms:* the planar-stack TR solve already contains the Cherenkov pole of a Cherenkov-active layer (note on `frank-tamm-homogeneous-dielectric`). Adding this source to a TR result for the same layer would double count. That is a consumer decision outside this claim (finding 6).

### Gates

- *Energy feedback:* the ratio of in-band optical energy $\int E\,(dN/dE)\,dE$ (eV) to the soft loss $\sum_r(T_{0,r}-T_{1,r})$ (eV) of the scored rows is dimensionless. It is the correct measure of the neglected back-reaction on $dT/ds$, which transport does not include. A limit of $10^{-2}$ is generous against the physical $\sim2\times10^{-4}$. Two points: the ratio is an aggregate over all scored rows, including subthreshold rows that dilute it, and it counts only the in-band part of the Cherenkov loss. Because the per-length Cherenkov loss over $S(T)$ is bounded by a material constant for all $T$, the aggregate is still a sensible order-of-magnitude guard (finding 4).
- *Recoil:* the quantum correction to the Frank–Tamm cone and yield is of relative order $\hbar\omega/(pc)$ or smaller. Comparing the largest photon energy with the smallest radiating kinetic energy is conservative, since $T\le pc$ for $T\lesssim2m_ec^2$ and $T$ is the lower bound. The smallest radiating $T$ is bounded below by $T_t(n_{\max})$. Units (eV/eV) are consistent.

## Source-to-code comparison

The implementation was read only after the derivation above.

| Item | Derivation | Code (`src/pyrite/montecarlo/spectrum/cherenkov_tracks.py`) | Result |
|---|---|---|---|
| Prefactor | $\alpha/\hbar c$ eV$^{-1}$ m$^{-1}$ | `FRANK_TAMM_PER_EV_M` from `cherenkov.py` (line 55), the anchored constant | match |
| Lorentz factor | $\gamma=1+T/m_ec^2$ | `g0`, `g1` with `rest_energy_eV = M_E_EV` (lines 197–198) | match |
| Threshold | $\gamma_t^2=n^2/(n^2-1)$, $\infty$ for $n\le1$ | line 202 | match |
| Clipping | $a=\max(\gamma_{\rm lo},\gamma_t)$, $w=\max(\gamma_{\rm hi}-a,0)$ | lines 203–204 | match |
| Above-threshold fraction | $w/\lvert\gamma_1-\gamma_0\rvert$; $\Theta(\gamma_{\rm lo}-\gamma_t)$ at constant speed | line 207 (strict `>`, zero at threshold) | match |
| Mean integrand | $\bar f$ with $\ln(1+x)/x$ | lines 209–212, `_log1p_ratio` (lines 172–176; series $1-x/2$ below $10^{-8}$, error $<x^2/3$) | match |
| Rounding guard | $\bar f\ge0$ | `np.maximum(mean, 0.0)` (line 213), which removes only negative rounding at threshold | match |
| Row yield | $K z^2 L\,(w/\lvert\Delta\gamma\rvert)\,\bar f$ | line 216 | match |
| Units | keV→eV, Å→m | `* 1e3`, `* 1e-10` (lines 356–359) | match |
| Charge | $z=-1$; $+1$ for `launch_kind == 3` | `_charges` (lines 113–120); missing `launch_kind` means no positrons | match |
| Primary share | `generation == 0` | lines 146–149; all primary if no `generation` field | match |
| Layer | rows with `layer == L` only | line 142 | match |
| Normalization | sum over rows divided by caller's incident count, which must be at least the number of distinct histories | `photons_per_eV` (line 248); check against `np.unique(electron_id)` | match |
| Shortcut | rows with $\gamma_{\rm start}\le\gamma_t(n_{\max})$ give zero | `hot` filter (lines 351–352): exact, since $\gamma_{\rm start}=\gamma_{\rm hi}$ after the monotone check | match |
| Refractive index | $n=\operatorname{Re}\sqrt\varepsilon$ behind the weak-loss gate | `gated_refractive_index` (`cherenkov.py` lines 204–229): refuses non-positive energies, active media, $\operatorname{Re}\varepsilon\le0$ and loss tangent above the medium's gate | match |
| Feedback gate | in-band energy over soft loss, eV/eV | lines 378–379, `energy_fraction`, `_check_gates`; $\infty$ for emission with zero soft loss | match (finding 4) |
| Recoil gate | $E_{\max}/T_{\min,\rm rad}$ | line 305; `min_kinetic` = smallest end energy of emitting rows, raised to $T_t(n_{\max})$ (line 370) | match; conservative |
| Refusals | frozen, grooved, channeling zone, nonmonotone, negative length | `cherenkov_track_rows` (lines 123–170) | match (finding 5) |
| Rest-mass refusal | docstring lists "nonelectron rest mass" as refused | no code refuses it; `row_cherenkov_yield` accepts any `rest_energy_eV`, while the source hard-codes `M_E_EV` | wording (finding 1) |

**Independent numeric spot check.** An mpmath (30-digit) adaptive quadrature in $s$ of the Frank–Tamm integrand, with $T$ linear in $s$, the threshold point split out, and Malitson fused-silica $n(E)$ evaluated directly from the Sellmeier formula (no PyRITE tables), was compared with `row_cherenkov_yield` given the same $n$. The rows were 1000→150 keV, 400→190 keV, 195→185 keV (crossing the 1.5 eV threshold at 193.4 keV), 2000→1999.99 keV (nearly constant), 500 keV constant, and 160→150 keV (subthreshold). Photon energies were 1.5, 2.5, 3.5 and 6.0 eV ($T_t$ = 193.4, 189.3, 183.7, 160.3 keV). Every nonzero case agreed to $6.13\times10^{-10}$ relative, a uniform offset equal to the truncated `ALPHA_FS = 1/137.035999` against CODATA. The subthreshold row was exactly zero in both. Reversing the endpoint order and the charge sign changed nothing (difference 0).

## Tests run

`pixi run --locked test tests/montecarlo/spectrum/test_cherenkov_tracks.py`: 18 passed in 2.1 s.

How the tests cover the ledger Checks:

- *Constant speed (1e-12):* compared against `frank_tamm_yield`, an independent code path. Pins the limit.
- *Closed form vs 4e5-point quadrature (1e-8):* the quadrature is written in the test, independent of the closed form, and includes a row whose threshold crosses the band. Pins the primitive and threshold clipping.
- *Split, permutation and batch additivity:* splits are exact linear-interpolant splits. Pins additivity and `combine`.
- *Zeros:* zero length, subthreshold, other layer and $n\le1$ are pinned.
- *Population:* zero-yield denominator, positron charge and primary share are pinned, but only on synthetic dicts. No real secondary- or positron-transport result goes through `track_id`/`generation`/`secondary_tracks` (finding 5).
- *In-band energy budget:* the test recomputes the same trapezoid, so it is self-consistent rather than independent. The soft-loss sum and the $(0,10^{-2})$ fraction range are pinned.
- *CSDA:* real midpoint transport (continuous loss, `straggling=False` by default, no secondaries) of six 400 keV electrons in a 1 mm silica slab. Only fully stopped histories are used. The test compares with $\int Y/S\,dT$ using the transport's own spliced stopping and an independent `frank_tamm_yield` band integral, at rel $10^{-4}$. This is a sound test of the identity. Its precision is limited by the second-order interpolation error, and the observed $4\times10^{-6}$ is consistent with that.
- *Subdivision convergence:* monotone decrease of the error under `subdivide_flights` and an unrefined error above $10^{-3}$ are pinned.
- *Refusals and gates:* each named refusal is pinned by its message.

## Findings

1. **Low (docstring wording).** The module docstring lists "nonelectron rest mass" among the refused validity gates, but no code refuses it. `row_cherenkov_yield` accepts any `rest_energy_eV`, and `cherenkov_track_source` hard-codes `M_E_EV`. This is harmless, because transport rows are electrons or positrons, but the gate as written does not exist. Either remove it from the docstring or say "electron rest mass assumed".
2. **Low (accuracy statement).** "Error controlled by the row's fractional loss" (ledger Assumptions) and "the interpolation error of a row scales with its fractional energy loss" (physics page) are true but loose. The derivation and the convergence table give a per-row relative error that is second order in $\Delta T/T$ (third order in $L$) and a global error of $O(L^2)$. That is the same order as the transport's RK2 endpoints, so the interpolation is consistent with the midpoint rows.
3. **Medium (scope).** The population is the set of *transported* tracks. Delta rays deposited locally have no rows and contribute no Cherenkov light, even when their energy exceeds the threshold (about 160–195 keV in silica). That covers delta rays below `secondary_threshold_eV`, and all delta rays in runs without secondary transport (`inelastic_model="continuous"`). This is not double counting, and it is consistent with the claim's wording, but the omission is not stated in the ledger Assumptions or on the physics page. For MeV electrons in thick radiators it can be a percent-level underestimate.
4. **Low (gate definition).** The feedback gate compares an aggregate in-band energy with an aggregate soft loss over all scored rows, subthreshold rows included. It bounds the mean ratio, not each row, and it ignores Cherenkov loss outside the band. Because the per-length Cherenkov loss over $S(T)$ is bounded by a material constant (about $10^{-3}$ or less for dielectrics in the optical), the gate is still a sensible order-of-magnitude guard with a $10^{-2}$ default. Documenting it as "aggregate, in-band" would remove the ambiguity.
5. **Low (test coverage / API).** The population checks (`track_id`, `generation`, `secondary_tracks.launch_kind`) are exercised only on synthetic dicts. No real `secondary_threshold_eV` or `positron_transport` result is scored, so the schema coupling to real secondary transport is not pinned. Also, `cherenkov_track_source` accepts a prebuilt `CherenkovTrackRows` and then skips the frozen, groove, zone and monotonicity refusals of `cherenkov_track_rows`. The in-band energy-budget test is self-referential.
6. **Info (double counting outside the claim).** The TR stack solve already contains the Cherenkov pole of a Cherenkov-active layer, so this source must not be added to a TR result for the same layer without a decision. The note sits on `frank-tamm-homogeneous-dielectric` but not on this row, which is the one a production consumer would use.
7. **Info.** `ALPHA_FS = 1/137.035999` gives a uniform $6\times10^{-10}$ relative offset from CODATA. This is immaterial and already recorded on the base claim.

No factor, sign, exponent, unit or convention differs between the derivation and the code.

## Verdict

The original verdict below predates the Geant4 comparison.

`rederived`. The per-row closed form, threshold, constant-speed limit, exact additivity, population normalization, CSDA identity and gate definitions all match the independent derivation. The independent mpmath quadrature agrees at the constant-truncation level, and the error-order study confirms second-order convergence consistent with the RK2 rows. The findings concern wording, scope and test coverage. None is a physics discrepancy. The suggested ledger change is to set the status to `rederived` (not `anchored`, which still awaits the pending Geant4 slowing-electron comparison), link this write-up, and tighten the Assumptions per findings 2–4 and 6. Human sign-off belongs to #277.

## Independent check of the production disk

At revision `2dba86202`, a second fresh-context check derived the result
before inspecting the code or the earlier write-up. The internal diagnostic
counts all bulk photons before optical losses. Start with the vacuum
wavelength form of Frank–Tamm in PDG Eqs. (34.43)–(34.44){cite:p}`zyla2020passage`.
Changing variables with $\lambda=hc/E$ gives
$2\pi\alpha z^2\lvert d\lambda/dE\rvert/\lambda^2=\alpha z^2/(\hbar c)$.
For $N_{\rm inc}$ independent unit-weight histories, sum over each
primary $p$ and its charged segments $r$ to get

$$
Y(E)=\frac{\alpha}{\hbar c\,N_{\rm inc}}
\sum_{p=1}^{N_{\rm inc}}\sum_{r\in p}z_r^2L_r
\int_0^1 \left[1-\frac{1}{n(E)^2\beta_r(u)^2}\right]_+\,du.
$$

For fractional path length $u$ and kinetic endpoints $T_0,T_1$ in eV,
$\gamma_r(u)=1+[(1-u)T_0+uT_1]/(m_e c^2)$ and $\beta^2=1-\gamma^{-2}$.
The bracket vanishes at and below threshold.
With $L_r$ in metres the result is photons per eV per incident primary.
A change of direction affects the distance traversed, with no solid-angle
factor. Tracks of either sign contribute equally. Empty histories stay in
the denominator.

For $n>1$, set $a=\max(\gamma_{\rm lo},n/\sqrt{n^2-1})$ and
$b=\gamma_{\rm hi}$. For a nonconstant row with $b>a$, the bracket
averaged over the whole path is

$$
\frac{b-a}{\gamma_{\rm hi}-\gamma_{\rm lo}}
\left[1-\frac{1}{n^2}\left(
1+\frac{1}{2(b-a)}\ln\left(1+\frac{2(b-a)}{(a-1)(b+1)}\right)
\right)\right].
$$

This follows by partial fractions of $1/(\gamma^2-1)$. At constant speed
use the local bracket directly. A zero-length, vacuum or entirely
subthreshold row contributes zero. Splitting the same linear trajectory
partitions the integral exactly.

### Energy and recoil

For a forward passage through thickness $d=1\,\mu\mathrm{m}$ with
transverse direction cosine at most $0.30$, the total material length
obeys $\sum_r L_r\le d/\sqrt{1-0.30^2}=1.048285\,\mu\mathrm{m}$ to the
shown precision. One electron at fixed $n=1.46$ has constant $Y(E)$
across $[E_1,E_2]=[1.5,3]\,\mathrm{eV}$. Hence even a two-endpoint
trapezoid integrates $E Y(E)$ exactly. With the angular factor bounded
by one and PDG Table 1.1{cite:p}`pdg2024constants`,

$$
U_{\rm bulk}\le
\frac{\alpha}{\hbar c}\frac{d}{\sqrt{1-0.30^2}}
\frac{E_2^2-E_1^2}{2}
<0.131\,\mathrm{eV}.
$$

For soft loss at least $460\,\mathrm{eV}$ this gives a fraction below
$2.85\times10^{-4}$. The upper speed $\beta\le 1/1.37$ further limits
the angular factor to $1-(1.37/1.46)^2$, giving $U_{\rm bulk}<0.01564\,\mathrm{eV}$.
The lower speed $\beta=1/1.52$ corresponds to $167.52\,\mathrm{keV}$.
Radiation requires $T>m_ec^2(n/\sqrt{n^2-1}-1)\simeq190.34\,\mathrm{keV}$,
so $E/T<1.58\times10^{-5}$ wherever bulk radiation is produced.
These are bounds on the in-band internal expectation and single-photon
recoil only. The coherent outgoing field has a
[separate energy check](cherenkov-disk-feedback.md).

### Production comparison and verdict

{source}`src/pyrite/montecarlo/spectrum/cherenkov_tracks.py::row_cherenkov_yield`
evaluates the same logarithm as the difference of two `log1p` terms.
The array namespace follows the supplied operands.
{source}`src/pyrite/montecarlo/runner/cherenkov_emission.py::OpticalScorer._internal`
stages FP64 endpoints and lengths on the selected backend, converts keV
to eV and Å to m, and sums electron rows at each of 33 photon energies.
`OpticalScorer.add` checks every forward primary and the tighter $0.30$
direction cut before scoring. `result` divides once by the complete incident
count, including zero-yield passages. Only the collected field receives the
pulse population factor.

The disk screen requires $4.60\,\mathrm{eV}\le0.01\,\Delta T_{\rm soft}$
for **each** passage. Thus the $460\,\mathrm{eV}$ premise holds and the
bulk diagnostic passes the $10^{-2}$ energy cut analytically. Even the
slowest allowed electron gives $E/T<1.80\times10^{-5}$, below the $10^{-3}$
recoil cut. The $4.60\,\mathrm{eV}$ ceiling applies to the joint field.
Adding bulk photons to it would count the same current twice.

An independent path quadrature used 32 and 64 Gauss–Legendre nodes above
threshold and the PDG constants. At $n=1.46$ a $1\,\mu\mathrm{m}$
electron row slowing from 190.600 to 190.140 keV crosses threshold and gives
$8.93155746\times10^{-6}$ photons/eV. The two orders differ by less than
$4\times10^{-18}$ photons/eV. For the two-leg path of
{source}`tests/campaign/test_cherenkov_production.py::test_production_bulk_and_repeated_ids`
the independent expectation at 230 keV is $0.003883837558$ photons/eV,
or $0.01310795176\,\mathrm{eV}$ in band. At 175 keV both calculations give
zero. The $9.11\times10^{-10}$ relative offset on positive values includes
the rounding of both `ALPHA_FS` and `HBARC_EV_ANG` against the SI conversion.
Using a common prefactor leaves less than $2\times10^{-17}$ photons/eV
absolute difference. These numerical comparisons hold the paths fixed
and exclude transport, material and boundary uncertainties.

### Geant4 anchor

The {source}`checks/cherenkov_geant4/reference/silica_e_stop.npz` sample
contains 203,976 steps with initial $\beta>0.6$ from 4,000 primary
1 MeV electrons in silica. Of these, 6,339 stay below threshold throughout
the 1.5–5.9 eV band and produce zero photons. Independent path quadrature
using the stored index table gives 544,806.884 photons. Doubling from 32 to
64 path nodes and from 16 to 32 energy midpoints per histogram bin changed
the prediction by less than 0.002 photon. Geant4 11.4.2 recorded 544,103,
a residual of $-0.954$ in units of the Poisson standard deviation
$\sqrt{544806.884}\simeq738$. The comparison uses identical recorded
steps, including any discrete losses in the final kinetic energies.
It tests the internal source independently of tracking.

**Verdict at `2dba86202` — rederived.** Units, signs, limits, normalization
and gate inequalities agree. The analytic, CSDA and
{source}`tests/montecarlo/spectrum/test_cherenkov_track_geant4_reference.py`
anchors passed on CPU, supporting the existing `anchored` status.
This check supplies no GPU parity evidence.
