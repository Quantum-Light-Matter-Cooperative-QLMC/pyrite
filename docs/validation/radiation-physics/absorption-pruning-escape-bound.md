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

At each photon node the error is one-sided. Pruning can only lower the continuum.
For any nonnegative band or quadrature weights $w_k$,
$0\le\sum_k w_k\Delta Y(E_k)\le\epsilon\sum_k w_k\sum_{p\in\text{dropped}}S_p(E_k)$.
The right-hand side scales with the omitted **unattenuated** source.
This gives an absolute bound at each scored node and on the weighted sum,
with no relative-error guarantee for the escaping yield.

**Admission.** Workload admission (`brem_admission_refusal`) is decided once per top-level continuum call, independently of $\epsilon$. A refused call (non-CuPy backend, non-FP64 precision, a non-BremsLib model, or fewer than $10^6$ row-node cells) scores the analog estimator and omits nothing. Admission changes execution, never the bound. Because a memory-budget block below 512 nodes tightens the minimum, the dropped set, and so the pruned output, can depend on the realized photon blocking; every realization obeys {eq}`eq-pruning-bound`.

## Audit certificates (#1570)

The bound {eq}`eq-pruning-bound` is valid but loose: qualification measured $\epsilon\sum S_p$ at $10^3$–$10^4$ times the observed omission, because thick targets drop far more unattenuated source than they let escape. Two sharper certificates follow from the same derivation. Both are audit quantities, not production pruning rules.

**Depth-weighted certificate.** The derivation already gives $T_p(E_k)\le e^{-\lambda_p}$ per node of the piece's photon block, not just $<\epsilon$. Hence, at every node $E_k$ of block $\mathcal B$,

```{math}
:label: eq-pruning-depth-certificate

0\le\Delta Y(E_k)\le W(E_k)\equiv\sum_{p\in\text{dropped}(\mathcal B)}S_p(E_k)\,e^{-\lambda_{p,\mathcal B}}\le\epsilon\sum_{p\in\text{dropped}(\mathcal B)}S_p(E_k).
```

$\lambda_{p,\mathcal B}$ belongs to the block in which $p$ was dropped. $W$ is evaluated by rescoring the dropped pieces at zero escape path with their fraction scaled by $e^{-\lambda_{p,\mathcal B}}$ (`checks/absorption_pruning_budget_1570.py`). That costs about one analog score (0.71–1.12× in jobs 16913/16914), so it serves audits, not acceleration.

**Table-cell envelope.** For the atomic BremsLib DDCS route, the unattenuated piece source factorizes as $S_p(E_k)=\sum_{e}w_{p,e}\,\sigma_e(T_p,\theta_p,E_k)$. Here $w_{p,e}\ge0$ is the element row weight (number density, path, piece fraction, electron-band weight, and the estimator's $1/(4\pi N_e)$ normalization), and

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

An implementation must reuse the scorer's own row and angle-cell indices (`lower_row`, `cell`) rather than re-binning $T$ and $\theta$, and should inflate $\bar v$ by about $10^{-12}$ relative, because a floating-point convex combination can exceed its node maximum by a few ulps.

Use the depth-weighted or threshold certificate wherever the envelope's
positive nodal-DDCS assumptions are unavailable. The original #1570 host audit
excluded lattice-share corrections, coupled soft–hard continua, and the EEDL
or Bethe–Heitler fallbacks. Its optional coarsening merges adjacent incident-row
and angle cells and takes the maximum over every staged node those brackets
can read. The #1939 collector below admits fixed nonnegative nodal corrections
and the full expected-value continuum on coupled histories; it still excludes
live source subtraction and the soft-plus-event estimator.

### Error budget and measured cost

The certificates bound deterministic omission conditional on a fixed set of
transport histories, a fixed scored axis, and the same source and attenuation
models in the analog and pruned arms. They apply to nonnegative quadrature and
band weights on that axis. Relative certificates use the retained observable
as a lower bound on the analog observable when the retained value is positive.

Four other terms have separate references or require separate measurements.

| Error source | What to compare |
| --- | --- |
| Monte Carlo sampling | Estimate standard error across histories for the same scored observable. In the 32-primary qualification at $\epsilon=10^{-8}$, the band relative standard error was 0.16–0.33. The depth-weighted and cell certificates were at most $9\times10^{-7}$ of that measured band standard error. |
| CXR Fourier bin integration | Compare the implemented CXR reducer with exact bin means at fixed line parameters. Signed numerical discrepancies in that reducer are outside the continuum certificates. See [Fourier evaluation of sinc² bin means](cxr-line-fourier-reduction.md). |
| Finite spectral bandwidth | Compare the included band with the out-of-axis contribution. For CXR the [line-grid resonance bandwidth audit](../beam-transport/line-grid-resonance-bandwidth.md) measures or bounds the line mass outside the selected axis independently of the pruning threshold. |
| Physical-model uncertainty | Compare source and attenuation models with independent reference data or alternatives under the same conditions. The certificate uses the chosen DDCS and attenuation tables as inputs. |

CUDA jobs 16927, 16930 and 16934 and ROCm jobs 16928 and 16931 compared
the certificates against direct scoring, including MoS₂ on sapphire and a
thin HOPG control. The zero-omission control showed differences at the
GPU reduction roundoff level. On thick targets, the unmerged envelope was
1.04–1.10 times the depth-weighted certificate in the median node. Merging
16 incident-row brackets by 16 angle brackets increased that ratio to
1.47–1.77. In the CUDA 1 MeV, 1 mm W case the coarsened evaluation took
0.16 s versus 0.46 s for exact depth-weighted rescoring. The exact evaluation
was faster for W at 100 keV and 200 µm. Timings for the envelope exclude
shared pruning setup. See the [qualification record](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1570)
for the job revisions and case settings.

### Device-resident audit certificate (#1939)

The private
{source}`src/pyrite/montecarlo/spectrum/_brem_absorption_certificate.py::brem_certificate_scope`
collects the existing pruning mask and FP64 endpoint depth before compaction.
It adds no second transport, geometry, pruning or dropped-piece scoring pass.
{source}`src/pyrite/montecarlo/spectrum/_brem_certificate_kernels.py`
keeps the piece histogram and envelope reduction on CUDA/HIP devices; the final
node bounds are read back when the request is complete. This is an opt-in audit
implementation of {eq}`eq-pruning-cell-certificate`, not a new pruning rule.

**Independent coarsening derivation.** Let a supercell contain incident
brackets $r_0,\ldots,r_0+15$ and angular brackets $a_0,\ldots,a_0+15$.
Every interpolant reads vertices in $r_0,\ldots,r_0+16$ and
$a_0,\ldots,a_0+16$, clipped only at the table boundary. Maximizing all these
$17\times17$ vertices at each reduced-energy node therefore bounds every
constituent cell. With $V_{e,c,j}$ that maximum, the coefficient of the
reduced-energy range maximum is

$$
B_{e,c}=\frac{10^{-11}Z_e^2 n_e}{N_e}
\sum_{p\in c\cap\mathrm{dropped}(\mathcal B)}
L_p f_p e^{-\lambda_{p,\mathcal B}},\qquad
C(k)=\frac1k\sum_{e,c}\mathbf1[k\le T_c^+]
B_{e,c}\max_{j\in J_c(k)}V_{e,c,j}.
$$

Here $n_e$ is in atoms/Å³, $L_p$ in Å, $k$ and $T_c^\pm$ in eV, and
$N_e$ is the incident-primary count, not the piece count. The factor
$10^{-11}=10^{24}10^{-8}10^{-27}$ converts density, length and millibarns;
the scorer's internal $4\pi$ cancels its final $1/(4\pi)$.
$C$ has units photons/(eV sr incident electron). The actual dropped-piece
energy extrema and the scorer's own row and angular brackets determine the
cells and $J_c$. Outward energy endpoints and one extra neighboring reduced
knot on either side enclose the division and reciprocal evaluation routes.

**Source and route scope.** The proof uses the actual finite nonnegative
staged DDCS nodes and their convex interpolator. A fixed nonnegative correction
already tabulated into those nodes is covered; this does not validate that
correction's physical model. Live isotropic-share subtraction, unavailable
BremsLib coverage, FP32 source rows, per-history bands, channeling flux and
externally weighted cone-split copies are refused. Ordinary nonnegative
element compositions and affine multilayer escape use the same sum. Table
maxima come from the exact staged snapshot, not its mutable host parent;
cached inputs retain the case-constant no-mutation contract. Axis shapes,
ordering, knot identity and positive top-interval widths are checked before
use. Dropped incident energies below the scorer's $10^{-30}$ eV kinematic
floor, or above $2^{1022}$ eV where their reciprocal would be subnormal,
are refused. These guards preserve the support mask and the outward
reduced-energy interval.

In the admitted normal-reciprocal domain, round-to-nearest binary64 obeys
$1/\operatorname{nextup}(T)\le\operatorname{fl}(1/T)
\le1/\operatorname{nextdown}(T)$. To see this, write $T=m2^e$ with
$1<m<2$ and $h=2^{-52}$. The upward-endpoint reciprocal gap is
$2^{-e}h/[m(m+h)]$, greater than the half-ulp reciprocal rounding error
$2^{-e}h/4$ because $m\le2-h$; the downward-endpoint gap is larger.
At powers of two the reciprocal is exact. Monotonicity of rounded positive
multiplication therefore places the scorer's reciprocal product inside the
outward division interval regardless of how tightly the table knots are
spaced. Neighbor-knot padding is additional margin.

The full expected-value coupled wrapper
{source}`src/pyrite/montecarlo/spectrum/brem_events.py::mc_coupled_brem_spectrum`
also preserves this factorization: once its histories are frozen, it scores the
same full DDCS with no photon-cutoff mask. Hard-event recoil only changed the
supplied histories. Thus $\Delta Y\le C$ holds for each realized history set,
without an expectation or compensator argument. The soft partition and sampled
hard-event estimator are refused, including their early-zero paths. Their
equality in expectation to a track-length estimator does not give a
sample-by-sample omission certificate.

**Outward numerical evaluation.** With binary64 machine epsilon
$\varepsilon_{64}=2^{-52}$, define
$\Gamma_m=m\varepsilon_{64}/(1-m\varepsilon_{64})$. The implementation rounds
this guard upward and refuses $m\varepsilon_{64}\ge1/8$. For $n$ absorber
layers it divides the computed depth by an upward-rounded
$1+\Gamma_{2n+2}$, rounds downward and clamps at zero to obtain
$\lambda_{\mathrm{lo}}\le\lambda$. Histogram and cell sums receive
an upward-rounded multiplier
$(1+10^{-12})/(1-\Gamma_{4P+8C+128})$, where $P$ is the supplied piece count
and $C$ the number of supercells. These counts overbound the positive
reductions; the $10^{-12}$ term covers interpolation-level rounding.

The exponential bound avoids assumptions about device-library exponential
accuracy. Set $x=\min(\lambda_{\mathrm{lo}},700)$ and use the upper binary64
constant $a=\texttt{0x1.62e42fefa39f0p-1}\ge\ln2$. For the selected integer
$n$, the outward remainder $r_\uparrow=\max(0,\operatorname{up}(na-x))$
satisfies $r_\uparrow\ge n\ln2-x$. When $r_\uparrow\le1$,

$$
e^{-\lambda}\le e^{-x}
\le 2^{-n}\left(\sum_{j=0}^{16}\frac{r_\uparrow^j}{j!}
+8.5\times10^{-15}\right),
\qquad
\frac{e}{17!}<\frac3{17!}<8.5\times10^{-15}.
$$

Each positive polynomial product, division and sum is rounded upward.
The final power-of-two scaling remains normal for $x\le700$. Source products,
physical normalization and final additions likewise round upward, including
positive products that round to zero. Nonfinite bounds, missing scoring calls
or missing photon blocks refuse the certificate. An empty dropped set or
zero effective lengths for all dropped pieces give an exact zero bound.
An interpolated zero can still have positive neighboring table vertices.

**Interpretation and evidence.** This is a mathematical omission bound on the
stored source and attenuation inputs. It does not include differences caused
by changing reduction order, prepared coefficients or the production
`auto` scorer's admitted FP32 escape calculation. Pruning can change the
retained rows' tile-dependent precision admission, so that numerical term must
be checked separately. The scope is `matched_sample`: it cannot be promoted
to a population-uniform bound or replace full-estimator uncertainty with a
pruned-estimator confidence interval in the #1938 procedure.

{source}`tests/montecarlo/spectrum/test_brem_absorption_certificate.py`
provides analytic constant-source normalization, cell/kinematic boundaries,
multilayer composition, refusal and scoring-invariance anchors. Its general
source comparison uses the production interpolator and is not an independent
validation of the DDCS physics.
{source}`checks/absorption_pruning_certificate_1939.py`
compares analog, pruned and pruned-plus-certificate arms with identical frozen
inputs, plus separate all-FP64 and depth-weighted audits. Its timing boundary
includes certificate reduction and readback. The engineering overhead
$(t_{P+C}-t_P)/t_A$ on the seed-11 W replay at 1 MeV, 1 mm, threshold
$10^{-9}$ and $8\times 8$ cells was 2.96% on CUDA and 6.22% on HIP at
128 primaries. Both exceeded the 25% gate at two primaries. The
[device measurements](../../repo-design/compute/bremslib-precision-profile.md#device-certificate-on-frozen-tungsten-histories)
include the earlier threshold failures and the limits of this comparison.

**Independent review of blocking and reduction (2026-12-28).** A change
of photon partition changes the minimum attenuation and hence the omitted
set. Each node belongs to one slice in each population block, so the same
proof applies with that slice's $\lambda_{p,\mathcal B}$. The private
experiment can reuse the incident energy, cosine and effective length for
each original piece and the row and angle brackets for each element during
a blocked sweep. The direction, rows, geometry and staged tables are fixed
throughout that sweep. Each slice computes its own depth, mask, extrema and
envelope. A retry opens a fresh sweep. An independent 41-track C/Si probe
at 3,814 nodes gave maximum depth-weighted omission divided by the envelope
of 0.840 and 0.790 for the eight- and eleven-slice layouts. Switching the
cache on preserved both CPU scores and bounds bit for bit within each layout.

For the single-layer W FP64 kernel, a second check bounds summation
roundoff **conditionally**. Suppose the computed retained terms are
identical and nonnegative in both passes, the arithmetic is normal and
$C$ also covers the computed dropped terms. Let $P$ denote the retained
score, $F$ the unpruned FP64 score, and $u=2^{-52}$ the binary64 spacing at
one. With $g=786u/(1-786u)$ the test uses

$$
P\,\frac{1-g}{1+g}\le F\le\left(\frac{P}{1-g}+C\right)(1+g).
$$

Indeed the unrounded retained sum lies between $P/(1+g)$ and $P/(1-g)$.
The full sum adds an amount between zero and $C$ before its own reduction.
For $m$ nonempty electron blocks sharing the same $N_e$, block $b$ with
$r_b$ original escape pieces requires $t_b=\lceil r_b/65536\rceil$ raw tiles.
A path includes one product, at most 512 lane additions, seven tree
levels, at most $t_b$ tile updates, two normalizing divisions and at most
$m-1$ block additions. Because every other block has at least one tile,

$$
1+512+7+t_b+2+(m-1)\le 522+\sum_b t_b\le 778.
$$

The check reserves eight more operations and uses twice the usual unit
roundoff. It requires 128 threads, no node split, matching row and
launch counts and at most 256 raw tiles across population blocks.
The photon slices must repeat in order for each population block.
Summing launches across disjoint photon slices would count work at
other nodes. Neither the tile count nor the padding proves the
assumptions on interpolation, underflow or device elementary functions.

For the host calculation let $e=786u$, $a=1-2e$ and $b=1-e$.
Since $g=e/b$, the interval is exactly $aP\le F\le P/a+C/b$.
Both denominators are representable in binary64. The current
{source}`checks/absorption_pruning_intervals_1939.py` rounds the lower
product toward zero and each upper quotient and their sum upward.
With gradual underflow a positive quotient cannot round to zero because
both denominators are smaller than one. The check preserves exact zeros
and refuses nonfinite endpoints.

For a separately reduced dropped score $D$, the offline audit compares
the stored binary64 numbers as exact rationals. It requires $bD\le aC$,
equivalent to $D/(1-g)\le C$. The retained and dropped terms are
nonnegative, so their sum inherits the same relative reduction bound.
Reconstruction therefore requires $a(P+D)\le F\le (P+D)/a$.
Rounding $P+D$ first can hide a small omitted contribution at a boundary.

In the separate CUDA 24247 and HIP 24264 term audits, the dropped score
divided by $C$ was at most 0.764. All 30,512 measured nodes on each
device enclosed the unpruned FP64 result. These are eight-slice tests
on selected W calibration histories. The production `auto` comparison
uses observed differences. Validation remains `rederived` for matched
omission. Population coverage and externally weighted cone splitting
remain outside this claim.

### What omission can change in a fixed set of primary histories

Let $n\ge2$ be the realized number of unit-weight original primaries.
Give each primary all of its descendants and retain zero-yield primaries.
On this fixed prefix let $p_i$ and $d_i$ be the nonnegative vectors of
retained and omitted band yields for primary $i$. For fixed, nonnegative
band weights, suppose the means satisfy $\bar p\le P$ and $\bar d\le C$
entrywise. Here $P$ and $C$ are upper bounds in band units. Under the
conditional FP64 assumptions above, project the stored retained spectrum
divided by $1-g$ and the omission certificate, respectively.

The nominal sample covariance of the vector mean, in products of band
units, is

$$
V(x)=\frac{1}{n(n-1)}\sum_{i=1}^n (x_i-\bar x)(x_i-\bar x)^\mathsf{T}.
$$

For any two nonnegative columns $u,v$,
$0\le\sum_i u_i v_i\le(\sum_i u_i)(\sum_i v_i)$.
Subtract $n\bar u\bar v$ and divide by $n(n-1)$ to put the cross term
between $-\bar u\bar v/(n-1)$ and $\bar u\bar v$. Expanding the two
retained–omitted cross terms and the omitted covariance gives

$$
R_{jk}=P_j C_k+C_j P_k+C_j C_k,\qquad
-\frac{R_{jk}}{n-1}
\le [V(p+d)-V(p)]_{jk}\le R_{jk}.
$$

These bounds apply entry by entry. They imply no ordering of the two
covariance matrices. The upper limit is attained when one primary
carries all yield and both mean bounds are exact. Disjoint carriers in
two bands can attain the lower off-diagonal limit. A zero projected
certificate forces both limits to zero. A positive certificate still
allows zero actual omission.

The nominal standard error of a band mean is the Euclidean norm of its
centered column divided by $\sqrt{n(n-1)}$. By the reverse triangle
inequality its change is at most $\sqrt{V(d)_{jj}}\le C_j$.
The same argument bounds the change for a signed linear combination
with coefficients $w$ by $\sum_j |w_j|C_j$.

{source}`checks/absorption_pruning_families_1939.py` computes the nominal
moments of the recorded unpruned scores with exact rational centering
and accumulation, then rounds the result to binary64. It also projects
the stored spectra with the stored binary64 quadrature weights in exact
rational arithmetic and rounds the reported limits outward.
The limits cover the effect of omission on the unrounded terms.
They exclude rounding differences between reduction paths. The
separately measured unpruned covariance and these limits cannot recover
a pruned primary covariance matrix or establish coverage after stopping.

An independent derivation (2026-12-29) confirmed the signs, the
original-primary divisor and the standard-error limit. The T400
replay (26133) matched all 156 outward-rounded endpoints against
exact arithmetic on two prefixes. The verdict remains `rederived`
for fixed-prefix omission under the stated FP64 assumptions.

## Incoherent CXR lines (#1600)

A record with `lines = true` (`LINE_PRUNING_MODEL = incoherent-line-pruning-v1`) also screens final incoherent CXR lines. Each line $j$ (a segment row and reflection) is scored as a nonnegative profile $\phi_j(E)\ge0$ centred on its resonance energy $E_j$, with weight (`_cxr_weight_core`, `_fused.line_weights`)

```{math}
:label: eq-line-weight

w_j=K_j\,T_j,\qquad
K_j=\frac{\alpha\,\omega_j}{4\pi^2\hbar c}\,t_{L,j}^2\,|A_j|^2\,W_j\ge0,\qquad
T_j=f_r\sum_q\phi_{r,q}\,\bar T_{r,q}(E_j).
```

$T_j$ (`T_abs`) is the row's piece-mean escape transmission (`segment-escape-average`), evaluated at the single energy $E_j$ in the admitted line attenuation model. It is weighted by the row's piece fraction $f_r\ge0$, and the sub-piece shares satisfy $\phi_{r,q}\ge0$ with $\sum_q\phi_{r,q}=1$. With $\mu\ge0$, $T_j\le f_r$; the unattenuated weight is $u_j=K_jf_r$.

**Rule.** `_line_keep` keeps a line when $T_j\ge\epsilon f_r(1-10^{-5})$, or when $T_j$ or $f_r$ is non-finite, $T_j<0$ or $f_r\le0$. A dropped line therefore has $w_j<\epsilon u_j$.

**Bound.** At any photon node or bin $k$ the omitted line spectrum is $\Delta L_k=\sum_{j\,\text{dropped}}w_j\phi_j(E_k)$, so

```{math}
:label: eq-line-pruning-bound

0\le\Delta L_k\le\epsilon\sum_{j\,\text{dropped}}u_j\,\phi_j(E_k),
```

and likewise for any nonnegative band or quadrature weight. Integrated over the profile, each dropped line loses less than $\epsilon$ times its unattenuated area. This holds within the admitted attenuation model, which evaluates $\mu$ at $E_j$ for the whole line. It is not a bound on the physical attenuation of a line wider than an edge.

**Scope.** Only the final incoherent line evaluation enters the scope (`runner/absorption_pruning.py::final_lines`). That covers the plain line score, the separate rescoring of a reflection-selected set, and each streamed block's lines. Selection metrics score inside the line session but outside `final_lines`, so they stay analog. A single-pass selection, whose production-axis shells are also the metric, scores analog and records `cxr:single_pass_selection`. Edge-truncation and line-yield audits accumulate every line before the keep mask. Coherent emission, temporal profiles and line roulette are refused at case validation. Components and collecting, mass-only or attributing audits bypass (`_cxr_policy`). Admission is per backend, CuPy only (`line_admission_refusal`).

**Assumptions specific to lines.** $|A_j|^2\ge0$, $W_j\ge0$ and $t_{L,j}^2\ge0$ by construction. The reduced profile is nonnegative for node sampling and exact bin means. The Fourier bin-mean route approximates the nonnegative exact bin mean; its own approximation error (ledgered separately) is outside this bound.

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
- **Out of scope:** coherent and temporal line fields (refused for lines), flight-grouped reductions, channeling zones and photon transport (refused by `AbsorptionPruning.validate_case` or never in the scope); per-history band-weighted continuum scoring used by adaptive monitors (bypassed); characteristic pruning (an experimental qualification scope only, not in this production claim). Incoherent CXR lines are in scope only with `lines = true` (#1600; see above).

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

## Independent verification of the audit certificates (2026-12-01)

Fresh-context verifier, covering {eq}`eq-pruning-depth-certificate`, {eq}`eq-pruning-cell-envelope` and {eq}`eq-pruning-cell-certificate`. The derivation below was written from the existing derivation and the stated interpolation scheme before the evaluation kernels and the check were read.

### Independent derivation

**Depth-weighted certificate.** Keep the notation of the first verification: piece $p$ has nonnegative affine layer paths $\ell_{p,i}(s)$, and block $\mathcal B$ has per-layer node minima $m_i=\min_{E_k\in\mathcal B}\mu_i(E_k)$. For every $E_k\in\mathcal B$ and every $s$, $\tau_p(E_k,s)\ge\sum_im_i\ell_{p,i}(s)\ge\lambda_{p,\mathcal B}$, so

$$
\bar T_p(E_k)=\int_0^1e^{-\tau_p(E_k,s)}\,ds\le e^{-\lambda_{p,\mathcal B}} .
$$

With $S_p(E_k)\ge0$, $\Delta Y(E_k)=\sum_{p\in\text{dropped}(\mathcal B)}S_p\bar T_p\le\sum S_pe^{-\lambda_{p,\mathcal B}}=W(E_k)$. A dropped piece has $\lambda_{p,\mathcal B}>-\ln\epsilon\,(1+10^{-5})+10^{-8}>-\ln\epsilon$, so $e^{-\lambda_{p,\mathcal B}}<\epsilon$ and $W\le\epsilon\sum S_p$. The certificate is exact when a piece has constant depth and the node is the block's minimum-$\mu$ node, so it cannot be tightened without piece-specific information.

For $W$ to be measurable by rescoring, $S_p$ must be linear in a per-piece weight, and the rescoring must apply transmission exactly 1. The estimator scores $n_e\,L\,f_p\,\sigma_e\,\bar T_p/(4\pi N_e)$, linear in the piece fraction $f_p$, so scaling $f_p$ by $e^{-\lambda_{p,\mathcal B}}$ at zero path gives $S_pe^{-\lambda_{p,\mathcal B}}$.

**Table-cell envelope.** Suppose the scaled DDCS is a tensor-product interpolation with clipped fractions $f_r,w_a,g\in[0,1]$:

$$
\tilde\sigma=\sum_{r'\in\{r,r+1\}}\sum_{a'\in\{a,a+1\}}\sum_{j'\in\{j,j+1\}}c_{r'}(f_r)\,c_{a'}(w_a)\,c_{j'}(g_{r'})\,v[r',a',j'],
$$

where every coefficient set is nonnegative and sums to 1. The $k/T$ fraction $g_{r'}$ may depend on the row through the held top node, but the bracket $j$ must not. Then $\tilde\sigma$ is a convex combination of the eight node values, so $\tilde\sigma\le\max v[r',a',j']$ over those nodes. The bracket index $j=L(x)$, with $L$ nondecreasing in $x$, satisfies $L(k/T^+_c)\le L(x_p)\le L(k/T^-_c)$ for $T_p\in[T^-_c,T^+_c]$. The nodes used are therefore $j\in[L(k/T^+_c),\,L(k/T^-_c)+1]=J_c(k)$. This needs $x_p=k/T_p$ computed with the same $T_p$ the bound uses, and $(r,a)$ equal to the indices the code actually selects. The physical factor $4\pi\,10^{-27}Z^2/k$ is common to the cell, the dielectric factor satisfies $0<F\le1$, and the physical mask $0<k\le T_p$ implies $k\le T^+_c$. Multiplying by $w_{p,e}e^{-\lambda_{p,\mathcal B}}\ge0$ and summing gives {eq}`eq-pruning-cell-certificate`, provided every $v\ge0$.

### Comparison with the implementation

| Item | Independent requirement | Code | Result |
|---|---|---|---|
| $\lambda_p$ in the check | the pruning call's block minimum | `dropped_unattenuated` rebuilds `coeff` exactly as `prune_brem_pieces` does (`stack(layer_mu)` else `mu[None, :]`), reruns `piece_keep` with the active `threshold`, and takes `xp.min(float64 coeff, axis=1)` and `_piece_depth_lower`, the functions `piece_keep` uses | matches |
| dropped set | the call's dropped pieces | complement of the same deterministic `piece_keep` mask, checked to partition the call; an unpruned or bypassed call returns no pieces | matches |
| hook reach | every block | `staged_escape_rows` imports `prune_brem_pieces` at call time, so the patched attribute is used; photon blocks re-enter `mc_brem_spectrum` with their own `mu` | matches |
| zero-path rescoring | $\bar T=1$ exactly; same normalization | zero `start`/`end` give $\tau_0=\tau_1=0$, so $d=0$, the series is 1 and $e^{0}=1$, in the portable `mean_transmission`, the CPU fused `_transmission` and the CUDA `weighted_cell`; `seg_L = seg_L[owner] * fraction` is linear; dispatch uses `unpruned_rows`, and the result keeps the same `/(4 pi)/Ne` | matches: the score is $\sum S_pe^{-\lambda_p}$ |
| $\ln T$ bracket | convex, clipped | `_incident_bracket`: row from `searchsorted(log_grid, log_T, "right") - 1`, clipped; fraction clipped to $[0,1]$ | matches |
| $\theta$ bracket | convex, clipped, independent of $T$ | `_angular_brackets`: one common `theta_rad` grid, cell and weight clipped; `_brem_angular_gather` blends cells $a$, $a+1$ for rows $r$, $r+1$ | matches |
| $k/T$ bracket | one monotone $L$ for both rows | `_along_reduced_energy`: `searchsorted(inner, reduced, "right")` with `inner = nominal[1:-1]`, giving $L\in[0,16]$ and nodes $L$, $L+1$; the CPU `_lower_node` and CUDA `bracket` bisect the same predicate `nominal[mid+1] <= reduced`; the FP32 JIT scan `reduced >= nominal[lower+1]` is equivalent | matches |
| held top node | indices shared, top per row | for $L=16$ the upper abscissa is `top[row]` or `top[row+1]`, which changes only the clipped fraction; node 17 is in $J_c$ whenever $L(k/T^-_c)=16$; staged `top` exceeds `nominal[16]` by at least 0.015 | matches |
| $x$ | actual $T$ | `reduced = photon_eV / T_eV` uses the unclipped `incident_energy_keV`, so the envelope must use piece $T^\pm_c$, as the doc states | matches |
| scaling | $4\pi\,10^{-27}Z^2/k$ | portable: `4 pi * scaled * 1e-27 * Z * Z / k` (with `unit_cm2 = 1` in FP64); CPU fused identical; CUDA `node_scale` precomputes $4\pi\,10^{-27}Z^2/k$ (#1633) | matches |
| $F$ | $0<F\le1$ | portable and CPU fused: `(k / hypot(k, gamma Ep))**2`; CUDA (#1633): $k^2/(k^2+s^2)$ with $s=\gamma E_p$, sharing one division with the escape factor | matches; the same ratio, rounded differently |
| mask | $0<k\le T$ | portable and CPU fused: `(photon_eV > 0) & (reduced <= 1)`, `k <= 0 or reduced > 1` returns 0; CUDA (#1633): `k <= 0 or k > T` returns 0, the exact form of the mask | matches; the routes can differ only for $k$ within one ulp above $T$ |
| node sign | $v\ge0$ | not enforced by the loader for DDCS; data scan below | holds empirically |

**Routes and exclusions.** Covered BremsLib rows use this factorized form in all three FP64 paths (portable, CPU fused, CUDA `fp64_spectrum`). The electron–electron factor and the incident-grid refinement are baked into the staged nodes, so they are covered by $v$. The excluded routes are the following:

- Rows with `available` false or uncovered elements use EEDL or Bethe–Heitler, which have no BremsLib nodes.
- `without_isotropic_share` applies only to elements without a staged table, so it never alters a BremsLib cell. Its exclusion is conservative.
- Coupled radiative segments are refused by `mc_brem_spectrum` and routed through `mc_coupled_brem_spectrum`. Excluding them is also conservative.

The channeling flux weight would only rescale $w_{p,e}$ by a nonnegative factor, and that scope is refused. No in-scope route breaks the factorization without being named. The exclusion list is complete.

**Caveats (not discrepancies).**

1. **Cell assignment.** The bound requires $(r,a)$ to be the indices the scorer selects (`lower_row`, `cell` from `_angular_brackets`), not a separate assignment of $T$ and $\theta$ to the grid. With the code's indices, the angle cell is correct by construction. With $T^\pm_c$ from the pieces, near-node rounding of $\ln T$ is harmless. An implementation should reuse the bracket outputs.
2. **Normalization of $w_{p,e}$.** To compare with the spectrum, $w_{p,e}$ must carry $n_e\cdot10^{24}\cdot L_p[\mathrm{cm}]\cdot f_p/(4\pi N_e)$. The doc's list of factors omits the $1/(4\pi N_e)$ estimator normalization, which cancels the $4\pi$ in $\sigma_e$. This is a wording point, not a different bound.
3. **Floating point.** $v_0+f(v_1-v_0)$ in floating point can exceed $\max(v_0,v_1)$ by a few ulps. A strict implementation should inflate $\bar v$ by a relative $10^{-12}$ or so. No excursion was observed (below).
4. **Node sign.** $v\ge0$ is an empirical property of the installed release, as the first verification noted. The minimum staged node over H, C, Al, Si, Cu, W, Au and Pb is $2.2\times10^{-12}$ mb/sr.
5. **Unchecked evidence.** The 0.71–1.12× cost from jobs 16913/16914 is not re-checked here.

### Independent numerical check

The verifier scratch script (`scratch/verify_1570_certificates.py`, not committed) builds envelopes directly from the raw `scaled_ddcs_mb_sr` array with its own `searchsorted` brackets:

- **Interpolation rebuild.** An independent trilinear evaluation from the raw $(T_1,k/T,\theta)$ array reproduces `evaluate_bremslib` to a relative $1.1\times10^{-11}$ at worst, over the eight elements. This confirms the convex tensor-product structure with a shared $k/T$ bracket.
- **Cell envelope.** There are 400 random cells per element, each holding 64 pieces with $T$ in a random sub-interval of the row (grid endpoints included) and $\theta$ in the angle cell (edges included). Photon energies are random, at $k/T$ nodes, in the top band $(0.99T,T]$, at $k=T$ and beyond $T^+_c$. Pieces are grouped by the code's own (`lower_row`, `cell`). Over $1.92\times10^6$ evaluations per element (about $1.68\times10^6$ positive), the largest ratio of evaluated DDCS to envelope was $0.99999998$ (H). The other elements reached $0.99995$–$0.999999$. No positive value had a zero envelope.
- **End to end.** CPU FP64 `mc_brem_spectrum`, BremsLib W, on 600 random 2 Å segments in a 300 µm slab with isotropic directions, $T\in[15,60]$ keV and $N_e=50$, exiting at 0.5 rad. Grids were 1–59 keV (300 nodes) and 1–9 keV (120 nodes), with $\epsilon\in\{10^{-3},10^{-6},10^{-8}\}$ and whole-grid or 37-node blocks, all through the check's `dropped_unattenuated` hook. The cell certificate {eq}`eq-pruning-cell-certificate` was computed independently per block, with an analytic escape depth.
  - The code's dropped counts equal the independent prediction in every case (for example 3582 and 2296 pieces).
  - At every node, $0\le A-P\le W\le\epsilon U$ and $W\le$ cell certificate, with no violation at any precision printed.
  - The largest ratio $(A-P)/W$ was $0.999998$, so the depth certificate is tight where a piece has near-constant depth.
  - The median $W/(\epsilon U)$ was $2\times10^{-3}$–$2\times10^{-2}$ on the thick cases, and the cell certificate exceeded $W$ by only 2–5 %.
  - With the 1–59 keV whole-grid block nothing was dropped, the transparent-node effect the derivation describes.

### Verdict

`rederived` (audit-only). {eq}`eq-pruning-depth-certificate`, {eq}`eq-pruning-cell-envelope` and {eq}`eq-pruning-cell-certificate` follow from the existing derivation and the BremsLib interpolation structure. The check's depth-weighted hook computes exactly $\sum_{\text{dropped}}S_pe^{-\lambda_{p,\mathcal B}}$ with the pruning call's block minimum. No factor, sign, index range or convention diverges. Caveats 1–3 must be respected when the envelope is implemented (#1570). Caveat 4 is inherited from the escape bound.

## Independent verification of the line extension (2026-12-01)

Fresh-context verifier for the #1600 extension at commit `878c266cb`. The derivation below was written from the ledger row, the `segment-escape-average` piece model and the line-weight definition before the pruning code bodies (`_line_keep`, `cxr_batched_keep`, `cxr_per_hkl_keep`, `runner/absorption_pruning.py`) were read.

### Independent derivation

An incoherent line route first splits each parent segment of length $L$ into collinear rows $r$, the affine escape pieces of `segment-escape-average`, with row fraction $f_r=L_r/L\ge0$ and $\sum_rf_r\le1$. A row may again be cut into sub-pieces $q$ with shares $\phi_{r,q}\ge0$ and $\sum_q\phi_{r,q}\le1$, each with affine depth $\tau_{r,q}(E,s)=\sum_i\mu_i(E)\,\ell_{r,q,i}(s)$, $\ell\ge0$. For $\mu_i\ge0$ the sub-piece mean

$$
\bar T_{r,q}(E)=\int_0^1e^{-\tau_{r,q}(E,s)}\,ds
=e^{-\min(\tau_a,\tau_b)}\,\frac{1-e^{-\Delta}}{\Delta}\in[0,1]
$$

is the exact Beer--Lambert average. Line $j$ (row $r$, reflection and orientation) is the finite-time PXR/CBS line of the parent segment, restricted to the row's share of its source length:

$$
w_j=\underbrace{\frac{\alpha\,\omega_j}{4\pi^2\hbar c}\,t_{L,j}^2\,|A_j|^2\,W_j}_{K_j\ge0}\;T_j,
\qquad
T_j=f_r\sum_q\phi_{r,q}\,\bar T_{r,q}(E_j),
$$

with $t_{L,j}=L/(\beta c)$ the parent time, $|A_j|^2\ge0$ the polarization-summed squared amplitude and $W_j\ge0$ the mosaic weight. The emitted spectrum at node or bin $k$ is $L_k=\sum_jw_j\,\varphi_j(E_k)$ with a profile $\varphi_j\ge0$ that does not depend on $w_j$ or on any other line's presence.

1. $0\le T_j\le f_r\sum_q\phi_{r,q}\le f_r$, with equality at $\mu=0$ when the shares sum to one. So $u_j=K_jf_r$ is the unattenuated weight and $T_j/f_r$ is a transmission in $[0,1]$.
2. Dropping line $j$ only when $T_j<\epsilon f_r$ gives $w_j=K_jT_j<\epsilon K_jf_r=\epsilon u_j$.
3. Because $L_k$ is linear in the $w_j$ and every $\varphi_j\ge0$, $\Delta L_k=\sum_{j\,\text{dropped}}w_j\varphi_j(E_k)\in\left[0,\epsilon\sum_{j\,\text{dropped}}u_j\varphi_j(E_k)\right]$. Integrating $\varphi_j$ over energy gives the per-line area statement.

Requirements: (i) the $T_j$ and $f_r$ in the test must be exactly the factors multiplied into $w_j$; (ii) the mask must remove a line from every reduction it feeds and from nothing else; (iii) audits and selection metrics, which describe the analog population, must see every line; (iv) coherent fields, whose omitted amplitude enters quadratically with cross terms, and any route that reweights lines (roulette) or sums unweighted boxes (temporal profiles) lie outside this bound.

### Comparison with the implementation

| Item | Independent | Code | Result |
|---|---|---|---|
| $T_j$, layered/per-hkl | $f_r\sum_q\phi_{r,q}\bar T_{r,q}(E_j)$ | `_batched._escape_weights`: `piece_mean_transmission(frac, path_start, path_end, mu)` then `T_abs *= piece_fraction`; `_per_hkl._accumulate_reflection`: the same, `[:, 0]`, times `st.piece_fraction[idx]` | matches |
| $T_j$, fused single layer | same | `_fused._TRANSMISSION_BODY`: $\sum_p$ `fraction[p]`$\,e^{-\min\tau}(1-e^{-d})/d$ (series $1-d/2+d^2/6$ below $d=10^{-4}$), times `piece_fraction` | matches; the same formula as `mean_transmission` |
| $f_r$ | row share of the parent | `expand_escape_pieces` sets `line_piece_fraction` to the cut fraction and `line_parent_L_ang` to $L$; `_setup` uses both only off the coherent/grouped routes, else `piece_fraction = 1` | matches |
| $\sum_q\phi_{r,q}$ | $\le1$ | `_segment_escape_paths`: consecutive differences of sorted cuts in $[0,1]$, dropping pieces below $10^{-12}$; padding slots carry zero | $\le1$; the write-up's "$=1$" holds up to discarded $10^{-12}$ slivers, so $T_j\le f_r$ is unaffected |
| weight | $K_jT_j$, $K_j\ge0$ | `_cxr_weight_core`: $\alpha\omega/(4\pi^2\hbar c)\,t_L^2\,$`T_abs`; `line_weights`/fallback: `pref * A2 * WM`; per-hkl: `pref * A2 * wm`; `good` requires finite $w>0$ | linear in `T_abs` with nonnegative cofactors |
| test operands | the $T_j,f_r$ of the weight | `cxr_batched_keep`: `transmission.reshape(-1)[indices]` and `piece_fraction[blk.sb][indices // n_g]` for the row-major `(rows, N_g)` survivors `gm_idx`; per-hkl passes `T_abs` and `piece_fraction[idx]` | matches, same arrays |
| rule | drop iff $T_j<\epsilon f_r$ | `_line_keep`: keep iff $T\ge\epsilon f(1-10^{-5})$, or $T$/$f$ non-finite, $T<0$, $f\le0$ | conservative: dropped $T<\epsilon f(1-10^{-5})$; the margin covers FP32 rounding of `pref` |
| reductions | linear, $\varphi\ge0$ | CPU node/bin matmul and `accumulate_sincsq`, windowed tail (`node-support-window-tail`), Fourier bin-mean queue (`cxr-line-fourier-reduction`) and CUDA queue (`queue_kept_lines`) all take only the kept rows; per-hkl folds the mask into `good` before `_reduce_lineshapes` | matches; the Fourier route's own approximation error is outside this bound, as the write-up states |
| audits before the mask | every line | batched: `_queue_unit_lines` runs `_accumulate_edge_truncation` per unit before `queue_kept_lines`; CPU fallback audits before `gm_idx[keep]`; per-hkl audits (and would add temporal boxes) before `cxr_per_hkl_keep`; attribution is recorded before the mask; joint-history tiles reuse `_batched_incoherent_block` | matches |
| bypassed requests | coherent, temporal, components, collecting/mass-only/attributing audits | `_cxr_policy` returns `None` and records `cxr:coherent_temporal_components_or_audit` | matches |
| case refusal | coherent, temporal, roulette | `AbsorptionPruning.validate_case` refuses `coherent_emission`, `temporal_profile`, `line_roulette` when `lines`; called from `MonteCarloCase._validate_absorption_pruning` | matches |
| scope | final incoherent evaluations only | `_line_phase` wraps only the plain `cxr.evaluate(batch, "spec")` in `final_lines`; the coherent evaluation follows outside it. `selected_line_spectrum` wraps only the separate `_selected_spectrum` rescoring; `select_case_reflections`, reference and band-mass pilots run before and outside it, and a single production-axis pass records `cxr:single_pass_selection`. `BlockSpectrumScorer._lines` wraps the plain and the selected-set rescoring; `roulette_selected_spectrum` stays outside (and is refused). Inside the scope `_ACTIVE` carries route `cxr-incoherent`, so any continuum call there bypasses (`_policy_for`); the session is cleared within `final_lines`, so nesting cannot reopen it | matches |
| admission | per backend | `line_admission_refusal` admits only CuPy; refusal scores analog and records `cxr:unadmitted_backend` | matches |

**Observations (not discrepancies).** (a) The returned `spec` also contains the diffracted-bremsstrahlung line (`case_diffracted_brem`, added after the line phase). It is never pruned, so $\Delta L_k$ is unchanged by it; in the silicon check below the fully pruned `spec` equals that term to the bit. (b) Non-resonant reflections give `T_abs = NaN` where $\mu(E_{\rm res})$ is NaN; their weights are non-finite, so `good` excludes them before the mask, and `_line_keep` would keep them anyway. (c) The bound is relative to the admitted attenuation model, which takes $\mu$ at $E_j$ for the whole line, as the claim states.

### Independent numerical check

The verifier scratch script (not committed) runs fixed-$N$ cases (`Ne = Ne_brem = 4`, per-electron transport, CPU) with `line_admission_refusal` patched to admit the host. All decisions went through the batched route. For each threshold it scores four variants: analog $A$; pruned $P$; $D$, only the lines the rule drops (inverted mask, attenuated); and $U$, the same dropped set with $\mu=0$ inside the final scope (the mask decided on the true attenuated $T$). It checks $0\le A-P$, $A-P=D$, $A-P\le\epsilon U$, and $T_j<\epsilon f_r$ for every recorded dropped line.

| Case | $\epsilon$ | lines | kept | max dropped $T/(\epsilon f)$ | $\min(A-P)/\text{peak}$ | $\max(A-P)/(\epsilon U)$ |
|---|---|---|---|---|---|---|
| HOPG 1 µm, 30° | 0.999, 0.99, 0.9 | 162 | 0, 4, 58 | 0.99897, 0.99940, 0.99926 | $4.4\times10^{-6}$ | 0.975 |
| HOPG 30 µm, 75° | 0.5, 0.1, $10^{-2}$, $10^{-3}$ | 602 | 0, 0, 7, 17 | 0.057, 0.287, 0.971, 0.988 | $2.6\times10^{-8}$ | 0.809 |
| Si 20 µm, 60° | 0.5, 0.1, $10^{-2}$, $10^{-3}$ | 12165 | 0, 362, 1277, 2079 | 0.454, 0.997, 0.999, 0.999 | $5.2\times10^{-8}$ | 0.837 |

- **One-sidedness and bound:** $A-P\ge0$ at every node and $A-P\le\epsilon U$ everywhere, with ratios below one in every case.
- **Linearity of the omission:** $|A-P-D|\le4.9\times10^{-16}$ of the peak for both HOPG cases. For Si, $A-P-D$ first equalled minus the unpruned diffracted-bremsstrahlung term exactly (observation (a)), about $1.9\times10^{-3}$ of the peak; with that term zeroed, $|A-P-D|\le3.0\times10^{-16}$ of the peak and the bound ratios are unchanged.
- **Transmission:** an independent 64-point Gauss--Legendre quadrature of $\int_0^1e^{-\tau}ds$ on the scorer's own inputs agrees with `piece_mean_transmission` to $4.1\times10^{-14}$ relative, and $\max_r\sum_q\phi_{r,q}=1$. A separate random multilayer test (200 rows, 4 pieces, 3 layers, 256-point quadrature) agrees to $3.8\times10^{-14}$; $\mu=0$ returns $\sum_q\phi_{r,q}=1$ to $2.2\times10^{-16}$.
- **Not exercised:** the CuPy fused kernels (`piece_transmission`, `line_weights`) and the CUDA line queue have no device here. They were compared symbolically above, and admission is CuPy-only, so GPU qualification remains the evidence for those kernels.
- **Anchors:** `tests/montecarlo/spectrum/test_absorption_line_pruning.py` passes (10 tests).

### Verdict

`rederived`. The line extension matches the independent derivation: `T_abs` is $f_r\sum_q\phi_{r,q}\bar T_{r,q}(E_j)$ on every incoherent route, each line weight is $K_j\,$`T_abs` with $K_j\ge0$, the rule drops only lines with $T_j<\epsilon f_r(1-10^{-5})$, every reduction is linear with a nonnegative profile over the kept rows, audits see every line, and the scope contains only the final incoherent evaluations. No factor, sign or convention diverges. The non-blocking notes are that sub-piece shares sum to at most one, not exactly one (this only tightens $T_j\le f_r$), and that the device kernels were checked symbolically, not run.
