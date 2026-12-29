# Charged feedback from a named tungsten filter

The observable for `photon-named-filter-feedback` is the forward aperture
photon yield from **charged particles created by photons in the filter**.
The incident 4 MeV electrons strike a 4 mm tungsten target. A 2 mm vacuum
gap separates it from the 1 mm tungsten filter. Only primary bremsstrahlung
created in the target starts a scored shower. Its descendants can return
to either body.

**The held-out comparison passes.** PyRITE predicts 141.61 photons per
million incident electrons and Geant4 predicts 146.40. The difference is
0.38 combined standard errors. The [decision and scope](#held-out-decision)
apply to the integrated yield for this scene.

## Independent derivation

Start with the [contiguous benchmark's block estimator](photon-coupled-shower-benchmark.md#estimator-and-decisions).
For each photon $j$ reaching the forward square aperture in the integrated
$100\ \mathrm{keV} \leq E_\gamma < 4.1\ \mathrm{MeV}$ window, trace its path
back to the source. Let $F_j$ be one if any edge on that path connects a
photon to a charged daughter created in the filter, and zero otherwise.
Define $T_j$ analogously for the target.
The weight $w_j$ is the number of represented photons, one for an analog
Geant4 hit.

The medium is static and the branches propagate independently conditional
on their parent. Removing a daughter leaves its siblings and the parent's
other products unchanged. Thus pruning every qualifying subtree removes the
union of their hits. With $J_b$ the accepted photons in history block $b$,
the full and surviving counts are

$$
C_b = \sum_{j\in J_b} w_j,\qquad
C_b^{(0)} = \sum_{j\in J_b} w_j (1-F_j).
$$

For $n$ incident electrons per block the paired increment is

$$
d_b = \frac{C_b-C_b^{(0)}}{n}
    = \frac{1}{n}\sum_{j\in J_b}w_j F_j
    = \frac{C_{b,01}+C_{b,11}}{n},
$$

where the two subscripts after the comma give $T_j$ and $F_j$ in that order.
A second qualifying ancestor cannot double a hit's weight. A charge born in
the target can radiate in the filter without making $F_j$ one. Conversely,
a filter-born charge can radiate in the target and still contribute. The
control keeps photon interactions and target-only feedback on the surviving
branches. Removing the plate would also alter those contributions.

For one engine with $B$ independent blocks of equal exposure,

$$
\widehat Y = \frac{1}{B}\sum_b d_b,\qquad
s_Y^2 = \frac{\sum_b (d_b-\widehat Y)^2}{B(B-1)}.
$$

Form the difference within each block before estimating its variance. This
retains the covariance of the two counts and of contributions from the same
electron across energies. In particular, an empty block contributes zero to
the numerator of the mean and its full exposure to the denominator. The
two engines use independent streams. For PyRITE (P) and Geant4 (G)
the combined error and the contiguous redistributed-yield criterion are

$$
s = \sqrt{s_{\mathrm P}^2+s_{\mathrm G}^2},\qquad
\lvert \widehat Y_{\mathrm P}-\widehat Y_{\mathrm G}\rvert
\leq \max(0.10\lvert \widehat Y_{\mathrm G}\rvert,3s).
$$

### Checks before comparison

- **Units.** Photon energy selects hits in eV. Both the mean and its standard
  error count photons per incident electron. Neither aperture solid angle,
  bin width nor the number of sampled source photons divides the result.
- **Limits.** In the absence of filter births, the full and surviving counts
  coincide even if target feedback is large. Agreement at zero carries no
  information about charged feedback. With a filter birth on every path the
  increment equals the full yield.
- **Signs and conventions.** Nonnegative weights imply
  $0\leq d_b\leq C_b/n$. Interchanging the engines preserves the combined
  error and absolute difference. The fractional allowance uses Geant4 as the
  reference.
- **Numerical example.** In two blocks of four incident electrons, give the
  first block weights 2, 3, 5 and 7 for neither, target alone, filter alone
  and both, respectively. Leave the second block empty. The first full count
  is 17 and the control count is 5. The block increments are 3 and 0, giving
  a mean and standard error of 1.5 photons per incident electron each.

## Comparison with the two scorers

The frozen protocol in
{source}`checks/photon_full_track/named-filter-results/protocol.json`
sets a common frame. The two tungsten bodies span 50 mm on each transverse
axis and occupy $0 \leq z \leq 4$ mm and $6 \leq z \leq 7$ mm. For a world
exit at $(x,y,z)$ in mm with direction $\hat{\mathbf u}$, require $u_z>0$.
Extrapolate by $(104-z)/u_z$ mm along the ray. The hit must lie within
50 mm of the axis in **each** transverse coordinate.
{source}`checks/photon_full_track/compare.py::_parse` maps TestEm5
coordinates $(X,Y,Z)$ in mm to $(Y,Z,X+2)$ and permutes directions without
the shift. Multiplication by $10^7$ converts mm to Å.
{source}`checks/photon_full_track/cases.py::hits` and
{source}`src/pyrite/montecarlo/transport/photon_histories.py::PhotonAperture.intersect`
implement the same forward and edge conventions.

### PyRITE

{source}`src/pyrite/montecarlo/runner/photon_aperture.py::score_photon_aperture`
uses primary target segments with `primary_reentry=False`. The per-electron
CPU core supplies the primary histories. The scorer samples 1,280 weighted
BremsLib proposals for each group of eight electrons. The source
weight already accounts for the proposal count and the sampling density.
Multiplying the production spectrum by its bin widths and the primary
count recovers the sum of hit weights. The production histogram includes
its final edge, whereas the comparison excludes 4.1 MeV. This edge lies
above the 4 MeV source endpoint.

{source}`src/pyrite/_photon_scene_feedback.py::prepare_feedback_scene`
requires a named catalog material matching the filter composition. Both
bodies use catalog tungsten. The photon queue deposits electrons with
kinetic energy at or below 1 keV locally. The coupled stage admits
electrons above 1 keV and all positrons in material. Positrons at or
below 1 keV annihilate at rest. The photon cutoff is 1 keV.

This run permits up to 64 coupling rounds, 64 material visits per charged
lineage in a stage, 64 relaxation rounds per material stage and 1,000
photon generations per photon transport call. A visit or relaxation
overflow raises an error. Capture rejects an incomplete energy ledger,
including unresolved photon or charged energy.

{source}`src/pyrite/montecarlo/transport/photon_reentry.py::SceneFeedbackStage`
preserves the original charged owner through subsequent material visits.
{source}`checks/photon_full_track/filter_feedback.py::pyrite_block`
records the launch body's bit using the original vertex and forwards the
mask through the parent map in `_book_stage`. Photon scattering retains it.
The instrumentation checks admission, completeness and the production
integral. A separate uninstrumented run checks all bins for the setup seed.

### Geant4

In [TestEm5 11.4.2](https://github.com/Geant4/geant4/tree/8cc04f65977807f1848da7b958c421cd5e162f26/examples/extended/electromagnetic/TestEm5)
with `empenelope`, the
{source}`checks/photon_full_track/filter-lineage.patch` selects `eBrem`
photons produced by track 1 in the target. This selection excludes primary
radiation in the plate. Geant4 continues tracking the primary after target exit.
For each step of a selected descendant the patch uses the **pre-step**
volume and only that step's children. The inherited mask gains a bit
only on a photon-to-charge edge. A scattered photon and a recoil electron
can therefore carry different masks. The scorer reads the photon's mask
at the world boundary.

At the nominal 1 nm range cut, TestEm5 reports production thresholds of
990 eV for photons, electrons and positrons in tungsten. The lowest
electron kinetic energy setting is 1 keV. Fluorescence, Auger and PIXE
are enabled and atomic de-excitation ignores production cuts. Both engines
disable energy-loss fluctuations. The catalog's two W atoms per 3.1648 Å
cubic cell give 0.06309445 atoms/Å³. TestEm5 uses 19.30 g/cm³ and 183.85 g/mol, giving
0.06321856 atoms/Å³, about 0.20% higher. The cross-code comparison
inherits the contiguous benchmark's 10% allowance for different source
and secondary models, cuts and material definitions. The quoted standard
errors measure sampling variation alone.

## Attribution controls and replay

{source}`checks/photon_full_track/filter_feedback.py::counts` aggregates
hit weights by history block. The full and control counts and the
disjoint tagged terms reproduce the numerical example above.
{source}`checks/photon_full_track/filter_replay.py::compare` uses the
sum of tagged terms to avoid subtracting nearly equal counts. For equal
$n$, the variance factor in `_mean_se` reduces to
$n^2 B/[(nB)^2(B-1)] = 1/[B(B-1)]$ as required.

The setup controls come from job 26141 in
{source}`checks/photon_full_track/named-filter-results/setup.json.gz`. Forward and reverse
neutral probes met both material faces in the expected order. A ray
25.01 mm off axis missed both bodies. The physical veto in each engine
suppresses charged daughters created by photons in the plate.

| Setup tally over the full window | PyRITE (weight) | Geant4 (hits) |
| --- | ---: | ---: |
| Full | 0.386435437 | 1,156 |
| Matched control | 0.384473296 | 1,153 |
| Physical veto | 0.384473296 | 1,128 |
| Target only under veto | 0.000646505 | 10 |
| Filter or mixed under veto | 0 | 0 |

PyRITE reused its source seed and reproduced the matched control. The
Geant4 veto used a distinct seed, so equality of the two control totals
is unnecessary. Neither veto enters the held-out difference. The setup
includes no PyRITE crossings and cannot establish re-entry coverage.

The extra crossing control in
{source}`checks/photon_full_track/named-filter-results/crossing-control.json.gz`
repeats sizing seed 20631004 in job 26226. This was the first sizing seed
with target-only and filter-only signal and both crossing directions.
The full and veto runs both recorded two charged entries into the filter
and one into the target. The veto preserved the target-only weight
(0.00284941), removed all filter-tagged weight (0.00364681) and recovered
the matched control. This check and the sizing runs carry no weight in
the decision.

## Held-out decision

The protocol frozen at `ec729c699` requires all listed seeds, electron
and positron births in each body, charged crossings in both directions,
positive target-only yield in each engine and at least 1,000 tagged Geant4
hits. Both engines must satisfy $\widehat Y > 5s_Y$ with $s_Y>0$.
The 504–520 keV interval is diagnostic only.

| Quantity | PyRITE (job 26207) | Geant4 (job 26208) |
| --- | ---: | ---: |
| Incident electrons | 7,680 | 10,000,000 |
| Blocks × electrons per block | 960 × 8 | 40,000 × 250 |
| Blocks with zero filter signal | 752 | 38,579 |
| Electron / positron births in target | 4,548,569 / 8,112 | 122,910,341 / 35,531 |
| Electron / positron births in filter | 222,884 / 1,082 | 2,508,196 / 5,242 |
| Charged entries into target / filter | 1,887 / 2,329 | 15,768 / 19,183 |
| Target only (photons per million electrons) | 420.50 ± 18.22 | 417.50 ± 6.48 |
| **Filter increment (photons per million electrons)** | **141.61 ± 12.03** | **146.40 ± 3.87** |
| Filter increment / standard error | 11.77 | 37.85 |
| Filter increment in 504–520 keV (photons per million electrons) | 54.82 ± 6.77 | 56.00 ± 2.38 |

Each uncertainty is one standard error. Geant4 recorded 1,455 filter-only
and nine mixed hits. The PyRITE tagged weight was 1.08757937, with only
one block contributing mixed ancestry. The birth and entry counts establish
coverage. They count simulated particles and depend on the source sampling
scheme, so their magnitudes are not comparable across engines.

In photons per million incident electrons, the absolute difference is 4.79.
The 10% allowance is 14.64 and three combined standard errors are 37.90.
The difference fits both. The estimate is 3.27% lower in PyRITE, but the
sampling error is too large to establish equivalence within 10%.

### Independent replay and provenance

The independent replay used
{source}`checks/photon_full_track/named-filter-results/pyrite.json.gz`
and {source}`checks/photon_full_track/named-filter-results/geant4.json.gz`.
Subtracting the control in each block and adding the disjoint tagged
weights gave the same result to floating-point precision. Both calculations
retained every zero block. The replay reproduced all 63 values in
{source}`checks/photon_full_track/named-filter-results/report.json`.
{source}`tests/montecarlo/transport/test_named_filter_feedback.py::test_named_filter_held_out_gate`
pins the tagged totals and repeats the decision from full minus control.

- **Capture.** All 1,360 original reductions, seed assignments, revision
  stamps and manifests matched the compact records and
  {source}`checks/photon_full_track/named-filter-results/provenance.json`.
  Independent reprojection of both setup logs and Geant4 shards 0000, 0199
  and 0399 in TestEm5 coordinates recovered all six tallies by block and
  all birth and crossing counters. A separate full-array audit (job 27600)
  reproduced the totals from 3,928,025 photon exit records with the same
  joined manifest digest.
- **Source.** The review reproduced all 19 frozen acquisition file hashes
  at `aee470796`, both deployment digests and the TestEm5 source tree
  hashes before and after the lineage patch. Both deployments included
  the same 11 extra beam, detector and profile definitions. The explicit
  scene uses none of them. The scientific data inventory was identical across deployments.
- **Rebase.** The rebased acquisition patch `5d2f271fa` has the same
  stable patch ID. Photon navigation on the new base shares rate lookups
  for identical materials while preserving region indices.
  {source}`checks/photon_full_track/named-filter-results/rebase-parity.json`
  records job 27380 at `e7d305f38`. Both control pairs and every 120th
  PyRITE shard starting at seed 20640000 matched the original compressed
  captures byte for byte. All 12 repeats are outside the qualifying sample.

### Scope

The independent derivation matches the implementation. The measured
agreement covers the CPU forward aperture increment in this two-body
tungsten scene. The crossings show that the run exercises transport across
the gap. The tally also includes filter-born charges that radiate without
crossing it. The result cannot isolate photons that required a return visit
or establish agreement for mixed ancestry alone, individual spectral
features, primary re-entry, other materials or GPU transport.
