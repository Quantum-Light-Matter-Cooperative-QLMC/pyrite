# Charged feedback from a named tungsten filter

The observable for `photon-named-filter-feedback` is the forward aperture
photon yield from **charged particles created by photons in the filter**.
The incident 4 MeV electrons strike a 4 mm tungsten target. A 2 mm vacuum
gap separates it from the 1 mm tungsten filter. Only primary bremsstrahlung
created in the target starts a scored shower. Its descendants can return
to either body.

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
uses primary target segments with `primary_reentry=False`. The CPU run
samples 1,280 BremsLib proposals for eight electrons together. The source
weight already divides by the proposal count and the sampling density.
Multiplying the production spectrum by its bin widths and the primary
count recovers the sum of hit weights. The production histogram includes
its final edge, whereas the comparison excludes 4.1 MeV. This edge lies
above the 4 MeV source endpoint.

{source}`src/pyrite/_photon_scene_feedback.py::prepare_feedback_scene`
requires a catalog material matching the filter composition. The photon
queue deposits electrons at or below 1 keV locally. The coupled stage
admits the remaining electrons and all positrons in material.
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
radiation in the plate. It imposes no kill on track 1 at first exit.
For each step of a selected descendant the patch uses the **pre-step**
volume and only that step's children. The inherited mask gains a bit
only on a photon-to-charge edge. A scattered photon and a recoil electron
can therefore carry different masks. The scorer reads the photon's mask
at the world boundary.

The nominal 1 nm range cut gives reported production thresholds of
990 eV for photons, electrons and positrons in tungsten. The lowest
electron kinetic energy setting is 1 keV. Both runs disable energy-loss
fluctuations. The catalog's two W atoms per 3.1648 Å cubic cell give
0.06309445 atoms/Å³. TestEm5 uses 19.30 g/cm³ and 183.85 g/mol, giving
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

The {source}`checks/photon_full_track/named-filter-results/setup.json.gz`
record from job 26141 contains the setup controls. Forward and reverse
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

The independent review reproduced the 19 acquisition file hashes at
`aee470796`, both TestEm5 source tree hashes before and after the lineage
patch, the setup manifest digest and the probe and control macros. The
protocol frozen at `ec729c699` separates setup and sizing seeds from
the held-out arrays. The compact
record retains digests for remote binaries and logs.

## What the comparison can establish

The decision requires 960 PyRITE blocks of eight electrons and 40,000
Geant4 blocks of 250 electrons. Each engine must register electron and
positron births in each body, charged crossings in both directions and
nonzero target-only yield. Geant4 must supply at least 1,000 tagged hits.
Each engine must satisfy $\widehat Y > 5s_Y$ with $s_Y>0$ before applying
the agreement criterion. The 504–520 keV interval is diagnostic only.

The crossings establish that the run exercises transport across the gap.
The yield includes filter-born charges that radiate without crossing it.
The comparison cannot isolate the fraction of detected photons that
required a return visit, certify primary re-entry or establish agreement
for individual spectral features, other filter materials or GPU transport.
