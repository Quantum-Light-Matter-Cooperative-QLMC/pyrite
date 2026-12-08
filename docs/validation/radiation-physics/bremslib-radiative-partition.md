# `bremslib-radiative-partition`

## Scope and source

Validation: `bremslib-radiative-partition`. This fresh-context verification started from the [BremsLib v2.0.8 description](https://web.vu.lt/ff/a.poskus/files/2025/02/BremsLib_v2.0.pdf), the ledgered quantity and assumptions, and the [BremsLib angular-model derivation](bremslib-angular-model.md) before inspecting the implementation. BremsLib supplies scaled single-differential cross sections (SDCS) in mb and scaled double-differential cross sections (DDCS) in mb/sr. It does not supply a joint photon/electron angular distribution. The question here is whether one interpolated SDCS can be divided at a positive photon threshold without changing its first moment, and whether sampled photons obey the corresponding conditional angular law and momentum convention.

## Independent derivation

For incident electron kinetic energy $T$, photon energy $k$, atomic number $Z$, and reduced energy $x=k/T$, let $\chi(T,x)=(k/Z^2)d\sigma/dk$ denote the BremsLib SDCS in mb. With $C=10^{-27}Z^2\,{\rm cm}^2/{\rm mb}$,

$$
\frac{d\sigma}{dk}=C\frac{\chi(T,k/T)}{k},\qquad
\sigma_h(T;k_c)=C\int_{k_c}^{T}\frac{\chi(T,k/T)}{k}\,dk,
$$

$$
S_s(T;k_c)=C\int_0^{k_c}\chi(T,k/T)\,dk,\qquad
S_h(T;k_c)=C\int_{k_c}^{T}\chi(T,k/T)\,dk.
$$

Here $0<k_c\le T$. The hard rate $\sigma_h$ has units cm$^2$ per atom. The first moments $S_s$ and $S_h$ have units eV cm$^2$ per atom; multiplying them by number density in cm$^{-3}$ gives eV/cm, while multiplying $\sigma_h$ by that density gives cm$^{-1}$. The identity $S_s+S_h=C\int_0^T\chi\,dk$ is exact for one fixed interpolated $\chi$, regardless of $k_c$.

On a cell $[k_0,k_1]$ with $k_0>0$ and linear $\chi(k)=a+bk$, direct integration gives

$$
\int_{k_0}^{k_1}\frac{\chi(k)}{k}\,dk
=a\ln\frac{k_1}{k_0}+b(k_1-k_0),\qquad
\int_{k_0}^{k_1}\chi(k)\,dk
=\frac{\chi(k_0)+\chi(k_1)}{2}(k_1-k_0).
$$

Inserting $k_c$ as a cell boundary makes each cell wholly soft or hard. The first cell may start at zero; only its finite first moment is integrated. At $k_c=T$, $\sigma_h=S_h=0$ and $S_s$ equals the full first moment. If $\chi(T,0)>0$, the zeroth moment diverges logarithmically as $k_c\to0^+$, so no finite zero-cutoff hard rate is claimed.

The BremsLib scaled DDCS $D(T,x,\theta)$ has units mb/sr. After normalizing its angular integral to the parent SDCS, the conditional solid-angle density is $p(\Omega\mid T,k)=D/\chi$, with polar density

$$
p(\theta\mid T,k)=\frac{2\pi\sin\theta\,D(T,k/T,\theta)}{\chi(T,k/T)},
\qquad 0\le\theta\le\pi.
$$

Azimuth is uniform on $[0,2\pi)$. Sampling the hard photon energy from the normalized hard SDCS and its angle from this conditional DDCS therefore uses the same parent evaluation.

For an unchanged electron direction $\hat{\mathbf v}$, a photon direction $\hat{\mathbf n}$, and electron rest energy $m_ec^2$, momenta are written in eV/$c$ as $p(T)c=\sqrt{T(T+2m_ec^2)}$. The residual target momentum required by vector conservation is

$$
\mathbf p_{\rm target}
=\bigl[p(T)-p(T-k)\bigr]\hat{\mathbf v}
-\frac{k}{c}\hat{\mathbf n}.
$$

The target is treated as infinitely heavy: its recoil energy is neglected. This is a momentum-accounting convention, not an electron-deflection prediction from BremsLib.

## Source-to-code comparison

`hard_radiative.py::_cell_moments` evaluates the logarithmic zeroth moment and trapezoidal first moment of each linear cell. `build_radiative_partition` includes both incident-grid tip locations and the cutoff in its breakpoint union, integrates the zero-start cell only for its first moment, and partitions all positive cells at the cutoff. Its `sample_photon_energy` inverts the same cell masses. `_jit_radiative.py::radiative_moments_scalar` and `::sample_hard_photon_energy_scalar` use the same formulas in both exact CPU schedulers, and `_jit_radiative_device.py::_rad_moment` and `::_rad_sample_photon_eV` transcribe them for the CUDA kernel. The host/scalar tests compare moments and fixed-quantile samples at grid nodes, between nodes, and at cutoff endpoints.

`hard_radiative_photon_at_energy` integrates the piecewise-linear DDCS against $2\pi\sin\theta$, draws uniform azimuth, keeps the outgoing electron direction, and assigns the vector residual above to the target. `complete_hard_radiative_events` uses a separate random stream for the post-transport direction. The test checks photon plus outgoing-electron energy, unit directions, and the full three-vector momentum sum.

The issue [#795](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/795) completion path batches that same angle calculation by element without changing the hard-photon energy sampler, distribution, draw order, or output schema. It retains the scalar sampler as the bitwise reference; the [remote verification protocol](../beam-transport/completion-795.md) specifies the outstanding CUDA and performance gates. No new physics-validation or speedup claim is made before those results.

The focused `test_hard_radiative.py` and `test_brem_events.py` run passed together (14 tests, 2026-09-25). These synthetic-table and internal-parity anchors do not compare a full transport history with an independent transport code; the Geant4 comparison below does. `test_hard_radiative_cuda.py` passes 4/4 on an NVIDIA GeForce RTX 5080 (CuPy 14.2.0, 2026-09-25), including first-row parity with the per-electron CPU core at `rtol=1e-12`.

## Full-track cross-check against Geant4 (issue #182)

The pinned Geant4 11.4.2 TestEm5 comparison is in
`checks/full_track_bremslib/README.md`. It covers 300 and 800 keV primaries in
10 µm W and 100 µm Si, with a 10 keV electron stop and PenBrem photons
above 990 eV.

*Terminal fractions (10,000 primaries).* Source photon yields above 10 keV
agree within 1.91 standard errors in all seven runs, for both elastic
options. Electron transmission and backscatter depend on the elastic model:
Mott differs from Geant4 by up to 14 standard errors for W 300 keV and Si
800 keV. This is an elastic-transport discrepancy outside this claim; the Si
Mott excess is tracked in #183.

*Isolated radiative loss (100,000 primaries).* Each code's primary
track-length spectrum is scored in 1 keV energy bins. Evaluating this
partition's hard moments on Geant4's spectrum reproduces Geant4's realized
photon energy and count above 1 and 10 keV within 1.94 standard errors in
every case. The largest relative difference is −6.7 % for Si, where the
1σ resolution is about 5–7 %. On PyRITE's own spectrum, realized hard
counts and energies at `kc` = 1, 5 and 10 keV match the partition within 1.48
standard errors (W within 2.4 %). Hard energy plus the re-evaluated soft
first moment is independent of `kc` within 4.1 % and 0.66 standard errors.
This isolates the radiative moments from the elastic mismatch. Direct
full-track W 300 keV photon energy is 10 % above Geant4 because PyRITE's
Mott primary path is 11 % longer.

*Photon angle and recoil.* The mean cosine of the photon angle to the
parent electron, for photons of at least 10 keV, agrees within 0.039 (at most
2.18 standard errors) with PENELOPE's independent angular shape functions.
Target recoil computed in this claim's convention from both codes' joint
`(T, k, θ)` samples agrees within 6 % (at most 1.01 standard errors).
Geant4's PenBrem uses a different convention. The electron leaves along
`p_in u − k n`, a mean 2.6–4.6° deflection, and the target takes a collinear
remainder 14–32 % smaller. Both neglect recoil energy and debit exactly `k`.
The unchanged-direction convention is therefore a documented modelling choice,
not a defect. Neither code derives the electron deflection from BremsLib.

All 76 pre-registered checks pass (tolerances: 5 % model, 1 % implementation,
0.5 % cutoff estimator, 0.03 mean cosine, each plus 3σ). This does not cover
electron–electron bremsstrahlung, photon transport or detected yield (#171),
Mott elastic transport (#183), or energies and materials outside the four
cases.

## Extension to 100 MeV against ESTAR (issue #439)

With `tables-bremslib-2` (BremsLib to 100 MeV, SB85 electron–electron term,
dielectric suppression at the catalog plasma energy), the released-table
partition at `kc` = 1 keV closes exactly. Soft + hard equals the uncut first
moment to within 3e-16 at 1, 3, 10, 30, 40, 50, 60, 80 and 100 MeV, for C,
Si, Mo and W. Against the pinned NIST ESTAR downloads
(`checks/reference/estar/`):

| Ratio to ESTAR | 30 MeV | 50 MeV | 100 MeV |
| --- | --- | --- | --- |
| Si radiative | 1.025 | 1.023 | 1.031 |
| Si collision (SBETHE) | 1.002 | 1.000 | 0.999 |
| Si total | 1.011 | 1.012 | 1.021 |
| W radiative | 1.026 | 1.042 | 1.048 |
| W collision (SBETHE) | 1.006 | 1.003 | 0.998 |
| W total | 1.021 | 1.035 | 1.044 |

Graphite radiative is 1.034–1.053 and Mo is 1.014–1.027 from 1 to 100 MeV.
Collision stopping is within 1.7 % everywhere. The radiative excess comes
from comparing BremsLib plus SB85 electron–electron against ESTAR's own tables,
which is inside Seltzer and Berger's quoted 3–10 % uncertainty. So the
maintainer decision (2026-10-22) gates each part separately: collision within
2 %, radiative within 0.97–1.06, and total within 5 %. The original 2 % total
target fails for W above 30 MeV and is not claimed. The CSDA range, integrated from 10 keV over SBETHE collision plus coupled
radiative stopping with ESTAR's 10 keV range added, is 0.989–0.996 of ESTAR
for Si and 0.978–0.992 for W from 1 to 100 MeV. It is pinned within 3 %. Both tests are in
`tests/montecarlo/cascades/test_hard_radiative.py`. This section is a moment and
stopping-power anchor only, not a full-track benchmark.

## Verdict

- **Claim:** `bremslib-radiative-partition` — `montecarlo/transport/hard_radiative.py::build_radiative_partition` and related sampling functions; `montecarlo/transport/_jit_radiative.py::radiative_moments_scalar` and `::sample_hard_photon_energy_scalar` — BremsLib v2.0.8 scaled SDCS/DDCS definitions.
- **Filters:** units pass; limits pass; signs and conventions pass.
- **Re-derivation:** matches — no divergent factor, moment, angular measure, or momentum sign found.
- **Verdict:** `rederived`; anchored to ESTAR to 100 MeV by the section above.
- **Write-up:** `docs/validation/radiation-physics/bremslib-radiative-partition.md`.
- **Ledger change:** status `rederived`, linked from the ledger; human sign-off remains pending.

## Source B consistency (#1662)

The angle-integrated scorer uses the same staged SDCS, $Z^2$ and mb-to-cm²
conversion as the partition. Above the same cutoff, summing bins to the
kinematic endpoint must give its hard zeroth and first moments; below the
cutoff, a positive score floor omits the corresponding low-energy first
moment (and the vacuum zeroth moment is infrared divergent at zero).
The hard mark sampler's conditional bin probabilities are the individual
hard zeroth moments divided by the total hard rate. Its mean mark energy is
hard first divided by hard zeroth. `test_brem_source_4pi.py` checks these
relations with the native Numba moments and inverse CDF, including dielectric
suppression, using stratified quantiles. It ran and passed on 2026-12-04 as a
synthetic-table regression anchor, not a completed released-table or
coupled-transport qualification.

### Independent verification of source B consistency (#1662, 2026-12-04)

In fresh context at `0bd6b8a8d`, both quantities were checked against the
transport scalars on the same staged table.

- **Summed hard bins.** At fixed $T$, the bins tiling $[k_c,T]$ give

  $$
  \sum_j\int_{I_j}k^q\sigma' F\,dk=\int_{k_c}^{T}k^q\sigma' F\,dk ,
  $$

  which is `hard_rate` for $q=0$ and `hard_first` for $q=1$ in
  `radiative_moments_scalar`. Both use the same node set: nominal knots,
  both bracket tips, $k_c$ and $T$. They also use the same hold above
  $\kappa_{\rm top}$ and the same $\gamma E_p$.
- **Bin probabilities.** For a hard event at $T$, the conditional bin
  probability $P(k\in I_j)$ is the bin's hard zeroth moment divided by
  `hard_rate`. This is the CDF that `sample_hard_photon_energy_scalar`
  inverts.
- **Tests.** `test_hard_moments_and_native_sampler` passes, with $E_p=0$ and
  40 eV, at `rtol=2e-9`. It uses stratified quantiles with bounds of $1/n$
  per bin and range$/n$ for the mean.

Verdict: `rederived` for the consistency statement, with no divergent term.
The row stays `anchored`. Add the test to its **Checks** field.


## Grooved transport (issue #199)

The independent review starts from the BremsLib v2.0.8 SDCS scaling and the
[periodic blazed-groove geometry](../geometry/blazed-groove-geometry.md). At
row-start electron energy $T$, the hard rate in inverse angstroms is
$\mu_h(T)=10^{16}\sum_Z n_Z\sigma_{h,Z}(T)$, where $n_Z$ is in
Å$^{-3}$ and $\sigma_{h,Z}$ in cm$^2$. The same conversion gives the
soft stopping in eV/Å from the first moment. A material row of length $s$
spends $\mu_h(T)s$ against the exponential threshold $-\ln U$. A facet that
first ends the row spends only the depth of the truncated flight. The
remaining depth carries across vacuum, where the density is zero and the
clock advances by $s_{\mathrm{vac}}/\beta$ at fixed energy and direction.
Material re-entry uses the rate at its new row-start energy.

The exact CPU lockstep and per-electron paths match this construction.
Deterministic stopping evaluates the soft moment at the predictor
midpoint. With Urban straggling, the row adds its starting soft stopping
times the material length to the sampled collision loss.
For the 45° seeded re-entry fixture, the first material leg is 5583.264 Å
and the vacuum leg is 2639.361 Å. The test sums the host-partition
optical-depth debits from the material legs and checks the first hard
event against $-\ln U$. It also checks the photon energy debit and
unchanged direction after re-entry. As the groove spacing and depth tend
to zero at fixed tilt, the flat-face test recovers the corresponding
ungrooved core's hard-event sequence and row-end energies. Both checks
use synthetic BremsLib tables.

Units, limits and sign conventions pass. The groove extension matches
the existing partition derivation and its exact CPU implementation.
