# Local electron dose on Cartesian grids

Validation id `electron-local-dose` covers `campaign/dose.py::score_dose`.
The claim concerns the estimator for [midpoint rows](../../physics/beam-transport/transport-outputs.md).
It does not validate microscopic deposition or coupled photon transport.

## Independent derivation

A fresh reviewer derived the expression before inspecting the implementation.
[IAEA Radiation Oncology Physics §2.5, Eq. (2.10)](https://www-pub.iaea.org/mtcd/publications/pdf/pub1196_web.pdf#page=87)
defines $D=\mathrm{d}\bar\epsilon/\mathrm{d}m$. Integrating over material
gives the mass-weighted mean $D_v=\bar\epsilon_v/m_v$. For intersection
volumes $V_{vj}$ in Å³ with layers of density $\rho_j$ in g/cm³,
$m_v=10^{-27}\sum_j\rho_j V_{vj}$ kg. Vacuum has undefined dose.

A straight row of length $L_i$ with uniform continuous loss $C_i$ gives
$C_i\ell_{iv}/L_i$ on a voxel chord of length $\ell_{iv}$. With stopped
residual $R_i$, unlaunched kinetic energy $U_i$ and endpoint $b_i$, the
local energy in keV for history $h$ is

$$
E_{hv}=\sum_{i\in h}\left[C_i\ell_{iv}/L_i+(R_i+U_i)\mathbf{1}_v(b_i)\right].
$$

Count dispatched daughters in their primary's history and reserve binding.
All terms are nonnegative. Chord fractions sum to unity under full coverage,
so a stopped electron without binding deposits its incident energy.
For $N$ independent sampled primaries including misses, the estimate in
Gy per primary and the energy standard error for $N>1$ are

$$
\widehat D_v=1.602176634\times10^{-16}\frac{\sum_h E_{hv}}{N m_v},
\qquad
s_{\bar E_v}=\sqrt{\frac{\sum_h(E_{hv}-\bar E_v)^2}{N(N-1)}}.
$$

## Implementation comparison

The reviewer found matching units, signs, limits, normalization and
partition. At cutoff the endpoint energy precedes any hard transfer, so
$R_i=E_{\rm end}-W_i$. Only kinetic energy at or below the secondary threshold
enters $U_i$. The threshold metadata check allows rounding from eV through
keV and back. [Shell secondary transport](shell-secondary-transport.md)
owns the launch and binding conventions.

`tests/campaign/test_dose.py` anchors a 6 keV stop over 4 Å and a miss.
The first 2 Å receive 1 keV per sampled primary. In $8\times10^{-27}$ kg
that gives $2.0027207925\times10^{10}$ Gy per primary. Reversed and
diagonal chords, partial coverage, layer mass and live cascade checks
exercise the partition separately. This is an analytic anchor.

## Silicon depth comparison

The [transport example](../../reference/python-api/transport.md#local-electron-dose)
uses a normally incident 20 keV beam, 10 µm silicon, continuous stopping,
no straggling, 1 keV cutoff, seed 488 and 256 primaries.
[NBS Special Publication 400-19, Eq. (11) and preceding range fit](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication400-19.pdf#page=67)
reports the Everhart–Hoff empirical depth distribution. Its range
$R_G=4E^{1.75}$ in µg/cm² gives 3.24836 µm at 2.32915 g/cm³.
Integrate $0.60+6.2y-12.40y^2+5.69y^3$ over successive quarters of
$0\le y\le1$, where $y$ is depth divided by range. Normalize each
profile by its own integral over that interval to remove the backscatter
factor.

| Range fraction | Empirical fraction | Simulated fraction |
| --- | ---: | ---: |
| 0–0.25 | 0.288 | 0.245 |
| 0.25–0.5 | 0.366 | 0.338 |
| 0.5–0.75 | 0.256 | 0.280 |
| 0.75–1 | 0.090 | 0.137 |

The simulation deposited 17.897 keV per primary, including 0.404 keV
beyond the empirical range. Both peak in the second interval. The simulation
places more energy at depth. Rebinning 16 intervals to four reproduces the
four direct totals to eight decimal places in keV. This tests spatial
integration on fixed tracks. The empirical fit and small sample do not
establish absolute accuracy or transport convergence.

On one CPU run (Python 3.13, 87,490 rows), three warm repetitions with
100 range bins and one overflow interval took 146–149 ms for transport
alone and 189–191 ms including scoring. Separate traced allocation peaks
were 593 and 617 MB. Rescoring resident trajectories took 53–55 ms with a
26 MB traced peak. These are local measurements, excluding compilation.

## CPU sensitivity checks

With the same sampling settings and seed, the lockstep and per-electron
cores generated distinct tracks. Their totals were 17.8969 and 17.8976
keV per primary. The largest absolute bin difference was 0.5544 keV in
the third interval (standard errors 0.3110 and 0.2914 keV). This is a
small-sample comparison, without a claim of identical random streams.
With the per-electron core, changing only the cutoff to 2 keV gave
17.9049 keV per primary. Keeping the original 1 keV cutoff and limiting
fractional substep loss to 0.01 gave 17.9042 keV per primary. Neither
check constrains other energies, materials or secondary thresholds.

## Geant4 silicon benchmark

The total agrees within sampling error, but the depth distribution differs.
Beyond 3.2 µm PyRITE deposits 45% less energy than Geant4. A total-energy
check alone would miss this difference.

Both runs use a normally incident 20 keV pencil beam, a 5 mm square,
10 µm thick silicon slab at 2.32915 g/cm³, a 1 keV electron cutoff and
seed 488. The random streams are independent. PyRITE at `041e1876bafb`
uses the FP64 per-electron CPU core with continuous stopping, no straggling
and uncoupled radiation. Geant4 11.4.2 uses electromagnetic option 4 and
a 1 µm production cut (990 eV electron threshold in silicon). It sums
all particles' step deposits by physical slice, including descendants.
PyRITE clips rows after transport. Geant4 steps end at slice boundaries.
The geometry and scoring intervals match, while the scattering, stopping,
secondary production and photon models differ.

Values are mean ± one standard error in keV per primary. Total errors
come from per-history totals and include covariance between slices.

| Depth (µm) | PyRITE (4,096) | Geant4 (65,536) |
| --- | ---: | ---: |
| 0–0.8 | 4.709 ± 0.065 | 4.611 ± 0.018 |
| 0.8–1.6 | 5.741 ± 0.076 | 5.818 ± 0.021 |
| 1.6–2.4 | 4.728 ± 0.078 | 4.370 ± 0.020 |
| 2.4–3.2 | 2.263 ± 0.061 | 2.215 ± 0.016 |
| 3.2–10 | 0.476 ± 0.028 | 0.866 ± 0.011 |
| Total | 17.918 ± 0.077 | 17.880 ± 0.020 |

The last interval differs by about 13 combined standard errors.
With 1,024 PyRITE primaries it received 0.461 ± 0.055 keV.
Increasing the population reduces sampling noise without resolving
the discrepancy. The comparison does not establish local dose accuracy.

### Sensitivity

- Raising only the electron cutoff to 2 keV gave Geant4 17.870 ± 0.020
  keV in total and 0.866 ± 0.011 keV beyond 3.2 µm. PyRITE gave
  17.919 ± 0.077 and 0.478 ± 0.028 keV respectively.
- At 1 keV, reducing the Geant4 production cut to 0.0001 µm left the
  electron and photon thresholds at 990 eV and reproduced the same event
  file. Raising it to 100 µm changed both thresholds (121.823 and
  2.3201 keV respectively). The total fell to 17.799 ± 0.020 keV
  and the last bin to 0.841 ± 0.011 keV. This changes multiple channels.
- With PyRITE shell transport and 1,024 primaries, raising the secondary
  launch threshold from 1 to 2 keV reduced transported daughters from
  1,056 to 364. Local energy changed from 14.193 ± 0.124 to
  14.323 ± 0.125 keV per primary. Reserved binding fell from 3.788 to
  3.663 keV per primary. The local score excludes this reservoir, so
  it cannot be compared directly with the all-particle Geant4 tally.

### Reproduction

Run on a compute node with Geant4 11.4.2, its datasets (including
EMLOW 8.8) and a locked PyRITE environment. The reference arguments
are electron cutoff in keV, production range in µm and output path.
Each row holds five deposited energies in keV for one incident electron.

```bash
cmake -S checks/local_dose -B scratch/dose-build -DCMAKE_BUILD_TYPE=Release
cmake --build scratch/dose-build
scratch/dose-build/local_dose_geant4 1 1 scratch/si.txt
pixi run --locked python checks/local_dose/compare.py --reference scratch/si.txt
```

Repeat with Geant4 arguments `2 1`, `1 0.0001` and `1 100`, using separate
files. For PyRITE use `--cutoff-keV 2` or `--histories 1024 --secondary-eV 1000`
and `2000`. The baseline reference file from job 25545 has SHA-256
`11ac490f4ce0eb0aca1cae392baf7a4e06338a7cd99adb2f01f54382b0d28281`.

## Host scoring and storage

On a shared CPU node (job 25543, locked `runtime-cpu`), the five-bin
benchmark timed three rescoring passes after warm-up. A separate pass
measured peak traced allocations. Streaming includes HDF5 loading and
fingerprint verification with 65,536-row blocks. Both paths exclude
transport and writing the trajectory file.

| Primaries | Rows | Resident (s) | Streamed (s) | Resident / streamed peak (MB) |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 352,623 | 0.228–2.117 | 0.282–0.288 | 96.88 / 30.26 |
| 4,096 | 1,401,446 | 7.974–12.963 | 1.017–1.022 | 385.02 / 68.14 |

At 4,096 histories streaming reduced traced peak allocations by 82%.
The shared host and wide timing spread limit speed comparisons.
Fingerprint verification still reads a whole column. Both sizes reproduced
resident energy, standard error, mass, dose, layer totals and per-history
ledgers on streaming. Scaling the NPZ dose by one billion agreed with
the charge conversion for 160.2176634 pC. These checks cover CPU tracks.
