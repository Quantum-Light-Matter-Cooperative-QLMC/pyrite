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
