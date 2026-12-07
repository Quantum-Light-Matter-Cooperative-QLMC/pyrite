# Fixed-count warm-request screening for CLEO Figure 2

`transport_score.sbatch` is the historical submission script for job 16647. Its
scheduler directives record the original allocation.

Each request transports 2,000 primaries at 1 MeV into a 100 µm tungsten
slab. The table shows the median and observed range over seeds 105–107.
These fixed-count runs select the PyRITE scoring path for the
[time-to-precision figure](../precision-timing/).

- **Geant4 SS** uses the original v3 source-cone workload. The DPWA
  single-scattering executable tallies photons at creation into a
  90°-centered, 10° half-angle cone with unit transmission. Jobs 14474,
  14475, and 16066 used 32 Geant4 threads in 16 Slurm CPU slots on the
  Ryzen 9 9950X3D host `qlmc-queen`. The plotted value is `warm_request`
  after 100 warm-up primaries. The three archived JSON records carry
  the same executable digest.
- **PyRITE CUDA** uses QLMC job 16647, revision `6975189d6`, one RTX
  5080, four Slurm CPU slots, FP64 transport and scoring, and
  reproducible math. The request transports eight blocks of 250
  primaries at normal incidence and sums the attenuated directional
  BremsLib spectrum at 90° on a 3,814-node grid. Each arm warms one
  250-primary block in the same process before timing. The wall
  time starts before transport and ends at CUDA synchronization
  after scoring and accumulation. Output transfer and serialization
  follow the timer. Both arms use the default FP64 fused dispatch
  and identical transport substreams within a pair. Arm order
  alternates across seeds. Pruning uses the 512-node block and
  transmission cutoff of 10⁻⁸ from [job 16645](../pruning-16645/).

The time-to-precision benchmark uses pruning when it improves the median
and all three relative integrated spectral L1 differences stay within
10⁻⁷. Pruning cut this pilot's median end-to-end PyRITE time by 54%.

| Arm | Median warm time | Observed range |
|---|---:|---:|
| Geant4 SS, 32 threads | 0.713 s | 0.696–0.719 s |
| PyRITE RTX 5080, unpruned | 45.22 s | 44.71–45.66 s |
| PyRITE RTX 5080, pruned | 20.95 s | 20.79–21.14 s |

The paired PyRITE speedup was 2.16× (2.15–2.16×) with 67.1% of the
piece–photon pairs removed. The maximum relative integrated spectral L1
difference was 3.97 × 10⁻²⁸. The jobs use different photon scores and tungsten densities
(19.3 g/cm³ in Geant4 and 19.261 g/cm³ in PyRITE). The campaign's
equal-precision and numerical-equivalence gates remain open.

The [driver](transport_score.py), [batch script](transport_score.sbatch),
[run record](transport-score.json), and [checksums](SHA256SUMS) preserve the
timing and pruning evidence. Job 16646 stopped during construction of a
normal-incidence coherent-line sweep. The replacement uses normal incidence
after disabling line scoring for this continuum-only workload.
