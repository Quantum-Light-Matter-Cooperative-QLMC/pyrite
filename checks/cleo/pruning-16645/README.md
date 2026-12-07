# RTX 5080 BremsLib scoring for CLEO Figure 2

`score.sbatch` is the historical submission script for job 16645. Its scheduler
directives record the original allocation.

QLMC Slurm job 16645 ran on one GeForce RTX 5080 at PyRITE revision
`6975189d6d136d2a4f9cb426eb989eb620504f08`. The workload used 128 primaries
at 1 MeV on a 1 mm tungsten slab with 10° tilt and 100° azimuth, FP64
transport and scoring, reproducible math, and the native 3,814-node photon
grid. The allocation used four CPU slots on a Ryzen 9 9950X3D, with library
thread counts pinned to one. The scored component was the attenuated additive
BremsLib continuum. Both arms used the current scorer defaults and recorded
fused FP64 spectrum launches.

Calibration used seed 11 at a transmission cutoff of 10⁻⁸. Blocks of 256,
512, and 1,024 photon nodes had pruned scoring medians of 1.889, 1.635, and
1.706 s, respectively. All met the relative spectral L1 limit of 10⁻⁷.
The 512-node setting advanced to seeds 21–23. The harness reused each seed's
retained trajectories and photon grid, warmed each arm once, and alternated
the order for three paired repeats.

| Final scoring on seeds 21–23 | Median | Observed range |
|---|---:|---:|
| Unpruned wall time | 3.516 s | 3.293–3.575 s |
| Pruned wall time | 1.584 s | 1.504–1.706 s |
| Paired unpruned / pruned time | 2.19× | 2.06–2.27× |
| Removed piece–photon pairs | 62.2% | 61.6–62.7% |
| Relative spectral L1 difference | 1.12 × 10⁻¹⁰ | 1.10–1.37 × 10⁻¹⁰ |

Timing includes final scoring through CUDA synchronization. Transport, grid
construction, selection, output transfer, and serialization sit outside that
window. The plotted whiskers span the nine measurements. The JSON includes
individual timings, spectrum and band differences, dispatch and pruning
counts, and device/allocator snapshots. The `.resources` files record peak
host RSS for each full benchmark command.

[Batch script](score.sbatch), [source hashes](source.sha256),
[input hashes](data.sha256), [scheduler result](slurm.txt), and
[archive checksums](SHA256SUMS) document the run. The raw scoring records
match the remote checksums. GPU snapshots have trailing whitespace trimmed.
