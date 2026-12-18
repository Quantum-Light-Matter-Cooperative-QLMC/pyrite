# Fused BremsLib precision-variant profile

Nsight measurements of the experimental fused BremsLib scoring variants for
[issue #1625](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1625),
2026-12-02. These results are evidence only: no production default, precision
policy, physics model or `*_MODEL` marker changed. Every variant is CUDA-only
and remains opt-in through `fp64_fused_trial`.

**Result:** the fused kernel is limited by FP64 pipe throughput (about 86% active
in every arm). Its time tracks the number of executed FP64 instructions. The
specialized FP64 band control is slower because it repeats a row-invariant
FP64 division for every photon node. The FP32 DDCS variants are slower because
their FP32↔FP64 conversions add more FP64-pipe work than they remove.

## Protocol

- **Workload:** frozen tungsten trajectory, 1 MeV electrons, 1 mm (10⁷ Å),
  16 primaries, seed 11, tilt 10°, azimuth 100°; about 318,000 segments and 3,814
  photon nodes. Spectrum and per-primary band estimators. Transport runs once
  per process (`checks/fp64_launch_geometry_1575.py`).
- **Code and hardware:** deployment `4419bfa07757` (branch
  `perf-mixed-bremslib-attenuation`) on qlmc-king, RTX 5080. Driver 610.47,
  CUDA runtime 13.4, NVRTC 13.5, CuPy 14.2.0. Nsight Systems 2025.6.3,
  Nsight Compute 2026.1.1. Clocks were not pinned.
- **Uninstrumented speedups:** SLURM 17159.
  `checks/brem_mixed_precision.py --phase profile` runs seven alternating
  reference/candidate pairs per arm in one process.
- **Phase attribution:** SLURM 17159. `checks/brem_variant_profile_1625.py phases`
  runs one arm per process with NVTX and event timers on the `brems.*` ranges.
- **Profiler captures:** SLURM 17160–17171, one arm per job.
  `pyrite-dev performance capture` runs nsys over three warmed scores in a
  `cudaProfilerStart/Stop` window, ncu over 10 launches of the arm's scoring
  kernel, plus a line-info build and NVML telemetry. Every capture passed
  verification.
- **Numerics:** the reference is scored before the window in every process.
  All 24 profiled processes matched the original FP64 scorer at
  `rtol=1e-5`, with equal zero support, bitwise same-route replay and
  bitwise-identical scores inside the window. The specialized control is
  bitwise equal to the original.

Raw evidence (`.nsys-rep`, `.ncu-rep`, per-instruction SASS, JSON and logs with
`SHA256SUMS.all`) is in `~/dev/pyrite-benches/issue-1625-brem-variant-profile/`.
Profiled durations are diagnostic only. Speedups come from the uninstrumented
pairs.

## Arms and measurements

| Arm | Trial flags | Band speedup | Spectrum speedup |
| --- | --- | --- | --- |
| original | production FP64 fused scorer | 1 | 1 |
| control | `p0_control` (specialized FP64) | 0.933 (0.901–0.938) | 1.006 (0.992–1.010) |
| fp32_storage | `p0_cells=1` | 0.900 (0.890–0.918) | 0.971 (0.946–0.984) |
| fp32_chain | `p0_cells=2` | 0.857 (0.840–0.870) | 0.929 (0.899–0.945) |
| inv_t | `p0_inv_t` | 1.029 (1.019–1.050) | 1.042 (1.028–1.057) |
| depth32_inv | `p0_attenuation`, `p0_inv_t`, `p0_depth_limit=32` | 1.120 (1.110–1.145) | 1.089 (1.069–1.111) |

Speedup is reference time divided by candidate time: the median and range of
seven pairs. Reference scores take about 0.51 s (band) and 0.55 s (spectrum).

Hardware counters per scoring-kernel launch (ncu, mean over 10 launches), with
FP64 counts summed over those launches:

| Band kernel | FP64 add+mul+fma | Conversions | ncu ms | Occupancy | FP64 pipe | Registers |
| --- | --- | --- | --- | --- | --- | --- |
| original | 19.83e9 | 0.002e9 | 62.9 | 63.0% | 86.3% | 64 |
| control | 22.47e9 | 0.002e9 | 70.3 | 63.1% | 86.3% | 64 |
| fp32_storage | 22.47e9 | 0.88e9 | 72.9 | 63.1% | 86.1% | 64 |
| fp32_chain | 21.80e9 | 1.55e9 | 76.4 | 63.1% | 85.8% | 64 |
| inv_t | 18.28e9 | 0.002e9 | 60.4 | 63.0% | 85.8% | 64 |
| depth32_inv | 16.19e9 | 0.05e9 | 52.7 | 56.1% | 85.8% | 72 |

| Spectrum kernel | FP64 add+mul+fma | Conversions | ncu ms | Occupancy | FP64 pipe | Registers |
| --- | --- | --- | --- | --- | --- | --- |
| original | 23.12e9 | 0 | 70.8 | 73.3% | 86.3% | 56 |
| control | 23.12e9 | 0 | 70.8 | 65.6% | 86.3% | 64 |
| fp32_storage | 23.12e9 | 0.88e9 | 73.1 | 65.6% | 86.2% | 64 |
| fp32_chain | 22.46e9 | 1.54e9 | 76.8 | 65.6% | 85.9% | 64 |
| inv_t | 21.58e9 | 0 | 68.3 | 65.6% | 86.0% | 62 |
| depth32_inv | 19.73e9 | 0.05e9 | 61.6 | 73.8% | 85.9% | 56 |

No arm uses local memory (zero local loads and stores). Branch uniformity is
98–99% in every arm. DRAM throughput stays below 0.1% of peak. The CPU submit
time of a scoring kernel is about 0.1 ms. In the phase timers, the scoring
kernel accounts for 97–99% of device time in every arm.

## Band-control gap

The original and control kernels have the same C++ arithmetic for each cell.
Per-line SASS attribution from the line-info builds shows that control executes
`scale = (1 + T·1000/510998.95)·plasma` once per (row, node) cell: 2.34e9 FP64
instructions per 10 launches, including one full FP64 division. In the original
`fp64_band`, the compiler hoists that row-invariant expression out of the
photon-node loop. This accounts for about 71% of control's extra 3.28e9 FP64
instructions. An extra multiply on the return line accounts for most of the
rest. The opcode histograms differ by about one FP64 division sequence per cell:
7 DFMA, 3 DMUL, 2 DADD and one FFMA/FSETP slow-path test. Control also performs
one more generic 64-bit global load per cell: the original reads three of those
values through `LDG.CONSTANT`, and control reads four through plain `LDG`.

The spectrum kernel iterates rows inside each node, so the expression cannot be
hoisted in either kernel. Spectrum control therefore executes the same FP64
instruction counts as the original and runs at parity.

## Hypothesis verdicts

| ID | Hypothesis | Verdict | Evidence |
| --- | --- | --- | --- |
| H1 | FP32 interpolation does not cut executed FP64 instructions | Supported | FP64 counts for fp32_storage equal control (22.47e9). fp32_chain removes only 3% (0.67e9), about three DFMA per cell. |
| H2 | FP32↔FP64 conversions offset the savings | Supported | fp32_chain adds about 6 `F2F.F32.F64`, 6 `DSETP.GEU` and 1 `F2F.F64.F32` per cell, from `(Blend)` casts of FP64 fractions in `blend()`. On this GPU they compete for the FP64 pipe. Kernel time rises 3.7% (storage) and 8.7% (chain) over control. |
| H3 | DDCS staging or row qualification adds prep overhead | Rejected as primary cause; minor contributor | `brems.p0.stage_cells` takes 2.5 ms and the FP32 gather 3.5 ms GPU per score, against 16–37 ms of extra scoring-kernel time over control (62–83 ms over the original). The 27 exception rows add two `fp64_band` launches per score. The `count_nonzero` eligibility test is a host synchronization. |
| H4 | Register use lowers occupancy | Rejected | Band arms have equal occupancy at 64 registers. depth32_inv uses 72 registers and reaches only 56% occupancy, yet it is fastest. Spectrum control loses 8 occupancy points with no time change. |
| H5 | Compiler instructions differ between FP64 original and control | Supported | See [band-control gap](#band-control-gap): the plasma-scale division is not hoisted and runs once per cell. |
| H6 | FP64 division, exp and dielectric terms dominate | Supported | In original band, the transmission ratio `-expm1(-d)/d` uses 30% of FP64 instructions, `exp` 20%, `k/hypot(k, scale)` 22%, and `k/T` 9%: together 81%. In spectrum, the per-cell plasma-scale division adds another 10%. |
| H7 | The original benefits from a memory-access or cache pattern that control loses | Rejected | L1 hit rate is 97.5% vs 94.9% and L2 92.5% vs 96.5% (original vs control). DRAM use is about 0.03% of peak. The FP64 pipe is equally saturated in both. |
| H8 | Mixed attenuation causes warp divergence | Rejected | Branch uniformity is highest in depth32_inv (98.9%). That arm is the fastest. |
| H9 | Latency or dependency chains limit the kernel, not throughput | Rejected | The FP64 pipe is about 86% active in every arm. Across arms, kernel time scales with FP64 work. Short-scoreboard stalls reflect queueing on the saturated FP64 unit. |
| H10 | Launch and synchronization overhead explain the regression | Rejected | The control gap is entirely device time. Kernel submit costs about 0.1 ms per launch. The FP32 arms' host synchronization delays submission but does not add device work. |

## Recommendations

Ranked by expected gain. Each item needs its own issue, numerical
qualification and uninstrumented paired measurement before any production
change.

1. **Hoist row-invariant terms explicitly in band kernels, and precompute them
   per row tile for spectrum.** Compute the plasma scale (and `T·1000`) once per
   row instead of once per cell. Band control should then recover parity with
   the original. In spectrum, the change removes about 10% of FP64 instructions
   and keeps the result bitwise equal if the expression is unchanged.
2. **Keep FP32 attenuation with depth admission plus incident reciprocals
   (depth32_inv) as the candidate for qualification.** It is the only arm with
   a substantial gain (1.12× band, 1.09× spectrum) and passes the
   `rtol=1e-5` screen.
3. **Rewrite the FP32 DDCS chain to convert each fraction once,** or drop it.
   As written, it executes about 13 conversion and compare instructions per cell
   to save three DFMAs. Storage-only FP32 has no upside on an FP64-bound kernel.
4. **Fold the dielectric factor into a single division,**
   `ratio² = k²/(k² + scale²)` instead of `k/hypot(k, scale)` squared. This
   changes rounding and needs numerical qualification.

## Follow-up: production algebra (#1633, #1635, #1636)

Same workload and GPU. SLURM 17174 compares `main` (`3a30738f9f50`) with
`944b9f0a206f` in seven alternating process pairs per arm. Raw evidence is in
`~/dev/pyrite-benches/issue-1633-1635-brem-algebra/`.

The production FP64 fused route now:

- computes the cutoff `T`, its reciprocal, `s²` and the track factor once per
  row;
- cuts off at the exact comparison `k > T`, then multiplies by `1/T`;
- folds 4π into the per-node scale;
- uses the dielectric ratio `k²/(k²+s²)` (no `hypot`), sharing a single division
  with the escape factor `exp(-lo)(1-exp(-d))/d`.

The output changes only by rounding: maximum relative difference 6e-16, equal
zero support, bitwise replay.

| Arm (new vs main) | Band speedup | Spectrum speedup |
| --- | --- | --- |
| original (production) | 1.147 (1.145–1.151) | 1.261 (1.248–1.266) |
| control | 1.239 (1.231–1.268) | 1.262 (1.254–1.274) |
| fp32_chain, weights converted once (#1635) | 1.264 (1.250–1.289) | 1.280 (1.272–1.308) |

SLURM 17188 isolates one more exact change. Band kernels walk the reduced-energy
bracket forward from the previous node's interval instead of running a fresh
binary search: the band visits nodes in ascending order, so the reduced energy
never decreases. Against `944b9f0a206f`, band speeds up 1.029 (1.023–1.040) with
bitwise-identical output, about 1.18× over `main` in total.

ncu (SLURM 17175–17179, 10 launches) attributes the gain to FP64 work: executed
FP64 instructions fall from 1.98e10 to 1.54e10 (band) and from 2.31e10 to
1.54e10 (spectrum). The FP64 pipe stays about 86% busy. Control now executes the
same FP64 instructions as production.

Within the new code (`--phase profile`), control is at parity with production
(1.010 band, 1.016 spectrum). FP32 storage (0.959, 0.970) and the FP32 chain
(0.953, 0.942) still lose, even after converting each weight once. The chain cuts
FP64 instructions 6% below production, but it still executes 1.1e9
conversions, against 1.5e9 before #1635.
Recommendation 3 is therefore closed: the `p0_cells` trials were removed in
#1635. Above, `fp32_storage` and `fp32_chain` refer to those removed trials.
`p0_inv_t` is now part of the reciprocal production route. `depth_32` remains
1.10× over the new production route (#1634).


## Follow-up: FP32 shallow escape by default (#1634)

The default `PYRITE_BREM_FP64_FUSED=auto` route now contracts escape depths in
FP32 at admitted shallow photon nodes on CUDA and ROCm. The `fp64` setting
selects the all-FP64 fused route on both backends. Both GPU routes shipped
under the BremsLib identity suffix `/cuda-fp32-shallow-escape-v1`.
The ledger claim is `fp32-escape-depth-admission`.

**Error bound.** The FP32 escape factor is
`f(a, b) = (exp(-a) - exp(-b)) / (b - a)`, the mean of `exp(-x)` over
`[a, b]`. Each depth is a contraction of `n` nonnegative terms with FP32
operands, so `|δa|, |δb| ≤ (n + 2) u D` at admitted depth `D`, with
`u = 2^-24`. Both partials of `ln f` lie in `[-1, 0]` and sum to `-1`. The
FP32 subtraction adds `u D / 2`, and `expf` (2 ulp), `expm1f` (1 ulp), the
division and the product add at most `8u`. Hence

    |δ ln f| ≤ (n + 2.5) u D + 8u.

Admission (`_brem_cuda_p0.py::depth_cap`) caps the trial limit so this stays
within 1e-5 relative. The cap is 32 for up to two layers, 29.05 for three and 15.22
for eight. Nonnegative cell sums inherit the bound. The earlier comment, which
claimed margin for eight terms at depth 16, was slightly optimistic.
Admission folds tile representability into the device mask. It no longer
synchronizes with the host.

**Qualification (SLURM 17204, qlmc-king RTX 5080, `f9dcd34df4eb`).** The
in-process kernel ran 16 primaries per case against production FP64, with the
median of three pairs. Every case passed `rtol=1e-5`, with equal zero
support and bitwise replay.

| Case | Band speedup | Spectrum speedup | Max rel. error (band / spectrum) | Admitted nodes |
| --- | --- | --- | --- | --- |
| W 1 MeV, 1 mm | 1.113 | 1.108 | 7.2e-9 / 1.1e-7 | 30% |
| diamond 1 MeV, 1 mm | 1.153 | 1.222 | 1.1e-8 / 1.6e-7 | 53% |
| MoS₂ 300 keV, 100 µm | 1.115 | 1.104 | 8.1e-9 / 8.9e-8 | 30% |
| Si 300 keV, 100 µm | 1.038 | 1.041 | 8.7e-9 / 6.7e-8 | 38% |
| W 100 keV, 10 µm | 1.014 | 1.004 | 9.9e-9 / 5.5e-8 | 23% |

The gain follows the share of admitted nodes and the depth of escape paths
on these frozen fixtures. Thick targets gain 1.10–1.22×, and thin W is
effectively flat.

**ROCm qualification (SLURM 17398, Radeon 8060S, `67d6b3e72418`).** The
six-case matrix added a MoS₂/SiO₂/Si stack and passed band and spectrum
comparisons at `rtol=1e-5`, with equal zero support and bitwise replay in
all 12 depth-32 entries. Median scorer speedups against FP64 were
1.012–1.013× for thin W, 1.032–1.036× for the stack, 1.088–1.090× for Si,
1.137–1.139× for MoS₂, 1.138–1.141× for thick W, and 1.302–1.308× for
diamond. On the merged revision `beb2d752e643`, ROCm job 17420 passed
`spectrum-brem` (228 passed, 15 skipped) and `spectrum` (1,647 passed,
145 skipped) in both `auto` and `fp64`.

**Production tungsten control (SLURM 17360, `61ace1b2c`).** The established
`b1634` profile ran three uncached pairs with 300 keV, 100 µm W and 200 CXR /
2,000 bremsstrahlung histories. The median FP64-to-FP32 wall speedup was
1.001× (paired ratios 1.026×, 1.001× and 1.001×). The saved narrow and wide
bremsstrahlung spectra had identical grids and zero support, replayed
bitwise within each route, and differed between routes by at most
`7.90e-8` relative.

**Production MoS₂ comparison (SLURM 21910, RTX 5080, `beb2d752e643`).**
Three uncached `pyrite-dev perf` pairs alternated `fp64` and `auto` after
one warm-up per route. They used the bundled catalog, 300 keV incident
electrons, a 100 µm target, 10° tilt, 100° azimuth, the reference detector,
and a fixed case seed of 1. The case used 4 CXR and 128 bremsstrahlung
histories, three reflection families, and a 580-bin CXR grid with 50 eV
spacing. The bremsstrahlung grid had 3,595 bins.

| Pair | FP64 wall time (s) | Auto wall time (s) | FP64 / auto |
| --- | ---: | ---: | ---: |
| 1 | 6.53 | 6.54 | 0.998× |
| 2 | 6.56 | 6.45 | 1.017× |
| 3 | 6.51 | 6.45 | 1.009× |

The median wall ratio was 1.009×. The spectrum phase took 2.34–2.36 s in
`fp64` and 2.20–2.28 s in `auto`. Peak process RSS was approximately
1.50 GiB in both routes. Checkpoint grids and zero support agreed,
both routes replayed bitwise, and the maximum relative error across the
narrow and wide bremsstrahlung spectra was `8.03e-8`. The end-to-end
timing applies to this reduced profile. The original 99,985-bin CXR
profile did not finish its timed pairs.

**Production phase attribution (SLURM 21911, same revision and GPU).**
Separate Nsight Systems captures used 4 CXR and 64 bremsstrahlung
histories with the same reflection and grid settings. The W and MoS₂
targets were 100 µm thick at 10° tilt. The 1 µm MoS₂/SiO₂/Si stack
used 85° tilt, continuous inelastic loss, and disabled straggling.

Each pair launched the same number of fused scorer kernels. The `fp64`
route launched `fp64_spectrum`, and `auto` launched the mixed-precision
`spectrum` kernel. GPU-active times use the union of device kernel
intervals associated with launches inside each NVTX range. The
projected time spans also include idle gaps and cold compilation.

| Target | Fused launches per route | Fused kernel FP64 / auto (ms) | Bremsstrahlung phase FP64 / auto (ms) |
| --- | ---: | ---: | ---: |
| W | 5 | 220.07 / 186.15 | 222.12 / 198.71 |
| MoS₂ | 12 | 582.95 / 486.30 | 586.50 / 493.98 |
| Grazing MoS₂/SiO₂/Si | 5 | 34.98 / 26.01 | 38.38 / 28.23 |

All three instrumented endpoint pairs passed the same grid, zero-support,
and tolerance checks as the wall-time pairs. The maximum relative error
was below `8e-8`. These captures contain one pair per target.

Retain `auto` as the CUDA and ROCm default and `fp64` as the all-FP64
control. The measured gain is concentrated in fused scoring. The tested
full-case tungsten and reduced MoS₂ profiles had median wall ratios
of 1.001× and 1.009×, respectively.

## Follow-up: escape-geometry kernel variants (#1892)

**Variants.** The initial trial (`fp64_fused_trial(escape_specialization=True)`)
compiled the escape factor for the geometry a call can prove. The `none` variant
returns `{1, 1}` when every attenuation coefficient or every escape path
is exactly zero. It is bitwise identical to the general kernel. The
`single` variant handles one layer and stages `min(L0, L1)` and
`|L1 − L0|` per row, so each cell computes `tau_min = mu Lmin` and
`d = mu dL`. `exp(-tau_min)` is bitwise unchanged; only `d` rounds
differently. Both the FP64 (`fp64`) and P0 (`auto`) kernels implement the
variants. The FP32 admission bound covers the staged form; see
`_brem_cuda_p0.depth_cap`.

**Method.** SLURM 22043 ran on the RTX 5080 and 22045 on the Radeon 8060S.
Both used revision `6169ba855`, PYRITE_FP64, and
`checks/brem_mixed_precision.py --phase geometry`. Each specialized arm was
paired with the same flags on the general kernel in the same process. Each
fixture ran in two alternating rounds of three warm pairs, with a fresh
CuPy cache per process. A pinned `main` (`4d226ddd1318`) process ran the
same fixtures (`--phase followup --arms depth_32`) in the same job.

**Results.** Each row gives the median of six paired general/specialized
wall ratios per call (CUDA; ROCm).

| Fixture | Route | `fp64` | `auto` |
| --- | --- | ---: | ---: |
| W 100 keV, 10 µm spectrum | single | 0.99×; 1.01× | 1.02×; 1.01× |
| W 100 keV, 10 µm band, 10–60 keV | single | 1.02×; 1.01× | 1.03×; 1.01× |
| W 300 keV, 100 µm spectrum | single | 1.00×; 1.01× | 1.00×; 1.01× |
| Same band, all μ = 0 | none | 1.06×; 1.04× | 1.02×; 1.01× |

Individual pairs ranged from 0.74× to 1.13×. The executed route was
confirmed in every pair. Maximum relative errors were `≤ 5.6e-16` for
`fp64 single` and `≤ 1.3e-9` for `auto single`. The `none` arms were
bitwise equal. Zero support and replay were preserved in all arms.
General-kernel times matched the pinned `main` control within the run
spread on both devices.

**Initial verdict.** The first screen found no measurable gain from `single`, because
escape evaluation is a small share of these calls (about 2 s on CUDA,
1.5–1.9 s on ROCm). The `none` variant is bitwise-safe and about 4–6%
faster in `fp64` on the synthetic unattenuated fixture. It has no
production consumer:

- `mc_brem_spectrum` and the D escape-cone benchmark pass the
  material's total attenuation, which is positive.
- No supported geometry produces an all-zero-path call.
- The 4π source (`_brem_source_4pi.py`) does not use the fused route.

The attenuated fixtures recorded zero `none` launches.
Raw evidence: `~/dev/pyrite-benches/1892`.

**Rerun on the #1890 and #1891 defaults.** Those changes made the cell
body cheaper, which could raise the share of time spent in escape
evaluation, so the variants were screened again on top of them. SLURM 22132
ran on the Radeon 8060S at revision `d8fb24c73`. That revision has the same
content as the merged branch. The run used
`--phase geometry --arms prod_fp64_escape prod_auto_escape`. Both arms
use the production-default trial flags. In `auto`, those are depth-32 escape
admission and prepared `slope` coefficients. Both modes also use the
`shared_each` compound kernel for h-BN. Each specialized arm was paired with
the same flags on the general kernel. There were two alternating rounds of
three warm pairs. Each row gives the median general/specialized ratio and
the pair range.

| Fixture | Route | `fp64` | `auto` |
| --- | --- | ---: | ---: |
| W 300 keV, 100 µm spectrum | single, P0 `slope` | 1.02× [0.77, 1.10] | 1.02× [1.01, 1.10] |
| W 100 keV, 10 µm band, 10–60 keV | single, P0 `slope` | 1.01× [0.93, 1.07] | 1.00× [0.91, 1.00] |
| h-BN 300 keV, 100 µm spectrum | single, `shared_each` | 1.045× [1.03, 1.06] | 1.03× [1.02, 1.04] |
| h-BN 300 keV, 100 µm band | single, `shared_each` | 1.04× [1.03, 1.04] | 1.03× [1.01, 1.05] |

Every pair ran the `single` route; none fell back to the general kernel.
Maximum relative errors were `≤ 4.9e-16` in `fp64` and `≤ 2.9e-9` in `auto`.
Zero support and replay were preserved. The h-BN gain is consistent, but
it is 3–4 ms on calls of about 75–92 ms. The tungsten calls show no
gain. No arm reached the 1.05× adoption threshold on ROCm, which the
decision required on both devices, so the matching CUDA job (22131) was
cancelled. Raw evidence: `~/dev/pyrite-benches/1892/22132`.

**Rerun after reflection reuse (#1903).** SLURM 22167 (RTX 5080) and
22168 (Radeon 8060S) reused the live ordered reflection selection in both
arms. Six alternating warm pairs per fixture and mode used frozen
trajectories. The W 300 keV spectrum saved roughly 10 ms on the RTX 5080
and 17–21 ms on the Radeon 8060S. The median speedups (FP64 / auto) were
1.038× / 1.044× and 1.052× / 1.052×, respectively. All 16 fixture/mode/device
medians favored the specialized route. The full pair ranges and numerical
checks are recorded in [#1892](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1892).

**Production route.** The post-#1903 results supported adopting the
single-layer specialization. Fused GPU spectrum and band scoring select it
from the number of escape layers, including the `shared_each` compound
route. The FP32 admission bound uses the original endpoints. Multilayer
calls and shell-pair scoring use the general kernel. The synthetic `none`
variant remains in the archived trial branch. The BremsLib marker gains
`/gpu-single-layer-escape-v1`.

## Paired-shell scoring (#1915)

The paired FP64 kernel evaluates one escape and dielectric factor for both
shells. In thick tungsten, production `auto` ran 117 paired launches in 13
batches on each GPU. The isolated share-scoring phase took 1.891 s on the
RTX 5080 and 2.442 s on the Radeon 8060S. On the Radeon it accounted for
1.33% of total reflection-selection time. Narrow HOPG ran two paired launches
and the h-BN zero-share control ran none. [Attribution jobs 22224 and 22226](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1915).

The isolated scorer probe froze two adjacent admitted shells at seed 11.
Thick W (1 MeV, 1 mm, 32 primaries) supplied 587,190 scored rows and 413
photon nodes. HOPG (30 keV, 0.5 µm, 4,096 primaries) supplied 36,511 rows and
335 nodes. Removing all attenuation reduced thick-W time by factors of
1.95 and 2.10 on CUDA and ROCm. Replacing each interpolation with one gathered
knot gave factors of 1.21 and 1.22. These nonphysical ablations bound the
opportunity. The production FP32 mask admitted 22.56% of active W cells and
56.50% of active HOPG cells. [Isolation jobs 22231 and 22232](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1915).

The physical arms tested shallow FP32 escape and B1 incident-blended node
coefficients separately. Node preparation preserved the original terminal
interval. Timings include admission or coefficient staging. Each entry is
the median baseline/candidate wall ratio with the sample range from 21
alternating warm pairs. An independent seven-pair round gave the same
thick-W verdicts. [Screening jobs 22235–22238](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1915).

| Fixture and arm | RTX 5080 | Radeon 8060S |
| --- | ---: | ---: |
| Thick W, shallow escape | 1.016× [0.904, 1.020] | 1.139× [1.131, 1.154] |
| Thick W, prepared nodes | 1.102× [1.095, 1.112] | 1.052× [1.036, 1.077] |
| HOPG, shallow escape | 1.010× [0.994, 1.033] | 1.037× [0.925, 1.346] |
| HOPG, prepared nodes | 1.028× [0.690, 1.098] | 0.956× [0.840, 1.170] |

Both shell columns preserved exact zero support, nonnegativity, and same-route
bitwise replay. The largest pointwise relative errors against independent FP64
columns were 2.10e-7 for shallow escape and 5.13e-16 for prepared nodes.
The shallow-escape arm fell short of 1.05× on CUDA. Prepared nodes cleared
the median target on thick W on both devices, with a ROCm HOPG regression in
the longer screen. The measured prepared-node gain applies to the tested
thick-W paired scorer.

The first complete-case qualification hit a 22-minute watchdog at 32
histories (jobs 22239–22240). At eight histories, the measured CXR line
band [50, 287300] eV failed the shared bandwidth audit on both devices in
fixed and adaptive runs. It could omit 2.91% of weighted line yield above
the upper edge against a 0.01% budget. These runs yielded no paired parity
verdict. The follow-up uses the same kinematic-ceiling bandwidth and
bin-mean quadrature for both arms.
[Qualification jobs 22239–22245](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1915).

A follow-up screened prepared nodes with a 400-photon-node threshold on
revision `10754a07c754`. Each result uses 21 alternating warm pairs. On the
413-node tungsten fixture each candidate sample executed nine gathers, nine
preparation launches and nine paired scoring launches. The 335-node HOPG
control executed baseline paired scoring with zero preparation launches and
bitwise matching outputs on both devices.
[Guarded screening jobs 22254 and 22257](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1915).

| Fixture | GPU | Median wall, baseline / guarded (ms) | Median paired ratio [range] |
| --- | --- | ---: | ---: |
| Thick W | RTX 5080 | 70.01 / 63.36 | 1.105 [1.088, 1.110] |
| Thick W | Radeon 8060S | 108.27 / 102.95 | 1.052 [1.040, 1.066] |
| HOPG | RTX 5080 | 9.52 / 9.52 | 0.999 [0.969, 1.040] |
| HOPG | Radeon 8060S | 12.07 / 11.98 | 0.962 [0.834, 1.201] |

Thick-W peak device pool reservations were 2165 MiB on RTX and 932 MiB on
Radeon, shared across the timed arms. Whole-process peak host RSS was
2050 MiB and 1587 MiB, respectively. Prepared columns agreed with independent
FP64 columns to within 5.13e-16 relative, with exact support and bitwise
same-route replay. A host arithmetic probe exercised exact and one-ULP
neighbors of reduced-energy knots and the electron-energy cutoff, including
terminal intervals with both incident-row tip limits. It preserved support and
matched the paired FP64 values at the tested points.

On the matched thick-W attribution workload, warm selection plus continuum
correction took 88.40 s on RTX and 187.80 s on Radeon. Applying the guarded
paired-scorer ratios to the attributed 1.891 s and 2.442 s of share scoring
estimates savings of 0.180 s and 0.121 s. At fixed variance, the corresponding
FOM gains are about 0.20% and 0.064% for those warm phases. Including
transport in the denominator reduces the estimates to 0.15% and 0.051%.
These estimates use the same baseline attribution and isolated scorer timing
on each device. A complete case also includes the final line spectrum.

Fixed-case comparisons used eight shared histories (145,496 rows) and a
412,398-node bin-mean axis from 50 to 966,200 eV. Both devices observed 39
prepared launches in 13 paired batches with matching shell selection, grid,
and component support. The largest relative incoherent line discrepancies
were 4.88e-11 on RTX and 3.47e-11 on Radeon against the 2e-10 case tolerance.
The characteristic and both continuum arrays matched exactly.
[Fixed-history jobs 22255 and 22258](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1915).

Adaptive replay used eight realized line and continuum histories on each
device. Both runs reached the history cap with statistics-limited estimates
(CXR RSE 0.176 and continuum RSE 0.449 against a target of 0.15). The baseline
and prepared replays agreed on the stopping record and shell selection.
Each device observed 39 prepared launches in 13 paired batches. The largest
relative incoherent line discrepancies were 3.58e-11 on RTX and 4.47e-11 on
Radeon. Grids, support, characteristic and both continuum arrays agreed.
[Adaptive jobs 22256 and 22259](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1915).

B12 is archived as a qualified guarded scorer trial on the tested fixture.
Production adoption is deferred given the estimated gain below 0.21% for
warm selection plus correction and the statistics-limited adaptive fixture.

## Final scoring with absorption pruning and photon-block reuse (#1939)

[Engineering screen #1939](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1939)
used main `ab690dd84` and the pinned harness `0479afd32d3d`. Jobs 22271
(RTX 5080) and 22272 (Radeon 8060S) stored one seed-11 trajectory per
fixture and device, then ran eight balanced, warmed repetitions of each arm
on that trajectory. The scored outputs included all final components. A used
production `auto`, B added public pruning at `1e-8`, C enabled scoped
continuum setup reuse, and D enabled both. Each arm retained its production
photon-block policy. An additional unpruned `fp64` score had separate timing
and dispatch records.

The columns report median paired ratios of warm whole-score wall time,
before the certificate pass. Values above 1 favor the candidate. The last
column for each device adds the separately measured certificate wall time
to the median D time on admitted continuum calls and divides the median A
time by that sum. A dash denotes continuum refusal.

| Fixture | RTX A/B | A/C | A/D | A/(D + cert.) | Radeon A/B | A/C | A/D | A/(D + cert.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W 1 MeV, 2 primaries | 0.400 | 1.037 | 0.782 | 0.280 | 0.600 | 0.998 | 1.348 | 0.361 |
| W 1 MeV, 128 primaries | 1.970 | 1.000 | 2.479 | 0.688 | 1.524 | 1.000 | 2.407 | 0.635 |
| W 100 keV, 2 primaries | 0.311 | 0.999 | 0.561 | 0.206 | 0.354 | 1.016 | 0.794 | 0.248 |
| W 100 keV, 128 primaries | 1.009 | 0.996 | 1.433 | 0.509 | 1.220 | 1.000 | 1.794 | 0.603 |
| MoSe₂, 2 primaries | 0.299 | 1.002 | 0.635 | 0.209 | 0.381 | 1.011 | 1.096 | 0.279 |
| MoSe₂, 32 primaries | 1.052 | 0.995 | 1.693 | 0.501 | 1.376 | 1.001 | 2.457 | 0.598 |
| MoS₂/Si, 2 primaries | 0.244 | 1.004 | 0.525 | 0.171 | 0.246 | 1.006 | 0.709 | 0.184 |
| MoS₂/Si, 32 primaries | 0.621 | 1.008 | 1.073 | 0.365 | 0.810 | 0.999 | 1.539 | 0.468 |
| Thin HOPG, 2 primaries | 1.007 | 0.969 | 1.018 | — | 1.008 | 1.013 | 1.000 | — |
| Thin HOPG, 4,096 primaries | 0.421 | 0.964 | 0.650 | 0.300 | 0.586 | 1.008 | 0.907 | 0.460 |
| Thin h-BN, 2 primaries | 1.006 | 1.005 | 1.059 | — | 0.993 | 1.002 | 1.002 | — |
| Thin h-BN, 1,024 primaries | 0.333 | 0.993 | 0.611 | 0.244 | 0.445 | 1.012 | 0.957 | 0.313 |

A/C and B/D matched bitwise, including the grid and selection digests.
Route, pruning and warning records matched within those pairs. C had zero
hits throughout this matrix. D reused clipping, row preparation, geometry
and coverage only on calls that pruning blocked. Small HOPG and h-BN
refused continuum pruning at the admission cell floor. The larger thin
controls were admitted and regressed. The 128-primary W 1 MeV case
discarded 62% of attempted piece-node pairs on each device. In the D
attribution replay, screening and compaction used about 1.1% of continuum
wall on RTX and 1.2% on Radeon. Coverage staging dropped from 44 to 6 ms
on RTX and from 101 to 13 ms on Radeon when reuse was added to pruning.
The raw records distinguish setup and phase timing, launches, explicit
instrumentation fences, host peak RSS and device allocator snapshots.

The depth-weighted [#1570 certificate](../../validation/radiation-physics/absorption-pruning-escape-bound.md)
covered all measured all-FP64 continuum omissions within the stated
rounding slack. The certified bound and production A-to-D errors passed
their node allowances. The largest A-to-D relative difference above the
spectral floor was `1.47e-7`, and the largest integrated absolute difference
relative to A's yield was `5.12e-10`. Support matched on all continuum
fixtures. These comparisons hold for the matched histories and axes.
They measure omission separately from transport sampling, axis quadrature,
reflection truncation, Fourier reduction and model uncertainty.

The optional two-primary MoSe₂ line request reached the 420 s fixture
cap on each device. The follow-up h-BN line controls in jobs 22273 and
22274 kept all 276 line pairs, with bitwise line spectra across arms.
Whole-score A/B ratios were 1.012 and 0.997, and A/D ratios were 0.990
and 0.995, for RTX and Radeon respectively. The line route remains
unresolved on absorbing fixtures. The thin control establishes admission
and replay behavior at zero omissions.

B is rejected as a general performance route in this screen. C is
unsupported on the unblocked production continuum workloads measured
here. D is a bounded follow-up for large absorbing fixtures if a compatible,
cheaper certificate can be demonstrated. The exact pass cost 1.05–4.02
times the corresponding production score on admitted calls. The best
combined ratio after pricing that pass was 0.688. The thick-W attribution
puts certification cost ahead of external compaction, fused early exit or
a new tile bound for this route. Exact kinematic
skipping remains a separate #1888 B8 question. No route advanced to
complete-request precision or cone-splitting qualification.

The archive under `~/runs/1939/0479afd32d3d/` on the lab cluster holds
the frozen trajectories, output arrays, ordered pairs, deployed source and
catalog/table hashes, runtime records, and profile and warning logs.
All four archives passed checksum verification. The continuum archive
manifest SHA-256 digests are
`11d74250c1ac48b8978e51de53cec1827a8015de902c81cf6d3f84a6c731acd5`
and `6f8fbc6b471a6ed83e8227f682d0c27af43e290c604aa4864cdb7c774753a828`.
The raw reports' revision field resolved the enclosing lab checkout.
The deployment stamp, source hashes, and imported module path identify
the pinned payload. The harness now bounds Git discovery at the deployment.

### Device certificate on frozen tungsten histories

The device pass in `checks/absorption_pruning_certificate_1939.py` accumulates
an [omission bound](../../validation/radiation-physics/absorption-pruning-escape-bound.md)
during final continuum scoring. The comparison below charges capture and
readback. It excludes transport and the independent unpruned monitor.

The original 16 × 16 cells at a transmission threshold of `1e-8` exceeded
the node budget at six of 3,814 nodes on both devices for 128 primaries.
At 8 × 8 the historical fixture passed, but two new CUDA tuning realizations
failed. One still exceeded the budget with exact depths. Lowering the
threshold to `1e-9` retained more contributions and passed both tuning
realizations with 8 × 8 cells. The node allowance stayed fixed.

Jobs 23852 and 23853 replayed the original seed-11 trajectories at 1 MeV
through 1 mm of W with this stricter setting. Each row reports eight paired
rounds. The ratio divides analog time by certified score time. Overhead
divides the incremental certificate cost by analog time. Both columns give
paired medians.

| Device | Primaries | Ratio | Overhead | Certified score wins |
|---|---:|---:|---:|---:|
| RTX 5080 | 128 | 2.578 | 2.96% | 8/8 |
| Radeon 8060S | 128 | 2.360 | 6.22% | 8/8 |
| RTX 5080 | 2 | 0.506 | 56.73% | 0/8 |
| Radeon 8060S | 2 | 1.119 | 25.22% | 8/8 |

All four cases passed containment, numerical allowances and bitwise
retained-score parity. Both small cases exceeded the 25% overhead gate.
The lab archive `~/runs/1939/6431ba302264/` holds the matched inputs'
digests, outputs and timings. The other material controls used `1e-8`
on `64c08089db59` and cannot qualify the stricter setting.

For a request that needs an unpruned monitor on the same grid, the analog
score can supply the final spectrum directly. The paired qualification
worker pays for that score plus a second certified score. A score-only
ratio therefore cannot establish a reduction in time to reliable precision.

## Earlier continuum screens (#1888)

| Arm | Measured disposition |
| --- | --- |
| B4, 256-row shallow-attenuation mask | Rejected. Warm scorer medians improved 0.6–1.8% across W and h-BN spectrum and band. The 1e-5 cell bound, exact support, and bitwise replay held. Jobs 22170/22171. [B4 evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1906). |
| B5, cheaper deep escape evaluation | Rejected. The large-depth cutoff measured 0.990–1.011× on CUDA and 0.979–0.998× on ROCm. The small-depth polynomial measured 0.950× on CUDA and 1.025× on ROCm on thick W. Both passed the numerical gates. [B5 evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1913). |
| B6, width-two photon grouping | Rejected. The carried bracket hint recovered about 1% within the two-photon route. The hinted route scored at 0.998× on CUDA and 0.993× on ROCm against production, with exact support and bitwise same-route replay. [B6 evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1914). |
| B7, prefix-sum band integration | Deferred. The production band score has row-dependent escape and may have row-dependent dielectric suppression. The angle-integrated source also uses row-specific quadrature nodes. [B7 source audit](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1888). |
| B11, generic photon-block reuse | Unsupported on the measured production calls. They were unblocked and returned zero cache hits. The combined pruning and reuse arm stays conditional on a cheaper compatible certificate. Ordered reflection reuse shipped separately. [B11 evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1939). |

## Mixed dielectric and compound preparation (#1888)

The standalone B9 trial compared guarded FP32 dielectric arithmetic with
matched production-auto flags on a 300 keV, 100 µm tungsten spectrum.
ROCm job 22293 pinned revision `16743e5195ce` and froze 128 histories
with seed 42 (700,274 rows and 3,332 photon nodes). Across seven alternating
warm, uninstrumented pairs, median scoring wall was 1.348 s for the control
and 1.332 s for B9. The median paired ratio was 1.012× [1.001×, 1.119×].
All 11 scoring tiles executed B9. Exact zero support and bitwise replay
passed. The largest pointwise relative difference against the all-FP64
anchor was 7.23e-8. The Radeon run recorded 2.15 GiB peak
process RSS and a 15.86 GiB post-score CuPy pool reservation.

The earlier instrumented run reported 1.0275× in the fused kernel and
1.0264× in the fused scoring phase on the same workload. Depth admission
covered 9,871 of 36,652 tile–photon mask entries. The FP32 dielectric usage
fraction per cell remains unmeasured. The uninstrumented median fell below the
campaign's 1.05× gate.

CUDA job 22324 repeated the same pinned comparison on the RTX 5080. The
median paired scorer ratio was 0.999× [0.985×, 1.058×] over seven uninstrumented
pairs, with median wall times of 1.442 s for the control and 1.428 s for the
candidate. All 11 tiles ran B9. Zero support and same-route replay matched, and
the largest pointwise error against the all-FP64 control was 7.65e-8. A separate
three-pair attribution pass measured 0.987× for the fused kernel and 0.988× for
the fused scoring phase. Both devices fell below the warm scorer gate. The
standalone B9 trial is archived. [B9 workload and evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1943).

The prior compound screens reported fused-kernel ratios of 0.9673× for
coefficient preparation alone on both h-BN and MoS₂, and 0.9990× and 0.9771×
respectively with B9 added. The two combinations were each compared with a
control. Dividing those ratios gives an indirect estimate of B9's contribution.
The reported screens support rejecting the tested compound preparation,
alone or combined with B9. The exact interval lookup proposal remains open.
[Campaign dispositions](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1888).

## Exact kinematic row-group skipping (#1942)

ROCm job 22295 screened an exact skip inside the spectrum loop on pinned
revision `54051d6dc22f`. The scorer computed a maximum scoring energy per
group of 128 rows and bypassed the group when the photon energy exceeded
that maximum. Retained rows kept their original reduction positions.
The GPU endpoint tests covered equality, one-ULP neighbors, a partial final
group and one- and three-part reductions.

Each fixture used seven alternating warm pairs on shared frozen trajectories
with seed 42. Matched scorer calls used cutoff replay for reflection setup.

| Tungsten fixture | Rows × photon nodes | Median paired wall ratio [range] |
| --- | ---: | ---: |
| 1 MeV, 1 mm, ≥750 keV | 591,424 × 117 | 1.002× [0.844×, 1.010×] |
| 1 MeV, 1 mm, broad | 591,424 × 3,814 | 0.999× [0.995×, 1.074×] |
| 300 keV, 100 µm, broad | 353,595 × 3,332 | 0.999× [0.900×, 1.003×] |

All compared spectra matched bitwise and all candidate tiles executed the
skip. An independent device-event replay of the upper grid measured
1.157× in the fused kernel (3.57 to 3.08 ms median) and 1.019× in the fused
scoring phase (19.85 to 19.43 ms). In the control, the median angular gather
and coefficient preparation each took about 6.6 ms. The warm scorer medians
fell below 1.05×. CUDA job 22341 repeated the fixture matrix and confirmed
both device endpoint tests and bitwise output parity in all pairs. CUDA
median paired scorer ratios were 0.998× [0.752×, 1.063×] for the upper grid,
0.998× [0.992×, 1.055×] for broad 1 MeV W, and 0.996× [0.924×, 1.005×]
for broad 300 keV W. CUDA event attribution on the upper grid measured
1.144× in the fused kernel and 1.065× in the fused scoring phase.

The in-loop skip is archived on both devices. A future screening pass can
price exact exclusion before angular gather and coefficient staging. Absorption
pruning and its certificate remain a separate qualification. [B8 evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1942).

## Exact reduced-energy bucket lookup (#1945)

The P0 spectrum trial staged a 256-byte table from the actual nominal FP64
knots. It used the reference bracket at each bucket's left edge and one exact
comparison with the next knot. Grids with more than one interior knot in a
bucket kept the binary search. Device tests checked knot and bucket neighbors,
the exact kinematic endpoint, unsupported-grid fallback, and split reductions.

Jobs 22323 (RTX 5080) and 22326 (Radeon 8060S) pinned `681b4efb3548`.
Both arms used the same frozen histories, live reflection-selection reuse,
and production auto launch geometry. Each row shows seven alternating
uninstrumented pairs. All candidate tiles used the lookup and all spectrum
comparisons and replay checks matched bitwise.

| W spectrum | Rows × photon nodes | CUDA median ratio [range] | ROCm median ratio [range] |
| --- | ---: | ---: | ---: |
| 300 keV, 100 µm | 700,274 × 3,332 | 1.016× [1.004×, 1.028×] | 0.994× [0.992×, 0.997×] |
| 1 MeV, 1 mm | 232,693 × 3,814 | 1.025× [1.006×, 1.031×] | 0.997× [0.992×, 1.017×] |

The lookup missed the 1.05× gate on both devices. A separate CUDA event pass
on 300 keV W measured 1.020× in the fused kernel and 1.015× for its enclosing
phase. The matching ROCm pass measured 0.994× in both. [B14 qualification and disposition](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1945).

## Shared legacy FP32 bracket search (#1944)

Jobs 22340 (CUDA) and 22339 (ROCm) pinned `cd0220854dd7` for seven alternating
warm pairs within each legacy CuPy spectrum and band route. Both arms
used the same frozen tungsten histories and live reflection-selection reuse.
The band integrated 10–60 keV. The candidate shared the reduced-energy
bracket across the two incident rows and retained both terminal fractions.

| W fixture and estimator | CUDA median ratio [range] | ROCm median ratio [range] |
| --- | ---: | ---: |
| 300 keV, 100 µm spectrum | 1.003× [0.949×, 1.043×] | 0.989× [0.969×, 1.152×] |
| 300 keV, 100 µm band | 0.992× [0.912×, 1.073×] | 1.003× [0.974×, 1.031×] |
| 100 keV, 10 µm spectrum | 1.000× [0.877×, 1.160×] | 1.018× [0.995×, 1.188×] |
| 100 keV, 10 µm band | 0.954× [0.829×, 1.049×] | 1.002× [0.983×, 1.221×] |

All 12 focused tests passed on each device. Spectrum counts were one photon
node per block on CUDA and 16 on ROCm. Both spectrum routes and ROCm's
ordered band kept exact score bits. CUDA's atomic band kept exact support
and per-primary moments, with maximum relative inter-arm drift of
1.67e-15. The candidate missed the timing gate on both devices. The trial
commit reached main before qualification finished. The rollback restores the
two-search production kernels. [B10 evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1944).

## Combined measurements of the landed routes (#1888)

Jobs 22347 (CUDA) and 22348 (ROCm) pinned main `00f2ff520f8f`. They compared
production auto with B0 scorer settings on the same source and frozen rows.
Both sides used live ordered reflection reuse. The B0 control retained the
tile-wide FP32 depth guard and used unprepared incident rows, per-element
scoring and general escape. Each measurement is seven alternating warm pairs
at 300 keV, 100 µm and seed 42. W used 32 histories and 181,717 rows, and h-BN
used 64 histories and 42,886 rows. Both bands covered 10–60 keV.

| Fixture and estimator | CUDA median ratio [range] | ROCm median ratio [range] |
| --- | ---: | ---: |
| W spectrum | 1.103× [1.076×, 1.131×] | 1.111× [1.105×, 1.114×] |
| W band | 1.043× [1.008×, 1.104×] | 1.047× [1.037×, 1.137×] |
| h-BN spectrum | 1.412× [1.262×, 1.461×] | 1.461× [1.449×, 1.470×] |
| h-BN band | 1.050× [0.794×, 1.264×] | 1.115× [0.846×, 1.176×] |

Same-route replay was bitwise and exact zero support held across both routes.
The maximum relative output difference was 2.80e-9 against B0 auto and
7.71e-8 against the independent all-FP64 control. Band results retain the
observed timing spread. These ratios cover continuum scoring.

Complete-case jobs 22349 and 22350 used 100 keV W, a 10 µm foil, seed 42 and
the same kinematic-ceiling line grid. At fixed N = 16, both routes scored the
same 27,661 frozen rows. The adaptive comparisons realized 16 CXR and 16
continuum histories in both arms and stopped at the cap. CXR RSE was 0.164
and continuum RSE was 0.119 on both devices against a target of 0.15.
The reflection selections, axes and support matched. The largest relative
differences across the fixed and capped adaptive cases were 2.63e-12 in
incoherent line intensity and 3.26e-9 in the continuum. The characteristic
component had zero reported error. [Combined campaign evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1888).

## CUDA source-band launch layout (#2055)

Nsight Compute job 22918 profiled main `5d1aaa333143` on an RTX 5080
after the B13 shuffle reduction. The replay used 65,536 rows from #1997.
Each production sample was the fifth qualifying full 256-thread launch
of a warm, continuous point-cone request at 3 MeV and seed 107.

| Launch | CTAs | Waves/SM | Achieved occupancy | Kernel duration | Barrier cycles/issue | Long-scoreboard cycles/issue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay, 16/16 nodes and 32 lanes | 131,072 | 65.02 | 45.85% | 114.94 µs | 0.03 | 10.22 |
| Replay, 464 nodes and 256 lanes | 65,536 | 156.04 | 77.72% | 478.34 µs | 1.43 | 9.82 |
| W 100 µm, 64/32/464 nodes and 256 lanes | 196,608 | 468.11 | 75.35% | 964.22 µs | 9.82 | 6.45 |
| Si 1 mm, 464-node pass and 256 lanes | 65,536 | 156.04 | 77.80% | 479.33 µs | 1.43 | 9.77 |

All four launches used 48 registers per thread. The 32-thread launch
was capped at 24 blocks/SM, or 50% theoretical occupancy. Registers capped
the 256-thread launches at five blocks/SM, or 83.33% theoretical occupancy.
The W launch spent 39.8% of issue intervals waiting at barriers. About
28% of sampled W long-scoreboard stalls were at the first use of the
fetched incident energy. Other hot sites consumed BremsLib table loads.
W achieved 1.21% of peak DRAM throughput. Supplemental job 22945
measured mean CTA residency from summed active CTA cycles divided by
the number of launched CTAs. At full tile size, mean residency was
1.60 µs for the short Si pass, 2.95 µs for the wide Si pass and 1.94 µs
for W. A nominal final wave represents less than 0.7% of the wave count
of either full 256-thread production launch. In the single-wave W
replay, the profiled kernel took 6.11 µs at 420 CTAs and 10.11 µs at
423 CTAs. A short tail therefore has a much lower CTA rate than the
full tile. Reusing the row setup and reducing redundant CTAs helped W,
where the existing layout uses 256 lanes for all three bands.

Job 22920 screened 14 layouts, including both production shapes, with
12 alternating pairs of ten calls. Sixteen additional tail cases checked
row counts around the eight-row packing boundary and at the full-tile
boundary. All candidates reproduced the FP32 row-band sums bitwise.
On W, the all-bands CTA ran 1.470× [1.470, 1.473] as fast as main and the
40-register cap ran 1.149× [1.148, 1.152] as fast. On Si, grouping the
split bands into the full CTA ran at 0.940× [0.911, 0.983]. The
short-row packing and register cap both had median Si ratios within
0.2% of 1.0.

The W and Si Geant4 point-cone requests used 42,951 and 23,314 histories,
respectively, with seed 107 and a 1,000,000-row chunk. In eight alternating
warm pairs per scene (job 22922), the register-cap trial gave paired
scoring ratios of 1.109× [1.102, 1.114] on W and 0.995× [0.911, 1.078]
on Si. The restricted all-bands prototype gave 1.323× [1.313, 1.328]
on W and 1.003× [0.975, 1.050] on Si. The restriction retained the split
on Si, where the first band fits in a warp. Short-row packing is
archived for these workloads. The register-cap trial is archived in
favor of the larger measured gain from the layout change.

The qualified implementation uses one 256-thread CTA per row for
eligible multi-band layouts whose first band exceeds 32 nodes. Each
band retains its 256-lane node stride and halving tree. On the replayed
W tile the integrated scorer ran 1.459× [1.457, 1.466] as fast as main.
Job 22979 compared the integrated checkpoint `e1358d84e26d` with main
over eight alternating warm pairs per scene. Spreads are the minimum
and maximum observed across the paired requests.

| Scene | Warm scoring, main → integrated median [range] | Paired scoring ratio [range] | Warm request, main → integrated median | Paired request ratio [range] |
| --- | --- | --- | --- | --- |
| W 3 MeV / 100 µm | 5.453 [5.420, 5.470] → 4.141 [4.123, 4.153] s | 1.317× [1.312, 1.327] | 7.890 → 6.577 s | 1.201× [1.183, 1.205] |
| Si 3 MeV / 1 mm | 1.475 [1.457, 1.561] → 1.503 [1.455, 1.525] s | 0.992× [0.959, 1.070] | 2.552 → 2.591 s | 0.994× [0.971, 1.059] |

Every W request used the all-bands route for all 5,369 scorer calls and
won all eight scoring pairs. Si retained 1,933 split and eight standard
calls per request with four scoring wins in eight pairs. The tile and
tail checks matched pre-grouping FP32 row sums bitwise. Full-request
non-cone arrays matched byte for byte. The largest full-request cone
difference was 6.11e-16 relative with FP64 atomic grouping. The 119
focused CUDA tests passed, including the ordered grouping checks.
[Issue and evidence index](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2055).

## HIP source-band route (#2054)

Before #2054, ROCm scored each continuous source band in its own fallback
launch. That launch did two linear `k/T` scans per cell and used the full
256-lane halving tree. ROCm now uses the packed FP32 source-band route
from #2040 and #2055, with the shared bracket and the narrow and
all-bands layouts. It keeps the barrier reduction tree and adds the exact
256-bucket bracket lookup (B14). That lookup is HIP only, because it
missed the gate on CUDA (#1888, job 22908). Every route keeps each band's
node stride and halving order, and ROCm groups primaries in row order. The
default output bits are therefore unchanged.

Job 23662 (Radeon 8060S, `bfcbfed59cf0`, warp size 32) passed the focused
ROCm tests, including the packed-versus-per-band and route checks. It
replayed the #1997 tile in 13 band layouts, with 12 alternating pairs of
ten calls. Every arm matched the fallback row sums bitwise and won every
pair. Paired median speedups over the fallback were 1.04–2.36× for the
shared bracket with barrier tree (B10), 1.15–2.43× with the lookup added,
and 1.07–2.35× with the wave32 shuffle tail (B13).

Job 23676 ran the Geant4 point-cone requests from #2055: continuous source
scoring at 3 MeV, seed 107 and a 1,000,000-row chunk, with 7 rotating warm
rounds of all four arms. Each request asserted its route: main used only
per-band fallback launches, and every candidate used only packed launches.
Every score array in every candidate request matched main byte for byte.
Ratios are main over the candidate, with ranges over the paired requests.

| Scene | Main scoring | B10 | B10 + lookup | B10 + B13 | Lookup over B10 | B13 over B10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W 3 MeV / 100 µm, 42,951 histories | 60.17 s | 2.582× [2.572, 2.591] | 2.765× [2.758, 2.780] | 2.606× [2.596, 2.627] | 1.073× [1.068, 1.075] | 1.010× [1.008, 1.017] |
| Si 3 MeV / 1 mm, 23,314 histories | 22.15 s | 3.151× [3.113, 3.180] | 3.403× [3.383, 3.483] | 3.218× [3.153, 3.251] | 1.088× [1.064, 1.102] | 1.022× [1.011, 1.033] |

With the lookup, warm request wall time improved 2.217× on W
(69.75 → 31.46 s) and 2.557× on Si (25.74 → 10.03 s). W used the
all-bands route for all 5,371 calls. Si used 1,933 split and 8 standard
calls per request. Peak host RSS was 1.99 GiB on W and 1.14 GiB on Si.
The device-wide peak was 21.1 GiB on W and 17.1 GiB on Si; the Radeon
shares this memory with the host. B10 and the lookup each cleared the
1.05× gate on both scenes and were adopted. The shuffle tail compiled and
was bitwise on wave32, but it gained only 1.0–2.2% over B10 and is
archived. The lookup cache is keyed by staged-grid identity and holds at
most eight entries. A case scope stages each grid once per case; a caller
without one restages it, and rebuilds the lookup, on every scorer call.
[Issue and evidence index](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2054).
