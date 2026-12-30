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

**Keep pruning opt-in.** For 1 MeV electrons incident on 1 mm of W,
the fastest candidate keeps the scalar monitor unpruned and scores the
final continuum once. With segments on the GPU, the
[initial repeats](#request-times-with-a-fixed-layout) saved 15–17%
per total-band request and 27–31% per L-band request. In the
[math-mode comparison](#complete-requests-with-both-math-modes)
all arms reused GPU prefixes after an early stop. Certified pruning
with setup reuse saved 16–20% and 26–31% respectively in reproducible mode.
A full-spectrum monitor already returns the spectrum. Paying for a
[second score](#which-part-of-the-request-can-pruning-replace) lost on
both devices. No measured L-band request reached the target precision.
These timings cannot establish a gain in time to reliable precision.
Keep [reproducible math](#does-fast-math-help-on-the-tungsten-grid)
for this study. Neither GPU could use the fast continuum interpolator.

### Four-way screen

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
digests, outputs and timings.

### Does the tighter threshold transfer to other targets?

The other ten seed-11 controls first ran at `1e-8` on `64c08089db59`.
Jobs 26130 (RTX 5080) and 26129 (Radeon 8060S) replayed those inputs
at `1e-9`, with 8 × 8 cells and the standard 512-node blocks. Neither
device used the slices fitted to 1 MeV W. **Keep the larger 100 keV W
and MoSe₂ cases as candidates on both devices.** The MoS₂/Si stack
passed only on Radeon. Reject this route for the small and thin cases.

Each row compares the final continuum on one frozen transport.
The five scores are auto (A), full FP64 (F), pruned FP64 with setup
reuse (N), N plus the certificate (P), and P with reuse of certificate
inputs (C). A warmup in that order precedes eight rounds, the first
four cyclic orders each followed by its reverse. The clock includes
setup, synchronization and certificate readback. The independent
depth-weighted sum and the numerical audit are outside the clock.

A is the median auto time in ms. The next columns give paired medians
of $1-t_C/t_A$ (saving), $(t_C-t_N)/t_A$ (cost) and $1-t_C/t_P$
(cache alone, with wins against P). Passing requires at least 5%
saving, seven wins against A and at most 25% cost. Every positive
saving won all eight pairs against A and passed the cost gate. Every
negative saving lost all eight. Refused cases produced no certificate.

| Target, primaries | RTX A | Saving | Cost | Cache | Radeon A | Saving | Cost | Cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W 100 keV, 2 | 10.6 | −208.36% | 8.19% | 2.22% (4/8) | 12.2 | −62.73% | 28.89% | 6.54% (8/8) |
| W 100 keV, 128 | 119.8 | 16.24% | 10.07% | 5.81% (4/8) | 201.2 | 31.19% | 4.84% | 2.07% (8/8) |
| MoSe₂, 2 | 25.3 | −110.53% | 50.69% | 25.41% (6/8) | 34.6 | −16.23% | 29.53% | 5.23% (8/8) |
| MoSe₂, 32 | 186.7 | 25.78% | 13.23% | 1.83% (4/8) | 309.0 | 44.40% | 9.62% | 3.50% (8/8) |
| MoS₂/Si, 2 | 39.5 | −195.16% | 58.13% | 7.08% (5/8) | 37.0 | −66.13% | 26.89% | 7.09% (8/8) |
| MoS₂/Si, 32 | 192.4 | −11.33% | 14.44% | 9.91% (7/8) | 304.9 | 23.96% | 8.12% | 3.64% (8/8) |
| HOPG, 2 | — | refused | — | — | — | refused | — | — |
| HOPG, 4,096 | 34.5 | −101.61% | 14.87% | 19.71% (8/8) | 55.1 | −66.67% | 9.41% | 1.12% (8/8) |
| h-BN, 2 | — | refused | — | — | — | refused | — | — |
| h-BN, 1,024 | 30.3 | −121.74% | 30.93% | 12.84% (6/8) | 46.1 | −43.14% | 21.90% | 3.36% (8/8) |

N, P and C returned bitwise identical retained scores on admitted inputs.
The larger stack dropped 56.16% of piece–photon pairs on both devices
yet the time savings differed in sign. W and MoSe₂ dropped 54.64% and
65.52% at their larger sizes. The two larger thin targets dropped only
15.54% and 27.84%. The fraction dropped alone cannot select a fast route.

Every admitted input passed the independent depth check and the
integrated, edge-window and upper-quintile allowances. The certificate
consumed at most 3.64% of the node allowance. Differences against auto
consumed at most 13.76% of the separate empirical allowance. Refused calls returned
the unpruned FP64 spectrum. This screen does not extend the single-layer
W reduction proof to other materials or to layered scoring. The QLMC
archives are in `~/runs/1939/aacb9aacbd39/controls/` and retain the
earlier 23844/23845 input records.

### Which part of the request can pruning replace?

The distinction is whether a monitor has already scored every photon
node. On the 1 MeV, 1 mm W fixture, providing that full spectrum and then
computing a second, certified one increased elapsed time in every measured
pair. With a fixed history count and **one** final score, pruning reduced
elapsed time in every pair. The two comparisons used the same eight
128-primary tuning populations, including both extremes of the W L window.
Each had a separate warmup. The times below include setup, transport,
scoring, writing and checked readback of six bands. Each percentage is
the median of the paired changes from the corresponding production `auto`
baseline. Positive values indicate more time.

| Device | Full plus certified | Single certified | Single-score medians in seconds (auto / unpruned FP64 / certified FP64) |
|---|---:|---:|---:|
| RTX 5080 | +17.76% | −15.74% | 4.113 / 4.509 / 3.451 |
| Radeon 8060S | +22.82% | −16.81% | 5.603 / 6.215 / 4.633 |

QLMC jobs 24105 and 24106 recorded the two-score route. Jobs 24109 and
24108 recorded the single-score route with the stricter threshold and
8 × 8 cells. For each device, the separate term audits (24247 and 24264)
checked 30,512 unpruned FP64 nodes against the
[conditional reduction interval](../../validation/radiation-physics/absorption-pruning-escape-bound.md#device-resident-audit-certificate-1939).
The largest radius used 27.09% of the allowed error. The comparison with
`auto` used observed differences, reaching 9.11% of its node gate. The
scripts and outputs are under `~/runs/1939/1df97ed5a3d3/` on QLMC.
{source}`checks/absorption_pruning_intervals_1939.py` replays the
`single` and `terms` archives with `--single-fp64` and `--terms`.
These calibration samples cannot establish coverage or a stopping-time gain.

### Adaptive requests with a scalar monitor

A per-primary BremsLib band integral leaves the final spectrum to be
scored. The experiment holds the production `auto` monitor fixed and
changes only the final score. The independent FP64 control checks the
certificate outside the candidate clock. The candidate pays for the
conditional interval and any refused certificate triggers an unpruned
FP64 score on the same prefix, charged in full.

The seed-11 calibration used 2,311,487 segments, split into 2,311,600
affine escape pieces. After the original screen, 2,612,355,602
piece–photon pairs remained inside the incident-energy support. The
eleven-block trial reduced that count by 15.0%, while staging 29.9% more
rows over the sweep. Simply using 256-node blocks reduced the count by
8.1% and increased row staging by 60.4%. The sweep cache can also retain
original piece inputs and element-specific brackets. Each block recomputes
its own attenuation minimum, mask, histogram and bound.

To reproduce the eleven slices, use QLMC CPU jobs 26084 and 26085 under
`~/runs/1939/b9c57c904229/census/`. The first extracts the grid, attenuation,
incident energies and minimum path lengths from the frozen histories. The
second prices candidate slices of $w\le512$ nodes. Slice boundaries fall
on multiples of 16, except for the end of the grid at 3,814. If the screen
keeps $R$ pieces and $U$ pairs from those pieces satisfy $E_\gamma\le T$,
where $T$ is incident kinetic energy, the trial cost is
$U+0.07(wR-U)+12R$. These weights penalize out-of-support cells and row
staging. They are heuristic, in units of one in-support pair. Dynamic
programming minimizes the sum over eleven contiguous slices. The exclusive
ends are 512, 1024, 1536, 2048, 2336, 2480, 2608, 2752, 2864, 3312 and 3814.

To check the fit without running transport, set `runs` to a local copy
of the QLMC archive root `~/runs/1939/` and run

```bash
pixi run --locked python -m checks.absorption_pruning_layout_1939 \
  "$runs/b9c57c904229/census/cpu-26084/population.npz" \
  "$runs/a8d54bf55d57/adaptive/cuda-26092" \
  "$runs/a8d54bf55d57/adaptive/rocm-26093"
```

The CPU check sorts the minimum path lengths once. For each distinct
attenuation minimum, it finds the last retained piece using the same
rounded depth comparison as the scorer. As the minimum decreases,
newly retained pieces enter a histogram of incident-energy limits.
Prefix sums then give $U$ for each of 7,152 allowed slices. Integer
costs in hundredths of a work unit reproduce the eleven cuts. All
684 slice counts matched the GPU records across both devices,
including warmups. The check breaks equal-cost ties by the earliest
cut. Only the unused nine-slice fit differed from the original search.
Rounding had separated two layouts with identical work by one unit
in the last place.

Job 26091 priced two further cuts on the same population. On the fitted
layout, removing pieces unable to emit even the first photon in their
slice would reduce staged rows from 10,305,025 to 9,349,960. It leaves
the in-support count unchanged and saves 1.65% in the work model.
Taking the minimum attenuation only over photons each piece can emit
removes 0.041% of in-support pairs and saves a further 0.069% in that
model. With the original slices the corresponding figures are 0.102%
and 0.132%. Neither justifies a per-piece search here.

Even testing every photon separately at the same transmission threshold
would leave 1,982,449,554 in-support pairs, 10.71% fewer than the eleven
slices. The offline check reproduced the counts with the scorer's rounded
depth comparison, grouping pieces by their last eligible node. These
estimates exclude the extra tests and predict no particular wall time.

{source}`checks/absorption_pruning_requests_1939.py` tests both changes
separately and together on the frozen input. In the layout archive,
`P` already reuses the scorer setup. `C` also caches certificate inputs,
`L` changes only the slice ends and `B` combines those changes. All
four use FP64 with a `1e-9` transmission threshold and 8 × 8 cells.
After warming up auto, unpruned FP64, P, C, L and B in that order,
the worker ran PCBL, CLPB, LBCP and BPLC twice.
An alternative must pass the numerical checks, save at least 5% in
paired median score time and win at least seven of eight pairs against
the eight-block certified scorer. Each device freezes its fastest
qualifying choice before any adaptive runs. The calibration clock
excludes transport and file I/O.

The adaptive runs use independent ordinary IID streams for the total
(100 eV–1 MeV) and L (8.21–12.21 keV) windows, with unit weight per
original primary. The three arms in a triplet share the same stream.
`A` uses production `auto`, `F` uses unpruned FP64 and `P` uses the
variant selected on that device.
Both requests target 5% relative standard error with 128–512 primaries
and the default decision schedule. The monitor checks one band at a
time. Its stop rule uses effective sample size, largest history share
and stability, and bypasses the variance-of-variance guard. Reaching
this stop does not qualify joint coverage of the six output bands.

In the original runs a GPU transport chunk could fill the cap before
an early stop triggered a second transport of the realized prefix.
The timer included both passes, the unchanged scalar monitor, final
scoring, checked output and six band integrals. The workers hashed
the transport arrays for verification outside this clock.
{source}`checks/absorption_pruning_adaptive_1939.py` replays each stop from
the unpruned per-primary scores and checks arm identity and output.
All eight measured triplets per window count, including requests that
exhaust the history budget without meeting the monitor target.
The same 5% and seven-win timing gate now compares the chosen route
with production `auto`.

#### What the cache and the eleven slices saved

Both devices chose the combined layout on the 128-primary calibration
input. The timing gate applied only to the first two rows below. The
remaining rows come from a separate replay of the initial adaptive
prefixes, with no further tuning. Each cell gives the median saving
in eight paired final scores against the eight-block certified scorer.
Wins count faster scores. The times include setup, scoring,
certificate readback, the live numerical gate and any fallback.
Transport, file I/O and offline audits are separate.

| Device and input | Certificate cache only | Eleven slices only | Both | Wins for both |
|---|---:|---:|---:|---:|
| RTX 5080, calibration | 1.05% | 2.27% | 6.16% | 7/8 |
| Radeon 8060S, calibration | 4.76% | 1.18% | 7.93% | 8/8 |
| RTX 5080, total | 3.11% | 4.79% | 8.49% | 6/8 |
| RTX 5080, L | 2.42% | 4.02% | 7.42% | 8/8 |
| Radeon 8060S, total | 5.00% | 1.17% | 8.41% | 8/8 |
| Radeon 8060S, L | 4.88% | 1.31% | 8.11% | 7/8 |

The one-time CPU jobs took 219 s to extract the population and 6 s
to price the layouts. Slurm elapsed times include environment setup.
The six GPU warmup scores took 33.47 s on RTX and 41.54 s on Radeon.
Including the 32 measured scores, calibration took 61.04 s and
92.08 s respectively.

In the RTX total replay, the combined layout lost one pair by 86.91%.
Its aggregate cost was 27.10 s against 26.01 s despite the positive
paired median. All variants passed the numerical checks. Caching
preserved spectral bits within each layout.
On the calibration input, repeated atomic sums varied by less than
$10^{-15}$ of the peak certificate.

#### Request times with a fixed layout

**Two configurations passed on both offset groups.** Keep the
single certified final score as an opt-in candidate with segments
on the GPU, using automatic resources on Radeon or `throughput`
on RTX. Radeon saved 14.85–15.65% on total and 26.90–27.17% on L,
winning all 32 pairs. RTX saved 15.90–16.71% on total and 30.75–31.01%
on L, winning 31 pairs. With default resources on RTX, one warmup
failed. Neither RTX host window passed initially. Only total passed
the RTX host repeat.

All runs used seed 19396301. The first group used offsets 0–8 for
total and 10–18 for L. The second used 30–38 and 40–48. Both kept
the layout frozen. Jobs from 26118 onward used revised outward
rounding. Only the first offset per window was a warmup. All eight
remaining triplets count. Each group had to meet the gate independently.

Radeon's Slurm limit fell to 6,000 MiB before the host repeat. In
26119 the first auto warmup streamed instead of retaining segments.
Replaying it in 26120 required 2.94 GB of additional
host allocation with 2.41 GB available. The runner switched to
streaming, which cannot supply the retained input for this comparison.
Disabling the pinned pool, changing the host allocator threshold and
collecting garbage each left this refusal in place (26121–26123).
Switching to GPU segments after the host trials in 26120 and 26121
also led to streaming. A fresh process using GPU segments first in
26123 retained both warmups. No timed pairs came from these diagnostics.

All runs with GPU segments requested `keep_segments_on_device=True`
for **all three arms**. With default resources, the workers attempted
the 30/40 offset group first, then the 0/10 group. The RTX
`throughput` trials ran in the reverse order.
Host admission checks still applied. The worker verified the CuPy
segment-length array after each request and copied arrays for hashing
outside the timer. These runs do not establish zero-copy execution.

The offset column identifies the warmup. A/F/P gives median request
times in seconds. Savings and wins compare certified P with auto A.
Paired savings are the median of $1-t_P/t_A$. Aggregate savings are
$1-\sum t_P/\sum t_A$ over the same eight pairs. The last column
uses paired savings for the final score alone.

| Device and job | Segments | Offset | Window | A / F / P (s) | Paired | Wins | Aggregate | Final |
|---|---|---:|---|---:|---:|---:|---:|---:|
| RTX 26092 | Host | 0 | total | 80.879 / 78.436 / 77.747 | 4.91% | 6/8 | 4.44% | 44.66% |
| RTX 26092 | Host | 10 | L | 54.978 / 59.490 / 60.203 | 2.48% | 6/8 | −2.80% | 45.37% |
| RTX 26118 | Host | 30 | total | 47.114 / 47.483 / 37.952 | 13.51% | 7/8 | 15.37% | 45.27% |
| RTX 26118 | Host | 40 | L | 59.193 / 61.181 / 57.771 | 8.54% | 6/8 | 4.16% | 45.81% |
| RTX 26125 | GPU | 30 | total | 16.619 / 17.929 / 13.880 | 16.43% | 8/8 | 16.14% | 47.45% |
| RTX 26125 | GPU | 40 | L | 9.718 / 11.193 / 6.705 | 30.96% | 8/8 | 30.72% | 47.72% |
| RTX 26139 | GPU, throughput | 0 | total | 16.250 / 17.470 / 13.593 | 16.71% | 8/8 | 16.43% | 48.60% |
| RTX 26139 | GPU, throughput | 10 | L | 9.649 / 11.131 / 6.648 | 30.75% | 8/8 | 30.80% | 47.87% |
| RTX 26140 | GPU, throughput | 30 | total | 16.714 / 17.994 / 13.919 | 15.90% | 7/8 | 13.52% | 47.93% |
| RTX 26140 | GPU, throughput | 40 | L | 9.757 / 11.203 / 6.676 | 31.01% | 8/8 | 30.98% | 48.27% |
| Radeon 26093 | Host | 0 | total | 27.838 / 30.185 / 23.921 | 12.99% | 8/8 | 13.21% | 41.40% |
| Radeon 26093 | Host | 10 | L | 18.141 / 20.481 / 13.614 | 24.26% | 8/8 | 24.14% | 41.19% |
| Radeon 26127 | GPU | 0 | total | 25.896 / 27.900 / 22.040 | 15.65% | 8/8 | 15.12% | 41.12% |
| Radeon 26127 | GPU | 10 | L | 16.271 / 18.570 / 11.754 | 27.17% | 8/8 | 27.31% | 40.82% |
| Radeon 26124 | GPU | 30 | total | 26.815 / 29.018 / 22.727 | 14.85% | 8/8 | 14.91% | 41.07% |
| Radeon 26124 | GPU | 40 | L | 16.314 / 18.788 / 11.877 | 26.90% | 8/8 | 27.19% | 41.24% |

The warmup used AFP. The measured order was APF, PFA, FAP, PAF,
AFP, FPA, APF, PFA. A preceded P four times and followed it four
times. For the two configurations that passed both groups, we
also split each window by that order. The smallest median saving
among these four-pair subsets was 14.13% for total and 26.48% for L.
Leaving out one pair at a time gave minima of 14.69% and 26.46%.
These checks describe sensitivity to order and individual pairs.
Only the eight-pair comparison determined the decision.

The RTX final score saved 44.66–45.81% on the host runs. That saving
did not reliably reduce the request time. For L at offset 15, for
example, transport and monitoring took 31.07 s for A and 63.45 s for P.
On the second set of inputs, the host worker accumulated 1,135 s of
system CPU time in 1,243 s of wall time before final scoring over all
24 measured L requests. With GPU segments, the corresponding totals
were 6 s and 82 s. These jobs ran separately. Their difference cannot
isolate a memory-transfer cost.

On RTX with GPU segments and automatic resources, 26125 passed both
windows. Job 26126 failed the other group's warmup before any
measured pair. All three arms had the same 8,547,647 segments. F
and P matched on the characteristic spectrum. A differed at 3,180
nodes by at most $2.23\times 10^{-16}$ of peak. We retained the
exact equality check.
Across 54 comparisons between RTX jobs 26118 and 26125 (including
warmups), 42 changed from one electron block to two. Only these 42
changed the characteristic spectrum and the continuum.

Job 26150 replayed the characteristic calculation alone. It stopped
before saving the two-block output because a live policy held tuples
where the archive held JSON arrays. Its saved one-block output and
sampling record matched the original A after excluding clock fields.
The checker now compares canonical JSON and still rejects a changed
band edge.

Job 27507 held the same 451 primaries fixed and varied only the
electron block count for characteristic scoring. One block reproduced
A bitwise. Two blocks with 4,271,217 and 4,276,430 segments reproduced
F and P bitwise, including the same 3,180 differences from A.
Changing the block count alone sufficed to reproduce the discrepancy.
Job 26126 did not record the characteristic partitions directly.
The cause of the original allocation decisions remains unknown.
We still exclude the failed warmup from all timings.

A separate RTX test used `PYRITE_MC_RESOURCE_POLICY=throughput`
for all three arms with GPU segments. Jobs 26139 and 26140 cleared
overrides for pool fraction, sharing and release frequency. They
recorded an 85% device budget fraction and a release interval of 16
cases. The `balanced` defaults on this device are 70% and 8 cases.
The earlier workers requested automatic resources without recording
those resolved values. The policies also differ in their host limits
and transport budgets. The comparison cannot isolate a single setting.

Each window passed independently in both groups, with 31 wins in 32 pairs.
The loss occurred at total offset 31. P took 18.48 s against 17.93 s
for A. Final scoring took 7.14 s against 6.38 s.

Compare 26139 to 26092 and 26140 to 26125 at the same offsets,
including warmups. The final score went from two electron blocks to
one in 12 and 42 of the 54 arm executions, respectively. Only these
executions changed the continuum and characteristic output bits.
The unpruned monitor went from one block to two at offsets 4, 31, 43
and 47. Of the 512 original scores, 187 changed at offset 4 and 198
at offset 31. The other two vectors matched. The largest relative
change was below $4.51\times10^{-10}$ and relative standard errors
moved by less than $4.2\times10^{-13}$ in absolute terms. The stops
were unchanged. Within each new triplet all arms still agreed exactly
on the monitor and characteristic spectrum.

#### Numerical and sampling checks

Within every completed comparison, all three arms matched on stream,
transport digest, weights, unpruned primary scores, stopping checks
and warnings. The two offset groups contain **32 distinct measured
requests per device**. Repeating a placement or resource test adds
timing data on those same inputs. The characteristic band is a
diagnostic. Only the continuum band determines the stop.

| Monitor | Offsets | Retained | Transported | Met scalar stop | Hit cap without passing |
|---|---|---:|---:|---:|---:|
| Total | 1–8 | 3,620 | 7,204 | 7 | 1 |
| Total | 31–38 | 3,710 | 7,806 | 8 | 0 |
| L | 11–18 | 4,096 | 4,096 | 0 | 8 |
| L | 41–48 | 4,096 | 4,096 | 0 | 8 |

Counts are per arm and device. At each early stop the runner
transported the retained prefix a second time. The single total request that
missed the target ended at 5.10% relative standard error.
All 16 L requests per device exhausted 512 histories. Each cap miss
issued a `CxrYieldStatisticsWarning`. L-band relative standard
errors were 9.11–34.94% and effective sample sizes were 8.1–97.7.
Every measured variance-of-variance estimate exceeded 0.01, including
the total requests that stopped with this guard bypassed.

The unpruned monitor records all 512 scores even at an early stop.
A separate, post-run check used those full vectors at a common budget.
For each group, divide the sample variance of the eight means by the
average of their estimated variances, each $s^2/512$. Each stream
enters once. Results agree to the displayed digits across the tested
devices and policies.

| Monitor | Offsets | Variance ratio | Range after omitting one stream | Largest single-primary share of centered sum of squares |
|---|---|---:|---:|---:|
| Total | 1–8 | 2.167 | 1.330–2.591 | 18.36% |
| Total | 31–38 | 0.886 | 0.425–1.033 | 19.99% |
| L | 11–18 | 0.942 | 0.771–1.060 | 94.85% |
| L | 41–48 | 0.656 | 0.227–0.788 | 93.46% |

The range shows sensitivity to each stream. It has no confidence
level. In the first L group, one primary accounted for 94.85% of a
request’s centered sum of squares despite the ratio being close to
one. Calibration uncertainty remains unresolved. These data cannot
qualify the stopped estimator or a joint six-band decision.

#### All six unpruned bands at 512 primaries

**None of the 32 engineering streams met a simultaneous width target
on either device.** This retrospective check uses the complete FP64
columns, including every primary beyond a scalar stop. It keeps the
four groups of eight offsets separate. The devices replayed the same
streams, so together they still provide 32 samples of the estimator.

For a single look at 512 primaries, divide the two-sided Student
half-width $t_{511,1-0.01/12}\,s/\sqrt{512}$ by 5% of the corresponding
band scale from job 23870. The Bonferroni allocation uses six bands.
Even before charging numerical error, all 192 widths per device
exceeded their allowances. The table also counts failures of the
guarded variance-of-variance limit (0.25) and the single-primary
share limit (0.35). The last column gives the range of the four
variance ratios defined above. Both devices agree to the digits shown.

| Band | Half-width / allowance | VOV failures | Share failures | Variance ratio |
|---|---:|---:|---:|---:|
| Total | 2.30–3.45 | 0 | 0 | 0.190–2.167 |
| Soft | 3.72–25.30 | 20 | 22 | 0.564–1.770 |
| L | 3.30–27.45 | 18 | 21 | 0.656–1.440 |
| K | 3.71–6.41 | 0 | 2 | 0.104–1.919 |
| Hard | 2.33–3.38 | 0 | 0 | 0.201–2.194 |
| Tail | 3.37–5.61 | 0 | 0 | 0.351–3.675 |

One primary accounted for as much as 95.08% of the soft band's
centered sum of squares. Omitting one stream at a time gave variance
ratios from 0.065 to 4.306. With eight means per group, calibration
remains unresolved. This check uses the scales only as tolerances.
It has no independent reference mean, excludes the planned sequential
looks and provides no estimate of coverage.

#### Spectral error on the measured prefixes

In each complete run the [conditional FP64 interval](../../validation/radiation-physics/absorption-pruning-escape-bound.md#device-resident-audit-certificate-1939)
contained F at all 61,024 measured nodes and 96 band integrals.
At node $i$ the live radius allowance is
$10^{-6}\max(P_i,10^{-9}\max P)$. The largest radius used less
than 6.61% of its allowance. No measured request required fallback.
The separate empirical gate on $|P_i-A_i|$ allows
$10^{-6}\max(P_i,10^{-9}\max A)+10^{-12}\max A$. The largest
difference used less than 9.20% of that allowance.

The table gives the largest absolute difference in a continuum
band integral divided by the corresponding A or F integral across
the eight complete runs. The last column counts A integrals outside
the FP64 interval in each run. The counts agreed across runs.
Production `auto` uses a different precision path. The conditional
interval cannot certify that path.

| Band | Energy (keV) | Relative to A | Relative to F | A outside interval |
|---|---|---:|---:|---:|
| Total | 0.1–1,000 | $6.58\times 10^{-9}$ | $4.86\times 10^{-12}$ | 16/16 |
| Soft | 0.1–10 | $4.41\times 10^{-11}$ | $4.41\times 10^{-11}$ | 0/16 |
| L | 8.21–12.21 | $2.66\times 10^{-10}$ | $2.66\times 10^{-10}$ | 0/16 |
| K | 67.53–71.53 | $1.40\times 10^{-8}$ | $2.17\times 10^{-16}$ | 16/16 |
| Hard | 100–800 | $6.59\times 10^{-9}$ | 0 | 16/16 |
| Tail | 800–1,000 | $8.37\times 10^{-9}$ | 0 | 16/16 |

The direct omission audit used the calibration input, then the first
request and the request with the largest relative radius in each
initial window. It matched 13 retained fields and shared constants to
the uncompressed kernel inputs. Setting just the retained track factors
to zero isolated the dropped score. Its largest ratio to the certificate
was below 0.75294. The four adaptive replays per device included two
RTX cases split across electron batches. Independent host masks matched
all 6,303 track tiles on RTX and 6,292 on Radeon.

The initial check rounded the upper endpoint outward once
after evaluating it. Exact comparison of the stored binary64 inputs
found 2,711 RTX and 2,675 Radeon upper endpoints slightly below the
padded formula. The largest shortfall was under half a unit in the
last place. All still covered the formula for the 778-operation limit.
Using outward rounding at each operation and exact comparisons
in the dropped-row check preserved every decision. After these runs,
the general certificate reader also began rejecting duplicate or
reversed nodes within a block. The timed finalist already checked each
slice against the exact ordered grid.

#### Primary covariance and the effect of shortening a tile

The five complete jobs with segments on the GPU supplied 80 measured
triplets from 32 distinct streams. Both devices had identical case
keys, streams, weights and stopping prefixes. Their transport digests
differed on every stream, so we checked each device separately.
For all six continuum bands we replayed the unpruned `auto` and
FP64 reductions with the original stream, weight and stopping prefix.
Each row sums a primary and all its descendants. Primaries with zero
yield still count. The nominal covariance of the mean divides the
centered sum of products by $n(n-1)$ for $n$ retained primaries.
It describes these fixed histories. Stopping and reusing the same
streams preclude treating it as independent coverage evidence.

| Device and repeat | Six bands | Mask check | All 512 before taking prefix |
|---|---:|---:|---:|
| RTX 26125 | 26137 | 26143 | — |
| RTX 26139 | 26238 | — | 26238 |
| RTX 26140 | 27637 | — | 27637 |
| Radeon 26127 | 26135 | 26216 | 26572 |
| Radeon 26124 | 26134 | 26142 | 26577 |

Replaying the original electron partitions reproduced the monitor
exactly. A separate `auto` reduction on **only** the retained prefix
changed 8 of 15,522 active scores on Radeon and 4 of 7,806 on RTX
with default resources. The largest relative change was below
$4.97\times10^{-11}$. The shorter final tile admitted additional
photon nodes to the lower-precision attenuation path. For each
affected prefix, the paired audit verified the retained inputs,
tile widths and order. Intersecting the new flags with those of the
original tile recovered every per-piece score digest and primary sum.
FP64 scores already matched. No stopping decision used a rescore.

The extra Radeon jobs evaluated all six columns on the original
512 histories, then took each recorded prefix. Every active score
matched the monitor and every retained FP64 value matched the direct
rescore. Changing the order on `auto` changed 12 of 93,132 entries
across eight primaries. Eight were in total and four in K. The largest
relative difference was below $1.98\times10^{-10}$. The largest absolute
change in an entry of the nominal covariance, divided by the product
of the corresponding FP64 standard errors, was below
$1.34\times10^{-12}$.

For RTX `throughput` we used the original A monitor's electron
block counts for all six bands and both precisions on the full
512 histories. The check refuses a recorded count if the current
memory budget requires more blocks. Job 26915 completed offsets 31
and 32, then refused 33. With 9,903,857 segments at 1,024 bytes each,
it lacked 21.3 MiB for a single block.

Job 27637 started a fresh process for each prefix with the same
resource policy. Its arrays matched both completed offsets bitwise.
Across 26238 and 27637 the active column matched every monitor score.
For all 32 requests the FP64 prefix also matched a separate
retained-only reduction bitwise.

For the second RTX group, all 46,836 retained FP64 entries matched
between jobs 26137 and 27637. In `auto`, 526 total-band
entries and one K entry differed. This includes offsets 43 and 47,
where the active L monitor itself matched. The largest relative
change was below $7.55\times10^{-10}$. The largest covariance change,
scaled as on Radeon, was below $2.77\times10^{-11}$. Both the
population used in the reduction and the resource policy changed,
so this comparison cannot attribute the differences to either
factor alone.

{source}`checks/absorption_pruning_families_1939.py` computes the
unpruned moments using exact rational arithmetic. Integer sums and
cross products reproduced every reported binary64 mean and
covariance. The differences between these means and the band
integrals of the final spectra, divided by the corresponding
means, were below $6.08\times10^{-11}$ for A and
$1.5\times10^{-15}$ for F.

The [omission limits](../../validation/radiation-physics/absorption-pruning-escape-bound.md#what-omission-can-change-in-a-fixed-set-of-primary-histories)
bound how far omission alone can move a nominal standard error or
covariance entry on these histories. For scale, use
$s_j=\sqrt{V(F)_{jj}}$ from the unpruned FP64 scores. Across all
prefixes $C_j/s_j$ was below $1.23\times 10^{-7}$ and $R_{jk}/(s_j s_k)$
below $2.45\times 10^{-6}$. These are conditional limits on unrounded terms.
For comparison, the observed
$|V(A)_{jk}-V(F)_{jk}|/(s_j s_k)$ was below $2.44\times10^{-8}$.
The final pruned score does not return per-primary yields, so its
covariance was not measured directly.

#### Reproduction and limits

The request workers used Python 3.13.18, CuPy 14.3.0, NumPy 2.5.5
and Numba 0.68.1. Package listings in `runtime.txt` matched within
each device after excluding the editable checkout. `pinned.env` and
`source.sha256` identify the deployed code. All timings refer to
those deployments. The later CPU checks replay their records.

QLMC archived the initial runs in `~/runs/1939/a8d54bf55d57/`.
Directories `adaptive/` (26092, 26093), `terms/` (26097, 26098)
and `attribution/` (26100, 26101) contain the requests, direct omission
checks and layout replays. Under `~/runs/1939/aacb9aacbd39/`, `repeat/` holds the
repeats and admission diagnostics (26118–26127, 26139, 26140).
`blocking/` and `blocking-check/` hold 26150 and 27507.
Match each repeat to the original device. With `runs` as above, omit
`--repeat` for the original requests or add it to check a repeat
without executing its archived worker.

```bash
original="$runs/a8d54bf55d57/adaptive/rocm-26093"
next="$runs/aacb9aacbd39"
repeat="$next/repeat/rocm-26124"
pixi run --locked python -m checks.absorption_pruning_adaptive_1939 \
  "$original" --repeat "$repeat"
pixi run --locked python -m checks.absorption_pruning_families_1939 \
  "$original" "$repeat" "$next/families/rocm-26134" \
  --masks "$next/masks/rocm-26142"
```

The Radeon example uses the retained-only reductions and
their separate mask checks. For RTX `throughput`, pass `aligned/cuda-26238`
or `isolated/cuda-27637` as the last directory and omit `--masks`.
For the [fixed-budget check](#all-six-unpruned-bands-at-512-primaries),
pair RTX repeats 26139 and 26140 with those two directories respectively.
Pair Radeon 26127 with `uncut/rocm-26572` and 26124 with `uncut/rocm-26577`.
For example, with the same shell variables as above, run

```bash
pixi run --locked python -m checks.absorption_pruning_families_1939 \
  "$original" "$repeat" "$next/uncut/rocm-26577" \
  --fixed-budget-scales "$runs/1df97ed5a3d3/analysis-24106-d4fabff81/scales.json"
```

The verified CPU readback and reports are in
`$next/analysis-f8cc80d97e48/`. The SHA-256 of its `SHA256SUMS` is
`21d8477d30f19e662cbbf8de4ef03a886873a9511d65d789f857b1a3740663bc`.
The included `README.md` and `job-paths.tsv` map the 36 input
archives into `scratch/1939/`. From the repository root, run
`pixi run --locked python -m scratch.1939.readback`. This includes
the failed warmup, material controls, fixed-budget ratios, integer
covariance checks and placement comparisons. The original analysis
used `f8cc80d97e48`. Replaying it at `fbcd61715` with
`PYRITE_MATH=fast` reproduced all 48 archived reports byte for byte.
The tungsten reference requests explicitly pin reproducible math.

The original request workers peaked at 7.13 GiB host RSS on RTX and
3.92 GiB on Radeon. The RTX host repeat reached 9.60 GiB. With
segments on the GPU, peak host RSS was 1.53 GiB on RTX and 1.68 GiB on Radeon.
The largest sampled post-request device pools were 11.35 GiB on
RTX and 16.73 GiB on Radeon.
The Radeon request workers reported one leaked `SharedSignalPool`
signal on teardown. The family replays reported one or two and the
separate streaming probes up to 43. These warnings remain in the archives.

These comparisons measure the cost of one scalar-monitor request.
Joint coverage, fixed-budget variance calibration and time to reliable
precision remain unresolved. We reject the second score for full-spectrum
monitors. The certificate excludes cone splitting. No production
default changed.

### Does fast math help on the tungsten grid?

**Use `math="reproducible"` for these measurements.** With
`math="fast"`, the best paired median savings were 0.09% on frozen
scores and 0.83% on [complete requests](#complete-requests-with-both-math-modes).
The [fast CuPy continuum scorer](gpu-algorithms.md#fast-continuum-scoring)
can interpolate an unpruned final spectrum with `auto` fusion. The
scalar monitor, explicit FP64 control and certified pruned score
keep their usual calculations. Each mode has a distinct
[case identity](math-mode.md#identity-and-provenance).

The 3,814-node axis spans energies with very different spacings.
The largest step is 12,447.68 times the smallest, well above the
1.1 limit. The same check excludes all ten [control inputs](#does-the-tighter-threshold-transfer-to-other-targets).
Their ratios span 977.21 (HOPG) to 25,899.09 (MoS₂/Si). The stack
also has multiple absorbers.

Relaxing the spacing check alone would still leave **2,796 nodes**
adjacent to electron cutoffs. The planner requires fewer than 1,907
direct nodes. To see what drives the cost, append `--fast-grid` to
the [layout replay](#adaptive-requests-with-a-scalar-monitor).
On both archived W spectra the regular and opacity samples raised
the initial count to 2,946. Applying the refinement rule to the
archived auto values selected 865 more. Those 3,811 nodes account
for 7,984,509,102 of 7,991,442,376 supported pairs (99.91%).
This is a work count conditional on the archived values. The live
planner declined interpolation and evaluated the full grid.

#### Frozen scores

QLMC jobs 28054 and 28055 reused the seed-11 W transport with
128 primaries. The archive root is `~/runs/1939/1e29f402122f/fast/`.
Each job contains the driver `frozen.py` (SHA-256 prefix
`a9e5c065b0d0`), ordered scores, input hashes and launch records.
A is production `auto`, F is unpruned FP64 and B
uses the eleven fitted slices with both caches and the live
certificate. Each route and mode warmed separately. Eight paired
rounds balanced which mode ran first. The timing gate required
at least 5% median saving and seven wins out of eight. The table
shows median wall seconds and the median of the paired savings
$1-t_{\mathrm{fast}}/t_{\mathrm{reproducible}}$.

| Device | Route | Reproducible (s) | Fast (s) | Saving | Fast wins |
|---|---|---:|---:|---:|---:|
| RTX 5080 | A | 1.501 | 1.506 | −0.17% | 2/8 |
| RTX 5080 | F | 1.848 | 1.849 | 0.09% | 5/8 |
| RTX 5080 | B | 0.841 | 0.844 | −0.12% | 4/8 |
| Radeon 8060S | A | 2.541 | 2.544 | −0.20% | 3/8 |
| Radeon 8060S | F | 3.111 | 3.107 | 0.01% | 4/8 |
| Radeon 8060S | B | 1.520 | 1.528 | −0.53% | 2/8 |

In reproducible mode, B saved 44.16% on RTX and 40.15% on Radeon
against A, winning all eight pairs on each device. These times
exclude transport and file I/O. Each route's spectra matched bitwise
across modes and against jobs 26092 and 26093 on the same device.
The separate atomic omission sums varied by less than
$7.36\times10^{-16}$ of their peak. All conditional intervals
contained F, including the six bands. The maximum radius consumed
4.45% of its allowance and the largest observed gap from A used
8.54% of its gate. Neither mode required fallback. Radeon reported
one leaked `SharedSignalPool` signal on exit.

#### Complete requests with both math modes

We repeated the [scalar monitor](#adaptive-requests-with-a-scalar-monitor)
on the same engineering streams, with GPU segments and the original
resource policies from RTX 26139 (`throughput`) and Radeon 26127
(`auto`). P is the certified B layout. Each request paid for lowering,
transport, the unpruned monitor, prefix handling, final scoring,
certification where applicable, any retry, checked output and six
band integrations. Row hashes ran outside the clock.

Each window warmed all six cases separately. The six warmups cost
93–180 s per completed job. For eight measured offsets we
kept the original arm order and ran both modes together per arm,
with `fast` first four times. The 5% and seven-win gate applied
separately to each job and arm. Times are medians. Savings use the
paired times, so a ratio of the two displayed medians can differ
from the saving. The two completed Radeon total runs reused the
same offsets.

| Device | Window | Job | Arm | Reproducible (s) | Fast (s) | Saving | Fast wins |
|---|---|---:|---|---:|---:|---:|---:|
| RTX 5080 | Total | 28094 | A | 13.981 | 13.971 | −0.02% | 4/8 |
| RTX 5080 | Total | 28094 | F | 15.314 | 15.364 | 0.03% | 4/8 |
| RTX 5080 | Total | 28094 | P | 11.180 | 11.209 | −0.07% | 3/8 |
| RTX 5080 | L | 28095 | A | 9.640 | 9.639 | −0.06% | 4/8 |
| RTX 5080 | L | 28095 | F | 11.087 | 11.127 | −0.25% | 2/8 |
| RTX 5080 | L | 28095 | P | 6.617 | 6.630 | 0.55% | 6/8 |
| Radeon 8060S | Total | 28085 | A | 23.662 | 23.656 | 0.03% | 5/8 |
| Radeon 8060S | Total | 28085 | F | 25.831 | 25.973 | −0.07% | 3/8 |
| Radeon 8060S | Total | 28085 | P | 19.516 | 19.523 | 0.10% | 5/8 |
| Radeon 8060S | Total | 28103 | A | 23.483 | 23.508 | −0.50% | 3/8 |
| Radeon 8060S | Total | 28103 | F | 25.779 | 25.948 | −0.09% | 3/8 |
| Radeon 8060S | Total | 28103 | P | 19.558 | 19.398 | 0.53% | 6/8 |
| Radeon 8060S | L | 28067 | A | 16.423 | 16.547 | −0.34% | 3/8 |
| Radeon 8060S | L | 28067 | F | 18.860 | 18.747 | 0.13% | 5/8 |
| Radeon 8060S | L | 28067 | P | 12.070 | 11.939 | 0.83% | 5/8 |

Across the five completed jobs, **none of the 15 comparisons met
either timing threshold**. No individual math pair saved 5%.
Omitting any one pair left every median saving below 1.27%.
The `fast` auto route tried the grid planner in every warmup and
measured request. It always declined interpolation. Within each
pair, the input hashes, primary scores, stopping decisions,
dispatch and spectral arrays agreed exactly.

With reproducible math, P saved time against A even after paying
for the certificate. The range covers the eight individual request
savings. The last two columns give the median paired saving on the
final phase alone and the fraction of total A time spent in that
phase across the eight requests.

| Device | Window | Job | P vs A | Range | P wins | Final saving | Final share of A |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 5080 | Total | 28094 | 19.85% | 15.55% to 20.92% | 8/8 | 48.27% | 39.23% |
| RTX 5080 | L | 28095 | 30.99% | 29.96% to 31.75% | 8/8 | 48.05% | 64.32% |
| Radeon 8060S | Total | 28085 | 17.25% | 13.54% to 17.99% | 8/8 | 41.10% | 40.28% |
| Radeon 8060S | Total | 28103 | 16.36% | 14.09% to 18.28% | 8/8 | 41.01% | 40.38% |
| Radeon 8060S | L | 28067 | 26.32% | 25.68% to 27.89% | 8/8 | 40.94% | 65.32% |

In each completed job the conditional FP64 interval contained F at
all 61,024 measured nodes and 96 band integrals across both modes.
The largest radius used 5.64% of its allowance. The largest gap
from A used 9.08% of its empirical gate. Relative band errors
stayed below $1.34\times10^{-8}$ against A and
$1.92\times10^{-10}$ against F. No measured pair required fallback
or a GPU memory retry.

On both devices seven of eight total requests met the scalar target.
For the same 3,620 retained primaries per arm, reusing the GPU
prefix reduced the number transported from 7,204 in the earlier
runs to 4,096.
Both modes and all arms shared that saving. Every L request
reached the 512-primary cap. The timings include capped requests.
They measure request cost and give no estimate of time to joint
precision.

#### Why the first requests disagreed

Jobs 28064 (total) and 28065 (L) failed RTX warmup. The first A
monitor used one electron block and the next used two. For the total band,
89 of 512 scores changed by at most $7.29\times10^{-12}$ of the peak.
Both A calls stopped at 451 and returned identical spectra. In L,
the monitor values matched but final scoring also changed partitions.
The A spectra differed at 3,120 characteristic and 3,164 continuum
nodes. The largest changes were less than $9.5\times10^{-16}$ and
$7.1\times10^{-11}$ of their respective peaks. These comparisons
cannot isolate a math effect.

Collecting garbage and synchronizing after each request (28072)
still left 4,033,192,448 live pool bytes and reproduced the total
failure. Direct calls (28075) left zero. Job 28078 repeated the first A
request six times in reproducible mode. The first request's arrays
stayed live through five further calls. The reference chain for the
full block reached the Python import machinery. Each subsequent
monitor used two blocks and reproduced the same 89 changes.
Relative standard error moved by $1.69\times10^{-14}$ in absolute
terms, with identical stops and spectra throughout.

The Radeon total run (28085) also held 4,033,192,448 bytes after
all 54 calls, though its larger device budget accommodated one block
throughout. Radeon job 28092 traced the first full, trimmed and
joined arrays to live frames reaching the GPU launcher import.
The second call released its own arrays. Job 28093 loaded the
launcher first in 0.373 s. Both calls then released all three arrays
and left zero live pool bytes. All four warmups matched on inputs,
monitor scores, stops and output spectra. The pool could still
reserve free memory.
{source}`checks/absorption_pruning_requests_1939.py` now records
the one-time import separately before calibration.

Jobs 28094 and 28095 loaded the launcher before the first transport.
The import took 0.043 s and 0.031 s respectively. Both jobs reported
zero live pool bytes after every request. The Radeon repeats matched
the inputs, monitor scores, stops and spectral arrays of 26127.
The RTX runs matched all final spectra and stops from 26139.

At total offset 4, the original RTX host run 26092 used one electron
block for the monitor and two for the final spectrum. The GPU repeat
26139 used two and one respectively. Job 28094 used one for both.
Its monitor matched 26092 exactly. Against 26139, 187 primary scores
changed by at most $1.10\times10^{-10}$ of peak. The relative standard
error moved by less than $4.20\times10^{-13}$ in absolute terms.
All three runs stopped at 497 primaries.

#### Host memory during verification

On Radeon, three total runs finished three measured pairs per arm
before the first P at offset 4 needed 4,718,055,809 host bytes.
The runner switched to streaming, which the benchmark refuses.
All three archives retain the completed pairs. None of these partial
runs qualifies for a timing comparison.

| Job | Change from preceding row | Host bytes available at refusal | Peak RSS (KiB) |
|---|---|---:|---:|
| 28066 | Original worker | 4,629,421,671 | 1,571,500 |
| 28097 | Import the GPU launcher before transport | 4,640,012,698 | 1,687,860 |
| 28098 | Also hash input columns in 4 MiB batches | 4,660,748,698 | 1,358,540 |

{source}`checks/absorption_pruning_certificate_1939.py` hashes rows
outside the timer, but these allocations can affect the next request.
Peak process memory was 322 MiB lower with batched transfers in
this comparison. The fingerprints matched. Host admission still failed.

Job 28103 repeated 28098 with one change. It set
`MALLOC_MMAP_THRESHOLD_=1048576` before starting Python.
All eight pairs finished. At least 4,828,889,088 host bytes were
available after each request. The earlier run 28085 used the same
threshold and 4 MiB hashes with the original import order. Its
minimum was 4,825,092,096 bytes.
Both runs kept the original 6,000 MiB allocation and admission
policy. The threshold applies only to these job processes.
The Radeon runs logged one leaked `SharedSignalPool` signal each
on exit.

#### Replaying the math comparison

The QLMC directories retain their deployment IDs. All 17 jobs
verified 186 tables and datasets. The four deployments match
checkout `fbcd61715` on all 1,501 files under `src/`, the project
manifest and the lock. The workers in the job directories record
the benchmark variants.

| Directory under `~/runs/1939/` | Jobs |
|---|---|
| `1e29f402122f/fast/` | 28054, 28055 |
| `1a1ac7b17ef7/requests/` | 28064–28067 |
| `1a1ac7b17ef7/{collection,lifetime,observers}/` | 28072, 28075, 28078 respectively |
| `1a1ac7b17ef7/{bounded,warmrefs,preload}/` | 28085, 28092, 28093 respectively |
| `1a1ac7b17ef7/staged/` | 28094, 28095 |
| `e67db5726909/driver/` | 28097 |
| `33850b7fb3b9/{chunks,mmap}/` | 28098, 28103 respectively |

For example, to check RTX total against its original inputs at
`fbcd61715`, set `runs` to the local mirror as above. Verify the
files before using the archived worker. Its `check` mode replays
the recorded attempts on CPU.

```bash
set -eu
job="$runs/1a1ac7b17ef7/staged/cuda-total-28094"
prior="$runs/aacb9aacbd39/repeat/cuda-26139"
(
  cd "$job"
  echo "7753c8c95b8102fc465d9c84bc984602558acd3ac46765e7cfabd43a4adea5fc  SHA256SUMS" | sha256sum -c -
  sha256sum --check SHA256SUMS
)
(cd "$prior" && sha256sum --check SHA256SUMS)
mkdir -p scratch/1939/replay
cp "$job/study.py" scratch/1939/replay/request.py
pixi run --locked python -m scratch.1939.replay.request "$job" "$prior" total check
```

For each of the eight measured offsets, compare the `seconds` fields
in `R/rounds.jsonl` and `X/rounds.jsonl` on the same arm. R denotes
reproducible and X fast. For the pruning comparison, use A and P
from the same reproducible row.
Exclude only the first row of each completed job, the warmup.

## Earlier continuum screens (#1888)

| Arm | Measured disposition |
| --- | --- |
| B4, 256-row shallow-attenuation mask | Rejected. Warm scorer medians improved 0.6–1.8% across W and h-BN spectrum and band. The 1e-5 cell bound, exact support, and bitwise replay held. Jobs 22170/22171. [B4 evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1906). |
| B5, cheaper deep escape evaluation | Rejected. The large-depth cutoff measured 0.990–1.011× on CUDA and 0.979–0.998× on ROCm. The small-depth polynomial measured 0.950× on CUDA and 1.025× on ROCm on thick W. Both passed the numerical gates. [B5 evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1913). |
| B6, width-two photon grouping | Rejected. The carried bracket hint recovered about 1% within the two-photon route. The hinted route scored at 0.998× on CUDA and 0.993× on ROCm against production, with exact support and bitwise same-route replay. [B6 evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1914). |
| B7, prefix-sum band integration | Deferred. The production band score has row-dependent escape and may have row-dependent dielectric suppression. The angle-integrated source also uses row-specific quadrature nodes. [B7 source audit](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1888). |
| B11, generic photon-block reuse | The unblocked production calls had zero cache hits. Pruning introduced blocks that could share setup. The [device certificate](#device-certificate-on-frozen-tungsten-histories) priced this combination on thick W. Ordered reflection reuse shipped separately. [B11 evidence](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1939). |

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
