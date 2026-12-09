# Hosted Ferrite Cu CXR qualification

The [Linux x86-64 diagnostic](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/actions/runs/47704298271/artifacts/16010452555)
reproduced #1732 on PyRITE `065b4db9f`. The pinned Cu case used a 30 keV
beam, 1,000 photon rays, the same table markers and one thread per numerical
pool. Each arm used a fresh Numba cache and measured one cold sample and
three warm samples. The separate diagnostic replay matched all timed
hashes and native dispatch counts. The runner used an AMD EPYC 9V74, glibc
2.43, NumPy 2.5.5 and Rust 1.93.1. NumPy reported `X86_V4` dispatch for
both FP64 `log1p` and `exp`.

All 18 native gathers covered 11,962,314 pairs per sample. Bracket indices,
linear fractions, edge masks, and all four coupling outputs matched
bitwise. The first difference was in the log fraction at a fixed index
(161,026 pairs, maximum 2 ULP). With the NumPy log fraction substituted,
244,040 attenuation values still differed by at most 1 ULP. The log-attenuation
blend agreed bitwise at the native log fraction. Evaluating NumPy's
exponential on this same blend removed every residual difference against
the NumPy gather at that bracket. These substitutions isolate separate
rounding effects from the log fraction and exponentiation.

Five of the six final arrays matched bitwise. The CXR spectrum (`spec`)
differed in 22 of 400 bins, with a maximum absolute difference of
`1.03e-25`, maximum relative difference of `3.08e-16`, and maximum
distance of 2 ULP. The trapezoidal integral of both spectra was
`2.0954395986314264e-6`. There were no zero or nonfinite mismatches.

| Path | Cold seconds | Warm median seconds [range] | Peak RSS MiB |
| --- | ---: | ---: | ---: |
| NumPy | 23.394 | 7.426 [7.373, 7.471] | 1,533.7 |
| Ferrite | 23.834 | 7.807 [7.777, 7.848] | 1,476.5 |

## Qualification decision

For this pinned FP64 fixture, use a relative budget of eight binary64
epsilons (`1.78e-15`) for both individual finite, nonzero spectrum bins
and integrated yield, with zero absolute tolerance. NumPy's discrete
brackets, the five unaffected outputs, and each arm's timed replay remain
exact. The budget allows a small number of rounding steps in the separate
log and exponential paths, with room above their observed propagated
spectrum error. Keep byte mismatches visible in the diagnostic report.
The budget is confined to the hosted qualification comparator.

### Hosted qualification after the diagnostic fix

Dispatching `ferrite.yml` with `qualify_cxr=true` passed on Linux x86-64
and macOS arm64 at `26c75879bb7a0b4bd5e41e1cc8c14950dd817ad2`.
Both runners used the pinned Cu 30 keV case with seed 1, 1,000 photon
rays, identical table markers, FP64 CPU scoring, and one thread per
numerical pool. Each arm used a separate fresh Numba cache, one cold
sample, and three warm samples. The artifacts record the lockfile and
wheel hashes for Ferrite 0.1.0 ABI 1, built with Rust 1.93.1. Both used
NumPy 2.5.5 and Numba 0.68.1. Linux used Python 3.13.18 and macOS used
Python 3.14.10. [Workflow run](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/actions/runs/48359644981)

| Runner | Path | Cold s | Warm median s [min, max] | Cold peak RSS MiB | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux x86-64 | NumPy | 37.874 | 17.668 [17.445, 17.842] | 1766.7 | 1851.9 |
| Linux x86-64 | Ferrite | 37.761 | 18.098 [17.920, 18.711] | 1680.0 | 1790.2 |
| macOS arm64 | NumPy | 58.950 | 36.323 [36.256, 37.579] | 2525.4 | 2696.3 |
| macOS arm64 | Ferrite | 56.563 | 41.640 [40.506, 42.368] | 2574.7 | 2758.1 |

Each Ferrite sample executed 40 native gathers over 31,987,140 pairs
with zero fallbacks. Each NumPy sample executed zero native gathers.
The separate diagnostic reproduced all six timed hashes within each
arm and the native dispatch counts on both runners. The discrete
brackets agreed bitwise.

| Output | Linux x86-64 | macOS arm64 |
| --- | --- | --- |
| `E_grid` | Bitwise equal | Bitwise equal |
| `E_grid_brem` | Bitwise equal | Bitwise equal |
| `brem` | Bitwise equal | Bitwise equal |
| `brem_wide` | Bitwise equal | Bitwise equal |
| `spec_characteristic` | Bitwise equal | Bitwise equal |
| `spec` | 17/400 bins differ, qualification passed | Bitwise equal |

On the AMD EPYC 9V74 Linux runner, NumPy used `X86_V4` dispatch for
`log1p` and `exp`. Log fraction was the first divergent stage, with
389,723 differing pairs at up to 2 ULP. Substituting NumPy's log
fraction left 619,001 attenuation differences at up to 1 ULP. At a
fixed native bracket, the blended log attenuation matched bitwise,
and NumPy's exponential eliminated the attenuation differences against
NumPy at that bracket. The final `spec` maximum absolute error was
`1.03e-25`, maximum relative error was `2.59e-16`, and maximum distance
was 2 ULP. There were no zero or nonfinite mismatches. Both arms
integrated to `2.2577849225797745e-6`. [Linux artifact](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/actions/runs/48359644981/artifacts/16312926867)

On macOS, NumPy used baseline NEON dispatch for both functions. The
diagnostic found no divergent stage and both arms integrated to
`2.257784922579775e-6`. [macOS artifact](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/actions/runs/48359644981/artifacts/16315403076)

Keep Ferrite CXR opt-in. Both runners passed the existing `1.78e-15`
budget for individual spectrum bins and integrated yield. Ferrite's
warm median was 2.4% higher on Linux and 14.6% higher on macOS. Peak
RSS fell by 61.7 MiB on Linux and rose by 61.8 MiB on macOS.

## Ferrite gather arms (#1731)

The [gather probe](ferrite_cxr_gather.py) uses the pinned #1716 Cu photon
case, layered MoS₂/Si case, and HOPG occupancy control. Dense Ferrite is the
reference. The four arms independently switch log spans and survivor
packing. Complete cases use the production 60% cutoff. The synthetic
45–70% sweep uses a 75% cutoff to measure packing above the production
threshold. The 100% control uses the production cutoff and takes the dense
fallback.

Run from the pinned checkout on one Linux x86-64 allocation with four
bound logical CPUs. Set `wheel` to the release wheel artifact and
`wheel_site` to the directory containing its installed files. Bind the shell
to the allocated CPUs before starting the schedule. Each process discards
its first case as warmup. The schedule reverses arm and thread order in the
second half of each comparison. Run this block with Bash.

```bash
set -euo pipefail
out=$(mktemp -d)
probe=.github/qualification/ferrite_cxr_gather.py
export PYTHONPATH="$wheel_site"
export PYRITE_MC_BACKEND=cpu PYRITE_FP64=1 PYRITE_MC_TRANSPORT_PRECISION=fp64
export PYRITE_MATH=reproducible PYRITE_FERRITE_RNG=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYRITE_FFT_THREADS=1
export NUMBA_THREADING_LAYER=omp NUMBA_CACHE_DIR="$out/jit"
sha256sum pixi.lock "$wheel" > "$out/sha256.txt"
lscpu > "$out/cpu.txt"
taskset -pc "$$" >> "$out/cpu.txt"

paired() {
    local case_name=$1 occupancy=$2 limit=$3 candidate=$4
    local entry number=0 arm threads
    for entry in dense:1 "$candidate:1" "$candidate:4" dense:4 \
        dense:4 "$candidate:4" "$candidate:1" dense:1; do
        number=$((number + 1))
        arm=${entry%:*}
        threads=${entry#*:}
        NUMBA_NUM_THREADS=$threads pixi run --locked python -u "$probe" "$case_name" \
            "$out/$case_name-$occupancy-$candidate-$number-$threads-$arm.json" \
            --arm "$arm" --threads "$threads" --occupancy "$occupancy" --limit "$limit"
    done
}

for candidate in spans survivors combined; do
    paired photon-case 100 0.60 "$candidate"
    paired layered 100 0.60 "$candidate"
    paired control 100 0.60 "$candidate"
    for occupancy in 45 50 55 60 65 70; do
        paired control "$occupancy" 0.75 "$candidate"
    done
done
pixi run --locked python "$probe" compare "$out"
```

Each report has raw wall times and process peak RSS from the uninstrumented
runs. The separate warmed replay must reproduce their output hashes and full
reflection selection records, including the selected HKL digest. Its
exclusive stage times cover Python orchestration, packing, table gathering,
and reduction. Native bracket and gather binding times include the Python
call and native output allocation, and nest inside the stage times. Per-block
counts confirm the keep fraction and path. The packed-array payload and
temporary index bytes show additional storage proportional to the survivors
in one existing reduction block. Process RSS includes the complete case and
allocator retention and is reported separately.

Compare the complete-case warm spread across fresh processes before drawing
an adoption conclusion. Compare survivors against dense and combined against
spans on the full-occupancy control to check the cost of mask admission on
the dense fallback. The gathered-pair count should remain unchanged in both
comparisons. The x86-64 complete-case adoption gate remains open.

### ARM smoke parity

The probe at `645609320` passed all four arms on the Cu and layered MoS₂/Si
complete cases and the 45% and 100% HOPG controls. Single-thread Linux
aarch64 replays matched every output array hash and complete reflection
selection record. The installed Ferrite 0.1.0 ABI 1 extension had SHA-256
`6cbd3ff36a0f0ee2acd589e616871b4d35b110f292364e1aedd6c2f061e7c39a`.

| Workload | Dense and spans gather pairs | Survivors and combined gather pairs | Packed blocks | Max packed payload plus index scratch, bytes |
| --- | ---: | ---: | ---: | ---: |
| Cu 30 keV | 11,962,314 | 5,282,401 | 18 | 113,322,612 |
| Layered MoS₂/Si 100 keV | 37,281,906 | 17,410,059 | 48 | 119,053,506 |
| HOPG 45% | 600,000 | 270,000 | 1 | 66,690,000 |
| HOPG 100% | 120,000 | 120,000 | 0 | 0 |

The forced-wheel layered unit tests also matched the ordered line arrays
within each reduction call, the PXR and CBS component spectra, and the
truncation audit with natural, empty, and full masks. The ARM runs establish
local parity and block allocation evidence. Pinned x86-64 timing and peak RSS
comparisons remain open.

## Bracketing only surviving pairs (#1856)

SLURM job 21837 used the pinned PyRITE revision
`76d93ec7d35b7ca9ce39cf200f7b18e85679549d` on an AMD Ryzen AI Max+ 395.
The installed Ferrite wheel used the unchanged native tree `5eacb082` and
SHA-256 `7aa507a8056ed459e601fe5a07123bd5e40947a47ee3693437c28a0edb77a1a7`.
The locked CPU runtime used Python 3.13.18, NumPy 2.5.5 and Numba 0.68.1.
The qualification driver was staged separately and checked against its pinned
file SHA-256 `8209bc105914b493c2796f0951131b8cb86f956be35adfbebb57079bc651ae2a`.

The three arms used the same four bound physical cores, FP64 transport and
scoring, reproducible math, one BLAS/FFT thread, and Numba budgets of one and
four. Rayon used the same requested lane count. The Cu case used seed 1 and
1,000 photon rays. The layered case used seed 1432. All arms kept identical
tables, photon grids and reflection selection settings for each case. The
HOPG controls exercised 120,000 dense pairs and 600,000 all-rejected pairs.
The NumPy/Numba arm used its ordinary pair mask, and both Ferrite arms
used the production 60% packing cutoff. [Qualification driver](ferrite_cxr_survivors.py)

The process order was NumPy 1, Rayon 1, survivors 1, survivors 4, Rayon 4,
NumPy 4, then its reverse. Each process discarded its first score and
contributed two uninstrumented warm scores. A separate replay timed stages
and checked pair counts. The report gives medians and full warm ranges over
four samples per entry. Peak RSS uses the process high-water mark through
the last warm score. Stage medians come from two four-lane diagnostic
replays. Bracket bytes count the output arrays of the largest bracket call.
Packed bytes include the packed scoring columns, survivor indices and
survivor bracket output for one admitted block.

| Case | Lanes | NumPy/Numba wall s | Rayon wall s | Survivor bracketing wall s |
| --- | ---: | ---: | ---: | ---: |
| Cu 30 keV | 1 | 11.307 [11.256, 11.385] | 11.193 [11.109, 11.240] | 10.690 [10.686, 10.712] |
| Cu 30 keV | 4 | 8.511 [8.420, 8.528] | 7.707 [7.700, 7.742] | 7.249 [7.218, 7.276] |
| Layered MoS₂/Si 100 keV | 1 | 26.775 [26.728, 26.826] | 25.807 [25.734, 25.864] | 24.988 [24.892, 25.121] |
| Layered MoS₂/Si 100 keV | 4 | 21.896 [21.810, 21.932] | 19.493 [19.388, 19.576] | 18.641 [18.587, 18.739] |
| HOPG 100% keep | 1 | 0.085 [0.069, 0.100] | 0.103 [0.103, 0.104] | 0.103 [0.103, 0.104] |
| HOPG 100% keep | 4 | 0.067 [0.066, 0.067] | 0.069 [0.068, 0.069] | 0.069 [0.068, 0.069] |
| HOPG 0% keep | 1 | 0.077 [0.070, 0.092] | 0.073 [0.068, 0.084] | 0.068 [0.062, 0.076] |
| HOPG 0% keep | 4 | 0.074 [0.070, 0.084] | 0.074 [0.069, 0.081] | 0.067 [0.061, 0.074] |

| Case | Lanes | Scoring median s (NumPy / Rayon / survivors) | Peak RSS MiB (NumPy / Rayon / survivors) |
| --- | ---: | ---: | ---: |
| Cu 30 keV | 1 | 11.126 / 11.016 / 10.513 | 1740.8 / 1533.4 / 1516.4 |
| Cu 30 keV | 4 | 8.331 / 7.531 / 7.071 | 1575.9 / 1532.8 / 1511.5 |
| Layered MoS₂/Si 100 keV | 1 | 26.738 / 25.770 / 24.954 | 3883.0 / 3740.5 / 3704.2 |
| Layered MoS₂/Si 100 keV | 4 | 21.863 / 19.460 / 18.608 | 3747.8 / 3719.1 / 3699.8 |

| Case | Candidate pairs | Bracketed pairs (Rayon → survivors) | Gathered pairs | Largest bracket output bytes (Rayon → survivors) | Largest packed payload plus indices, bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cu 30 keV | 31,987,140 | 31,987,140 → 13,422,421 | 13,422,421 | 25,999,584 → 11,928,696 | 113,322,612 |
| Layered MoS₂/Si 100 keV | 53,554,984 | 53,554,984 → 24,551,123 | 24,551,123 | 25,997,920 → 12,531,948 | 119,053,506 |
| HOPG 100% keep | 120,000 | 120,000 → 120,000 | 120,000 | 3,120,000 → 3,120,000 | 0 |
| HOPG 0% keep | 600,000 | 600,000 → 0 | 0 | 15,600,000 → 0 | 0 |

| Case | Arm | Window and slope s | Packing s | Bracket s | Gather s |
| --- | --- | ---: | ---: | ---: | ---: |
| Cu 30 keV | NumPy/Numba | 0.174 | 0.965 | 0.453 | 1.589 |
| Cu 30 keV | Rayon | 0.187 | 1.108 | 0.658 | 0.307 |
| Cu 30 keV | Survivor bracketing | 0.175 | 0.877 | 0.437 | 0.312 |
| Layered MoS₂/Si 100 keV | NumPy/Numba | 0.288 | 1.698 | 0.697 | 3.608 |
| Layered MoS₂/Si 100 keV | Rayon | 0.297 | 1.802 | 1.135 | 0.573 |
| Layered MoS₂/Si 100 keV | Survivor bracketing | 0.286 | 1.425 | 0.799 | 0.581 |

All same-arm timed arrays and reflection selection records matched the
instrumented replay. Both Ferrite arms matched bytewise for the ordered
gather inputs and outputs, spectra and reflection selections at both lane
counts. The installed-wheel tests also covered energy endpoints, layered
components and audits, and block admission on either side of the cutoff.

Packing remained visible in the stage attribution. A separate bounded
600,000-pair HOPG block on an Intel Core i7-13620H compared the existing
row/column projections with flat survivor indices. The latter used
`flatnonzero` to select directly from contiguous dense pair columns.
It retained the current native bracket and gather and reproduced the packed
fields bitwise. Across 12 interleaved samples per arm, median pack, bracket
and gather time changed from 32.20 to 26.59 ms at one lane and from 27.77 to
23.71 ms at four. It used 2,160,000 additional index scratch bytes for the
270,000 survivors. The qualified path uses row and column projections.

A native-only synthetic replay compared packing coupling table rows with
lookup through an existing flat survivor index. It reused the same
270,000 prebracketed queries, coupling tables and gather arithmetic.
Across 16 alternating samples per arm on the same Intel host, the direct
lookup gave bitwise-identical output and changed median gather time
including row preparation from 6.43 to 5.55 ms at one lane and from 3.82 to
3.32 ms at four. These times describe the bounded gather.

Adopt survivor bracketing within the existing Ferrite pair-mask and Rayon
opt-ins for admitted FP64 CPU incoherent node-grid blocks using the separate
native bracket binding. Empty admitted blocks skip both bracketing and
gathering. The dense fallback keeps its dense layout and full bracket.
Against the current Rayon arm, the whole-case median fell 4.5% and 5.9%
for Cu at one and four lanes, and 3.2% and 4.4% for layered MoS₂/Si.
Dense-control warm ranges matched at each lane count, and the empty-control
medians fell. The existing pair mask and segment-major reduction order
remain the numerical contract.

The scheduler recorded `FAILED` (exit `1:0`) after 33 min 57 s because
the pinned summary formatter received a stringified NumPy integer after
writing all 48 run records. The corrected reader validated all records,
including all 96 uninstrumented warm scores, and an independent census
confirmed the allocation, source revision, and bitwise parity across both
Ferrite arms and both lane counts.
