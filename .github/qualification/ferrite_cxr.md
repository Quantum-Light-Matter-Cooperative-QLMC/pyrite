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

Keep Ferrite CXR opt-in. The hosted CPU run measured a smaller peak RSS
and a slower warm median, with no integrated yield difference. The
numerical result supports retaining the opt-in path while larger tests
remain responsible for broader adoption decisions.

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
