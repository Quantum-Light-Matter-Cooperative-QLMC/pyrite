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
