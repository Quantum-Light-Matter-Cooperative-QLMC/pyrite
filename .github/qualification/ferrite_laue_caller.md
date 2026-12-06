# Ferrite Laue modes in the Ge DBR and Kossel caller

This [qualification for #1789](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1789)
exercises the production depth accumulator with a single perfect Ge slab.
The 100 keV beam sends 20 electrons through 2 µm of Ge with seed 1789.
The detector direction lies on the Ge Kα1 `(-4, 0, 0)` Kossel cone at 9,886 eV.
Both arms score identical transport rows on the same 501-node output grid
from 9 to 11.5 keV. The runner produced 1,551 segments.

## Caller and parity

The archive's [Laue reducer](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/56dc57a7607bb6fc78db136081ed79a12fab8113/crates/pyrite-spectrum/src/laue_modes.rs)
partitions flat output into disjoint row-major blocks. The landed wheel
traverses the grid serially and writes its requested outputs directly.
Both current arms prepare the polarization terms in Python. NumPy
broadcasts depth against photon energy and allocates arrays for both
polarizations. The native path packs the polarization terms per call
and computes transmitted intensity only where the caller needs it.

The production depth accumulator groups source contributions into 64 depth
bins and adds them across electron blocks. Its scorer works per admitted
reflection on a dense near-Bragg window, then deposits on the output
grid. The combined setup timer includes reflection selection, emitter
phases, and per-reflection depth weights. The scorer timer uses the same
prepared accumulator repeatedly and includes term preparation, packing,
mode evaluation, depth contraction, and deposition. The probe leaves
transport outside both intervals and does not change term caching or
thread scheduling.

Ferrite returned four DBR grids of 64 × 2,001–2,002 and two Kossel grids of
64 × 2,001 and 64 × 4,723. Both Kossel calls computed the complex cross term.
Dropping the emitter phases in the NumPy arm measurably changed the
characteristic output, confirming its standing-wave contribution.
Both final spectra had the same shapes, dtypes, and exact zero bins as
NumPy. The spectra differed in bytes. Maximum absolute error was
1.03 × 10⁻²⁵ for DBR and 4.24 × 10⁻²² for Kossel, around one binary64
epsilon of each peak. The check uses the existing Laue grid relative
tolerance of 5 × 10⁻¹³ and scales its 5 × 10⁻¹⁵ absolute tolerance by the
component peak to allow roundoff after signed contraction.

The existing forced-native suites cover near-Bragg mode grids, zero
depth and coupling, the complex Kossel cross term, an unsupported-grid
fallback, and default and GPU dispatch. Local Linux ran 41 tests with the
installed wheel, and 25 passed with 16 optional-native skips without it.

## Matched CPU timing

PyRITE `f70fd2a2a2cbe0db839c6acb8509a3d21c273065`, Linux x86-64,
Intel Core i7-13620H logical CPU 15, CPython 3.13.18, NumPy 2.5.5, and
one OpenBLAS thread. The release ABI3 wheel SHA-256 was
`074c4feb32530f3fca2b82ab1b404ee4e3c159f446323f3ff27be62edc441934`.
The probe warms each arm three times and then alternates arm order for
21 pairs. It emits each wall and process CPU sample in milliseconds;
the table retains only pairs with CPU time at least 97% of wall time
in both arms. The host preempted the scorer during much of this pass.

| Phase | Retained | NumPy ms, median [min, max] | Ferrite ms, median [min, max] | Paired wall reduction, median [min, max] |
| --- | ---: | ---: | ---: | ---: |
| Reflection and depth setup | 21/21 | 41.33 [39.08, 46.38] | 41.48 [39.49, 46.03] | −2.0% [−13.1%, 5.6%] |
| Prepared DBR and Kossel scoring | 3/21 | 364.68 [349.59, 371.02] | 233.12 [226.11, 240.14] | 35.3% [34.2%, 37.2%] |
| Setup plus scoring | 17/21 | 455.17 [419.15, 707.14] | 300.86 [287.14, 370.48] | 33.6% [28.2%, 56.6%] |

The unfiltered scorer medians were 825.35 ms NumPy and 503.40 ms Ferrite.
The corresponding process CPU medians were 414.44 and 252.59 ms.
The combined phase is a separate measurement, so its medians can
differ from the sum of independently measured setup and scorer medians.

```sh
export PYRITE_MC_BACKEND=cpu PYRITE_FP64=1
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYRITE_FFT_THREADS=1
PYTHONPATH="$wheel_site" taskset -c 15 pixi run --locked python \
  .github/qualification/ferrite_laue_caller.py
```

**Disposition.** Keep the existing opt-in. This measured many-bin Ge
caller gained in the prepared scorer and the combined interval. The
fixture leaves production coverage over other crystals, window sizes,
and CPU architectures open.
