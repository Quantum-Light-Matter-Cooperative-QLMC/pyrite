# Complete CPU BremsLib lattice-share qualification (#1793)

## Fixture and parity

The case runs through the production driver from transport to final spectra.
It sends 16 point-beam primaries at 100 keV through 200 nm of HOPG and 300 nm
of silicon at 45°, with continuous inelastic transport, straggling, and
coupled BremsLib emission. Seed 1793, the per-electron transport core, a
1 × 1 mm detector at (0, 0, 10) mm, eight requested CXR families, and explicit
100-node line and 96-node continuum grids fix the comparison. Only the
lattice table correction is forced. Both arms use the existing CPU scorer.
The probe uses the radius and density values from the released HOPG and
silicon ELSEPA requests so that last-bit differences in the host's lattice
calculation cannot change which fixture tables the production resolver loads.

Both arms use the production corrected-table keys and the 256 MiB profile
cache. The first three regimes each require fresh corrected tables.
Partial preloads alternating entries from the same arm's complete profile
cache. The table-hit regime preserves the full corrected-table entries and
checks their reuse by object identity. This regime represents a repeated
case with the same production identity.

| Regime | Unique profile rows requested | Hits | Touched C / Si energy rows | Compiled profile / angular interpolation / angular integral calls |
| --- | ---: | ---: | ---: | ---: |
| Empty | 1,128 | 0 | 94 / 94 | 188 / 188 / 4 |
| Partial | 1,128 | 564 (50%) | 94 / 94 | 188 / 188 / 4 |
| Warm | 1,128 | 1,128 (100%) | 94 / 94 | 0 / 188 / 4 |
| Corrected-table hit | 0 | — | 0 / 0 | 0 / 0 / 0 |

Both corrected tables have shape 277 × 18 × 841. Production lattice kernel,
carbon table, and silicon table SHA-256 identities are
`c3e47b70d9260c9181e9ca496554f3630e0bd2aba4938356e986ef47082d6aa4`,
`96e2249059332f64229281bbf65eb61509b12ad96b69c39567527d394ddc9f91`, and
`07e5423a92f371aba21dac396d5978e7e38fd2cbe17b5be707b5cc1535eda46e`.

The installed Linux wheel matched Python byte for byte for staged DDCS and
SDCS, both energy axes, both continuum arrays, the line and characteristic
spectra, and the integrated continuum yield of
`1.770753711146558e-5 photons / incident electron / sr` over 1–99 keV.
The no-wheel run produced the same output and table hashes. Each arm
transported 34 HOPG and 86 silicon segments with matching array hashes
and requested profile rows in identical order. Cached rows retained
their original objects.
The assertions allow 128 binary64 epsilons relative for SDCS and final
continuum values to accommodate libm interpolation and angular reduction
roundoff. DDCS uses the same budget scaled by the parent node to allow
cancellation in the subtraction. Final zero bins must remain zero.

## Timing setup

PyRITE base `ee09f590c585609fff6db4bb76188e984f2304c4`, Linux x86-64,
Intel Core i7-13620H, CPython 3.13.18, NumPy 2.5.5, Numba 0.68.1,
OpenBLAS 0.3.34. The release wheel from the merged Ferrite batch has SHA-256
`3da7e1214cdb4adf84d5c270431dfee39df509f5b8576bd4df9564e736d699c8`.
Native source is identical between batch commit `b859f7995` and the base.
Pixi lock SHA-256
`95ed4f8b0251f447798c8aa29f9c5c6973c3b0bd65754362fe960c2820e07206`.

Run with the wheel on `PYTHONPATH`. Use `parity` for the installed-wheel
comparison and `fallback` with the wheel absent. For timing, run the
`python` and `ferrite` modes in fresh processes. Alternate arm order and
pass `--reverse` to both arms of every other pair.

```sh
export PYRITE_MC_BACKEND=cpu PYRITE_FP64=1
export PYRITE_FERRITE_CXR=0 PYRITE_FERRITE_RNG=0 PYRITE_FERRITE_BREM=0
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYRITE_FFT_THREADS=1
PYTHONPATH="$wheel_site" taskset -c 14 \
  pixi run --locked python .github/qualification/ferrite_lattice_case.py python
```

CPU 14 is a single logical core without an SMT sibling on this host. Warm
timings follow one first case per process and reuse its Numba code. The
first case starts with empty application caches and the existing Numba disk
cache. Case lowering is timed separately. Complete-case wall includes
transport and all scoring. The staging timer includes reflection weights,
cache lookup, NumPy/native conversions, and angular integration. It excludes
profile seeding and the outer corrected-table cache lookup. RSS is the
process high-water mark, including setup, captured at each sample and
reported as the maximum per arm.

Six alternating pairs were attempted. The first pair was excluded because
a sample's process CPU time fell below 97% of its pinned wall time. Every
retained warm sample had at least 99.5% CPU time. The retained pairs ran
Ferrite first, Python first, Ferrite first, Python first, then Ferrite first.
The probe reversed the cache-regime order in both arms of every even pair.

| Regime | Python case ms, median [min, max] | Ferrite case ms, median [min, max] | Paired wall reduction, median [min, max] | Python / Ferrite staging ms, median [min, max] |
| --- | ---: | ---: | ---: | ---: |
| Empty | 930 [684, 1073] | 537 [452, 838] | 33.5% [9.9%, 49.0%] | 669 [489, 790] / 266 [239, 486] |
| Partial | 622 [555, 1123] | 419 [382, 549] | 35.1% [24.4%, 51.9%] | 408 [360, 786] / 193 [183, 257] |
| Warm | 395 [364, 547] | 379 [299, 558] | 16.1% [−4.2%, 22.0%] | 171 [157, 277] / 110 [103, 212] |
| Corrected-table hit | 314 [205, 403] | 310 [196, 535] | −0.1% [−32.7%, 4.5%] | 0 / 0 |

Whole-case samples in ms, with columns in empty, partial, warm, table-hit
order within each arm.

| Pair | Python | Ferrite |
| --- | --- | --- |
| 2 | 930, 1123, 547, 403 | 838, 540, 558, 535 |
| 3 | 1073, 774, 481, 263 | 742, 549, 404, 263 |
| 4 | 684, 555, 364, 317 | 452, 419, 379, 377 |
| 5 | 807, 620, 383, 205 | 537, 382, 299, 196 |
| 6 | 954, 622, 395, 314 | 486, 403, 317, 310 |

| Cold or process-wide metric | Python | Ferrite |
| --- | ---: | ---: |
| Case lowering ms, median [min, max] | 294 [274, 355] | 315 [282, 375] |
| First case ms, median [min, max] | 2141 [1986, 3229] | 2173 [1811, 2573] |
| First-case staging ms, median [min, max] | 993 [901, 1466] | 812 [697, 875] |
| Max peak RSS MiB | 843.3 | 811.6 |

## Disposition

No-go for caller adoption from this fixture alone. Fresh-table staging
was consistently faster at 0% and 50% profile-cache hits and used about
32 MiB less process peak RSS. The table-hit path bypasses staging, and the
whole-case advantage varied for warm profiles and first cases. A caller
adoption decision needs its observed corrected-table miss rate and warm
profile mix. Keep Ferrite staging opt-in. Defer prepared log coordinates
and a monotone cursor. The miss-path timings establish a staging gain
without isolating either as a remaining hotspot.

The existing #1763 forced-native workflow step now runs the complete-case
parity probe on both wheel builders. Local Linux installed-wheel and no-wheel
parity passed. Hosted Linux and macOS results await publication.

## Ge/Si follow-up

The `--fixture ge-si` case exercises the same production path with 16
primaries at 65 keV through 120 nm of germanium and 260 nm of silicon at
30°. It uses seed 1793, the same detector and transport settings, and
96 continuum nodes from 1 to 64 keV. The probe pins the released germanium
and silicon ELSEPA request inputs. The HOPG/Si fixture remains the default.

On Linux x86-64, the installed wheel reproduced all six Python output
arrays, both layers' staged DDCS and SDCS, and the integrated continuum
yield of `2.5318321432295826e-5 photons / incident electron / sr` byte for
byte in every cache regime. Both arms transported 87 Ge and 83 Si
segments with identical row ordering. The probe touched 94 energy rows
per element. Empty, partial, and warm profile caches hit 0, 752, and
1,504 of 1,504 unique profiles, respectively. Fresh corrected-table
construction called the compiled angular interpolation 188 times and
the integration binding four times. Reusing corrected tables bypassed
all three native staging bindings. The existing numerical budget applies.

The Ge table digest was
`b56ed3f4eb99c54ee486c3d8543b94cba2de6f6929bb74033c9b7abe9fe52ba4`.
The silicon table and lattice kernel digests matched the HOPG/Si run.

The comparison used PyRITE `f70fd2a2a2cbe0db839c6acb8509a3d21c273065` on
the i7-13620H, pinned to CPU 13 without an SMT sibling. The batch-9
Linux x86-64 ABI3 wheel SHA-256 was
`074c4feb32530f3fca2b82ab1b404ee4e3c159f446323f3ff27be62edc441934`.
The Pixi lock and numerical library versions match the first fixture.
Use the same environment exports as above. Run each arm in a fresh
process and swap arm order and cache-regime order for even pairs.

```sh
probe=.github/qualification/ferrite_lattice_case.py
PYTHONPATH="$wheel_site" taskset -c 13 pixi run --locked python "$probe" --fixture ge-si python
PYTHONPATH="$wheel_site" taskset -c 13 pixi run --locked python "$probe" --fixture ge-si ferrite
```

Pair 2 had a warm sample with a process CPU-to-wall ratio below 97%.
The five retained pairs had minimum warm ratios of 99.2% or higher.
Time ranges are medians [min, max] in milliseconds. Positive paired
wall reductions favor Ferrite.

| Regime | Python whole case | Ferrite whole case | Paired wall reduction | Python / Ferrite staging |
| --- | ---: | ---: | ---: | ---: |
| Empty | 1,021 [941, 1,386] | 653 [625, 919] | 34.6% [2.4%, 52.9%] | 727 [684, 1,073] / 353 [329, 453] |
| Partial | 834 [809, 898] | 595 [543, 824] | 31.3% [−0.7%, 34.9%] | 539 [512, 590] / 278 [256, 445] |
| Warm | 493 [461, 544] | 453 [409, 507] | 11.7% [−7.3%, 17.1%] | 208 [191, 218] / 147 [133, 168] |
| Corrected-table hit | 281 [254, 317] | 288 [283, 329] | −3.9% [−18.3%, 9.4%] | 0 / 0 |

Whole-case samples in milliseconds, ordered empty, partial, warm, and
corrected-table hit in each cell.

| Pair | Python | Ferrite |
| --- | --- | --- |
| 1 | 941, 842, 461, 254 | 919, 595, 461, 287 |
| 3 | 1,134, 898, 544, 317 | 650, 617, 453, 329 |
| 4 | 1,021, 818, 472, 277 | 811, 824, 507, 327 |
| 5 | 956, 809, 496, 313 | 625, 550, 438, 284 |
| 6 | 1,386, 834, 493, 281 | 653, 543, 409, 283 |

Median first-case wall time was 2,721 ms for Python and 2,316 ms for
Ferrite. Median staging within those first cases was 1,239 and 835 ms,
respectively. Median case lowering was 354 and 369 ms. The maximum
process RSS across retained runs was 852.6 MiB for Python and 853.8 MiB
for Ferrite. Numba disk caches were already warm.

**Disposition.** The staging gain on corrected-table misses carries
over to Ge/Si with similar peak memory. Whole-case gains vary with
cache regime and timing variation is visible even in the table-hit
control, where neither arm stages. Keep Ferrite opt-in pending caller
measurements of the production miss rate and profile-cache mix.

The Ge/Si no-wheel probe matched the installed-wheel output hashes.
The HOPG/Si default still passed installed-wheel parity, and all 13
focused lattice-share tests passed. The second fixture is a manual
qualification using the existing forced-native workflow coverage.
