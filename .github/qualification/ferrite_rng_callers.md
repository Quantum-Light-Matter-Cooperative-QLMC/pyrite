# CPU Philox qualification in photon histories and planar channeling

With a compatible optional Ferrite wheel, CPU execution batches each photon generation's
Philox construction and two flight draws in Rust. Each stream continues at
draw three for collisions. Planar MCWF uses the same native generator per
electron. Both callers use NumPy when the wheel is absent or incompatible.
Set `PYRITE_FERRITE_RNG=0` to select NumPy or `1` to require Ferrite on CPU.
The existing counter streams still require explicit opt-in. Device dispatch
is unchanged.

## Complete caller timings

Linux x86-64, Core i7-13620H, logical CPU 3, CPython 3.13.18, NumPy 2.5.5,
Rust 1.93.1 release ABI3 extension, bundled catalog. Peak process RSS across
all three arms was 270,868 KiB. The table reports median wall milliseconds
[min–max] and median within-round speed ratios over 12 warm rounds.
One warm-up per arm preceded timing. Starting order rotated each round.
The original arm used the Python implementations from `4e0de6595` of
`track_photon_histories`, `_flight`, `_assemble`, `scatter_direction` and
`MCWFSolver` in the same process. The other arms used the revised Python
code with the RNG switch off and on before enabling automatic selection. All three gave identical SHA-256
digests of field names, shapes, dtypes and output bytes on every call.

| Workload | Original | Revised NumPy | Revised Ferrite | NumPy / Ferrite (revised) | Original / Ferrite |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thin Cu | 68.75 [65–101] | 54.92 [52–94] | 24.13 [23–63] | 2.27× | 2.83× |
| Layered Cu/Si | 87.37 [85–98] | 72.73 [70–76] | 63.81 [60–89] | 1.16× | 1.38× |
| Planar Si(110) | 461.90 [443–598] | 307.07 [300–323] | 297.32 [287–491] | 1.04× | 1.54× |

Photon runs include validation, lineage, navigation, conditional collisions,
relaxation, daughter generations and ledger assembly. Seed 341, normal
incidence, 1 keV photon and electron cutoffs. Thin Cu uses 4,096 photons at
30 keV through 1 µm. Layered Cu/Si uses 1,024 photons at 60 keV through
200 µm Cu and 800 µm Si. Planar runs include all 200 steps of
`MCWFSolver.run` for 1,000 electrons at 17 MeV, seed 7, 1 mrad divergence,
1 µm depth, four cells and order eight. Timings exclude fixture and solver
construction, imports, hashing and campaign I/O.

## Attribution and limits

- The thin queue benefits most from cheaper streams. A separate nine-pair
  comparison against constructing Ferrite generators individually gave
  1.09× for batching in thin Cu and 1.02× in layered Cu/Si.
- In the original 512-photon layered profile, collisions took 61 of 72 ms.
  Two generic cross products per scattering rotation took 14 ms. The
  revised scalar three-vector products retain operation order. A single
  source per history now scatters incident energy directly into sorted
  rows. Multiple sources retain ordered `fsum`.
- In the original 2,000-electron profile, jump candidates took 426 of
  1,080 ms. The solver now caches the two possible lag maps, builds each
  needed matrix once per jump, and shares the plane with the loss calculation.
  Both arms also compute stream keys in one vectorized call. These changes
  account for most of the gain. A separate nine-pair run under variable
  load gave 0.96× for Ferrite versus revised NumPy on planar MCWF.
  Treat the incremental planar RNG benefit as inconclusive.

## Repeating the comparison

With the release extension or wheel on `PYTHONPATH`, the
[paired harness](ferrite_rng_callers.py) compares the two current arms
in nine alternating warm pairs and checks every output digest. It requires
the default to select Ferrite before timing it against the explicit NumPy
override. The historical control above came from a separate three-arm run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
pixi run --locked taskset -c 3 python .github/qualification/ferrite_rng_callers.py
pixi run --locked python .github/qualification/ferrite_numpy_rng.py
```

## Default selection with the built wheel

The same Linux ABI3 wheel was unpacked into an isolated directory for
both interpreters. Its SHA-256 was
`a1de2ca049833de272133a41fecb6fc13b1b990d200f24f2b89c6773d40edaad`.
All three output digests matched the original run on both interpreters.
The table shows median paired speedups of automatic selection over
`PYRITE_FERRITE_RNG=0` using the revised callers, nine pairs each.

| CPython | Thin Cu | Layered Cu/Si | Planar Si(110) | Peak process RSS |
| --- | ---: | ---: | ---: | ---: |
| 3.13.18 | 2.31× | 1.18× | 1.05× | 270,480 KiB |
| 3.14.10 | 2.23× | 1.19× | 1.05× | 285,836 KiB |

The machine was shared. The 3.13 thin-Cu default times spanned 25–64 ms
and the NumPy times spanned 60–160 ms. Interpret ratios within each
paired run. The table does not measure interpreter performance differences.
