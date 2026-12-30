# `cr-density-matrix-split-operator`: abTEM frozen-phonon oracle

Evidence for issue #504. This page compares band populations from an independent wave-optics simulation with the density-matrix solver running the TDS kernel alone. abTEM has no electronic excitation.

- **Harness:** `checks/abtem_channeling_oracle.py`.
- **Case:** Si(110), 16.92 MeV, normal incidence, 293.15 K, 1 µm depth.
- **Record:** `docs/validation/check-records/abtem_channeling_oracle.jsonl` (verdict `pass`, revision `be673d11`).

## Oracle

The original anchor used abTEM 1.0.10 with the Lobato potential on a GPU via CuPy in single precision. At 1 µm, the CPU and GPU float32 means differ by 0.0022 in band 2, exceeding the previously reported 0.0003. The [double-precision rerun](#reruns-and-precision) compares GPU abTEM with the PyRITE density solver.

- **Crystal:** diamond-structure Si oriented so the (110) planes contain the beam direction `[1, −1, n]`.
- **Thermal vibrations:** each frozen configuration displaces every atom by an isotropic Gaussian with `a² = B/8π²` per axis (the Einstein model).
- **Supercell:** 8 true periods in `x`, so its plane-wave momenta are the solver's Bloch grid.
- **Projection:** at each exit plane the wave is projected onto PyRITE's Bloch states, $P_n(z) = \langle \sum_r \lvert \langle r n \mid \psi(\cdot, y) \rangle \rvert^2 \rangle_y$, then averaged over the frozen configurations in each run.
- **Interaction constant:** abTEM's `σ = 2π m λ e/h²` equals `e/(ħv)` to 8e-9 at 0.2–54.5 MeV.
- **Potential:** Lobato and Waasmaier–Kirfel Mott–Bethe `f^e` agree to 1e-3 for Si.

The solver runs with `tds_kernel` (`n_cells = 8`), with no sink (margin ∞) and `dz = 25 Å`.

## Model and convergence checks

Max |ΔP_n| over bands 0–3 and depths 0–1 µm:

| Variant | vs PyRITE | Notes |
|---|---|---|
| Random-string planes (atoms uniform in `y`, `z`) | 0.109 | Amorphous in-plane: static-disorder scattering at `q_y ≠ 0` that a crystal diffracts coherently. Rejected as an oracle. |
| Crystal `n = 7` | 0.179 | `[1 −1 7]` is close enough to a zone axis that the atom strings along the beam act coherently, as in axial channeling. Not planar. |
| Crystal `n = 11`, sampling 0.02 Å | 0.0057 | Planar regime. |
| Crystal `n = 15`, sampling 0.02 Å | 0.0064 | Within 0.0017 of `n = 11`, so converged in beam direction. |
| Crystal `n = 11`, slice 0.5 Å (vs 1 Å, paired seeds) | — | Changes populations by ≤ 0.0017. |
| **Crystal `n = 11`, sampling 0.0125 Å** | **0.0021** | **Anchor** (8 configurations). |
| PyRITE band `H` = 24 / 32 / 40 | — | Identical to 1e-4 over 1 µm. |

The residual is abTEM's grid. At 0.02 Å sampling its potential holds no Fourier components above ~157 Å⁻¹, and the antialias aperture removes scattering beyond ~105 Å⁻¹. Most of the large-`q` TDS tail acts on the ground band, which is centred on the nuclei. The ground-band gap at 1 µm falls from 0.0054 to 0.0019 when sampling goes from 0.02 to 0.0125 Å. The ratio, 0.35, matches the `(0.0125/0.02)² = 0.39` expected for truncating a `q⁻²` tail.

## Anchor

| z [Å] | abTEM bands 0–3 (± SEM) | PyRITE bands 0–3 |
|---|---|---|
| 0 | 0.3211 / 0 / 0.4462 / 0 | 0.3211 / 0 / 0.4462 / 0 |
| 5000 | 0.1813 / 0.0512 / 0.3719 / 0.0150 (± 0.0005 / 0.0002 / 0.0002 / 0.0001) | 0.1808 / 0.0515 / 0.3708 / 0.0150 |
| 10000 | 0.1161 / 0.0675 / 0.3142 / 0.0250 (± 0.0005 / 0.0006 / 0.0004 / 0.0002) | 0.1142 / 0.0675 / 0.3134 / 0.0251 |

The tolerance is 0.004 absolute over 1 µm, the sum of the oracle's systematic budget: grid ≈ 0.002, slicing ≤ 0.0017, statistics ≈ 0.0006. The measured value is 0.0021, so the check passes.

## Reruns and precision

In December 2026, issue #344 repeated the fine-grid case at revision `a8a0ff04dab5` with independent-atom potentials on both sides (`--independent-atom`, seed 504). The bonding correction added in #1177 is off because the Lobato potential has none.

Job 26055 at `c1e473247a36` ran the same case in GPU float64. Both the first eight configurations and the full set of 16 pass the 0.004 absolute limit. The comparison covers bands 0–3 at 21 depths from 0 to 10,000 Å in 500 Å steps.

Only the maximum absolute difference determines the verdict. The last column adds twice the standard error of the mean (SEM) at each band and depth before taking the maximum.

| Run | Configurations | Max abs. difference | Largest abs. difference + 2 SEM |
|---|---|---|---|
| GPU float64 (26055) | 8 | 0.00248 | 0.00375 |
| GPU float64 (26055) | 16 | 0.00283 | 0.00348 |
| CPU float32 (25719/25720) | 8 | 0.0031 | 0.0045 |
| CPU float32 (25719/25720) | 16 | 0.0032 | 0.0038 |
| GPU float32 (26038), both atom orders | 64 | 0.0018 | — |
| GPU float32 corrected to float64 | 64 | 0.0024 | 0.0029 |
| CPU float32 corrected to float64 | 16 | 0.0028 | 0.0035 |

- **The anchor is a GPU float32 result.** The harness atom order at `be673d117`, configurations 0–7, reproduces the anchor means and SEMs to printed precision. The anchor therefore holds eight configurations. The later atom order gives different draws for the same seed, but the two 32-configuration means agree within 0.0005.
- **float32 drifts.** On identical configurations 0 and 1 at 10000 Å (GPU float64 job 26042), GPU float32 lowers band 2 by 0.0014 and CPU float32 raises it by 0.0008. Summed population over 49 states is 0.9947 in float64, 0.9896 on the GPU and 0.9976 on the CPU. The offset varies by less than 0.00002 between the two configurations.
- **Correction check.** The last two rows subtract the mean float32 offset measured on configurations 0 and 1 at each depth and band. Job 26055 reproduced both float64 population arrays from job 26042 exactly. On the remaining configurations 2–15, the corrected CPU and GPU means differ from direct float64 by at most 0.000005 and 0.000020, respectively.
- **Residual after removing float32 drift.** The largest difference in both float64 comparisons occurs in band 0 at 7,500 Å. With 16 configurations, abTEM gives 0.143641 ± 0.000326 (SEM) and PyRITE gives 0.140810. The difference persists well beyond sampling error and stays within the budget for grid, slicing and statistics.

`run` now defaults to `--precision float64` and records the precision in each capture. GPU float64 takes about 10 minutes per configuration on an RTX 5080.

## Scope

- **Thickness:** the 1 µm thickness is far below the energy-loss scale (`ΔE/E ≈ 2e-5` at 17 MeV).
- **Not tested here:** electronic excitation, the dechanneling sink and energy loss. They are covered by `cr-dechanneling-collapse` and the solver's own tests.
- **Untested regimes:** other planes, other energies and diamond.
