# Capabilities and maturity

This inventory describes available paths and their limits, using the maintained
model references below. **Available does not mean validated:** the generated
[validation summary](../validation/status-summary.md) reports evidence and human
sign-off separately; the [domain inventories](../validation/domain-inventories.md)
link each claim to its authoritative ledger record.

| Model or effect | Availability | Scope and limits | Model and evidence |
|---|---|---|---|
| Elastic electron scattering and collision stopping | Default | Independent electron flights; ELSEPA elastic tables and SBETHE material stopping. Upstream beamline transport and space charge are excluded. | [Electron transport](beam-transport/electron-transport.md); [transport evidence](../validation/ledger-transport-background.md) |
| Shell soft/hard inelastic events | Conditional default | Automatic selection requires covered shell data for every layer and the supported transport configuration. Other cases use continuous loss; missing required reference tables raise. | [Selection and supported paths](beam-transport/shell-soft-hard-transport.md#configuration); [shell evidence](../validation/beam-transport/shell-soft-hard-transport.md) |
| Secondary electrons | Opt-in | Shell-collision secondaries use generation-based transport with explicit tracking thresholds and resource limits. Coherent spectra with secondary transport are refused. | [Secondary electron transport](beam-transport/shell-soft-hard-transport.md#secondary-electron-transport); [secondary evidence](../validation/beam-transport/shell-secondary-transport.md) |
| Pair conversion and positron transport | Opt-in | Coupled hard-photon cascades can create pairs; positron transport requires its own tables and explicit selection. This is not general photon multiple-scattering transport. | [Pair conversion](radiation-physics/hard-bremsstrahlung-events.md#pair-conversion-of-hard-photons), [positrons](beam-transport/positron-transport.md); [transport ledger](../validation/ledger-transport-background.md) |
| PXR and CBS lines | Default | First-order kinematic emission on the exact electron-recoil root (#1099). Physical flights and electrons normally add as intensities; the [central-ray screen](radiation-physics/coherent-radiation.md#runtime-kinematic-screen) selects experimental joint photon fields in eligible strong-mixing cases. | [Coherent radiation](radiation-physics/coherent-radiation.md); [coherent-physics evidence](../validation/ledger-core-coherent-physics.md) |
| Trajectory and bunch coherence | Opt-in | Phased tracking preserves trajectory phase with physical bunch-population weighting and geometry-dependent offset averaging; consumer restrictions apply. | [Coherent-emission tracking](radiation-physics/coherent-emission.md); [coherence evidence](../validation/radiation-physics/coherent-emission.md) |
| Bremsstrahlung and characteristic radiation | Default, requires tables | Missing BremsLib tables stop a default campaign. [Fallback to EEDL](../guides/physics-fallbacks.md) requires explicit opt-in. The characteristic cascade supplies a separate line component. | [Bremsstrahlung](radiation-physics/bremsstrahlung.md), [characteristic radiation](radiation-physics/characteristic-radiation.md); [radiation evidence](../validation/ledger-transport-background.md) |
| Planar quantum channeling | **Experimental** opt-in run integration | The [admission table](../reference/quantum-api.md#admission-and-the-unadmitted-opt-in) limits default runs. The channeling zone and source run on CPU. Native continuation can use CUDA. Admission covers a specific observable. | [Experimental planar guide](../guides/experimental-planar-channeling.md); [channeling evidence](../validation/ledger-channeling.md) |
| Axial channeling and vortex inputs | **Experimental** diagnostics and restricted runs | The default [axial admission rules](../reference/quantum-api.md#admission-and-the-unadmitted-opt-in) cover two calibrated silicon cases. Other cases require explicit acceptance of unquantified accuracy. A diagnostic alone does not establish admission. | [Experimental axial guide](../guides/experimental-axial-channeling.md); [axial evidence](../validation/channeling/cr-axial-2d-eigenproblem.md) |
| Photon escape and detector response | Default source escape; downstream response | Straight-ray attenuation and passive bulk dispersion. Detector acceptance, efficiency and measured-energy redistribution follow source scoring; general photon scattering, interface optics and feedback on electrons are excluded from this escape model. | [Photon escape](radiation-physics/photon-escape-and-dispersion.md), [detector response](detectors/detector-response.md); [detector evidence](../validation/ledger-detector-forward-models.md) |
| Cherenkov and joint optical field | Experimental, off by default. 175 or 230 keV primary electrons, 1.5–3 eV, one calibrated downstream window | Lossless 1 µm silica disk with fixed index and restricted tracks. Only the tested windows meet the 5% study target. Separate TR is refused. | [Run and replay](../guides/cherenkov-observation.md) · [Matched disk evidence](../validation/radiation-physics/cherenkov-bent-disk.md#production-elsepa-crossings) |
| Transition radiation | Opt-in planar-stack TR and CTR; off by default | Flat interfaces, dielectric-band and coherence limits apply; default omission bounds are observable-dependent. | [Model and limits](radiation-physics/transition-radiation.md); [TR/CTR demo](../guides/transition-radiation-demo.md); [detected omission bound](../validation/radiation-physics/tr-detected-omission-bound.md) |

## Beam-energy validity

Electron (and positron) beams outside channeling. "Benchmarked" names the
external comparison behind the tier; the ledger rows carry the evidence and
none is human signed-off.

| Beam energy | Physics state | Benchmarked against | Known limits |
|---|---|---|---|
| ≤ 1 MeV | ELSEPA elastic, SBETHE stopping, shell soft/hard events, coupled BremsLib radiative loss | Geant4 TestEm5 full track, W/Si at 300 and 800 keV; ESTAR stopping | EUV/soft X-ray transition radiation not omissible ([TR decisions](radiation-physics/transition-radiation.md#decisions)) |
| 1–30 MeV | As above on BremsLib's complete grid, with the Seltzer–Berger e–e term and Ter-Mikaelian suppression | TestEm5 W 100 µm / Si 1 mm at 3, 10, 30 MeV (`mev-full-track-transport`); ESTAR collision/radiative stopping and CSDA range; Seltzer–Berger spectra (`brem-source-comparison`); EPDL pair totals | Forward soft X-rays need the opt-in TR component; photons are attenuated, not transported (thick-target warning above 0.05 X₀, #341) |
| 30–100 MeV | BremsLib extension rows (library SDCS to `k/T` = 0.95; tip and `k > 0` angles modelled, `bremslib-high-energy-extension`); uncoupled radiative loss refused unless `radiative_model="uncoupled"` | TestEm5 at 50 and 100 MeV (W θ_rms excepted: Geant4's point-nucleus Mott correction); ESTAR to 100 MeV; Seltzer–Berger reported, not gated | Filled tip `k/T > 0.95` 0.6–1.9× Seltzer–Berger at 100 MeV; inner-shell ionization may double-count the density effect above ~10 MeV ([closure note](../validation/beam-transport/penelope-shell-rate-closure.md)); TR dominates forward keV continua below 25–30 keV |
| > 100 MeV to 1 GeV | Outside production coverage. SBETHE still covers collision stopping. Released ELSEPA and coupled BremsLib tables end at 100 MeV. | [Experimental elastic panels](../validation/beam-transport/high-energy-elastic.md) for Si and W at 300 MeV and 1 GeV. Unsuppressed Seltzer–Berger first moments agree with ESTAR radiative stopping within 0.15% at those points. | [Bulk LPM and dielectric suppression](radiation-physics/hard-bremsstrahlung-events.md#experimental-high-energy-partition) are available for host energy partitions only. [Host photon angles](../validation/radiation-physics/high-energy-brem-angular.md) are experimental through 10 GeV. The [primary slab comparison](../validation/beam-transport/high-energy-full-track.md) failed four of 32 TestEm5 gates. |
| > 1 to 10 GeV | Outside production coverage. SBETHE also ends at 1 GeV. | Experimental Si and W elastic panels at 3 and 10 GeV. Against [ESTAR](https://physics.nist.gov/PhysRefData/Star/Text/ESTAR-t.html), an extended SBETHE grid agrees within 1.14% for collision stopping at 1, 3, 5 and 10 GeV. Unsuppressed Seltzer–Berger first moments agree within 0.15% for radiative stopping at 3 and 10 GeV. | The extended stopping grid and shell partition still need integration and full-track checks. The native ELSEPA angular grid misses the forward peak. |

**Numerical limits.** The line kernel uses cancellation-free Doppler factors
at all energies. CPU tests cover 30, 100 and 300 MeV, 1 and 10 GeV including
exact forward emission. The in-medium solver has a separate convergence
limit. At 1 mrad with a Si-like decrement, both precisions reject the
50 keV test line from 300 MeV onward and recover the 500 keV line.
These tests give no transport or line-yield guarantee above 100 MeV.

The campaign warning above 0.05 radiation lengths also applies above
100 MeV. For thin targets, formation across flights and interference
between interfaces still matter. The [transition-radiation bounds](radiation-physics/transition-radiation.md#decisions)
through 100 MeV cannot be extrapolated to higher beam energies.

Channeling ([#56](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/56)) and coherent PXR/CBS line couplings above ~1 MeV photon energy (#249) are tracked separately.

Explore the 1–30 MeV tier in the
[classical MeV radiation tutorial](../notebooks/specialized/16-classical-mev-radiation.ipynb),
which compares directional PXR/CBS, bremsstrahlung and transition radiation
from a thin silicon film.

Research designs may describe later tiers alongside implemented outcomes. Use
the linked run-surface restrictions for execution support, and the ledger for
the evidence behind a numerical claim. No maturity label in this table promotes
a ledger status or replaces formal human sign-off.
