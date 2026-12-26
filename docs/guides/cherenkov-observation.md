# Simulate and replay a Cherenkov observation

Use this experimental workflow to compare light from a thin dielectric
below and above the bulk Cherenkov threshold. You will record one calibrated
pulse per beam setting. All three spectra have units of **photons per
incident primary per eV** on a separate optical grid.

The example needs a working [PyRITE installation](getting-started.md).
Run the Python blocks in order in a writable directory. The CPU is
sufficient. The tiny sample checks the workflow and has no statistical
precision guarantee.

## Define the measurement

Use a centered point electron beam normal to a 1 µm thick, 2 µm radius
disk of amorphous silica in vacuum. The optical model assumes a constant
real refractive index of 1.46 over 1.5–3 eV. The detector covers
`x = 0.25…2.25 µm` and `y = −2…2 µm` in a plane 2 µm beyond the exit.
The calibration below is **synthetic**. For measured predictions you
would need independent evidence for both the material and the detector.

```python
import json
from pathlib import Path

import numpy as np
import pyrite as pr
from pyrite.beams import PointBunch, PointSpot
from pyrite.config import Cherenkov, FixedSampling
from pyrite.detectors import Detector
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.geometry import Footprint, Slab

response = CalibratedPulseEnergyDetector(
    energy_eV=np.array([1.5, 3.0]),
    efficiency=np.array([0.25, 0.75]),
    pulse_gain_v_per_j=1e8,
    calibration_id="synthetic ramp, isolated pulse",
)
window = Cherenkov.silica(detector=response, distance_um=2)
scene = pr.Scene(
    beam=pr.Beam(
        energy_keV=230,
        transverse=PointSpot(),
        longitudinal=PointBunch(),
        bunch_charge_pc=1.0,
        rep_rate_hz=5000.0,
    ),
    target=Slab(
        "sio2",
        10000,
        0,
        allow_normal_incidence=True,
        footprint=Footprint(0.004, 0.004),
    ),
    detector=Detector(),
    physics=pr.Physics(
        cherenkov=window,
        cxr_source="none",
        radiative_model="uncoupled",
        bremsstrahlung_model="eedl",
        inelastic_model="continuous",
        straggling=False,
        atomic_electron_deflection="none",
    ),
    numerics=pr.Numerics(sampling=FixedSampling(1, 1), seed=12),
)
result = pr.simulate(scene)
```

The transport slab uses ångströms for thickness and millimetres for
the square enclosing the disk. The optical scorer checks that **every**
charged history stays within the tested part of the disk. The scalar
`Detector()` controls the separate X-ray direction. The `Cherenkov`
record fixes the optical acceptance.

## Read the light and voltage

```python
score = result.optical
energy = score["energy_eV"]
for name in ("cherenkov_internal", "optical_joint", "collected"):
    print(name, np.trapezoid(score[name], energy), "photons per primary")
pulse = score["optical_detected"]
print(pulse["incident_joule_per_pulse"], "J per pulse")
print(pulse["expected_voltage_v"] * 1e9, "nV before saturation")
print(pulse["reported_voltage_v"] * 1e9, "nV reported")
print(pulse["average_absorbed_power_w"], "W absorbed")
```

- `cherenkov_internal` integrates the bulk Frank–Tamm source along the
  electron path. It vanishes below about 190.34 keV in this model.
- `optical_joint` estimates the escaped spectrum over the downstream
  hemisphere of an infinite film. The coherent field includes the two
  interfaces and changes of velocity. It can radiate below threshold.
- `collected` integrates the same field through the finite window.
  The area, distance and angular acceptance are already included.
- `optical_detected` applies bunch population, absorptance and pulse gain
  once. Repetition rate converts per-pulse energy to average power.
  No noise realization is drawn.

Do not sum these quantities, add a separate transition-radiation (TR)
spectrum, or multiply the window signal by a solid angle. The ordinary
X-ray spectra and totals keep their own grids and units.

To request the same aperture as a physical plane, replace only the scalar
detector. The detector center is 3 µm from the entrance in this example.

```python
from dataclasses import replace
from pyrite.detectors import PlanarDetector, PlanarPose

plane = PlanarDetector(PlanarPose((0.00125, 0, 0.003)), (0.002, 0.004))
planar = pr.simulate(replace(scene, detector=plane))
assert planar.spatial.optical is planar.optical
np.testing.assert_allclose(planar.optical["collected"], score["collected"], rtol=1e-11, atol=0)
```

## Keep the observation or replay the tracks

Use the observation store to revisit a pulse without transporting particles
or calculating the optical field again. The optional replacement calibration
must cover the same band. Here halving the gain halves the expected voltage.

```python
from pyrite.storage import ObservationStore, load_trajectories, save_trajectories
from pyrite.transport import simulate_trajectories

store = ObservationStore("disk", root=Path("observations"))
saved = store.load_optical(store.put_optical(result))
half_gain = replace(response, pulse_gain_v_per_j=5e7, calibration_id="half-gain control")
recalibrated = saved.rescore(response=half_gain)
np.testing.assert_allclose(
    recalibrated.expected_voltage_v, pulse["expected_voltage_v"] / 2, rtol=1e-11, atol=0
)

tracks = simulate_trajectories(
    scene.beam,
    scene.target,
    physics=scene.physics,
    numerics=scene.numerics,
    detector=scene.detector,
)
path = save_trajectories(tracks, Path("disk.h5"))
replayed = pr.score_spectra(load_trajectories(path, stream=True))
np.testing.assert_allclose(replayed.optical["collected"], score["collected"], rtol=1e-11, atol=0)
```

Use a new path for a new capture. Replay checks the API capture’s row
fingerprint one column at a time, then scores whole electron histories
so the amplitudes of a single passage stay together. It preserves the
recorded detector and continuum selection, including `brem_source="none"`.
Recalibrate a stored observation for a different gain. Rerun the scene
for a different aperture or material.

## Run both energies from the CLI

Save the complete measurement, including both model identifiers, material
response and calibration. Transport uses one seed per energy in list order.
The default repetition rate is 5,000 Hz. Changing it changes the mean
powers and the campaign identity, while the isolated pulse stays the same.

```python
request = {
    "beam_energy_keV": [175, 230],
    "histories": 1,
    "seed": 11,
    "bunch_charge_pc": 1.0,
    "rep_rate_hz": 5000.0,
    "cherenkov": window.to_record(),
}
Path("disk.json").write_text(json.dumps(request, indent=2), encoding="utf-8")
```

```bash
pyrite run --cherenkov disk.json --dry-run
pyrite run --cherenkov disk.json --trajectories captures -o json
```

Pass the file written by Python directly to `--cherenkov`. Rewriting
decimal fields as integers (for example, `2.0` as `2`) changes the canonical
measurement record and fails its identity check.

Copy `payload.stem` from the JSON into `STEM`. With the bundled catalog,
the following are representative values for this specific one-electron
sample. The two voltages use the synthetic gain.

| Beam (seed) | Bulk photons | Downstream estimate | Window photons | Expected pulse |
| --- | ---: | ---: | ---: | ---: |
| 175 keV (11) | 0 | 0.00070941 | 0.00023212 | 28.67 nV |
| 230 keV (12) | 0.00582161 | 0.00267674 | 0.00074959 | 96.24 nV |

```bash
pyrite checkpoint cherenkov STEM
pyrite run --cherenkov disk.json -o json
pyrite trajectories score captures/STEM --checkpoint-dir replay --max-segments 1
pyrite checkpoint cherenkov STEM --checkpoint-dir replay -o json
```

A complete resume reports `payload.computed = 0`. To replace a replayed
result, pass `--overwrite` to `trajectories score`. To rerun transport,
use `run --recompute`. Captures have separate overwrite protection.

For the API capture, `pyrite trajectories score disk.h5` writes
`disk.npz`. Read the three spectra
on `optical_energy_eV` and the pulse in `metadata["optical"]["optical_detected"]`
after parsing the JSON metadata.

To regenerate **only the X-ray components** in place, use the same stem
without a catalog profile or grid overrides. Each command requires the
recorded grids, history counts and transport tables. The optical score stays
unchanged. If the tables changed or you want a different number of primaries,
run the complete campaign again using the new settings.

```bash
pyrite checkpoint recompute brem STEM --redo-all
pyrite checkpoint recompute cxr STEM --redo-all
pyrite checkpoint cherenkov STEM
```

For a [configured remote target](../repo-design/cli/cli-reference-remote.md),
pin a clean checkout and use its 12-character revision in place of `SHA12`.
Choose a CPU target or one NVIDIA GPU.

```bash
pyrite remote sync --pin --target TARGET
pyrite run --cherenkov disk.json --remote --target TARGET --deployment SHA12 --trajectories --wait
pyrite remote trajectories --root deployments/SHA12/pyrite-output/trajectories pull STEM --target TARGET --yes
```

`--wait` pulls the checkpoint. The final command separately transfers
the complete trajectories. See the [run reference](../repo-design/cli/cli-reference-run.md)
and [saved-trajectory guide](saved-trajectories.md) for options.

## When a run is refused

Use fixed primary counts, a centered, monoenergetic point beam at 175 or
230 keV, the flat lossless disk above, and a distance of 1 or 2 µm. At 1 µm
move the optional plane center to `z = 0.002 mm`. Every in-band calibration
knot must lie on the 33 optical nodes. No standalone TR, coupled radiative
loss, added filters, pixel acquisition, multilayer, resonance or extrapolation
is supported.

An electron that turns back, leaves the disk, exceeds the path limits or
fails the energy budget invalidates the run. Keep the refusal in your study
record. Selecting new seeds until a batch passes would bias an ensemble.

The [matched disk study](../validation/radiation-physics/cherenkov-bent-disk.md#production-elsepa-crossings)
met the 5% target for accepted broadband photons in the tested windows.
The downstream hemisphere estimate differed by up to 7.56% on those eight
paths. Neither result establishes accuracy for arbitrary apertures or
measured silica. See the [physical limits](../research/physics/production-cherenkov.md)
for the path cuts and energy bound.
