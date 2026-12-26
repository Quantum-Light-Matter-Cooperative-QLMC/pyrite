(from-emitted-photons-to-pixel-counts)=
# Acquire expected and realized pixel counts

Use [From X-rays to detector counts](../notebooks/designing/06-detector-counts.ipynb)
for the guided, editable example, its complete public-API source and captured
images. This recipe assumes a physical beam and target are already configured.
For filter attenuation, Timepix response and band signal-to-background estimates,
continue with [Will the PXR line survive my detector?](../notebooks/designing/15-pxr-signal-background.ipynb).

For an isolated optical pulse through a single window, use the
[Cherenkov observation guide](cherenkov-observation.md). It uses a separate
calibration and has no pixel-count acquisition.

## Configure and acquire

1. Construct a `PlanarDetector` with a `PlanarPose` and `PixelGrid`, and put it
   in the geometry-only `Scene`. Set distance and pixel pitch in **mm** and
   pose angles in **degrees**; these determine pixel rays and solid angles.
2. Construct an `Observation` selecting that detector, a response model,
   `AngularSampling` and an `Acquisition`. Declare exposure in **s**, measured
   energy-bin edges in **eV**, and a seed for `mode="poisson"`.
3. Pass `observation=observation` to `simulate`. Keep physical bunch charge and
   repetition rate separate from the sampled transport histories.
4. Call `result.acquire(region=(slice(None), slice(None)),
   components=("cxr", "brem", "characteristic"))` for the complete panel and
   explicitly selected source components. Reshape `batch.expected.sum(axis=-1)`
   and `batch.total_counts` to the panel's pixel shape to compare fractional
   expectations with integer realized counts.

Use the [independent-observation recipe](../reference/python-scene-recipes.md#compose-independent-observations)
for runnable construction and repeated acquisitions from one source result.
The [observations API reference](../reference/python-api/observations.md)
owns signatures; [finite-filter composition](../reference/python-scene-recipes.md#place-a-finite-filter-over-detector-pixels)
covers plates between source and detector.

## What has been counted?

`IdealPhotonCounter()` registers one event per incident photon with unit
efficiency and no energy broadening. It is an idealization, not a Timepix
hardware model. Pixel acquisition integrates pixel solid angle, applies the
response and multiplies by the physical source-electron population.
**Do not multiply acquired counts by solid angle or beam current again.**
Configured finite filters attenuate pixel rays before response and counting.

Only events in the selected reporting interval appear in the images. Underflow,
overflow and below-threshold expectations remain separate in the batch; a
windowed image is not the all-energy photon yield. See
[detector-response accounting](../physics/detectors/detector-response.md#native-measured-bins-and-counting-acquisition)
for units, response models and reporting-bin conventions.

## Resolution and limits

Angular tiles share source spectra across pixel-centre rays. A fine pixel grid
does not imply equally fine angular scoring. Refine histories, angular tiles,
energy grids and reflection coverage before quantitative use. Changing an
acquisition seed creates another count realization from the same estimated
source; it does not create an independent transport simulation. Poisson
fluctuations exclude source-estimation uncertainty, calibration uncertainty and
external backgrounds.

For campaign observations saved alongside checkpoints, use the
[pixel-observation reference](../reference/results-and-apps.md#pixel-detector-observations).
The earlier fixed CPU example remains downloadable as a
{download}`script <../examples/detector_observations.py>` with its
{download}`cached output and provenance <../examples/data/detector_observations.json>`;
its bounded sampling is illustrative, not a convergence or calibration study.

## Estimate relative exposure from a count image

The {download}`PyMC example <../examples/count_inference.py>` reads the cached
16 × 16 expectation above. It draws a new Poisson image at 1.25 times the
reference exposure with seed 2195. Run it from a Linux x86-64 checkout with
the optional `inference` environment. No simulation or table download is
needed.

<!-- verify: skip (standalone Python example in the optional Pixi inference environment) -->
```bash
pixi run --locked -e inference python docs/examples/count_inference.py
pixi run --locked -e inference test --slow tests/dev/test_count_inference.py
```

Let $\mu_i$ be the expected counts in pixel $i$ over the single 500–4000 eV
reporting window. For a positive dimensionless exposure ratio $s$, assume
independent counts $y_i\sim\mathrm{Poisson}(s\mu_i)$. A Gamma prior with
shape 2 and **rate** 2 gives a Gamma posterior with shape $2+\sum_i y_i$
and rate $2+\sum_i\mu_i$. This gives an exact check of the sampled mean
and standard deviation. The script uses four serial chains with seed 42
and prints the central 95% posterior interval. The injected ratio is fixed
before drawing the data, so the posterior mean can differ from it.

For another acquisition, pass `fit_exposure` a reference image from
`batch.expected.sum(axis=-1)` reshaped to the panel and a separate integer
image. Match the pixel selection and order, reporting window, detector
response and source components. Use realized counts for the observation.
Pixels with no events still constrain the exposure when their expected
counts are positive. A positive count at zero predicted rate contradicts
this model.

This fit treats the simulated image as fixed. Its interval includes counting
uncertainty only. Transport sampling error, background, response calibration
and source intensity uncertainty require additional modeling. A common
intensity change is indistinguishable from a change in exposure here.
