# Optical wavefront propagation and a calibrated pulse detector (preliminary)

These **opt-in, separately staged** numerical building blocks implement limited
portions of [#616](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/616)
and [#617](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/617).
They are **not** a validated end-to-end CTR bunch-length diagnostic. They do
not modify the optical/X-ray continuum floor, the production TR component,
existing detector defaults, or the current planar TR/CTR source (#615).

## Monochromatic vacuum wavefront (#616)

`pyrite.montecarlo.spectrum.optical_wavefront.OpticalWavefront` contains a
complex electric **phasor** $\mathbf E_\parallel(x,y;\omega)=(E_x,E_y)$ in V/m,
with one photon energy in eV and sampling pitches $\Delta x,\Delta y$ in m.
The reference plane is $z=z_0$, normal to the **positive z** propagation
direction. The time convention is $\exp(-i\omega t)$; $E_z$ is determined for
each outgoing plane-wave component by $\mathbf k\cdot\mathbf E=0$.

`propagate_vacuum` applies the vector angular-spectrum propagator independently
to both tangential components:

$$
\widetilde E_{x,y}(k_x,k_y,z+\Delta z)
=\widetilde E_{x,y}(k_x,k_y,z)\exp(i k_z\Delta z),\quad
k_z=\sqrt{(\omega/c)^2-k_x^2-k_y^2},\quad
\operatorname{Im} k_z\geq0.
$$

The propagation is forward-only: negative distances are refused to avoid
unbounded amplification of evanescent waves. The FFT imposes a *periodic*
transverse window, so insufficient zero padding causes wraparound artifacts.
Neither propagation nor the data class supplies an optical source or chooses
the source mesh/window. For high-NA polarization or exact physical metal
apertures, solve the vector boundary conditions first. An inverse transform of
an **intensity-only** far-field TR spectrum cannot recover this input.

`apply_pupil` optionally applies a 2-D **amplitude** transmission in [0,1],
a spatial phase mask in radians and a constant passive 2x2 Jones matrix.
These are paraxial thin-plane operators. They do **not** model induced metal
currents, diffraction radiation from a beam missing an aperture, physical lens
aberrations, mirror geometry or calibrated optics. Jones singular values must
not exceed one. A hard-edged mask requires spatial-grid/padding convergence.

`forward_power_w` integrates the outgoing propagating normal Poynting flux
for a calibrated **monochromatic** phasor, including the longitudinal field:

$$
P_+=\frac{\Delta x\Delta y}{2 Z_0 N_xN_y}
\sum_{k_x^2+k_y^2<k_0^2}\frac{k_z}{k_0}
 \bigl(|\widetilde E_x|^2+|\widetilde E_y|^2+
       |\widetilde E_z|^2\bigr),\qquad
\widetilde E_z=-\frac{k_x\widetilde E_x+k_y\widetilde E_y}{k_z}.
$$

This result is in W and **cannot** be converted to J/pulse or photons/eV
without a specified temporal/spectral-field Fourier convention. Do not confuse
it with #615's outgoing `photons/eV/sr` intensities. Vacuum propagation and
FFT kernels accept an `xp` array backend; NumPy and CuPy are covered by
[remote parity evidence](#device-resident-field-operators-and-cuda-parity).

## Calibrated optical single-pulse energy channel (#617)

`pyrite.detectors.optical_energy.CalibratedPulseEnergyDetector` accepts measured,
explicitly identified spectral **energy-absorption fraction** $\eta(E)$ in
[0,1] over a strictly bounded photon-energy band, a single-pulse voltage gain
$G$ in V/J, optional electronics RMS noise in V and a positive saturation
voltage. There are **no** inferred optical constants or X-ray detector QE
fallbacks. The input to `predict` must already have been integrated over the
source, instrument acceptance and collection region:

$$
\Phi_{\rm collected}(E)\ \ [\mathrm{photons/(eV\,pulse)}],\qquad
U_{\rm incident}=e\!\int\!E\Phi(E)dE,\qquad
U_{\rm absorbed}=e\!\int\!E\eta(E)\Phi(E)dE,\quad
V_{\rm peak,expected}=G U_{\rm absorbed}.
$$

Here $E$ is numerically in eV and $e=1.602176634\times10^{-19}$ J/eV.
The integrals use trapezoidal quadrature on the **physical energy grid**:
`predict` accepts *spectral density*, not per-bin photon counts, and does not
extrapolate the calibration even for zero-valued samples. The readout separately
reports expected voltage and clipped voltage, an RMS-noise magnitude without
adding random noise, and a SHA-256 fingerprint of the calibration. If a
repetition frequency is given, it reports average incident/absorbed **optical
power** in W without misapplying a pulse V/J gain as a DC V/W responsivity.
Readings also report the collected photons per pulse $\int\Phi\,dE$. Temporal
response, AC coupling, pulse trains and digitized counts are the separate
operators below; integration gates, thermal recovery, shot noise and instrument
polarization are not modeled.

### Converting a collected spectrum

Before calling `predict`, convert a photon density per unit of spectral
coordinate $x$ to $\Phi(E)=\Phi_x(x)|dx/dE|$. This preserves the number
of photons per pulse in corresponding intervals. Use vacuum wavelengths
and ordinary frequency, with $h$ in eV s and $c$ in m/s.

| Coordinate $x$ | Energy in eV | Multiply the density by |
| --- | --- | --- |
| Frequency $\nu$ in Hz | $h\nu$ | $1/h$ |
| Wavelength $\lambda$ in m | $hc/\lambda$ | $\lambda/E$ |
| Wavenumber $\sigma=1/\lambda$ in inverse metres | $hc\sigma$ | $1/(hc)$ |

For photons per nm use $\lambda$ in nm in the multiplier and $hc$ in
eV nm in the energy conversion. Reverse an increasing wavelength grid
and its associated samples to obtain increasing energy. A dimensionless
absorptance curve only needs the coordinate change and reordering.
For bin totals, preserve each count and transform the bin edges before
dividing by the new energy width. Check quadrature convergence separately
when converting bin averages to nodal densities.

The source already accounts for bunch charge. An exposure containing
$M$ identical complete pulses collects $M U_{\rm absorbed}$ joules.
Use the actual pulse count for a short gate. Repetition rate converts
energy per pulse to average power. The temporal response below determines
how overlapping pulses contribute to a voltage sample.

Minimal *synthetic* use (these values are not a measured calibration):

```python
import numpy as np
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector

detector = CalibratedPulseEnergyDetector(
    energy_eV=np.array([0.2, 0.5, 1.0]),
    efficiency=np.array([0.25, 0.5, 0.7]),
    pulse_gain_v_per_j=1e9,
    calibration_id="synthetic demo: NOT a real detector calibration",
)
energy = np.linspace(0.2, 1.0, 101)
collected_photons_per_eV_per_pulse = np.ones_like(energy) * 1e6
reading = detector.predict(energy, collected_photons_per_eV_per_pulse, repetition_hz=1e6)
print(reading.absorbed_joule_per_pulse, reading.expected_voltage_v)
```

### Temporal response, pulse trains, AC coupling and counts

`pyrite.detectors.optical_temporal.DetectorTemporalResponse` is the measured
linear impulse response of the whole channel, normalized to its isolated-pulse
peak so the calibrated gain $G$ is unchanged:

$$
V(t)=G\sum_k U_k\,h(t-t_k),\qquad h(t)=\sum_j a_j e^{-t/\tau_j}\ (t\ge 0),\qquad \max_t h=1 .
$$

`single_pole(tau)` is a DC-coupled thermal detector (bolometer);
`with_low_pass(tau)` adds amplifier/shaping rise; `with_ac_coupling(tau)`
applies $\delta(t)-e^{-t/\tau}/\tau$. `pyroelectric(tau_T, tau_E)` is the thermal
pole AC-coupled by $RC$, whose transfer $H(\omega)\propto i\omega/[(1+i\omega\tau_T)(1+i\omega\tau_E)]$
is the standard voltage-responsivity shape (Porter 1981). For equal pulses $U$ at
rate $f=1/T$:

| Quantity | Expression |
|---|---|
| Transfer (s) | $H(\omega)=\sum_j a_j\tau_j/(1+i\omega\tau_j)$ |
| DC responsivity (V/W) | $G\,H(0)=G\int h\,dt$; zero when AC-coupled |
| Steady-state train | $G U\sum_j a_j e^{-s/\tau_j}/(1-e^{-T/\tau_j})$, $0\le s\le T$ after the latest pulse |
| $n$-pulse train | same, times $1-e^{-mT/\tau_j}$ for the $m\le n$ pulses so far |
| Mean | $G H(0)\cdot Uf$ (DC responsivity × average absorbed power) |
| Lock-in fundamental (peak) | $2GUf\,\lvert H(2\pi f)\rvert$; RMS is $1/\sqrt2$ of it |
| Pile-up ratio | steady-state peak / $G U$ |

`predict_pulse_train(detector, absorbed_J, response, f)` returns these in V with
both calibration hashes; `saturated` compares the larger steady-state swing
(positive peak or AC-coupled negative minimum) with the detector's saturation
voltage. Added shaping or coupling renormalizes $h$ to unit peak, so $G$ must be
calibrated at that shaped output. `Digitizer` maps $N=N_0+gV$ to counts clipped to
$[0,2^{\rm bits}-1]$, with noise $\sqrt{(g\sigma_V)^2+1/12}$ counts (uniform
quantization of a noise-dithered round-to-nearest ADC; valid for analog noise
of about 0.5 count or more).
The pulse gain is never reused as a V/W responsivity: average-power readings
need the temporal response. Shot noise, nonlinearity, thermal saturation and
dead time are not modeled, and no measured response ships.

```python
import numpy as np
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.detectors.optical_temporal import DetectorTemporalResponse, predict_pulse_train

detector = CalibratedPulseEnergyDetector(
    energy_eV=np.array([0.01, 1.0]),
    efficiency=np.array([0.5, 0.5]),
    pulse_gain_v_per_j=1e6,
    calibration_id="synthetic demo: NOT a real calibration",
)
pyro = DetectorTemporalResponse.pyroelectric(0.1, 1e-3, "synthetic demo")
reading = predict_pulse_train(detector, 1e-6, pyro, repetition_hz=10.0)
print(reading.fundamental_rms_v, reading.mean_v)  # lock-in signal; zero DC mean
```

### Detector-class calibration records

`pyrite.detectors.optical_detector_schema.OpticalDetectorCalibration` holds one
validated calibration: detector class, `calibration_id`, the measured spectral
energy-absorption table and the class's scalar parameters (SI unit in each
name). Missing or unsupported parameters, nonpositive values and unknown classes
are refused; `schema_sha256` fingerprints the record and is carried into the
built detector's `calibration_id`. `build()` returns the calibrated pulse
detector and its impulse response:

| Class | Required parameters | Impulse response |
|---|---|---|
| `energy_channel` | `pulse_gain_v_per_j`, `time_constant_s` | single pole |
| `pyroelectric` | `pulse_gain_v_per_j`, `thermal_time_constant_s`, `electrical_time_constant_s` | thermal pole AC-coupled by $RC$ |
| `bolometer` | `responsivity_v_per_w`, `thermal_time_constant_s`, `nep_w_per_sqrt_hz`, `noise_bandwidth_hz`, `operating_temperature_k` | single pole |
| `golay` | `responsivity_v_per_w`, `responsivity_modulation_hz` ($>0$), `time_constant_s`, `nep_w_per_sqrt_hz`, `noise_bandwidth_hz` | single pole |

Every class also accepts `shaping_time_constant_s` (amplifier low-pass) and
`saturation_v`. Power-responsivity classes are calibrated under sinusoidal
modulation at $f_m$ (fundamental voltage over fundamental absorbed power), so

$$
R(f_m)=G\,\lvert H(2\pi f_m)\rvert\ \Rightarrow\ G=R(f_m)/\lvert H(2\pi f_m)\rvert,
\qquad \sigma_V = R(f_m)\,\mathrm{NEP}\,\sqrt{\Delta f},
$$

with $f_m=0$ the DC responsivity; an AC-coupled channel has no DC
responsivity and is refused there (`pulse_gain_from_power_responsivity`).
The noise formula assumes white output noise over the declared band, with NEP
quoted at $f_m$.

Enter calibrations at this model's reference plane, not raw datasheet numbers:

- Responsivity and pulse gain are per **absorbed** power or energy; the
  absorptance table is applied separately. Divide an incident-power datasheet
  value by $A(\lambda_{\rm cal})$ first, or absorption is counted twice.
- $R(f_m)$ is a sinusoidal-fundamental ratio. A 50 % square-wave chop of
  on-power $P_{\rm on}$ read as lock-in RMS gives
  $R=\pi V_{\rm rms}/(\sqrt2\,P_{\rm on})$; an unconverted chopped value
  biases $G$ by $\pi/2$–$\pi/4$ depending on convention.
- Voltages refer to the **shaped** output: a detector-head calibration combined
  with `shaping_time_constant_s` biases $G$ by $\sqrt{1+(2\pi f_m\tau_s)^2}$.
`spectrometer` and `camera` have declared calibration needs
(`UNSUPPORTED_DETECTOR_CLASSES`) but no forward operator, and refuse with
`NotImplementedError`. No measured calibration ships.

## Boundaries and remaining gates

- **#616:** the PEC disc/annulus **magnetic-equivalent surface-current**
  source and finite-distance Green operator are implemented as an independent
  bounded reference, with oblique straight-charge incidence and transport
  handoff. Real materials, general finite surfaces and exact edge currents
  are not. Measured passive Jones elements and a pitch/window convergence
  diagnostic exist. For a realized bunch, [finite-screen dispatch](#single-case-disc-observation)
  can select and check the grid from an explicit optical setup. Measured
  elements, experimental comparisons and lens prediction belong to #2182.
- **#617:** supply a real measured and provenance-pinned detector calibration,
  temporal/electronic response and broader uncertainty propagation. The bounded
  field handoff, ideal polarized interferogram, conditional Gaussian fit,
  charge-jitter likelihood and scan convergence diagnostic are implemented
  below. A published closed-form interferogram is reproduced; measured-data
  reproduction with a real calibration remains open.
- **DTR:** the existing atomic Bragg DTR solver (#581) is a separate X-ray
  coherent-boundary model, **not** optical diffraction from a wavelength-scale
  grating or optical aperture DR.

Tests exercise analytically known plane waves, power and phase limits, evanescent
decay, linear pulse-energy integration, saturation, calibration hashing and
strict refusal of unsupported inputs. They are **not** experimental anchors.
`optical-wavefront-propagation` is `anchored` on published *theoretical*
near-field TR calculations (Casalbuoni et al., TESLA Report 2005-15, Figs. 8
and 15; see its [ledger row](../../validation/ledger-core-coherent-physics.md#optical-wavefront-propagation)
for the scope). Device parity alone does not establish a physical anchor.

## Circular PEC source (#616, bounded reference)

The opt-in `pyrite.montecarlo.spectrum.optical_finite_screen` module constructs
**physically normalized, single-electron** backward TR from a perfect-conductor
disc, or aperture diffraction radiation (DR) from a conductor annulus with a
beam passing through the hole. It is a **separate spectral-field representation**
from the steady-monochromatic `OpticalWavefront` above; the two must not be
substituted or combined without an explicit temporal Fourier normalization.

The geometry is the plane $z=0$, metal at inner radius $a\le\rho\le b$,
a straight electron with $\beta_z<0$ and $|\boldsymbol\beta|<1$ arriving
from the positive-$z$ (vacuum) half-space, and observation in positive $z$. Its charge is one signed
elementary charge: *not* a macro-particle carrying the bunch population. This
is an ideal-conductor, local planar boundary-source calculation; there is no
material permittivity or optical Fresnel factor to apply again.

For one **normally incident** electron passing the plane at
$(x_e,y_e,t_e)$, with temporal Fourier convention $\widetilde{\mathbf E}(\omega)=\int\mathbf E(t)
 e^{+i\omega t}dt$, the free-electron tangential incident field is

$$
\widetilde{\mathbf E}_{e,\parallel}(\boldsymbol\rho,\omega)=
\frac{q\kappa}{2\pi\epsilon_0|v_z|}
 K_1(\kappa r)\,\hat{\mathbf r}\,e^{+i\omega t_e},
\quad r=|\boldsymbol\rho-\boldsymbol\rho_e|,
\quad\kappa=\frac{\omega}{\gamma|v_z|}.
$$

The radiating electric boundary field on the metal is
$\widetilde{\mathbf E}_{s,\parallel}=-\widetilde{\mathbf E}_{e,\parallel}$,
and it is zero outside the metal. This is the normal-incidence scalar-medium
specialization of the vector PEC boundary condition in
[Shkvarunets and Fiorito (2008), Eq. (15)](https://arxiv.org/abs/0712.2848).
The source is an outgoing magnetic-equivalent sheet
$2(\hat{\mathbf z}\times\widetilde{\mathbf E}_{s,\parallel})$.
For field points $z>0$, `observe_screen_green` evaluates its retarded vector
Green-curl directly:

$$
\widetilde{\mathbf E}(\mathbf R)=
2\int_{\rm metal} \left[\nabla_{\mathbf R}
\frac{e^{ik_0|\mathbf R-\mathbf r|}}{4\pi|\mathbf R-\mathbf r|}
\right]\times(\hat{\mathbf z}\times
\widetilde{\mathbf E}_{s,\parallel}(\mathbf r))\,d^2r.
$$

This includes the exact $1/R$ and $1/R^2$ terms of the equivalent-current
field, not a ray or far-field detector approximation. `propagate_screen_field`
uses the **same outgoing solution** on a regular FFT angular-spectrum grid,
including decaying evanescent modes, but periodically tiles the source.
Use the direct Green operator for a selected set of physical observation points,
and the FFT operator for spatial-field maps when periodic-image and padding
errors have been converged. Both return complex **V\,s/m** spectral fields,
not V/m phasors.

`far_field_photons_per_eV_sr` evaluates the outgoing (positive-$z$) far-field
photon yield $d^2N/(dE\,d\Omega)$ at propagating FFT directions. With the
stated *two-sided* temporal Fourier convention,
`spectral_energy_per_eV` computes forward $dU/dE$ (joules per eV) from
$(\pi Z_0)^{-1}\sum_{k_\perp<k_0}(k_z/k_0)|\widetilde{\mathbf E}(\mathbf k_\perp)|^2$
(the outgoing normal flux of each propagating mode, including $E_z$; it
reduces to $(\pi Z_0)^{-1}\int|\widetilde{\mathbf E}|^2dA$ only paraxially) and the
$1/\hbar$ conversion; it is **not** average continuous-wave optical power.
Do not multiply these single-charge yields by a macro-charge squared. Use the
physical $N$ and a resolved coherent electron-field estimator as in #615,
retaining arrival phases, using the bounded finite-screen bunch path below.

The zero-screen limit returns zero; a finite aperture emits DR without a
boundary crossing; increasing aperture radius suppresses its yield. Absolute
far-field amplitudes approach the infinite-PEC Ginzburg–Frank formula at
1 eV for $\beta=0.95$ **and** the 30-keV electron $\beta\simeq0.328$.
Tests also compare direct finite-distance Green quadrature against FFT
propagation, check propagation composition/energy conservation, and verify
solid-angle Jacobian integration. **These are synthetic numerical checks,
not independent published finite-target evidence or experimental validation.**

Constraints: circular flat PEC screens only; negative $\beta_z$ (backward
radiation). With point sampling, the charge cannot fall exactly on a metallic
sample node. Disc dispatch integrates the singular core within pixels.
Insufficient mesh resolution and periodic FFT wraparound can bias the result.
Oblique beams are supported only under the straight-current ideal-PEC
approximation detailed below. No imperfect metals, finite-conductivity edge
currents, X-ray DTR, optical gratings or realistic apparatus are claimed.
Bounded field-operator CUDA parity is documented below.
The [finite-boundary ledger entry](../../validation/ledger-core-coherent-physics.md#optical-finite-boundary-field)
records the Schmidt theoretical disc benchmark. That anchor covers the
single-electron calculation. It does not cover a measured DR apparatus
or the coherent-bunch estimator below.

```python
import numpy as np
from pyrite.montecarlo.spectrum.optical_finite_screen import (
    PECCircularScreen,
    circular_pec_transition_field,
    propagate_screen_field,
    observe_screen_green,
    spectral_energy_per_eV,
    far_field_photons_per_eV_sr,
)

screen = PECCircularScreen(outer_radius_m=4e-6, inner_radius_m=0.5e-6, beta_z=-0.95)
field = circular_pec_transition_field(1.0, screen, nx=256, ny=256, dx_m=50e-9, dy_m=50e-9)
near_field = propagate_screen_field(field, distance_m=0.2e-6)
selected_points = observe_screen_green(field, np.array([[0.2e-6, 0, 0.2e-6]]))
theta, phi, photons_per_eV_sr = far_field_photons_per_eV_sr(field)
print(spectral_energy_per_eV(near_field), selected_points.shape)
```

## Oblique incidence and formation-scale guard (#616 extension)

The single-electron `PECCircularScreen` accepts `beta_x` and `beta_y` in
addition to the previously supported negative `beta_z`. For a charge in
uniform straight-line motion at total speed $v=c|\boldsymbol\beta|$, let
$\hat{\mathbf d}=\boldsymbol\beta/|\boldsymbol\beta|$ and
$\mathbf u=(x-x_e,y-y_e,0)$. Define
$\mathbf p=\mathbf u-\hat{\mathbf d}(\hat{\mathbf d}\cdot\mathbf u)$,
$a=|\mathbf p|/\gamma$, $t_*=\hat{\mathbf d}\cdot\mathbf u/v$,
$\gamma=(1-|\boldsymbol\beta|^2)^{-1/2}$. The exact Fourier transform
of the uniformly moving charge's *vacuum incident field* at the screen is

$$
\widetilde{\mathbf E}_{e}(\mathbf u,\omega)=
\frac{q\omega}{2\pi\epsilon_0\gamma^2v^2}
\exp[i\omega(t_e+t_*)]
\left[\frac{\mathbf p}{a}K_1\!\left(\frac{\omega a}{v}\right)
-i\hat{\mathbf d}K_0\!\left(\frac{\omega a}{v}\right)\right].
$$

The PEC equivalent tangential field on the metal is its negative, using
only the $x,y$ components. The $K_0$ term is important for oblique
incidence: there is generally a transverse field contribution from the
longitudinal velocity. The source phase also varies spatially by
$\exp(i\omega t_*)$. Setting $\beta_x=\beta_y=0$ reduces exactly to the
normal-incidence $K_1$ formula above. This expression has a separate
numerical test against direct time integration of the Liénard–Wiechert
field for a uniformly moving charge. That is an **independent analytical
limit**, not an experimental validation of the finite conductor.

The entrance-handoff rotation is still proper and explicit:
$\boldsymbol\beta_{\mathrm{PEC}}=
(\beta_{x,\mathrm{slab}},-\beta_{y,\mathrm{slab}},-\beta_{z,\mathrm{slab}})$.
Users must explicitly increase `max_angle_rad` to admit a tilted beam;
this prevents quietly broadening previously validated near-normal
applications. Aperture geometry and finite-grid constraints remain in force.

For radiation in the backward +$z$ hemisphere collected to polar angle
$\theta\le\theta_{\max}<\pi/2$, the inverse of the minimum phase-mismatch
rate across the cone is a conservative **1-radian kinematic length along the
trajectory**, not a quantitative finite-track radiation error bound:

$$
L_{f,\mathrm{back}}=
\frac{|\boldsymbol\beta|}{k_0[1-\beta_\perp\sin\theta_{\max}
-\beta_z\cos\theta_{\max}]},
\quad k_0=\frac{E}{\hbar c},\quad
\beta_\perp=\sqrt{\beta_x^2+\beta_y^2}.
$$

`backward_formation_length_ang(E, screen, theta_max_rad=...)` returns this
scale in Å. `min_formation_lengths=m` optionally requires the transported
post-entry straight run to be at least $mL_f$ at the *lowest* photon energy
in a band and its declared acceptance angle. It does not establish the
actual finite-current waveform, PEC foil transmission, deflection, optical
energy budget, or independence from other radiation mechanisms. Do not
promote the finite-boundary validation ledger claim on this basis alone.

## Finite-screen coherent-bunch scoring (#616 follow-up)

`pyrite.montecarlo.spectrum.optical_finite_bunch` connects the existing
`PECCircularScreen` *spectral Fourier* fields to the physical-population
contract in `OpticalBunchSource` (the same contract used by the planar CTR
source, #615). Unlike a far-field intensity multiplied by an arbitrary
``N**2``, the finite-screen scorer first computes the full complex
single-electron field for **each physical sampled history**, including the
actual impact position and arrival-time phase at the common conducting disc or
annulus. Distinct sampled trajectories may have different signed longitudinal
velocities (all must travel toward the screen, as required by the single-
particle model), so their responses need not be identical. A history carries
**one elementary charge**, never a macro-charge.

For sampled histories indexed by $i$, with positive importance weights $w_i$,
complex spectral field $S_i(\mathbf k_\perp)$, and $W=\sum_i w_i$,
$W_2=\sum_i w_i^2$, the estimates at every outgoing angular mode use the
physical vector-field Poynting metric $\|S\|_P^2=|S_x|^2+|S_y|^2+|S_z|^2$:

$$
I_{\mathrm{self}}=\frac{\sum_i w_i\|S_i\|_P^2}{W},\quad
I_{\mathrm{pair}}=\frac{\|\sum_i w_iS_i\|_P^2-
             \sum_i w_i^2\|S_i\|_P^2}{W^2-W_2},\quad
I_{\mathrm{bunch}}=N[I_{\mathrm{self}}+(N-1)|F_t|^2I_{\mathrm{pair}}].
$$

The common angular and spectral normalization is exactly that of
`far_field_photons_per_eV_sr`; *no* extra Fresnel factor, crossing spectrum,
photon energy, or bunch population is applied. $N=Q/e$ is determined solely
by `OpticalBunchSource.charge_pC`, not the number of simulated trajectories.
An `OpticalBunchSource.realization` instead requires exactly $N=M$ unweighted
physical electrons: its result is the exact complex bunch-field intensity
$\|\sum_i S_i\|_P^2$, and
`finite_screen_realization_field` returns the **summed complex temporal Fourier
field** [V s/m] for forward near-field propagation by `propagate_screen_field`
or direct observation with `observe_screen_green`.

The distinct-pair estimate is unbiased for independent weighted sampled
histories, but noisy when the true pair coherence is small. A negative estimate
must not be clipped into a false positive detection; such a result calls for
more sampling or an explicit uncertainty treatment. This reference model does
not calculate that uncertainty or correlations between physical electrons.

For independent **temporal-only Gaussian** or empirical offsets, source
histories must carry identical offset-free entrance positions/times; the
existing source object's `form_factor_squared` supplies $|F_t(E)|^2$. The
transverse covariance/profile **must be identically zero** for such analytic
laws. Unlike an infinite planar radiator, a finite disc or hole breaks
transverse translation invariance: changing the electron impact point changes
the induced boundary field itself. To model transverse position, bunch-front
tilt, arrival-time correlation or microbunching with a finite screen, specify
`OpticalBunchSource.sampled` or `.realization` and sample both the entrance
position and time in the `PECCircularScreen` histories. No analytic transverse
form factor is silently multiplied onto this finite source.

### Far-field angular collection to the calibrated energy channel

```python
import numpy as np
from pyrite.montecarlo.spectrum.optical_transition import OpticalBunchSource
from pyrite.montecarlo.spectrum.optical_finite_screen import PECCircularScreen
from pyrite.montecarlo.spectrum.optical_finite_bunch import finite_screen_bunch_band
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector

source = OpticalBunchSource.gaussian(
    charge_pC=1e-6,
    description="synthetic temporal Gaussian, no transverse spread",
    rms_t_fs=0.35,
)
screens = [PECCircularScreen(outer_radius_m=3.5e-6)] * 3
band = finite_screen_bunch_band(
    np.linspace(0.8, 1.2, 17),
    screens,
    source=source,
    nx=256,
    ny=256,
    dx_m=50e-9,
    dy_m=50e-9,
    theta_max_rad=np.pi / 4,
)
# These example values are NOT a measured detector calibration.
detector = CalibratedPulseEnergyDetector(
    energy_eV=np.array([0.8, 1.2]),
    efficiency=np.array([0.3, 0.3]),
    pulse_gain_v_per_j=1e9,
    calibration_id="SYNTHETIC EXAMPLE ONLY",
)
reading = detector.predict(band.energy_eV, band.collected_photons_per_eV_per_pulse)
```

`finite_screen_bunch_angular` exposes the single-energy self, pair and
bunch maps, and `collect_cone(theta_min_rad=..., theta_max_rad=...)` uses the
outgoing angular FFT-cell Jacobian. `finite_screen_bunch_band` iterates the
source mesh over a **strictly increasing** photon-energy grid, returning
photons/(eV pulse) integrated over the selected far-zone cone. It does not
include finite-distance optical acceptance, polarization-dependent collection,
window response, or measured detector calibration: add these explicitly before
claiming a *detected* bunch spectrum. The response operator in #617 then
converts such a collected spectrum to joules and an isolated-pulse signal.

NumPy is the default; an explicit active CuPy backend retains source fields
and moments on device. For transported realizations collected at finite
distance, use [the Green band dispatcher](#single-case-disc-observation).
For realistic bunches, memory is kept to a few FFT planes per energy, but
computational cost scales with sampled histories × photon energies × FFT mesh.
Numerical convergence must be established separately for the source/edge
pixels, periodic FFT window and padding, angular collection and photon-energy
grid. No independent measured TR/DR/CTR comparisons, current-profile
reconstruction, calibrated optics or real-hardware GPU parity is claimed.

## Transported entrance histories as finite PEC diagnostics (#616, transport handoff)

The opt-in handoff in
`montecarlo.spectrum.optical_finite_transport.entrance_pec_screens_from_crossings`
reads the established `BoundaryCrossings` contract. The convenience adapter
`montecarlo.runner.finite_screen_emission.case_finite_screen_band` extracts
entrance crossings from `transport["segs"]` using `boundary_crossings` and
`case_layers`. The companion `case_finite_screen_realization_field` returns a
**complex** spectral source field, but **only** for
`OpticalBunchSource.realization`, whose `Ne_brem` histories are the actual
physical electrons. For sampled macroparticle ensembles there is no unique
physical wavefront; use the self/pair spectrum instead.

This is **not** another transition-radiation term to add on top of planar TR:
it is an **alternative, explicitly idealized PEC radiator** placed at the
transport entrance plane. The simulated target need not be metal, and its
transport was **not** recomputed with that PEC radiator. Therefore, applying
this source to arbitrary transported trajectories is a counterfactual
source-only diagnostic, *not* self-consistent foil transport. It does not
include material response, scattering/recoil in the PEC, or the formation
zone following electron deflection. If the radiator and planar source describe
the same physical interface, summing their intensities would double-count
radiation. No automatic physical validity guarantee is implied.

The accepted geometry is the transport slab's `z=0` entrance, with primary
electrons traveling toward positive slab `z`; observation is upstream `-z`.
The change of frame is the **proper 180-degree rotation about x**,
`(x,y,z)_PEC = (x,-y,-z)_slab`. Consequently the PEC incident electron
has `-1 < beta_z < 0` and the source emits into positive PEC `z`. Photon
angles and complex field coordinates are **in the PEC frame**, not the
transport slab frame. The screen centre is `centre_xy_ang` in slab Å.

Only the first `Ne_brem` sampled histories are selected, indexed by their
`electron_id`; larger-ID electron histories transported for other purposes
are ignored. Precisely **one** vacuum-to-layer-0 entry is required for each
selected primary. A backscattered vacuum exit cannot masquerade as an entry.
No silent tilt correction is made: the default `max_angle_rad=1e-3` refuses
more-oblique histories, while a larger explicit threshold uses the exact
uniform-velocity oblique field (not a normal-incidence approximation).
`min_straight_after_ang` optionally bounds the first straight run **inside**
the transport target, and `min_formation_lengths` requests a multiple of the
kinematic backward-TR formation scale from the lowest energy and largest
collection angle. These are conservative *diagnostics*, not a sufficient
formation-zone bound or model of electron interaction with the PEC.
History clocks are `time_ang` in Å/c and are converted to arrival seconds
with an explicit, shared `time_origin_ang` reference. Source importance
weights remain indexed by the same `electron_id` and are not multiplied into
single-electron charge.

Example, once a case and optical source are available (synthetic PEC geometry;
**not a calibrated metal/detector**):

```python
import numpy as np
from pyrite.montecarlo.runner.finite_screen_emission import case_finite_screen_band
from pyrite.montecarlo.spectrum.optical_transition import OpticalBunchSource

# case, transport = ...  # a normal-incidence, midpoint PyRITE transport result
source = OpticalBunchSource.sampled(0.01, "entrance-timed sampled electrons")
result = case_finite_screen_band(
    case,
    transport,
    np.linspace(0.8, 1.2, 9),
    source=source,
    outer_radius_m=3e-6,
    inner_radius_m=1e-6,  # annulus = aperture DR
    nx=256,
    ny=256,
    dx_m=6e-8,
    dy_m=6e-8,
    theta_max_rad=0.3,
    # Optional: min_straight_after_ang=<independently chosen formation bound>
)
# photons/(eV pulse) inside a far-field vacuum cone, NOT a detector plane
print(result.collected_photons_per_eV_per_pulse)
```

The incidence angle, screen radius, sampling pitch/window, and
frequency/angular integration must be converged separately. The optical energy
nodes are passed **explicitly**: nothing lowers PyRITE's common X-ray floor,
invents optical constants, or modifies case persistence. As before, the
calibrated energy-integrating detector in #617 may consume this *cone*-integrated
spectrum only after any additional instrumental collection factors are
provided. A finite-distance sensor instead needs an explicit optical field
propagator and transfer/acceptance model.

The transported handoff is covered by synthetic field/phase/kinematics,
history-index, wrong-face, incidence-acceptance, aperture and source-law tests.
`tests/montecarlo/spectrum/test_optical_finite_case.py` additionally lowers a public
`Scene` to a real `Case` at 30 keV (seed 11). The CPU test scores the first
three of five transported primaries. The GPU test scores the first eight of
twelve. The normally incident `PointSpot`/`PointBunch` launch gives identical
entrance states, so the field scales with the scored population and the
collected spectrum with its square (9 or 64 times the single-charge
intensity, respectively). The test follows finite-plane collection
through a synthetic 25 % absorptance and pulse gain to joules/pulse, volts and
average watts. It also checks refusal of an excessive formation-length bound
using the real post-entry straight runs. No crossings or transport are mocked.
Run this transport acceptance check explicitly:

```bash
pixi run pyrite-dev test --slow \
  tests/montecarlo/spectrum/test_optical_finite_case.py --durations=0
```

This verifies the opt-in diagnostic handoff and population/unit contracts.
The common mesh in this normalization test does not establish source or
acceptance convergence. The [dispatched band](#single-case-disc-observation)
checks both separately. The synthetic detector calibration and the
formation-zone energy budget remain outside the finite-disc benchmark.

## Finite-distance, polarization-resolved collection (#616 next slice)

`pyrite.montecarlo.spectrum.optical_finite_collection` provides an **opt-in
reference with NumPy/CuPy field reductions** for the finite circular PEC screen source implemented in
`optical_finite_screen.py` and the physical-bunch estimates implemented in
`optical_finite_bunch.py`. Unlike the earlier angular-cone scorer, this operator
integrates **a physical area on a plane at a stated finite distance**. It does
not extrapolate the far-field photon intensity back to a close detector.

With the same temporal Fourier convention as the PEC source,

$$
\widetilde{\mathbf E}(\omega) = \int_{-\infty}^{\infty}
  \mathbf E(t)e^{+i\omega t}\,dt,\qquad
\frac{dU_{\mathcal A}}{dE}
  =\frac{1}{\pi\hbar}\int_{\mathcal A}dA\;
     \Re[\widetilde E_x\widetilde H_y^*
        -\widetilde E_y\widetilde H_x^*].
$$

The 2-D angular-spectrum field is propagated in **vacuum**, reconstructing
$E_z=-(k_x E_x+k_y E_y)/k_z$ and the magnetic components using
$\mathbf H=(\mathbf k\times\mathbf E)/(Z_0 k_0)$ on every outgoing FFT mode.
This retains evanescent components until propagation to the collection plane.
The local normal Poynting flux can be negative due to near-field interference;
values are **signed**, never clipped. A negative per-pulse photon-density
estimate cannot be passed to `CalibratedPulseEnergyDetector` as counts.

The explicitly declared `PlaneAcceptance` describes a **rectangle** (exact
pixel-area overlap) or **circle** (8×8 subpixel-area integration) within the
computational FFT cell. The aperture must lie strictly inside the grid window;
its size, mesh spacing, and physical propagation distance must be separately
converged. The grid is periodic, so a calculation can conserve the total
outgoing power while still suffering from periodic-image contamination in a
small aperture. A finite pupil here **collects** existing light; it does not
create diffraction radiation by driving currents on an additional metal edge.

An optional 2×2 passive `jones_sp` operator acts on the **propagating s/p
plane-wave amplitudes**, before spatial collection. This is a transverse
wavevector-dependent basis and **not** a uniform laboratory x/y polarizer.
`[[1,0],[0,0]]` selects s and `[[0,0],[0,1]]` selects p. The operator rejects
net gain (singular value over one), preserves relative phase, and removes
undetected evanescent components. It does not claim calibrated
angle-dependent reflection/transmission for real mirrors, windows or lenses.
Over the whole FFT plane, separately projected s and p powers sum to total
propagating power; on a finite region, their *spatial* interference need not
add to unfiltered local power, so specify the actual analyzer rather than
assuming two intensity maps are additive.

### Single electron or a physical realization

```python
import numpy as np
from pyrite.montecarlo.spectrum.optical_finite_screen import (
    PECCircularScreen,
    circular_pec_transition_field,
)
from pyrite.montecarlo.spectrum.optical_finite_collection import (
    PlaneAcceptance,
    collect_screen_field,
)

screen = PECCircularScreen(outer_radius_m=2e-6, inner_radius_m=0.5e-6)
field = circular_pec_transition_field(1.0, screen, nx=128, ny=128, dx_m=70e-9, dy_m=70e-9)
acceptance = PlaneAcceptance("circle", radius_m=1.5e-6)
reading = collect_screen_field(
    field,
    plane_z_m=1e-6,
    aperture=acceptance,
    jones_sp=[[0, 0], [0, 1]],  # ideal p-only analyzer
)
print(reading.photons_per_eV)  # photons/(eV * physical electron)
```

For a **physical realization**, supply the coherent source field returned by
`finite_screen_realization_field` instead of the one-electron field. Complex
fields are summed before collection, retaining the correlations and
cancellation that an incoherent sum would erase.

### Sampled physical bunches and calibrated pulse detector

`finite_screen_bunch_plane_band` performs the analogous **weighted self/pair
estimator** for a source sampled with law `sampled`, `gaussian`, or `empirical`,
using exactly the physical population and offset-law restrictions established
for `finite_screen_bunch_angular`. The local bilinear Poynting quantity is
computed from the **coherent sums of E and H** rather than from a scalar
$|E|^2$. The estimator is

$$
\begin{aligned}
S_1 &= \sum_i w_i\,\mathcal P[E_i,H_i],\\
S_2 &= \sum_i w_i^2\,\mathcal P[E_i,H_i],\\
C &= \mathcal P[\sum_i w_iE_i,\sum_i w_iH_i],\\
\frac{dU_{\rm bunch}}{dE}
 &= N\left[\frac{S_1}{W}+(N-1)|F_t(E)|^2
    \frac{C-S_2}{W^2-W_2}\right],
\end{aligned}
$$

where $\mathcal P$ is the area-integrated spectral Poynting bilinear, and
$W=\sum_i w_i$, $W_2=\sum_i w_i^2$. For an actual `realization`, the exact
$C$ is used, not the independent-electron estimate. Only **temporal** analytic
form factors are admitted: transverse translations alter the finite metal
surface currents, and must instead be represented by sampled intercepts.

```python
from pyrite.montecarlo.spectrum.optical_finite_collection import (
    PlaneAcceptance,
    finite_screen_bunch_plane_band,
)
from pyrite.montecarlo.spectrum.optical_transition import OpticalBunchSource
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector

# Here `screens` is a tuple of actual PEC source histories, for example from
# `entrance_pec_screens_from_crossings`. Optical detector calibration is external.
# Replace `screens` and `detector` with your explicitly configured sources.
source = OpticalBunchSource.sampled(1.0, "sampled physical bunch")
# result = finite_screen_bunch_plane_band(
#     [0.8, 1.0, 1.2], screens, source=source,
#     nx=128, ny=128, dx_m=70e-9, dy_m=70e-9,
#     plane_z_m=1e-6,
#     aperture=PlaneAcceptance("rectangle", width_m=3e-6, height_m=3e-6),
# )
# pulse_reading = result.detect(detector, repetition_hz=1e6)
```

The entry-point `runner.finite_screen_emission.case_finite_screen_plane_band`
connects the same scorer to transported primary entrance crossings. The PEC
screen is still an **independent diagnostic model**, not an extra physical
boundary in electron transport. If the optional straight-run formation check
is enabled, the user must explicitly provide a conservative
`formation_theta_max_rad`: an extended finite source cannot infer that bound
solely from the detector's centre ray. Optical detected joules per pulse and
volts remain separate from the source's photons/eV/pulse. The returned
`configuration` records the grid, aperture, plane, ideal s/p Jones matrix and
Fourier normalization; no optical response is inferred or re-applied.

For a physical realization with square pixels and no Jones filter, pass
`window_rtol=0.03` to require agreement within 3% at **every** energy node
with a direct, non-periodic Green sum of the coherently summed source.
The reference uses the same source pitch and detector pixel centres. The
adapter rejects nonpositive reference flux or a failed comparison. It
returns the FFT spectrum and records the tolerance and per-node relative
errors in `configuration["window_check"]`. Omit the option to skip the
extra source and Green calculations. Cost scales with the product of
illuminated source pixels and aperture pixels per energy.

The seeded 30 keV point-bunch test uses a 2 µm radius disc, a 2 µm square
aperture 0.5 µm downstream and 0.1 µm pitch. A 6.4 µm periodic window
fails at 0.8 eV. A 51.2 µm window passes at 0.8, 1.0 and 1.2 eV
([CUDA record](../../validation/check-records/optical-window-cuda.json)).
**Passing nodes do not cover the band between them.** The same 51.2 µm window
misses by 8.4% at 0.9 eV. Over 17 nodes from 0.8 to 1.2 eV the largest error
is 12%, 26% and 14% for 51.2, 102.4 and 204.8 µm windows. The FFT samples the
integrable $1/k_z$ singularity on the light circle at positions that shift
with energy. The error at typical energies roughly halves when the window
doubles, but the error at one energy can still grow.

For a band integral of a realization, use `method="green"`, which has no
periodic window. `case_finite_screen_plane_convergence` scores the same
transported histories with it and refines pixel pitch and energy nodes
separately. Set `pitch_rtol` and `energy_rtol` explicitly:

```python
# result = case_finite_screen_plane_convergence(
#     case, transport, [0.8, 1.0, 1.2], source=source,
#     outer_radius_m=2e-6, aperture=aperture, plane_z_m=0.5e-6,
#     nx=64, ny=64, dx_m=100e-9, dy_m=100e-9, xp=None,
#     pitch_rtol=0.05, energy_rtol=0.01,
# )
# result.converged, result.pitch_pointwise_change, result.energy_relative_change
```

`converged` needs at least two refinements and compares the largest change
on each axis with its tolerance. At every returned energy, the runner
halves the source pitch alone, the detector pitch alone and both together.
The other pitch stays at its base value during each independent check.
This catches errors that cancel when the pitches change together.
Each of `source_pointwise_change`, `detector_pointwise_change` and
`pitch_pointwise_change` (joint) must meet `pitch_rtol`. Each change is
scaled by the peak of the finer spectrum. The joint `pitch_rows` still
report pulse energies on the original energy nodes.

The runner also requires
`result.energy_phase_step_rad` to be at most $\pi/4$. The runner bounds the phase
advance on the finest grid from arrival times, oblique illumination
and the range of Green paths across the whole screen. It retains the
larger of this bound and the intercept estimate. Even one electron can
produce unresolved fringes. In an offset-aperture example, the last
two energy refinements changed the integral by less than 2%, yet nine
nodes captured only 29% of the 129-node result. If the phase check
fails, reduce the largest spacing in `energy_eV`. The bound includes
weakly illuminated edges and can be conservative. See the
[delay derivation](../../validation/radiation-physics/optical-wavefront-propagation.md#extended-green-delays).
`result.band` is the finest energy grid at the base pitch and can go to
`detect`. It can differ from the finest pitch by the sum of the pitch steps.

**Pixel size matters most for off-centre electrons.** The source field varies
over $\gamma v/\omega$, 68 nm for 30 keV electrons at 1 eV. One electron at the
screen centre sits symmetrically between pixels, which cancels the leading
error. Its spectrum changes by up to 19% over 200, 100 and 50 nm pixels, and by
up to 2% over 100, 50 and 25 nm
([CUDA record](../../validation/check-records/optical-green-cuda.json)).
For random intercepts at 1 eV the
[independent review](../../validation/radiation-physics/optical-wavefront-propagation.md#transported-direct-green-band-and-its-refinement-2026-12-24-issue-616)
found median flux errors of 103%, 27% and 10% for one electron at 100, 50 and
25 nm. For 100 simultaneous electrons in a 50 nm rms spot they were 33%, 4.8%
and 2.1%. Use a small `pitch_rtol`. In that review a 20% tolerance accepted
results with errors up to 63%.

For a metal crossing, set `subpixel_core=True` in the transported Green
band or its convergence check. The default remains point sampling.
The polar area factor cancels the $1/\rho$ pole. A smooth radial weight
selects the inner five pitches, and the Cartesian grid samples the
complement. The solver integrates the inner field at 24 radial and 48
azimuthal nodes and distributes it over 12 by 12 pixels using Lagrange
interpolation of the downstream kernel. These pixel values represent
quadrature weights. Do not interpret them as local surface fields.

Use square pixels no wider than $2\gamma v/\omega$ at the highest energy,
at least nine pitches of metal between each intercept and every rim, and
transverse speed at most 10% of the normal speed. For a trajectory through
a hole keep point sampling. Refine the pitch to resolve the propagation
distance, wavelength and aperture even when using the polar rule.

At fixed energy count, halving one pitch multiplies the approximate
Green interaction count by four. Halving both multiplies it by 16. The check does not cover history count,
electron transport or the PEC source model.

### Single-case disc observation

For a fixed midpoint simulation with a scalar detector, `pyrite.simulate`
can use the same histories for optical collection and X-ray scoring.
The experimental `finite_screen` mapping describes a separate ideal screen.
Supply the physical geometry, optical energy range and tolerances explicitly.
The slab footprint and X-ray detector do not determine them. Choose an
automatic grid or specify the mesh yourself.

The following example assumes a normal-incidence 30 keV point bunch with
eight scored physical electrons, a point spot and planar TR disabled.

```python
from pyrite import simulate
from pyrite.montecarlo.spectrum.optical_finite_collection import PlaneAcceptance
from pyrite.montecarlo.spectrum.optical_transition import OpticalBunchSource

options = dict(
    source=OpticalBunchSource.realization(8 * 1.602176634e-7, "eight physical electrons"),
    energy_eV=[0.8, 1.2],
    outer_radius_m=2e-6,
    plane_z_m=5e-7,
    aperture=PlaneAcceptance("rectangle", width_m=4e-7, height_m=4e-7),
    centre_xy_ang=(-500.0, 500.0),
    auto_grid=True,
    pitch_rtol=0.05,
    energy_rtol=0.01,
)
report = simulate(scene, numerics=numerics, finite_screen=options).finite_screen
photons_per_eV_per_pulse = report.band.collected_photons_per_eV_per_pulse
```

This uses the active backend, direct Green collection and subpixel integration.
The same options work with `run_case(case, finite_screen=options)["finite_screen"]`.
Use joined in-process histories. An executor, multiple CPU workers or
streamed scoring would separate the histories needed for coherent addition.

With `auto_grid=True`, pass the band endpoints or any strictly increasing
positive `energy_eV` nodes. The runner keeps every requested node and
bisects intervals until the **base** grid has at least four intervals
and the largest geometric phase step is at most $\pi/4$. This uses the
same arrival and extended-screen delay bounds as the final check.

The starting square pixel spans at most the narrowest aperture width,
a quarter of the shortest wavelength, a fifth of the detector distance and
a sixteenth of the screen radius. For a disc, it also respects the subpixel
core limit and leaves ten pixels between each intercept and the rim. For
an annulus, it resolves both the minimum hole clearance and the metal width
with at least six pixels. The source window includes an empty border.
These fractions seed the refinement. Acceptance still requires the separate
source, detector, joint and energy checks at the supplied tolerances.
They cannot establish the physical accuracy of the PEC approximation.

The automatic path caps each refined source and detector grid at 4096
pixels per side and the refined band at 4097 nodes, including retries.
Runtime also depends on the number of interacting pixel pairs. The
`band.configuration["auto_grid"]` entry records the input energies,
initial pitch in metres, initial pixels per side and initial node count.
To select a mesh yourself, omit `auto_grid` and supply all four of
`nx`, `ny`, `dx_m` and `dy_m`. For the example above, a manual alternative
uses 64 × 64 pixels at 100 nm and starting energies of 0.8, 1.0 and 1.2 eV.

By default, a failed pitch, energy or phase check raises `ValueError`.
Set `max_retries=1` in the mapping to allow one more attempt using the
same transport. Each retry halves both base pitches at fixed window if
any spatial check fails, and inserts energy midpoints if the energy or
phase check fails. All checks run again at the original tolerances.
The report describes the accepted grid. Its `band.configuration` records
`screen`, `sampling` and `refinement_retries`. Exhausting the budget or
exceeding the grid limit raises an error. Start with a valid grid and at
least two refinements. Each spatial retry can cost 16 times as much as
the previous attempt, and doubling energy intervals adds another factor
of about two. The example tolerances apply to this mesh study only.
For unconverged diagnostics use `case_finite_screen_plane_convergence` directly.

The output is transient. The runner never adds it to a directional spectrum
or saves it in a checkpoint. It refuses planar TR, shard sums, adaptive
sampling, channeling, grooved entrances, cone splitting and temporal profiles.

For a batch, pass one request per case to `run_cases`, for example
`run_cases([case, other_case], finite_screens=[options, None])`. Only the
first output has a `finite_screen` report. The whole batch runs serially
on the admitted backend so joined histories and optical arrays stay in
one process. Omit `max_workers` or set it to zero. Explicit threads and
transport-only runs are incompatible. To release each band after its
callback, set `keep_results=False`.

### Through-hole diffraction radiation

To place a separate annular PEC screen in vacuum before the target, supply
both `inner_radius_m` and `upstream_gap_ang` in the same mapping. Use a
positive gap in ångströms and a hole radius strictly between zero and the
outer radius. The screen lies at slab coordinate $z=-g$ for gap $g$.
Measure the detector distance `plane_z_m` from the screen toward the
upstream vacuum. The hole removes the singular core, so the runner uses
point sampling on the metal. Resolve both rims and the detector aperture.

The first `Ne_brem` launch snapshots include primaries that miss the
downstream slab. No material crossing is required. For a unit flight
direction $u$ the straight path to the launch plane is $L=g/u_z$.
Subtract $L u$ from the launch position and $L/\beta$ from the arrival
clock in ångströms of light travel before rotating into screen coordinates.
Every projected intercept must lie strictly inside the hole. Any requested
straight-path or formation-length minimum must fit within that vacuum drift.

This approximation assumes uniform motion and no upstream fields or
scattering. It leaves the downstream target intact and omits its optical
response. Use hole and screen radii and rim clearances much larger than
the wavelength. Mesh convergence alone cannot establish this regime.

The [explicit-grid CPU/CUDA comparison](../../validation/check-records/optical-simulate-cuda.json)
covers a 22 µm disc and an 11–22 µm upstream annulus. Both use eight
10 MeV primaries and a 0.2 µm square aperture 250 µm from the screen.
It checks complex fields and collected flux over seven meshes and 17
energies per geometry. The replay uses only launch snapshots for the
annulus. The measured slit experiment lacks a characterized horn acceptance,
so it cannot validate this through-hole model.

## Polarized two-port Martin–Puplett forward model (#617, new slice)

`pyrite.detectors.optical_interferometer` implements an opt-in **ideal Jones
reference** for a Martin–Puplett-type polarizing Fourier-transform
interferometer. This is a *forward* model, not spectral phase retrieval or
experimental proof of bunch-length inference. A real instrument requires
calibrated wire-grid transmission/reflection, roof-mirror rotations, polarization
axes, propagation/collection, detector impulse response and background ports.
The present model approximates the ideal polarization-retarder transfer derived
for the Martin–Puplett interferometer in [Interferometric polarization
control](https://doi.org/10.1364/AO.45.005107). It explicitly includes the
**input polarizer**; without it, an unpolarized field would not show the same
interferometric modulation. It does *not* claim a two-input differential MPI
or a measured wire-grid transfer.

Input `OpticalSpectralCoherency` requires strictly increasing energy [eV] and a
Hermitian positive-semidefinite $2\times2$ spectral polarization-density matrix
$J(E)$ in **photons/(eV pulse)**. Its diagonal trace is already spatially
collected. Cross polarization phase is specified by off-diagonal entries;
scalar intensity alone cannot determine it. A convenient *explicit* linear
polarization assumption uses `OpticalSpectralCoherency.linearly_polarized`,
with a provenance explanation. No such polarization is silently inferred from
`FinitePlaneBunchBand`, which contains only a signed intensity estimator.

Let $u=(\cos\alpha,\sin\alpha)$ be the input grid's transmitted Jones axis;
let $v_+=(\cos\eta,\sin\eta)$ and $v_-=(-\sin\eta,\cos\eta)$ be the two
output analyzing axes. The calibrated input spectral density passed into the
interferometer is $I_u(E)=u^\dagger J(E)u$. With passive **intensity** arm
transmissions $T_1,T_2$, the ideal arm Jones operator is

$$
D(E,\ell)=\operatorname{diag}(\sqrt{T_1},\sqrt{T_2}\,e^{i\delta}),
\qquad\delta(E,\ell)=\frac{2\pi E\ell}{hc}+\delta_0,\qquad
\ell=\ell_0+2\,\Delta x_{\rm mirror}.
$$

The output spectra are

$$
\Phi_{\pm}(E,\ell)=\eta_{\pm} I_u(E)
\left|v_{\pm}^{\dagger}D(E,\ell)u\right|^2,
$$

where $\eta_\pm\in[0,1]$ are explicitly chosen port *throughput* factors.
For Gaussian RMS *optical-path* jitter $\sigma_\ell$, only the interference
cross term is reduced by $\exp[-(2\pi E\sigma_\ell/hc)^2/2]$. This is not
an electron-bunch arrival-time jitter model: common arrival-time shifts cancel
from the two arms of a single pulse. At ideal $45^\circ$ input and output
grids and no loss, $\Phi_\pm=I_u(1\pm\cos\delta)/2$. The ports' sum equals
$I_u$ for any delay. Note that an initially **unpolarized** source loses half
its power at the *input grid* before either port, rather than producing a
false unit-efficiency signal.

The two explicitly supplied `CalibratedPulseEnergyDetector` objects transform
spectra to absorbed joules per *pulse*, readout voltage, RMS electronic noise
and saturation independently. Mirror displacement [m], actual OPD [m] and
optical delay [fs] are all returned. Repetition rate affects *average optical
power* only. `OpticalInterferogram.save` writes non-pickled NPZ arrays and
JSON calibration/provenance, including both detector response hashes.

```python
import numpy as np
from pyrite.detectors.optical_interferometer import (
    IdealMartinPuplett,
    OpticalSpectralCoherency,
    polarized_interferogram,
)
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector

energy = np.linspace(0.8, 1.2, 401)
# Synthetic example only: do not infer real beam polarization from intensity.
source = OpticalSpectralCoherency.linearly_polarized(
    energy,
    1e6 * np.ones_like(energy),
    angle_rad=np.pi / 4,
    provenance="synthetic input: assumed 45 degree linear polarization",
)
cal = CalibratedPulseEnergyDetector(
    np.array([0.8, 1.2]),
    np.array([0.5, 0.5]),
    pulse_gain_v_per_j=1e9,
    calibration_id="synthetic, unmeasured pulse response",
)
result = polarized_interferogram(
    source,
    np.linspace(-3e-6, 3e-6, 201),
    instrument=IdealMartinPuplett("ideal wire-grid and roof-mirror reference"),
    detectors=(cal, cal),
    repetition_hz=1e6,
)
print(result.optical_delay_fs, result.expected_voltage_v_ports)
```

### Finite complex field → polarimetric spectrum

`pyrite.montecarlo.spectrum.optical_interferometer_handoff`
`.coherency_from_screen_fields` accepts **complex, realized**
`ScreenSpectralField` arrays (one per photon-energy node) from #616, propagates
them to a bounded collecting plane, and constructs their Cartesian $x/y$
spectral coherency by integrating $\widetilde E_i\widetilde E_j^*$ over the
chosen physical aperture. The paraxial normalization is

$$
J_{ij}(E)=\frac{1}{\pi\hbar_{\mathrm{eV\,s}}Z_0E_{\mathrm{eV}}e}
\int_A\widetilde E_i(\mathbf r;E)\widetilde E_j^*(\mathbf r;E)\,dA.
$$

A finite-screen source is not always paraxial: the adapter **refuses** fields
with more than a declared fraction of spatial FFT energy outside a specified
numerical aperture (including evanescent components), or where this paraxial
power differs too much from the existing full-vector Maxwell/Poynting flux.
The Jones axes must approximate globally fixed instrument transverse axes,
so a wide-angle s/p basis that rotates with observation direction is not
silently identified with the instrument's wire-grid axes. This is an
opt-in conservative approximation, not an arbitrary near-field polarimeter.

For a known spatial phase at the input plane, pass a `SpectralPhasePupil`
from the same module as `phase_pupil`. It applies the existing thin-pupil
factor $\exp(+i\phi)$ to both transverse components of the realized field
before vacuum propagation. A constant phase cancels from the coherency.
A phase gradient changes the directions of the modes and can change the
energy collected through an offset aperture.

Supply unwrapped radians as a host array in (energy, y, x) order. Each
map must match the corresponding photon energy, centred pixel grid and
input plane exactly. To place the pupil downstream of the source, first
use `propagate_screen_field` to reach that plane. The detector must lie
farther downstream.

```python
from pyrite.montecarlo.spectrum.optical_interferometer_handoff import (
    SpectralPhasePupil,
    coherency_from_screen_fields,
)

pupil = SpectralPhasePupil(
    energy_eV=energies,
    phase_rad=phase_maps,
    dx_m=dx,
    dy_m=dy,
    z_m=pupil_z,
    provenance=map_source,
)
source = coherency_from_screen_fields(
    fields,
    plane_z_m=detector_z,
    aperture=aperture,
    phase_pupil=pupil,
    provenance=field_source,
)
```

The handoff checks angular leakage before and after applying the phase
and at the detector. It refuses adjacent phase steps of $\pi$ or more
along either grid axis. Finer sampling and a larger window are still
needed to check convergence. The map preserves transverse magnitude
in the paraxial model. It cannot predict a lens response from a focal
length or replace a high-angle vector boundary calculation. The scan
records the map provenance and a SHA-256 digest of the grid and maps.

The scan's `source_provenance` records the collecting plane in metres,
aperture geometry (`null` for the full FFT cell), angular limit in radians,
allowed angular leakage and relative flux tolerance. Each Jones chain
also records its declared collection half-angle. These settings enter
`model_configuration_sha256` even when two choices yield identical spectra.
The caller still supplies the source description and must establish that
the angles at the optical elements fall within their calibrated range.

Important limitations: the current field handoff is for **true complex
realizations**, not a sampled $N\gg M$ bunch's intensity-only self/pair
expectation. Neither the interferometer nor the adapter constructs the missing
complex ensemble coherence. Full optical instrument geometry, background
subtraction, shot-charge variation, uncertainty inference, finite-band
retrieval ambiguities and measured MPI comparisons are outstanding.
The field-to-coherency and instrument reductions retain their array backend,
with bounded CPU/CUDA parity recorded below. Synthetic forward/port-conservation tests do **not** anchor
`optical-instrument-observable`.

### Conditional Gaussian CTR bunch-duration inference (#617)

`pyrite.detectors.optical_ctr_inference` implements a **bounded parametric
forward fit**, *not* a unique electron-bunch profile reconstruction. It uses
exactly the ideal Jones/OPD-jitter transfer of `polarized_interferogram` and
the measured spectral efficiency and isolated-pulse gain of each
`CalibratedPulseEnergyDetector`. The *measured* inputs are calibrated two-port
pulse voltages vs actual mirror displacement and strictly positive, independent
RMS voltage uncertainties. Lock-in signals, exposure-integrated responses or
correlated noise require a separate observation operator; they cannot be
silently treated as pulse voltages.

The `GaussianCTRTemplates` source description separates two **already
collected, per-physical-bunch** photon density templates:

- `incoherent_photons_per_eV_per_pulse`: physical self and other fixed sources;
- `coherent_envelope_photons_per_eV_per_pulse`: physical distinct-pair excess,
  *before* temporal form-factor attenuation, including physical population,
  transverse factors, acceptance and all other fixed source physics.

Neither term should be multiplied by bunch charge, `N`, or `N(N-1)` a second
time. The construction of independent templates from a transport case is not
automatic; the inputs must be independently derived with stated calibration and
source validity. In particular, an unresolved **signed** pair Monte Carlo
estimate cannot simply be clipped and declared a nonnegative physical source.
For an independent Gaussian arrival-time offset with **RMS** duration
$\sigma_t$ and no added longitudinal/transverse correlations,

$$
\Phi(E;\sigma_t)=\Phi_{\rm self}(E)
+\Phi_{\rm pair,0}(E)\exp[-(E\sigma_t/\hbar)^2],
\qquad E_w=\hbar/\sigma_t.
$$

This shape *assumes*, rather than measures, Gaussian longitudinal structure.
The source's linear Jones polarization angle must also be supported by
independent knowledge; a scalar spectrum alone cannot establish it. The fit
optimizes $\sigma_t$ within **user-selected** positive bounds, optionally
profiling an overall nonnegative source scale and independent constant port
voltage offsets. An optional Gaussian relative scale prior can represent
*one common* charge/throughput calibration uncertainty, but is **not** a
substitute for correlated source-, transverse-, and response-model covariance.

Declared transverse-source and detector-response shapes enter through
`fit_gaussian_ctr(systematics=...)` as `CTRSystematicMode`s
(`pyrite.detectors.optical_ctr_systematics`). Each mode is a signed,
dimensionless 1σ fractional change $u_k(E)$ on the template grid, fully
correlated across energy: of the coherent pair envelope (`"transverse"`:
transverse form factor or pair-term acceptance) or of one or both ports'
spectral efficiency (`"response"`). With pulls $a_k\sim\mathcal N(0,1)$,

$$
V(\sigma_t,a)=s\Big[K(\sigma_t)+\sum_k a_k D_k(\sigma_t)\Big]+\text{offsets},
\qquad
\chi^2=\lVert (y-V)/\delta y\rVert^2+\sum_k a_k^2 ,
$$

where $D_k$ is the 1σ voltage change at unit source scale. With a fitted
$s$ this bilinear model is profiled exactly ($a_k$, offsets linear at each
$s$; $s\ge0$ searched), so $a_k$ keeps its declared prior. Profiling the
$a_k$ equals the chi-square with covariance $C+s^2\sum_k D_kD_k^{\mathsf T}$ at
fixed scale and offsets, so the Δχ² interval includes the declared
systematics; pulls are reported in `metadata["systematic_pulls"]`.
`CTRSystematicMode.from_shifted_density` builds a mode from templates or
efficiencies regenerated at the 1σ-shifted transverse size, acceptance or
calibration (new support where the nominal is zero is refused). The
modes are linear in $u_k$; if the data resolve the second-order change of a
1σ shift, refit the shifted templates instead. This is a constrained-nuisance
profile, not a marginal likelihood: for *fixed* nonzero true pulls the prior
shrinks the fitted pulls, and coverage of $\sigma_t$ falls below 95 % when
the data constrain a pull more tightly than its prior. Pulls are confined to the physical box $1+a_ku_k(E)\ge0$ on the band, so
at each $s$ the fit is a bounded linear least squares; declare shapes with
$|u_k|\ll1$ where the template matters. A two-port (`port=None`) response mode
partly duplicates a free source scale: at its box edge the efficiency keeps
only a remnant for a fixed penalty, and a large $s$ rescales that remnant
while other pulls become cheap, so $\chi^2(s)$ can have a deep branch far out
in $s$. With a free scale and no scale prior such modes are refused; give the
scale a prior or fix it. Single-port modes are allowed: the other port pins $s$.
The scale search is global ($s=0$, a log grid from $10^{-6}$ of the
linear-fit scale, a growing upper bound, Brent from every grid minimum),
because $\chi^2(s)$ can have a narrow minimum near $s=0$ where a pull's
voltage $s\,a_kD_k$ is cheap. A Gaussian transverse form-factor change
$u=-A(E/E_0)^2$ is first-order **degenerate** with $\sigma_t$: it widens the
duration interval by $A\hbar^2/(2\sigma_tE_0^2)$ per unit pull rather than
being identified separately. Not combinable with `charge_jitter`.

For independent Gaussian measurement uncertainties, the reported 95% interval
uses the conditional one-parameter profile criterion
$\chi^2(\sigma_t)-\chi^2_{\min}\le 3.841$. If it reaches a declared fit bound,
that endpoint is **`None` (open)**, not a finite fitted uncertainty; multiple
separated admissible regions are flagged. Without declared `systematics`,
this interval excludes spectral calibration errors, fitting the instrument transfer, sampling uncertainty of
the self/pair templates, drifts and correlated noise. A model can have a small
$\chi^2$ while its RMS duration remains **unidentified**. The returned
`is_identified_95` flag refers only to this stated Gaussian/conditional model.
The results expose the fitted $E_w$ and both measured-band edge form-factor
values, and document the **unmeasured continuation** rather than extrapolating
into a missing low-frequency band.

For a 200 fs RMS bunch, $E_w\approx0.00329$ eV (far-IR/THz), so a
0.05–3 eV optical system alone does not provide the low-energy turnover;
a solver must not return a falsely precise 200 fs result based only on a
vanishing visible-band factor. For other durations, the applicable energy
band and mirror travel must be checked independently. Mirror mechanical
travel is half the stated optical path difference.

Illustrative **synthetic** computation (not measured data or validation):

```python
import numpy as np
from pyrite.detectors.optical_ctr_inference import (
    GaussianCTRTemplates,
    OpticalVoltageScan,
    fit_gaussian_ctr,
    gaussian_ctr_forward_voltage,
)
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.detectors.optical_interferometer import IdealMartinPuplett

energy = np.linspace(0.0005, 0.025, 180)  # eV, includes 200 fs turnover
source = GaussianCTRTemplates(
    energy_eV=energy,
    incoherent_photons_per_eV_per_pulse=np.full(energy.size, 1e8),
    coherent_envelope_photons_per_eV_per_pulse=np.full(energy.size, 2e10),
    polarization_angle_rad=np.pi / 4,
    provenance="synthetic per-bunch templates, NOT transport-derived",
)
cal = CalibratedPulseEnergyDetector(
    np.array([0.0001, 0.03]),
    np.array([0.72, 0.72]),
    pulse_gain_v_per_j=1e12,
    calibration_id="synthetic detector, NOT measured",
)
mpi = IdealMartinPuplett("synthetic ideal reference")
mirror_m = np.linspace(-0.0012, 0.0012, 81)
voltage = gaussian_ctr_forward_voltage(
    source,
    mirror_m,
    rms_duration_fs=200.0,
    instrument=mpi,
    detectors=(cal, cal),
)
measurement = OpticalVoltageScan(
    mirror_m,
    voltage,
    np.full(voltage.shape, 1.5e-5),
    provenance="synthetic noise-free expectation with declared RMS error",
)
fit = fit_gaussian_ctr(
    measurement,
    source,
    instrument=mpi,
    detectors=(cal, cal),
    sigma_bounds_fs=(20.0, 3000.0),
)
print(fit.rms_duration_fs, fit.confidence_interval_95_fs, fit.is_identified_95)
fit.save("synthetic_ctr_fit.npz")  # arrays, model and calibration hashes
```

`GaussianCTRFit.save()` persists the predicted port voltages, residuals,
open/closed conditional confidence interval, calibration/source/scan hashes,
analysis bounds and assumptions without pickles. CPU-only focused tests cover
synthetic parameter recovery, detector-response/Jones-forward consistency,
unconstrained high-frequency bands and strict rejection of saturation or
unsupported calibration. These are **software and mathematical checks, not
independent measured-data anchors**. The published experimental comparison,
production device integration, broader spectral-band support, correlated uncertainty
propagation and nonparametric phase retrieval remain open in #617.

## Window-independent hemisphere energy and convergence (#616)

The k-space normal-flux density of an outgoing angular spectrum is

$$
\frac{dU}{dE\,d^2k}\propto\frac{k_z}{k_0}\Bigl(|\widetilde E_x|^2+|\widetilde E_y|^2
+\frac{|k_x\widetilde E_x+k_y\widetilde E_y|^2}{k_z^2}\Bigr),
$$

whose longitudinal term diverges as $1/k_z$ on the light circle
$k_x^2+k_y^2=k_0^2$. The singularity is integrable, but a Riemann sum on the
periodic FFT grid (`spectral_energy_per_eV`, `collect_cone` near
$\theta\to\pi/2$, and plane collection through FFT propagation) converges
slowly and **non-monotonically** with the window: for a 2 µm disc at 1 eV,
$\beta=0.95$, the FFT hemisphere total varies from 0.84 to 1.13 of the
converged value between 6.4 µm and 51 µm windows, independent of pitch.

`hemisphere_energy_per_eV` evaluates the same sampled source by a *direct*
(non-periodic) Fourier sum at Gauss–Legendre nodes in $u=\cos\theta$ and
uniform $\phi$. Because $d^2k=k_0^2\,u\,du\,d\phi$, the integrand is smooth;
it is exactly window-independent for a compact source and agrees with the
infinite-PEC Ginzburg–Frank hemisphere yield for a 5 µm disc with the charge
on a pixel corner at 0.1 µm pitch: $\sim10^{-5}$ observed, pinned at
$10^{-4}$ in `tests/montecarlo/spectrum/test_optical_finite_screen.py`. An off-corner
charge adds a pitch²-convergent sampling error (1.6 % at 0.1 µm for a
partial-pixel offset in the independent check).

**Validity range.** The source is the physical-optics boundary field
($-\widetilde{\mathbf E}_{e,\parallel}$ on the metal, zero off it), exact only
for an unbounded PEC. It requires screen and hole radii, and the electron's
distance to every edge, to be much larger than the wavelength; edge
diffraction corrections at the rim are not included.

`finite_screen_collection_convergence` (module `optical_finite_convergence`)
halves the pitch at fixed window and doubles the window at fixed pitch,
separately, and reports both relative changes plus `hemisphere_fft_bias`, the
FFT-vs-quadrature hemisphere ratio of the base source. `converged` requires all
three below `rtol`. It is a numerical diagnostic for one geometry and energy,
not physics validation.

`finite_screen_spectral_convergence` covers the energy and angle axes for a
band. It integrates the hemisphere photon count $\int(dU/dE)/(Ee)\,dE$ with
nested composite Simpson rules, halving the node spacing at each refinement
and reusing the earlier nodes. Separately it doubles both Gauss–Legendre
$\cos\theta$ and uniform $\varphi$ orders of `hemisphere_energy_per_eV` at
every base node. It reports the band changes and the largest pointwise
$dN/dE$ change. The quadrature has no window error, so the source pitch is
the only grid axis left, and the pitch diagnostic refines it. For
$\beta=0.95$ over 1–2 eV:

- A 3 µm disc reaches the planar Ginzburg–Frank photons/eV to within
  $2\times10^{-3}$ at every node. Its band count matches the planar
  $\propto\ln 2$ result to $10^{-4}$.
- A 1 µm disc rings around the planar yield by about ±7 % (edge
  interference). It needs about nine base nodes for a $10^{-4}$ energy
  change; three nodes give $2\times10^{-3}$.
- A 0.2 µm disc ($\ll\gamma\beta\lambda/2\pi$) is suppressed below the planar
  yield and recovers with $E$.

Angular orders 16×32 are converged to $10^{-5}$ for these sources.

`finite_aperture_spectral_convergence` does the same for a band collected
through a finite detector-plane aperture with the direct Green sum
(`collect_screen_green`), so there is no window axis. It refines three axes
independently: Simpson energy nodes, the detector pitch (halved) and the
source pitch (halved at a fixed physical window, evaluated on the base energy
nodes). It reports the band change in energy and, for each pitch, the
largest pointwise $dN/dE$ change over every pair of consecutive levels. Both
pitch axes are non-monotone: the aperture edge is weighted at detector pixel
centres, and the disc edge is a pixel-centre staircase on grids that are not
nested. One halving can therefore understate the error several-fold, so
`converged` requires at least two refinements (the default). For a 1 µm disc,
$\beta=0.95$, 1–2 eV, and a 2 µm square aperture 0.5 µm downstream, the
source-pitch changes are $1.6\times10^{-4}$ then $1.3\times10^{-3}$ from
0.1 µm to 25 nm, and the detector-pitch change is below $10^{-3}$. The source
axis converges the *sampled* disc; its departure from a continuous disc was
$4\times10^{-3}$ at a 0.1 µm pitch in the fresh-context review. The reported
band uses the finest energy grid at the base pitches. The aperture collects
0.5–1 of the hemisphere photons/eV, and that fraction varies with wavelength.
The cost is O(source pixels × aperture points) per energy node and grows 16×
over two refinements.

**Published finite-disc reference (Schmidt et al., arXiv:1803.00608, Sect. 2.3).**
For $\gamma=100$ and $\lambda=0.3$ mm, the solver (with `observe_screen_green`)
reproduces the absolute yields of the published closed forms:

- **Fig. 7(a) disc** ($a=3$ mm, $D=4$ m): the far-field yield
  $\mathrm{GF}\cdot(1-T)^2$ of Eq. (14) and the near-field Hankel integral
  of Eq. (15), both to $3\times10^{-3}$. The lobe moves from $\gamma\theta=1$
  to 4.6.
- **Fig. 7(b) disc** ($a=30$ mm, $D=0.2$ m): Eq. (15) to 1 % for
  $\gamma\theta\ge0.5$. The near-field peak sits at $\gamma\theta\approx3.2$,
  with a secondary maximum near 6.5. Near the on-axis minimum the vector
  $|\mathbf E|^2$ exceeds the scalar Eq. (15) by up to 5.7 %, because of the
  longitudinal near field $E_z\approx(a/D)E_\rho$. The transverse field alone
  follows Eq. (15) to $2\times10^{-3}$.

The periodic FFT propagation of case (b) is not window-converged at a 205 mm
window, so use the direct Green path for such large near-field sources.

`collect_screen_green` removes the window error from finite-aperture
collection. It sums the detector-plane fields directly from the compact source
with the free-space Green function: $\mathbf E=2\int\nabla G\times\mathbf A\,dA'$
with $\mathbf A=\hat{\mathbf z}\times\widetilde{\mathbf E}_s$, and

$$
\nabla\times\mathbf E=2\int\bigl[(\mathbf A\cdot\nabla)\nabla G+k_0^2G\,\mathbf A\bigr]dA',
\qquad
\mathbf H=\frac{\nabla\times\mathbf E}{ik_0Z_0},
$$

then integrates $\operatorname{Re}(\mathbf E\times\mathbf H^*)_z$ over the
aperture on a `pitch_m` grid. For the 2 µm disc and 2 µm aperture at 0.5 µm,
it agrees with the FFT path only once the FFT window reaches ~100 µm
(2×10⁻⁴); a 6.4 µm window over-reads by 19 %. Its H equals a finite-difference
curl of the direct E to 10⁻⁸. Passing `green_pitch_m` to the convergence
diagnostic adds this reference (`green_relative_difference`).

## Measured passive optical elements (#616)

`pyrite.detectors.optical_elements.CalibratedJonesElement` holds a *measured*
2×2 Jones transfer $T(E)$ on a bounded calibration grid in the source's Jones
basis, a calibrated maximum ray half-angle and provenance; its SHA-256
response hash enters the output provenance. `apply_optical_elements` maps
$J\to TJT^\dagger$ per energy, in beam order. Passivity (largest singular
value ≤ 1) is enforced at every node and preserved by complex-linear
interpolation (a convex combination of contractions is a contraction).
There is no extrapolation, no inferred optical constants, no etalon or
angle-resolved model, and the caller must state its collection half-angle.
`from_intensity_transmission` encodes a polarization-independent
$\sqrt{T(E)}\,\mathbb 1$ assumption. Tests: Malus law, lossless
retarder composition (QWP+QWP = HWP), interpolation and refusals.

## Shot-to-shot charge jitter in CTR templates (#617)

With per-shot population $N$ of mean $\bar N$ and RMS $r\bar N$, the
shot-averaged incoherent term keeps $\langle N\rangle=\bar N$ while the pair
term becomes $\langle N(N-1)\rangle=\bar N^2(1+r^2)-\bar N$, i.e. the
coherent envelope scales by $1+\bar N r^2/(\bar N-1)\to1+r^2$.
`GaussianCTRTemplates.with_charge_jitter(mean_electrons=, charge_rms_fraction=)`
applies exactly this, assuming charge is uncorrelated with bunch shape and the
scan voltages are linear shot averages. Ignoring it biases the fitted duration
(regression in `tests/detectors/test_optical_ctr_inference.py`). Common
arrival-time jitter cancels in the interferogram.

### Charge jitter in the scan likelihood

`with_charge_jitter` corrects the mean only. A scan value averaged over
$n$ shots also fluctuates with the charge, identically in both ports.
`ChargeJitterModel(mean_electrons, charge_rms_fraction, shots_per_point,
normalization)` passed as `fit_gaussian_ctr(charge_jitter=...)` models this.
With $q=N/\bar N$ and mean-bunch incoherent and pair voltages $a_p$, $c_p$,

$$
V_p=\alpha_p q+\beta_p q^2,\qquad
\alpha_p=a_p-\frac{c_p}{\bar N-1},\quad \beta_p=\frac{c_p\bar N}{\bar N-1}.
$$

| `normalization` | Expected value | Port covariance $\times\,n$ | Moments used |
|---|---|---|---|
| `"none"` (raw average) | $a_p+c_p\,[1+\bar N r^2/(\bar N-1)]$ | $\alpha_p\alpha_{p'}r^2+(\alpha_p\beta_{p'}+\beta_p\alpha_{p'})\,2r^2+\beta_p\beta_{p'}(4r^2+2r^4)$ | Gaussian third and fourth central moments of $q$ |
| `"per-shot-charge"` ($V_p/q$ per shot) | $a_p+c_p$ | $\beta_p\beta_{p'}r^2$ | mean and variance only |

The covariance depends on the fitted duration and scale, so the profile is
$-2\ln L=\sum_i[\mathbf d_i^{\mathsf T}C_i^{-1}\mathbf d_i+\ln(\det C_i/\det C_{i0})]$
with $C_i$ the readout diagonal plus the jitter covariance and $C_{i0}$ the
readout part alone; it reduces to $\chi^2$ at $r=0$. The reported
`chi_square` is then the quadratic form. Pass mean-bunch templates, not ones
already processed by `with_charge_jitter` (refused).

Assumptions: charge uncorrelated with duration, transverse shape and arrival
time; exact charge measurement; baselines subtracted before normalization;
the same number of shots at every mirror position. On 200 synthetic scans
per configuration (10 % jitter, 8 shots, 200 fs) the 95 % interval covers the
true duration in 0.90–0.96 of scans; a fit that ignores the jitter covers it
in 0.02–0.55. The fresh-context review pooled 7200 independent fits at
$0.941\pm0.003$, the same with exactly Gaussian data. A skewed charge law
breaks the raw-mode covariance (3 % at $r=0.08$, 43 % at $r=0.3$ for a gamma
law); the normalized mode is unaffected. Calibration and transverse-source uncertainties are still not
propagated.

## Scan convergence of the two-port interferogram (#617)

`detectors.optical_interferogram_convergence.interferogram_convergence`
refines three numerical axes of a symmetric mirror scan independently. The
fringe part of each port, $F_p=[V_p(\varphi)-V_p(\varphi+\pi)]/2$, removes
the constant level exactly; the difference $D=F_0-F_1$ is the cosine
transform of the response-weighted fringe spectrum $W(E)$ [V/eV], recovered
as $W_\mathrm{rec}(E)=(2/hc)\sum_j w_jD(\ell_j)\cos(2\pi E\ell_j/hc)$.

| Axis | Refinement | Failure it exposes |
|---|---|---|
| Energy nodes | $n\to2n-1$, scan voltages | fringe unresolved in energy at the largest delay |
| Mirror step | halved, $W_\mathrm{rec}$ | aliasing; `nyquist_ratio` (OPD step over $\lambda_\min/2$) must be below 1 |
| Mirror range | doubled, $W_\mathrm{rec}$ | truncation leakage; resolution $hc/(2\ell_\max)$ |

`converged` requires all three relative changes within `rtol` and a Nyquist
ratio below 1. For the filtered-Gaussian spectrum of the next section (2 ps,
band to 0.58 THz), a 0.25 ps step over ±40 ps changes by less than
$10^{-3}$ on every axis and recovers $W$ to $2\times10^{-3}$ of its peak; a
2 ps step, a ±5 ps range or 9 energy nodes are each flagged alone. These are
refinement differences, not source, optics or calibration accuracy.

## Published Martin–Puplett interferogram (#617)

Leissner et al. (PAC 1999, p. 2172) describe the TTF Martin–Puplett scan of
a Gaussian bunch behind an empirical high-pass
$g(\omega)=1-e^{-\xi^2\omega^2}$: detected spectrum
$S(\omega)=e^{-\sigma^2\omega^2}(1-e^{-\xi^2\omega^2})^2$ (their Eq. 4) and
its closed-form autocorrelation (Eq. 5), the normalized difference
interferogram $(U_1-U_2)/(U_1+U_2)$ up to $S(t{=}0)$.
`tests/detectors/test_optical_interferometer_leissner.py` feeds
photons/eV $=S/E$ through `polarized_interferogram` with a flat absorber and
reproduces Eq. (5) to $10^{-10}$ for $\xi$ from 0.5 to 3 ps. With the
published $\sigma=2$ ps and $\xi=0.75$ ps fixed by the 0.106 THz maximum
of the fitted spectrum in Fig. 4, the curve has its first zero at 2.23 ps and
side minima of $-0.616$ of the central maximum at 4.08 ps. The solid curve of
Fig. 3 reads $2.24\pm0.1$ ps, $-0.611\pm0.015$ and $4.1\pm0.2$ ps (the
plotted maximum is 0.895, which the ideal model does not describe). This exercises the Jones transfer, double-pass delay
and energy integral against a published formula. It uses no measured
calibration and no digitized data, and it does not test the inference.

## Minimal-phase bunch-profile reconstruction (#617)

`detectors.optical_phase_retrieval.reconstruct_minimal_phase_profile` turns a
measured longitudinal form-factor magnitude $|f(E)|^2$ into the
*minimal-phase* profile. The input is already divided by the single-electron
spectrum, $N(N-1)$, the transverse form factor and the instrument response.
With $f(\omega)=\int\rho(t)e^{i\omega t}\,dt$ (Leissner et al., PAC 1999,
Eq. 2) and $E=\hbar\omega$, the phase is their Eq. (6), from Lai and Sievers:

$$
\psi(\omega)=-\frac{2\omega}{\pi}\,\mathrm{PV}\!\int_0^\infty
\frac{\ln\bigl(|f(u)|/|f(\omega)|\bigr)}{u^2-\omega^2}\,du ,\qquad
\rho(t)=\frac1\pi\int_0^\infty|f(\omega)|\cos\bigl(\psi(\omega)-\omega t\bigr)\,d\omega .
$$

The printed Eq. (7) has $+\omega z/c$, which is $\rho(-t)$ in the Eq. (2)
convention. A magnitude cannot tell the two apart.

**The result is not a unique profile.** The same $|f|$ also belongs to
$\rho(-t)$ (`time_reversed()`) and to any arrival-time shift. Every zero of $f$
that could lie in the other half plane gives another profile. A trailing
bunch larger than the leading one, for example, comes back with the two
swapped. Deep in-band minima of $|f|$ mark such zeros near the real axis
(`spectral_minima_eV`, a heuristic relative to the adjacent peaks). The spectrum outside the band comes from the declared
continuation, not from data. Each result has `is_unique = False` and
lists these ambiguities.

**Missing band.** `MissingBandModel(low=..., high_power_exponent=p)` sets the
continuation and the result records it:

| Model | Below $E_\mathrm{lo}$ | Effect |
|---|---|---|
| `"gaussian-to-unity"` | $\ln\lvert f\rvert=\ln\lvert f(E_\mathrm{lo})\rvert\,(E/E_\mathrm{lo})^2$, $\lvert f(0)\rvert=1$ | area 1; needs $\lvert f(E_\mathrm{lo})\rvert\le1$ |
| `"constant"` | $\lvert f(E_\mathrm{lo})\rvert$ held to 0 | no normalization; long signed tails |
| `"parabolic-intensity"` | $\lvert f\rvert^2=A^2-BE^2$, value and slope joined at $E_\mathrm{lo}$; band divided by $A^2$ | Leissner thesis Eqs. (6.12)–(6.13); intensity in arbitrary units; needs falling $\lvert f\rvert^2$ at $E_\mathrm{lo}$ |
| above $E_\mathrm{hi}$ | $\lvert f\rvert\propto E^{-p}$ | analytic in Eq. (6); synthesis truncated at $8E_\mathrm{hi}$ |

The result changes with the continuation. For a 200 fs Gaussian whose band
starts at $|f|^2=0.70$, the two low models differ in RMS by more than 10 %.
Changing $p$ from 3 to 6 moves the in-band phase by more than 0.05 rad.
`extrapolated_power_fraction` is the share of $\int|f|^2$ that comes from the
continuation. `truncated_magnitude_fraction` is the share of $\int|f|$ cut
from the synthesis. Leissner et al. report shifts of up to 1 ps FWHM from
their low-frequency polynomial alone.

**Numerics.** $\ln|f|$ is piecewise linear between nodes. Eq. (6) is integrated
exactly per segment. The tail above the last node $X$ has the closed form
$(1/\omega)[g(X)\,\mathrm{artanh}(\omega/X)-p\,\chi_2(\omega/X)]$, with
$g=\ln|f|-\ln|f(\omega)|$ and $\chi_2$ the Legendre chi function. The
inverse transform integrates piecewise-linear $|f|$ and $\psi$ exactly, so
the node spacing need not resolve $\omega t$. RMS and FWHM are those of
the signed profile on the requested window. Both are NaN when its area or
variance there is not positive. `negative_lobe_fraction` above a few percent
means the data or the continuation do not match a nonnegative
minimal-phase profile.

**Uncertainty.** `propagate_reconstruction_uncertainty` samples a
`FormFactorUncertainty` through the same map and continuation. Each draw is
seeded, and the result gives the profile mean, standard deviation and 95 %
band, the per-draw RMS and its 95 % interval. The inputs are:

- independent absolute noise per node;
- bunch-charge RMS, with $|f|^2\propto N^{-2}$ on all nodes together;
- transverse form-factor and response relative RMS, scalar or per node.

Charge, transverse and response errors are each *fully correlated* across
frequency: one draw scales the whole array. This keeps smooth shape errors
intact. A common scale leaves $\psi$ unchanged, so charge uncertainty only
reaches the profile shape through the $|f(0)|=1$ normalization of
`"gaussian-to-unity"`. Draws are floored at a small positive value and
capped at $|f|=1$; both are counted. The band covers the declared inputs
only, not the ambiguities above. The Gaussian fit takes charge uncertainty
only through `scale_prior_rms_fraction`. Transverse and response
uncertainties are not propagated into it.

Validation: [`optical-phase-retrieval`](../../validation/ledger-core-coherent-physics.md#optical-phase-retrieval)
(`rederived`; analytic and quadrature regressions, no published anchor). Leissner Fig. 6
cannot be reproduced: the measured interferogram and the extrapolation
polynomial are not published.


## Device-resident field operators and CUDA parity

With `PYRITE_MC_BACKEND=cuda` selected before import, `ScreenSpectralField`
accepts NumPy or CuPy complex arrays. Propagation, direct Green electric
fields, far-field distributions, hemisphere quadrature and FFT/direct-Green
plane flux reductions use the namespace owning the field. Host arrays stay
on the CPU even with CUDA selected. Constructors copy the input storage;
NumPy copies are read-only, while CuPy copies remain writable.

The PEC source builder and bunch scorers accept an explicit `xp=np` (default)
or the active CuPy namespace. Select `PYRITE_MC_BACKEND=cuda` before import,
then pass `xp=cupy` to generate the mesh, metal mask, modified Bessel $K_0/K_1$
values and complex source field directly on the GPU. The CPU uses SciPy's
Bessel functions; the device uses `cupyx.scipy.special`, with no CPU fallback.
Unsupported source namespaces fail explicitly. Oblique velocity, impact point
and arrival-time phase use the same source equation on either backend.

Realized bunches sum complex fields on device. Sampled bunches stream weighted
self, squared-weight self subtraction and distinct-pair moments one history at
a time with O(nx×ny) field workspace, never a history-by-pixel tensor. Angular
and finite-plane band arrays retain the selected backend; finite-plane moments
use the bilinear flux of both coherently summed E and H. The three existing
`case_finite_screen_*` adapters default to NumPy even on a CUDA host.
Pass `xp=None` to follow the active NumPy or CuPy backend after the host
entrance and formation checks. Other active backends are unsupported.
Screen parameters, energy-node iteration, physical-population
laws, weights and crossing extraction remain host control. `collect_cone`
returns a host float by default; `to_host=False` retains its scalar on device.
Band arrays can feed `predict_batch` without downloading the spectrum.

Disc and through-hole observations dispatch these kernels without adding
self-consistent screen scattering or material response. Plane aperture masks and quadrature nodes
are built on the host and uploaded. Large complex field arrays stay on the
device during propagation and collection; validation checks and final scalar
fluxes synchronize with the host. The interferometer handoff now keeps its
reduced 2×2 coherency matrices on the field's device. Fields in a handoff must
share one backend. `OpticalSpectralCoherency` copies its inputs on that backend;
NumPy storage is read-only, while CuPy storage remains writable.

`CalibratedJonesElement.transfer` interpolates host calibration knots onto the
energy grid's backend; `apply_optical_elements` performs the complex
$TJT^\dagger$ map there. `CalibratedPulseEnergyDetector.predict_batch` accepts
`(..., energy)` photon densities and reduces the last axis using nonuniform
trapezoidal quadrature. Joules/pulse, saturation-clipped volts, declared RMS
noise and optional average watts retain the batch shape and backend. The
single-spectrum `predict` method retains its host-scalar return contract.

`polarized_interferogram` forms the two-port spectra and makes two batched
response calls, independent of delay count. Spectra, voltages and the other
scan arrays remain on the device. Validation checks synchronize scalar
predicates. SHA-256 provenance explicitly downloads the small input energy
grid and `(energy,2,2)` coherency once per scan, never the delay spectra or
voltage arrays. `OpticalInterferogram.save` explicitly downloads the result
arrays for the existing NPZ format. Calibration/configuration data remain
on the host and are staged at operator entry. CPU optimization/inference
control is unchanged; these forward reductions do not add a production source
dispatcher.

`tests/montecarlo/spectrum/test_optical_cuda_parity.py` checks normal-disc and oblique
annulus propagation, complex direct Green fields, FFT angular yields,
hemisphere energy, polarized finite-plane flux, monochromatic power, and
collected two-port voltages from paraxial device fields. Additional checks
exercise device-resident Jones interpolation, nonuniform batched detector
integration, unequal calibrated ports, OPD jitter, saturation and persistence;
they assert device array ownership and the explicit provenance-transfer
boundary. Float64/complex128
comparisons use relative tolerances of $10^{-12}$–$10^{-11}$ for reductions
and $10^{-11}$ plus a peak-scaled $10^{-12}$ absolute floor for complex fields.
These bound backend arithmetic differences; spatial/spectral convergence
and finite-screen model validity require separate checks.

[Recorded remote run](../../validation/check-records/optical-finite-cuda.json):
five field-operator tests passed in a bounded SLURM GPU allocation. The
[instrument-reduction follow-up](../../validation/check-records/optical-device-reductions-cuda.json)
records seven passing tests (SLURM job 2277, RTX 5080), including the retained
device arrays and provenance boundary. Each record pins the synced source
digest and test hash. Reproduce after syncing the intended tree and
staging the test (tests are not included in `pyrite remote sync`):

```bash
PYRITE_TEST_BACKEND=cuda pixi run -e nvidia pyrite-dev test \
  tests/montecarlo/spectrum/test_optical_cuda_parity.py --durations=0
```

The [aperture refinement run](../../validation/check-records/optical-aperture-cuda.json)
(SLURM 24110, RTX 5080) added
`test_optical_interferometer_handoff.py::test_aperture_refinement_converges_in_calibrated_port_voltages`
to those seven tests. Two opposite transverse modes pass through a rectangle,
a synthetic lossy retarder and two identical calibrated channels. Doubling
the samples per side from 32 to 64 to 128 reduces the error in the voltage
sum by a factor of four at each step. At 128 the relative error is below
0.00016. The CPU and CUDA checks compare each port separately at every
resolution. This isolates spatial integration for the prescribed field.

[Native-source hardware evidence](../../validation/check-records/optical-source-cuda.json)
records 15 passing tests (SLURM 2279): eight source checks and the seven retained
device-operator checks. `tests/montecarlo/spectrum/test_optical_source_cuda.py` generates
normal-disc, oblique-annulus and displaced/arrival-phased fields directly on
device with CPU Bessel calls disabled. It compares weighted sampled, temporal
Gaussian and realized bunch moments, finite-plane flux and device pulse output;
coincident sources give N² and opposite phases cancel. A real seeded 30 keV
`Case` transports four primaries, selects two optical histories and invokes
the device source/plane adapters. That transport check is marked `slow`.
Run it explicitly with the retained forward checks:

```bash
PYRITE_TEST_BACKEND=cuda pixi run -e nvidia pyrite-dev test --slow \
  tests/montecarlo/spectrum/test_optical_source_cuda.py \
  tests/montecarlo/spectrum/test_optical_cuda_parity.py --durations=0
```

Source comparisons allow relative $10^{-10}$ and a peak-scaled $10^{-12}$
absolute floor for complex fields/maps; collected flux uses relative
$10^{-10}$. These account for float64/complex128 Bessel and reduction ordering,
not physical mesh or aperture convergence. The record pins the synced source
and staged test hashes and includes the exact remote command.

These tests check hardware parity for the bounded reference operators.
For the simulation and batch paths, see [finite-screen dispatch](#single-case-disc-observation)
and [through-hole collection](#through-hole-diffraction-radiation).
