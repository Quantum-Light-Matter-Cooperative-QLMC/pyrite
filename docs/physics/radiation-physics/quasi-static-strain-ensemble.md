# Quasi-static strain and tilt ensembles for CBS, PXR and planar CR

**Experimental Python API**: [issue #1340](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1340), the follow-up to the [#1058 research note](../../research/physics/strain-acoustic-modulation-1058.md). This is a research input. It changes no default, no CLI and no production identity, and it never writes to the catalog `CRYSTALS` registry or to a loaded `MaterialCatalog`.

Imports come from `pyrite.experimental.materials`. The owners are `pyrite.materials.strain` (strain transform, quadrature, PXR/CBS line ensembles) and `pyrite.montecarlo.channeling.strain` (planar CR ensemble). Tilts are in radians and strain is dimensionless.

## Model

**Frozen crystal.** A 1 µm path takes 3.3 fs and a 1 mm path 3.3 ps. An acoustic drive at a few GHz or less (period ≳ 100 ps) is therefore static for each electron. When the acoustic wavelength is large compared with the path, or the wave runs across the beam, each electron also sees a locally uniform lattice: a plane tilt $\delta\psi$ and a homogeneous strain $\varepsilon$ ([note §1](../../research/physics/strain-acoustic-modulation-1058.md#1-regime-the-crystal-is-frozen)). The observable is the incoherent average

$$
\langle S\rangle=\iint p(\delta\psi)\,q(\varepsilon)\,S(\psi_0+\delta\psi,\;a_0(1+\varepsilon))\,\mathrm d\delta\psi\,\mathrm d\varepsilon
\simeq\sum_{ij}w_iv_j\,S(\psi_0+\delta\psi_i,\;a_0(1+\varepsilon_j)).
$$

Tilt and strain are taken as independent, so the weights form an outer product.

**Distributions** (`QuasiStaticDistribution(offset, amplitude, shape)`):

- For `"arcsine"`, a sinusoidal drive of amplitude $a$ about $x_0$ gives $p(x)=1/(\pi\sqrt{a^2-(x-x_0)^2})$. The Gauss–Chebyshev nodes are $x_k=x_0+a\cos\frac{(2k-1)\pi}{2n}$ with weights $1/n$. The rule is exact for responses that are polynomial of degree $\le 2n-1$; for example, $\langle x^2\rangle=a^2/2$ and $\langle x^4\rangle=3a^4/8$.
- For `"gaussian"`, a static spread of RMS $a$ uses probabilists' Gauss–Hermite nodes, exact to degree $2n-1$.
- `even=True` (the planar `even_tilt`) declares the response even about a zero offset. The rule then uses the $n$ positive nodes of the $2n$-point rule with doubled weights. An odd part would *not* cancel, so declare it only for a symmetric planar well at zero base incidence.
- At $a=0$ the rule returns the single node $x_0$ with weight one.

**Strain** (`LatticeStrain`). Isotropic strain scales $a,b,c$ by $1+\varepsilon$ and $V$ by $(1+\varepsilon)^3$, and keeps the cell system and angles. Biaxial strain applies $F=(1+\varepsilon)I+(\varepsilon_n-\varepsilon)\hat n\hat n$ to the direct vectors. Here $\hat n$ is the reciprocal normal of `normal_hkl`, $\varepsilon_n=r\varepsilon$, and $r=-2\nu/(1-\nu)$ for an elastically isotropic film (`LatticeStrain.biaxial`). Volume and number densities follow $\det F$.

**Levers per source.**

- **CBS (forward, planar).** $E_1=\hbar c\beta g\sin\psi/(1-\beta)$ ([note §3](../../research/physics/strain-acoustic-modulation-1058.md#3-cbs)), so $\delta E/E=\delta\psi\cot\psi$ to first order (exactly $\sin(\psi+\delta\psi)/\sin\psi-1$ on the classical root), and $\delta E/E=-\varepsilon$ for isotropic strain. The ensemble evaluates `photon_energies` at $\theta_{\rm obs}=0$ for a reflection that lies in the slab plane, tilted by $\psi$ toward $\mathbf g$.
- **PXR.** $E=\hbar\mathbf v\cdot\mathbf g/(1-\beta\hat n\cdot\hat u)$ is linear in $\mathbf g$. Isotropic strain therefore gives exactly $E/E_0=1/(1+\varepsilon)$ on the classical root. At a fixed detector, a plane rotation gives $\delta E/E=-\cot\theta_B\,\delta\psi$; for a reflection along the cut, $\theta_B=90^\circ-$`tilt_deg` ([note §4](../../research/physics/strain-acoustic-modulation-1058.md#4-pxr)).
- **Planar CR.** Tilt changes the entry Bloch populations through the incidence angle passed to `channeling_spectrum`. Strain rebuilds the planar profile on the strained cell. The harmonic estimate $d\ln E/d\varepsilon\approx-3/2$, plus a form-factor slope, follows from $U''\propto(Z-f)/V_{\rm cell}$ ([note §5](../../research/physics/strain-acoustic-modulation-1058.md#5-planar-channeling-radiation)).

`line_energy_ensemble` returns a `LineEnsemble`. It holds the member energies, their weights, the mean and RMS, and `spectrum(E, width)`, a unit-area Gaussian line shape. Line intensity is held constant across members (one kinematic reflection). Members without a resonance are NaN; their weight is reported as `lost_weight` and left out of the moments. `planar_strain_ensemble` returns a `PlanarEnsemble` holding every member `ChannelingSpectrum`, the weighted `spectrum`, and `average(f)` for any member quantity.

## Assumptions and scope

- The crystal is thin: tilt acts on *entry* populations. In thick crystals, dechanneling spreads the populations and lowers the contrast. A tilt that varies along the path within one dechanneling length (the bent-channel term) is not modelled.
- Fractional coordinates are fixed (no internal relaxation). Thermal $B$ factors and bonding-charge corrections keep their unstrained values. The planar TDS kernel's site densities and the exit-absorption composition also read the unstrained catalog, a relative error of $-3\varepsilon$ for isotropic strain. Elastic anisotropy enters only through the user-supplied normal ratio.
- Tilt and strain are independent. A single travelling wave locks them together; for that case, build the joint ensemble by hand from members.
- A biaxially strained cell is rebuilt in the canonical `general` frame. That adds a rigid roll about the cut normal, which `line_energy_ensemble` undoes by shifting the tilt and detector azimuths. Its biaxial normal must therefore lie along or perpendicular to the cut; an oblique normal, which would rotate the slab, is refused. `strained_catalog` alone keeps the roll.
- `planar_strain_ensemble` takes no beam geometry, so with nonzero strain its biaxial normal must lie along or perpendicular to the channeling-plane normal. An oblique normal rotates the planes, which would shift the entry incidence, and is refused.
- `even_tilt` relies on a symmetric well *and* a converged solver: a truncated Bloch basis (`max_order`, `n_cells`) breaks the $\pm\delta\psi$ symmetry at the percent level.
- Kinematic, single-reflection CBS/PXR lines with constant intensity across the ensemble. Dynamical diffraction, extinction relief and acoustic satellites ([note §2](../../research/physics/strain-acoustic-modulation-1058.md#2-displaced-lattice-satellites-and-the-quasi-static-limit)) are excluded; satellites carry the same second moment as the arcsine tilt ensemble when they are unresolved.
- Not modelled: time-dependent crystals, depth-dependent strain (for kinked planar superlattices see [`cr-planar-strained-superlattice`](../../validation/channeling/cr-planar-strained-superlattice.md)), and CLI or campaign exposure.

## Limiting cases

- Amplitude $a\to0$ returns the aligned spectrum. The rule has one node with weight one, and the result is bitwise equal to the direct `photon_energies` or `channeling_spectrum` call.
- $\varepsilon\to0$ returns the catalog cell itself, so the planar profile is bitwise equal to `planar_profile`.
- A small DC tilt reproduces $\delta E/E=\delta\psi\cot\psi$ for CBS and $-\cot\theta_B\,\delta\psi$ for PXR; isotropic strain reproduces $-\varepsilon$.

Validation: strain-quasi-static-ensemble. The regressions are `tests/materials/test_strain_ensemble.py` and `tests/montecarlo/channeling/test_planar_strain_ensemble.py`. `checks/strain_ensemble_1058.py` reproduces the #1058 record through this API.

## Example

```python
import numpy as np
from pyrite.experimental.materials import (
    LatticeStrain,
    QuasiStaticDistribution,
    line_energy_ensemble,
    planar_strain_ensemble,
)

# PXR Si(220) at theta_B = 45 deg under a 0.1 mrad arcsine tilt and a 1e-4 DC strain.
pxr = line_energy_ensemble(
    "silicon",
    16.92e6,
    hkl=(2, 2, 0),
    tilt_deg=45.0,
    theta_obs_deg=90.0,
    tilt=QuasiStaticDistribution(0.0, 1e-4),
    strain=QuasiStaticDistribution(1e-4),
)
pxr.mean_eV, pxr.rms_eV

# Planar Si(110) CR, arcsine tilt at 0.3 psi_c, even response (4 solves = 8-node rule).
cr = planar_strain_ensemble(
    "silicon",
    (1, 1, 0),
    16.92e6,
    1e4,
    np.linspace(2e3, 40e3, 400),
    0.0,
    tilt=QuasiStaticDistribution(0.0, 4.7e-4),
    n_tilt=4,
    even_tilt=True,
    strain=QuasiStaticDistribution(1e-4),  # DC film strain; strain_mode sets only its geometry
    strain_mode=LatticeStrain.biaxial(0.0, (1, 1, 0), poisson_ratio=0.28),
    divergence_rad=2e-4,
    absorption=False,
)
cr.spectrum  # photons/eV/sr/electron
```
