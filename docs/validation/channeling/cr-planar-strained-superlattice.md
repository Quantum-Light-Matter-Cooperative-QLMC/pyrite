# `cr-planar-strained-superlattice`: planar channeling through a kinked strained-layer superlattice

**Status:** see the [ledger row](../ledger-channeling.md#cr-planar-strained-superlattice). Task-owner derivation (2026-12-22, #1342).

## Problem

Ashrafi, Saenz, Überall and Fusina (J. Opt. Soc. Am. B 8, 2513 (1991), DOI
`10.1364/JOSAB.8.002513`, Zotero `8TCD7NKT`) consider 56 MeV electrons along
the (110) planes of a [100]-grown Ge$_x$Si$_{1-x}$/Si superlattice. Commensurate
growth fixes one in-plane lattice constant $a_\parallel$. The growth constant
$a_\perp$ alternates, so the [110] channel, inclined at about 45° to the growth
axis, kinks at every interface. They sum the line spectra of independent layers
and predict two families of channeling lines selected by rocking.

The owner is `montecarlo/channeling/superlattice.py`. It is a research module:
no default, CLI, catalog entry or production identity uses it.

## Geometry and virtual crystal

With $\Theta$ the beam angle from the 45° direction in the (001) plane, layer
$j$ is channeled at

$$
\psi_j=\frac{\pi}{4}-\arctan\frac{a_{\perp,j}}{a_\parallel},\qquad
d_j=\frac{1}{2\sqrt{a_{\perp,j}^{-2}+a_\parallel^{-2}}},\qquad
L_j=\frac{t_j}{\cos(\pi/4+\Theta)},
$$

where $d_j$ is the (220) spacing and $L_j\approx\sqrt2\,t_j$ the *beam* path
through a layer of thickness $t_j$ (not the channel path, see below). All eight sites of the cell lie on (220)
planes, so every structure factor is one. The virtual-crystal potential is the
site average of `cr-planar-continuum-potential`,

$$
U_m=-\frac{4\pi e^2}{g_m^2}\,\frac{8}{a_\perp a_\parallel^2}\sum_e c_e\,(Z_e-f_e(g_m))\,e^{-u_e^2g_m^2/2}.
$$

## Alloy-disorder scattering

Let a site hold species $e$ with probability $c_e$, independently of the other
sites, and let $v_e$ be its potential. Averaging over species and thermal
displacement gives the incoherent single-site intensity

$$
\langle|V|^2\rangle-|\langle V\rangle|^2=\sum_ec_e|v_e|^2\left(1-e^{-u_e^2q^2}\right)
+c_1c_2\left|v_1e^{-u_1^2q^2/2}-v_2e^{-u_2^2q^2/2}\right|^2 .
$$

The first term is the TDS of `cr-lindblad-jump-operators` weighted by
composition. The second is the static (Nordheim) term. With $D(q)$ its bracket,
the kernel in the momentum form of `operators.py` is

$$
C_{\rm alloy}(p+G,p)=\frac{n\,c_1c_2}{(\hbar v)^2}\int\frac{\mathrm dq_y}{(2\pi)^2}\,D(p+G,q_y)\,D(p,q_y),
$$

which is a sum of rank-one terms, so it is positive semidefinite. Above the
screening momentum $|D|^2\to(4\pi e^2/q^2)^2(Z_1-Z_2)^2$, the form quoted in the
issue.

## Interface map

The transverse state obeys $i\hbar v\,\partial_z\psi=H_j\psi$ in layer $j$, so it
is continuous at an interface (`cr-axial-z-dependent-hamiltonian`). Planes are
unbroken there: with $\mathbf G_j$ the planar reciprocal vector,
$\mathbf G_1$ and $\mathbf G_2$ have the *same* component along the interface.
A plane wave with momentum $\mathbf k_0+s\mathbf G_1$, where $\mathbf k_0$ is the
incident wave, therefore matches $\mathbf k_0+s\mathbf G_2$ for every $s$. In
layer coordinates

$$
q=\kappa_1+s\,g_1\;\longrightarrow\;q'=\kappa_2+s\,g_2,\qquad
\kappa_j=k\sin(\Theta-\psi_j),
$$

so $T\,e^{ip\Delta\psi x/\hbar}$ is the identity on amplitudes labelled by $s$.
It is unitary, and a return to the first layer undoes it exactly. Integer $s$ are
Bragg orders. Random transfers make $s$ fractional and stay on the Bloch grid
$s=h+r/n_{\rm cells}$.

Matching happens at constant growth depth $n$, not at constant distance along a
channel. With $\eta=\pi/4+\Theta$, $k_n=k\cos\eta$ and
$k_{n,s}=\sqrt{k^2-(k\sin\eta+sG_y)^2}$, the depth rate of order $s$ relative to the
incident wave is exact in the kinetic term. Written per beam path $\mathrm dn/\cos\eta$,

$$
(H_j)_{ss'}=\hbar v\cos\eta\,\frac{(\kappa_j+sg_j)^2-\kappa_j^2}{k_n+sG_{n,j}+k_{n,s}}\,\delta_{ss'}+U^{(j)}_{s-s'},
$$

which tends to the paraxial $\hbar^2[(\kappa_j+sg_j)^2-\kappa_j^2]/2\gamma m$ as $sg_j/k\to0$.
The dropped constant $\kappa_j^2$ is a common phase. Using the channel path
$t_j\sqrt{1+a_\parallel^2/a_{\perp,j}^2}$ instead is wrong by a relative
$\Theta-\psi_j$, a phase that accumulates over the stack.

Two consequences matter for an implementation:

- Scaling the *whole* momentum by $g_2/g_1$, rather than the transferred part,
  is wrong. It does not return to the starting state after two interfaces.
- The absorbing cut of the planar density-matrix engine cannot be used. A
  0.31° kink puts a channeled electron at $pv\,\Delta\psi^2/2\approx850$ eV, far
  above the default margin, and the next interface brings it back. The engine
  here keeps every state of the order window.

The 45° inclination is therefore included. What remains neglected is backscatter
and the small spread of directions in the potential and photon phases.

## Emission

For forward emission Jackson's radiation integral with $\dot{\boldsymbol\beta}\perp\hat n$ gives

$$
\frac{\mathrm d^2N}{\mathrm dE\,\mathrm d\Omega}=\frac{\alpha}{4\pi^2E}\,
\frac{1}{[\gamma mc^2\beta(1-\beta)]^2}
\iint \mathrm dz\,\mathrm dz'\,e^{iq(z-z')}\langle F(z')F(z)\rangle,\qquad
q=\frac{E(1-\beta)}{\hbar c\beta},
$$

with $F=-\partial_xU_j$ and the correlation taken through all layers. The force
form drops the radiation of the sharp entrance and exit. Two evaluations share it:

- *Coherent.* Without scattering, the integral equals $\lVert\chi(L)\rVert^2$ with
  $\partial_z\chi=(-iH_j/\hbar v+iq)\chi+F\psi$ up to a phase. Each layer is
  integrated exactly in its eigenbasis.
- *With scattering.* By quantum regression (`cr-quantum-regression-correlation`),
  $\sigma(z)=\int_0^z\mathrm dz'e^{iq(z-z')}\Lambda(z,z')[\rho(z')F]$ obeys the map of
  $\rho$, and the integral is $2\,\mathrm{Re}\int\mathrm{Tr}(F\sigma)\,\mathrm dz$. The
  trapezoid rule on $(z,z')$ keeps it non-negative. $\sigma$ is not Hermitian and
  is never symmetrized.

## Assumptions and scope

- One-way propagation, forward direction, dipole limit; no recoil, absorption, divergence
  or energy spread; no stopping in the stack.
- Independent atoms, Einstein TDS, uncorrelated alloy occupation, one isotropic
  displacement per element (Ashrafi's values). No bonding charge.
- Electronic scattering uses Bragg-additive oscillators of the alloy with the
  PENELOPE default valence selection, because no measured SiGe band is packaged.
- The current is the coherent planar force. Incoherent bremsstrahlung from the
  random kicks is not included.
- Sharp interfaces; no roughness, interdiffusion or backscatter. Planar only:
  the paper also needs the beam tilted a few degrees out of (001) to avoid the axis.

## Limiting cases

- Equal layers with no kink reproduce one layer of the total thickness.
- No scattering: the density matrix reproduces the coherent amplitude with an
  $O(\mathrm dz^2)$ error.
- Independent geometry: a split-step in growth depth through real 45° interfaces
  agrees within $10^{-3}$ of the spectral peak ($x=0.15$ and 0.5, three periods).
- Thick layer: the integrated 1→0 line approaches the golden-rule yield of
  `cr-yield-assembly`.
- One species: no alloy term; pure Si is the catalog profile without bonding charge.

## Comparison with Ashrafi et al.

`checks/strained_superlattice_1342.py` writes the
[committed record](../check-records/strained-superlattice-1342.json).

| Quantity | Paper | PyRITE |
|---|---|---|
| Channel directions, $x=0.5$ (Si / SiGe) | +8.644 / −9.571 mrad | +8.644 / −9.572 mrad |
| Channel directions, $x=0.15$ (Fig. 6) | +2.6 / −2.8 mrad | +2.761 / −2.746 mrad |
| Si 1→0, 2→1, 3→2, 4→3 spacing (eV) | 5.62, 3.84, 2.77, 2.12 | 5.46, 3.87, 2.79, 2.12 |
| Si$_{0.5}$Ge$_{0.5}$, same | 7.01, 5.04, 3.61, 2.77 | 6.91, 5.16, 3.79, 2.82 |
| 1→0 lines at $x=0.5$ | ≈137 and 172 keV (our estimate from their spacings) | 133 and 169 keV |
| Fig. 5, $n=0$ and $n=2$ at 0 | 0.212, 0.21 | 0.212, 0.210 |
| Fig. 5, $n=1$ maximum | 0.168 at 0.27 mrad | 0.167 at 0.26 mrad |
| Fig. 5, $n=2$ second maximum | 0.132 at 0.39 mrad | 0.131 at 0.39 mrad |
| Fig. 5, $n=5$ first maximum | 0.252 at 0.08 mrad | 0.254 at 0.085 mrad |

Fig. 5 values are read by eye from the scan (about ±0.005 and ±0.01 mrad). The
+2.6 mrad of Fig. 6 comes from rounding the kink to 0.15°; their own lattice
constants give +2.76 mrad. The level comparison uses their quoted tight-binding
values, computed with the relaxed lattice constants. PyRITE uses the strained cell.

**Natural width.** Their formula, FWHM $=3.5\gamma^2\pi\hbar c/L$, gives 1.33 MeV at
200 Å and 0.53 MeV at 500 Å. The paper quotes about 1 MeV and about 200 keV. The
500 Å value does not follow from the formula, and the path is $\sqrt2$ longer than
the layer, which only brings it to 0.38 MeV.

## Is the coarse model enough?

No, not for layers that can be grown. The 1→0 beat length
$2\pi\hbar v/\Delta\varepsilon$ is 2260 Å, against a 707 Å path in a 500 Å layer, so an
electron completes about a third of an oscillation before the next kink.
Per-layer lines do not exist there. Photon yields per steradian, scattering-free, $x=0.15$, as the ratio of the signal midway between the
channels ($\Theta=0$) to the largest value on the rocking curve:

| Layers | 20–200 keV | 0.2–1.2 MeV |
|---|---|---|
| Coarse line sum | $6\times10^{-13}$ | no lines |
| 2 × 20000 Å | 0.003 | 0.81 |
| 2 × 5000 Å | 0.009 | 0.83 |
| 2 × 500 Å | 0.107 | 1.00 |
| 10 × (2 × 500 Å) | 0.083 | 0.92 |

- *Line band.* The two rocking families survive at 500 Å, as Ashrafi argues, but on
  a pedestal of about a tenth of the peak rather than on zero.
- *Hard band.* The families disappear. An electron crossing planes at angle
  $\psi$ emits coherent bremsstrahlung near $2\gamma^2\hbar cg\psi$: 0.44 MeV midway,
  0.88 MeV from the unchanneled layers when the beam is on a channel. The coarse
  model has no such term. The paper's advice to accept a wide photon interval
  (> 200 keV) therefore reduces the contrast: for ten periods the midway signal is
  0.08 of the peak in 20–200 keV, 0.19 in 20–300 keV and 0.33 in 20–1200 keV. The two
  families stay visible in all three.

With scattering, 10 × (2 × 500 Å), 20–200 keV:

| Beam direction | Scattering-free (photons/sr) | With scattering |
|---|---|---|
| Si channel, +2.761 mrad | 0.178 | 0.195 |
| SiGe channel, −2.746 mrad | 0.232 | 0.236 |
| Midway, 0 | 0.027 | 0.039 |

Scattering raises the midway pedestal from 12% to 17% of the SiGe-channel value. Alloy
disorder alone changes the spectrum by at most 1% over three periods. At the plane its rate is
$1.3\times10^{-4}$ Å⁻¹, against $5.6\times10^{-4}$ for TDS and $5.1\times10^{-4}$ for
electrons.

**Convergence** (three periods, 30–190 keV, on the Si channel and midway): halving
the 15 Å step changes the spectrum by ≤ 1.0%, 8 → 16 Bloch cells by ≤ 0.03%, and
32 → 48 orders by ≤ 1.2%. Trace lost through the order window after ten periods is
≤ 0.9%. The band integrals use 16 photon energies.

The decision for #1342 is therefore that the full model is required at the layer
thicknesses of interest. The coarse model remains a check of the channel
directions, levels and populations.
