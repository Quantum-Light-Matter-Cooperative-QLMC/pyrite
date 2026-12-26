# openPMD electron injection

Validation: `openpmd-beam-injection`. The independent derivation preceded
inspection of `openpmd_source(data, *, z_origin_m, normalization, group)`
in `src/pyrite/montecarlo/_openpmd.py` and the shared sampler.

## Live records and kinematics

The [ParticleGroup record table](https://christophermayes.github.io/openPMD-beamphysics/api/particles/)
specifies position in metres, time in seconds, momentum in $\mathrm{eV}/c$,
and macrocharge in coulombs. Restrict the selected electron group to
`status` equal to 1. These live records must describe one lab snapshot
(common time) or one screen (common longitudinal position). Discarded rows
have no role in the charge, clock origin or sampling distribution.

Let $M=m_e c^2$ and $\mathbf u=c\mathbf p$. Both $M$ and the components
of $\mathbf u$ are in eV, so the momentum numbers already have the required
scale. The four-momentum invariant and velocity relation in
[PDG Kinematics, §49.1](https://pdg.lbl.gov/2025/reviews/rpp2025-rev-kinematics.pdf)
give $E^2-\|\mathbf u\|^2=M^2$ and $\boldsymbol\beta=\mathbf u/E$.
Taking the positive root and factoring the difference of squares gives

$$
E=\sqrt{M^2+\|\mathbf u\|^2},\qquad
K=E-M=\frac{\|\mathbf u\|^2}{E+M},\qquad
\hat{\mathbf d}_{\rm lab}=\frac{\mathbf u}{\|\mathbf u\|}.
$$

The ratio avoids cancellation at low momentum, where $K$ approaches
$\|\mathbf p\|^2/(2m_e)$. Divide the energy in eV by $10^3$ for transport
in keV. The velocity components retain their signs, with speed
$\beta=\|\boldsymbol\beta\|<1$. Zero momentum has no injection direction.

## Joint sampling and current

A positive live macrocharge magnitude $w_i$ represents $w_i/e$ electrons,
where $e>0$ is the elementary charge. Thus for a nonempty live set $L$,

$$
W=\sum_{i\in L}w_i,\qquad Q_{\rm electrons}=-W,\qquad
P_i=\frac{w_i/e}{W/e}=\frac{w_i}{W}.
$$

Draw one row per primary with replacement. For any joint observable $A$ of
position, direction, energy and time, the expected score per primary is
$\sum_{i\in L}P_i A_i$. A second weight factor would bias this mean. Equal
weights give uniform draws. Multiplying every weight by the same positive
factor preserves the probabilities. It scales the source current magnitude
$I=fW$ in amperes at repetition frequency $f$ in Hz, while an independently
specified current stays fixed.

## Signed flight and clocks

Use the [GDF entrance convention](gpt-gdf-injection.md). Subtract the lab
origin $\mathbf o=(0,0,z_{\rm origin})$ and rotate into the sample frame
with the inverse of the sample-to-lab rotation $R$. Keeping lengths in metres,

$$
\mathbf r_i=R^{\mathsf{T}}(\mathbf x_i-\mathbf o),\qquad
\hat{\mathbf d}_i=R^{\mathsf{T}}\hat{\mathbf d}_{{\rm lab},i}.
$$

For forward incidence $d_{iz}>0$, solve $r_{iz}+s_i d_{iz}=0$ for the
signed distance along the straight field-free ray. The entrance position
and the clock offset relative to the earliest live time $t_*=\min_{i\in L}t_i$
are expressed in angstroms, with $a=10^{10}$ angstroms per metre.

$$
s_i=-\frac{r_{iz}}{d_{iz}},\qquad
\mathbf r_{i,\rm ent}=a(\mathbf r_i+s_i\hat{\mathbf d}_i),\qquad
\ell_i=a\left[c(t_i-t_*)+\frac{s_i}{\beta_i}\right].
$$

A snapshot leaves just the flight term. A screen at the untilted entrance
leaves just the relative crossing times. Back-extrapolating a downstream row
subtracts the flight time. Taking an absolute distance would give the
wrong sign for both the clock and any transverse displacement.
A ray parallel to the face has no unique intersection.

## Independent numerical check

Take two live electron macroparticles at $(0,0,-48)\,\mu\mathrm{m}$
relative to an untilted entrance, crossing at 0 and 1 ps with weights
1 and 3 pC.
Include a 100 pC lost row at $-1\,\mathrm{ps}$. The live draws have
probabilities $1/4$ and $3/4$, and at 2 MHz the average current magnitude
is $8\,\mu\mathrm{A}$. Use the
[2022 CODATA constants](https://physics.nist.gov/cuu/pdf/wall_2022.pdf)
$M=510998.95069\,\mathrm{eV}$ and $c=299792458\,\mathrm{m/s}$.

- For $\mathbf u_1/M=(0.45,0,0.60)$ the energy ratio is $E_1/M=1.25$,
  so $K_1=127.7497376725\,\mathrm{keV}$ and
  $\boldsymbol\beta_1=(0.36,0,0.48)$. The ray travels $60\,\mu\mathrm{m}$
  to $x=36\,\mu\mathrm{m}$, with $\ell_1=10^6$ angstroms.
- For $\mathbf u_2/M=(0,0,4/3)$ the speed is $0.8c$. Its axial flight adds
  $60\,\mu\mathrm{m}$ to the light travel distance for 1 ps, giving
  $\ell_2=3597924.58$ angstroms at $x=0$.

## Source-to-code comparison

- `_live_columns` selects live electrons before testing time and position.
  `openpmd_source` rejects an empty live set, nonpositive live weights or
  energies, and live records with neither common time nor common position
  along the lab $z$ axis. If both are common, the snapshot choice removes
  the same zero time difference as the screen calculation.
- `p2` is $\|\mathbf u\|^2$ in $\mathrm{eV}^2$. The implementation converts
  the SI rest energy to eV, uses the rationalized kinetic energy in keV,
  and stores $\mathbf u/E$ and $w_i/W$. `OpenPMDSource.records` assigns
  signed charge $-W$. `Beam._from_openpmd_data` uses $10^{12}W$ in pC for
  `source_charge`. The conversion in `_pulse_current_na` divides pC times
  Hz by $10^3$ to give nA.
- `ParticleBeam.sample` multiplies row vectors on the right by $R$,
  equivalent to the column-vector equations above. It requires
  $d_{iz}>10^{-6}$ for every live ray to exclude grazing and backward
  incidence. One index selects all columns. `imported_entry` supplies
  no energy override, preserving individual energies and the screen clock.
  The time reference includes every live row even if a draw misses the
  earliest one.

With 16 draws and seed 2200, `Beam.from_particle_group` through the CPU
entrance helper yielded both predicted rows. The sampled transverse
positions were 360000 and 0 angstroms, with clocks 1000000.0000022 and
3597924.5800007 angstroms respectively. Moving the screen to
$+48\,\mu\mathrm{m}$ in the sampler reversed the first displacement and
clock. The live charge was $-4\,\mathrm{pC}$, the probabilities were
$(0.25,0.75)$, and the pulse parameters gave 8000 nA. Selecting
`pyrite_current` with 2.5 pC gave 5000 nA with the same sampled states.

The first kinetic energy was $127.74973767215\,\mathrm{keV}$. Computing
$M$ from the SI mass gives $510998.9506917531\,\mathrm{eV}$, a relative
difference of $3.4\times10^{-12}$ from the rounded reference. This accounts
for the energy and clock differences, well within the CODATA relative
standard uncertainty of $3.1\times10^{-10}$. At
$p=10^{-3}\,\mathrm{eV}/c$ the converter retained a positive
$9.78475590455\times10^{-16}\,\mathrm{keV}$, consistent with the
nonrelativistic limit.

**Verdict.** Units, limits, signs and normalization agree. This rederivation
covers decoded electron records through local incoherent CPU entrance
sampling. It does not test HDF5 decoding, device transport or radiation
yields.
