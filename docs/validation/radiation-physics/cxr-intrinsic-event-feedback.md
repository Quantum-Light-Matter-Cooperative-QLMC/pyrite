# `cxr-intrinsic-event-feedback`

Fresh-context independent verification for issue #2079. The
[derivation](#independent-derivation) was written from the ledger row, the
docstrings and the upstream rows `brem-lattice-coherent-fraction` and
`bremslib-radiative-partition`, before the function bodies, tests and research
note were read.

## Independent derivation

### Energy of one emission

For a static crystal the target takes momentum $\hbar\mathbf g$ (plus any
momentum from the finite flight) and a kinetic energy that vanishes with its
mass. The electron therefore loses the photon energy, $E_i-E_f=\hbar\omega$.
Later absorption of the photon acts on the medium, not on this electron. If
$K=K_{\rm esc}+K_{\rm abs}$ is the intrinsic photon energy, the electron
residual depends on $K$ alone.

### Overlap with the atomic table

In first Born order the radiated amplitude is linear in the static potential.
For atoms with Debye–Waller displacements, the squared density
splits as

$$
\frac{\langle\lvert\rho(\mathbf q)\rvert^2\rangle}{\mathcal V}
=n_{\rm at}\big(1-e^{-2W}\big)+e^{-2W}\frac{\lvert\rho^0(\mathbf q)\rvert^2}{\mathcal V}.
$$

An isolated-atom table corresponds to $n_{\rm at}$ alone. Averaged over
orientation, the second term equals $n_{\rm at}e^{-2W}$ in the continuum limit. The
table therefore already contains the mean CBS energy $Q_{\rm share}$ of the
selected reflections. An explicit CBS channel keeps the first term and
replaces the second. The radiative debit becomes
$Q_{\rm rad}-Q_{\rm share}+K_{\rm CBS}$.

A table for one static screened atom has no term from the dynamic
polarization of the target electrons. PXR scales with
$\chi_{\mathbf g}$ and its interference with $\chi_{\mathbf g}U_{\mathbf g}$, so
neither is in $Q_{\rm share}$ and there is nothing to subtract for them. With
the combined amplitude,

$$
\boxed{\;
E_0=E_{\rm res}+Q_{\rm coll}+(Q_{\rm rad}-Q_{\rm share})+K_{\rm esc}+K_{\rm abs}\;}
$$

Keeping the full $Q_{\rm rad}$ lowers $E_{\rm res}$ by exactly $Q_{\rm share}$.

Conditions on this balance:

- It holds for expectations. A sampled $Q_{\rm rad}$ can be smaller than a mean
  $Q_{\rm share}$ in one history. An implementation must remove the share
  from the emission rates or moments, not from a sampled loss.
- $Q_{\rm share}$ and $K$ must cover the same reflections, photon energies and
  full solid angle. A reflection below a cutoff stays in the table.
- The replacement is correct to Born order. The orientation mean is the part
  inside the table, so $K_{\rm CBS}\ne Q_{\rm share}$ for one orientation.

### Interference bound

For complex vector amplitudes and a nonnegative weight, Cauchy–Schwarz gives

$$
\Big\lvert K_{\rm tot}-K_{\rm PXR}-K_{\rm CBS}\Big\rvert
\le2\sqrt{K_{\rm PXR}K_{\rm CBS}},
\qquad
K_{\rm tot}\le\big(\sqrt{K_{\rm PXR}}+\sqrt{K_{\rm CBS}}\big)^2\le2(K_{\rm PXR}+K_{\rm CBS}).
$$

All three energies must use the same rows, reflections, energies and
directions.

### Multiplicity

The field of a prescribed current is a coherent state. Its photon count is
Poisson with mean $\bar N$, so $P(n\ge2)=\bar N^2/2+O(\bar N^3)$. A population of
different tracks has a mixture of Poisson laws, and $\langle\bar N^2\rangle\ge\langle\bar N\rangle^2$.
Recoil after the first photon breaks the prescribed-current premise at second order.

### Electron final state

On resonance, $\mathbf p_f=\mathbf p_i-\hbar\mathbf k-\hbar\mathbf g$ and
$E_f=E_i-\hbar\omega$ agree. Off resonance they do not: the difference in
longitudinal momentum goes to whatever ends the flight. For one straight
crossing of a planar slab, energy and in-plane momentum still fix the
first-order final state. For a flight ended by a collision, the photon amplitude
alone does not fix it, because the collision partner shares the momentum. The
final state is then undetermined in a trajectory model.

## Filters

- **Units.** Every term is an energy. Pass.
- **Limits.** Zero couplings give $K=Q_{\rm share}=0$ and the present coupled
  transport. The residual is the same for an escaped and an absorbed photon. Pass.
- **Signs.** Removing the share raises the residual, and adding CXR lowers it. Pass.

## Comparison with the code

| Term | Code | Result |
| --- | --- | --- |
| Balance | `energy_ledger` | matches. `residual + deposited + radiated` equals the incident energy |
| Share removed from emission only | `runner/emission.py` passes `layer_emission_tables` to the scorers. Coupled transport reads `_case_bremslib_tables` | matches |
| Full loss in transport | `build_radiative_partition` integrates the full table into soft and hard moments | matches, for the coupled mode only |
| Share content | `brem-lattice-coherent-fraction`: CBS only, Debye–Waller weighted, scored reflections, electrons above 5 keV | matches |
| No polarization radiation in BremsLib | [source comparison](brem-source-comparison.md): the atom is a static charge distribution | matches |
| No PXR in collision stopping | SBETHE `stp.dat` is collision stopping of a homogeneous medium, with no $\varepsilon_{\mathbf g\mathbf g'}$ | matches |

`radiative_model="uncoupled"` debits collision loss only. The benchmark rows use
that mode, so none of their radiative loss was debited. The 0.72 eV is a
tabulated integral along the rows. The overlap argument applies to the default
coupled mode.

## Benchmark numbers

The check was rerun, and the printed output agrees with the research-note
tables. Four derived values needed separate checks.

| Quantity | Stated | Found |
| --- | ---: | ---: |
| Collision loss per primary | 2772 eV | 2785 eV debited on the rows |
| Cauchy–Schwarz bound at 20 keV | 9.5e-5 eV/Å | 9.37e-5 eV/Å |
| Absorption / (Rayleigh + Compton) at (002) | at least 2800 | 2794 |
| Two-photon probability | at most 1.0e-10 | 1.07e-10 with the spread between primaries |

The collision integral uses `E_keV`, which is the start energy of each row.
With `E_repr_keV` the same integral gives 2779 eV, and the energies stored in the rows
fall by 2785 eV on average. The ratio of CXR to collision loss stays at
$5.0\times10^{-6}$.

That ratio covers (00l) only. The bound for all reflections is
$9.4\times10^{-5}/0.258=3.6\times10^{-4}$ of the collision stopping. Its PXR input is
a truncated, single-orientation value. The steps from 4 to 8 to 12 Å$^{-1}$ are
$4.3\times10^{-7}$ and $2.4\times10^{-7}$ eV/Å, so PXR is still
growing at the last cutoff. Doubling it raises the bound to $1.0\times10^{-4}$ eV/Å.

## Verdict

`rederived` for the balance, the double-debit term and the decision to keep
feedback disabled, under the conditions above. The collision number in the
ledger row needs the correction to 2785 eV. The balance must be read as one for
expectations, or for a $Q_{\rm rad}$ realized from tables with the share removed.
