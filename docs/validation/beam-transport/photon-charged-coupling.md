# Photon-born electron coupling

Validation ID: `photon-charged-coupling`. Verdict: **rederived**, restricted to
the bounded CPU stack reference. Snapshot: `5d418b562bd85fa7132e02257ce1c93648012846`.
The verifier did not implement this claim. The equations below were derived
from the ledger, signatures/docstrings and primary sources before reading
implementation bodies. Existing implementer research notes were not used.

## Sources and scope

[PENELOPE-2024](https://www.oecd-nea.org/upload/docs/application/pdf/2025-07/nea_mbdav_r_2024_1_penelope-2024_2025-07-10_15-48-34_125.pdf),
Chapter 7, especially §7.1 p.283, describes secondary-stack energy removal
when a secondary track starts. Section 1.4 explicitly omits secondary
production and is not the correct stack citation. Component transport laws
remain the separate `shell-secondary-transport`, `bremslib-radiative-partition`
and `photon-history-queue` claims.

The intended operation launches photon-born electrons in an existing charged
soft/hard cascade and returns its hard radiation to photon transport. Positions
are sample-frame Å; energies at this boundary are eV; charged transport uses
keV. Statistical weights are dimensionless and unchanged for descendants.
The charged stage assumes a contiguous stack starting at zero and matching
sample coordinates. Filter-box electrons deposit locally; positrons remain
pending in this electron-only stage. Charged clocks start at zero. Later
charged-generation stream addresses retain the existing batch dependence.

## Independent derivation

Let a launch have kinetic energy $T$, charged escape $X$, local deposition
$D$, reserved binding $B$ and emitted hard photons $k_j$. Energy conservation
requires

$$
T=X+D+B+\sum_j k_j.
$$

The deposited term includes inherited soft radiative loss and untransported
charged kinetic energy. This claim does not turn continuous soft loss into
new photon rows. With photon cutoff $E_c$, emitted energy partitions as

$$
\sum_j k_j=\sum_{k_j\leq E_c}k_j+\sum_{k_j>E_c}k_j.
$$

The first sum becomes local deposited radiation; the second becomes the next
photon round's incident energy. Launched kinetic energy and returned photon
energy are internal transfers. Substituting each stage balance into the
preceding photon balance cancels these internal transfers. For original
history $h$ this gives

$$
E_{0,h}^{(w)}=\sum_r P_{h,r}^{(w)}
+\sum_a w_a(X_a+D_a+B_a+L_a+S_a+V_a+U_a).
$$

Here $P$ contains photon-terminal terms, including unreleased pair rest
energy; $L$ is unlaunched local electron energy, $S$ is subcutoff returned
radiation, $V$ is pending positron kinetic energy and $U$ is capped unresolved
launch kinetic energy. These are mutually exclusive terminal accounts.
Weights multiply energy exactly once. Neither daughter count nor queue order
introduces a normalization factor. Scheduling may change random realizations;
the physical means are preserved provided the underlying streams and
transition laws remain valid.

Units pass: each term is weighted eV, and the explicit eV/keV conversion is
$10^3$. Signs pass: every terminal energy is added to the right-hand side;
binding remains reserved. Limits pass: no launch ends at round zero; a zero
round cap records launch kinetic energy as unresolved; a stage with no returned
photons ends after its charged stage; cutoff equality belongs to local energy.

## Comparison with the snapshot

`CascadeChargedStage.__call__` constructs explicit `LaunchState` positions,
directions and energies, converts eV to keV, and returns the per-history
escaped/deposited/binding/radiated split in eV. `transport_secondary_cascade`
and `_with_launch` replace beam sampling only for explicit generation-zero
launches; `launch=None` retains the original path.

`_hard_photons` exports every positive hard-radiative event at its row endpoint,
with its root launch owner and emission ordinal. `_book_stage` deposits
subcutoff photons and returns harder photons with their parent's weight,
history and root source kind. Daughter stream keys are derived from the
charged key and emission ordinal; `_root_keys` rejects duplicate source
addresses. `stage_seed` separates coupling rounds. `_split_charged` and the
round cap implement the terminal accounts above. `coupled_ledger_residual_eV`
subtracts the complete terminal sum from original incident energy.

No divergent factor, sign or unit was found. The original §1.4 stack citation
needs the Chapter 7 correction above; this is a provenance correction, not a
different energy equation.

## Evidence and limits

Focused coupling, feedback and Scene-handoff modules: 50 passed, one explicitly
slow test skipped, in 10.47 s. The separately selected slow
`test_cascade_stage_closes_per_row_and_returns_its_radiation` passed in 9.48 s
(8.24 s test call). Its eight Si launches span 0.3–1.5 MeV, with per-launch
closure and returned-radiation equality at relative tolerance $10^{-12}$.
The coupled 2 MeV Si test also passed. These tests support the source-to-code
comparison; their internal bookkeeping is not an external shower oracle.

This verdict certifies the stated energy substitution and handoff conventions.
It does not certify generalized charged geometry, external full-track spectra,
GPU parity or production support. Human sign-off remains separate.

## Nonradiative shell handoff in prepared CPU assemblies

The internal `AssemblyShellStage` uses the
[shell visit cascade](shell-visit-flight.md) in the same prepared geometry
as the photon queue. Every charged birth in that queue comes from a
material interaction. An electron emitted outward at a face can immediately
escape. Requiring a positive outgoing chord to launch it would incorrectly
book its kinetic energy as a local deposit.

For each launched electron, convert kinetic energy from eV to keV and
retain the photon daughter's key, position in Å, direction and clock if
present. Use the same threshold for the queue, electron cutoff and shell
daughter launch. Summing over descendants cancels the kinetic energy
transferred to each launched child. Thus a root with weight $w$ and
kinetic energy $T$ in eV contributes

$$
wT=1000w\sum_i (D_i+B_i+K_{\mathrm{escape},i}),
$$

where the three endpoint terms are in keV. The stage verifies each
unweighted balance. The queue applies the weight once to that root's
original history. There are no returned photons. Subthreshold electrons
remain local in the photon queue and positrons remain pending.

The seeded test uses 12 photons at 5 keV across a drilled aluminum plate
and either a reviewed aluminum tetrahedron or a
[sheared frame](shell-visit-flight.md#sheared-frame-backscatter). Each history has weights 0.5 and 1,
giving 7500 eV incident. Synthetic electron rates isolate the handoff.
The test checks the weighted residual at relative scale $10^{-12}$,
reverse batch order, zero-round truncation and device refusal. It does
not qualify radiative feedback or production material tables.

## Radiative feedback across a separated union

Both queues use the same [ordered components](photon-charged-reentry.md#separated-union-components).
Each component inherits its occurrence's material. Relabelling interactions
after the final round leaves all secondary energies and weights unchanged
(PENELOPE-2024 §7.1). For one component per occurrence the mapping is
the identity.

At seed 341, eight 1.5 MeV incident photons produced 30 initial and 11
returned-photon interactions in the independent silicon replay. The
maximum absolute ledger residual was below $1.8\times10^{-8}$ eV.
The regression compares the timed histories column by column against
separate placements after mapping both component indices to occurrence zero.

### Triangulated cuboid feedback

For a reviewed cuboid, [the exact local box reduction](photon-charged-reentry.md)
gives both queues the same oriented body. The rotated foil at seed 341
reproduces every charged, interaction, exit and ledger column of the
explicit boxes. The opt-in Scene conversion stores an ordinary box in the
manifest. The primary re-entry test checks its digest, visit index and
four-primary normalization after scoring. These checks use synthetic
radiation tables and establish accounting only.

### Internal joins inside one component

Independent review confirmed that the [filled ranges](general-csg-navigation.md#grid-cost-for-feedback)
each have one material owner and distinct navigation indices.
A birth in the overlap of the original leaves therefore launches
one charged particle. The timed silicon regression at seed 341
builds the downstream 200 mm body from two 100 mm pieces meeting
at a face or two 110 mm pieces overlapping by 20 mm. After mapping
indices, both reproduce the explicit two-body ledger, interactions,
charged rows and exits exactly.

### Restored foil

For a plug $B$ contained in foil $A$, $(A\setminus B)\cup B=A$.
The [common rigid placement](photon-charged-reentry.md#common-rigid-placement)
preserves this equality. The inner faces cause no handoff, so the
secondary stack has exactly the same energy terms as for the intact
foil. Independent review confirmed this limit for a tilted silicon
foil 0.01 mm thick with a 0.5 mm by 1 mm plug. Eight 300 keV histories
at seed 341 reproduced every ledger, interaction, charged and exit
column of the explicit box run. The absolute energy residual was
at most $10^{-7}$ eV per history.
