# Physics Validation

```{index} ! validation, ! validation status
```

Use the [status summary](status-summary.md) to check current coverage,
discrepancies and human sign-off. Find the relevant model in the
[domain inventories](domain-inventories.md). Each entry links to a claim
in the [validation ledger](physics-validation-ledger.md).

## Trace a claim

Suppose you want to know how PyRITE checked the crystal susceptibility
used in parametric X-ray radiation (PXR).

1. Find the susceptibility in the [PXR amplitude](../physics/radiation-physics/coherent-radiation.md#amplitudes).
   Identify the quantity and the assumptions in the calculation.
2. Open the [`pxr-amplitude` ledger entry](ledger-core-coherent-physics.md#pxr-amplitude).
   Match the claim to its implementation, source equation and recorded checks.
3. Read the [independent derivation](radiation-physics/pxr-amplitude.md).
   Find the lithium fluoride (200) check at 3,890 eV. Compare its
   reflection, photon energy and assumptions with your own.
4. Check the [status definitions](methodology.md#status-lifecycle).
   For example, `rederived` means an independent derivation agrees with the
   implementation. The check covers the susceptibility. Predicting a
   detector count also depends on transport, acceptance and response.

## Find other evidence

The summary reports **automated verdicts** and **ledger status** separately.
A missing automated verdict means the summary has no recorded run for that
claim. Check the ledger for derivations, tests and known discrepancies.

The [evidence index](evidence-index.md) collects derivations, analytic
checks, external calculations and experimental comparisons. For a specific
cross-code study, read the [PyRITE–Geant4 comparison](geant4-comparison.md).
Check the materials, energy range, observable and uncertainty before
applying an agreement figure to another setup.

Published records use placeholders for operator paths and machine names.
They retain numerical results, scientific settings and source revisions.
Digests refer to the original inputs, before redaction.

```{toctree}
:hidden:

status-summary
geant4-comparison
methodology
domain-inventories
evidence-index
physics-validation-ledger
```

```{toctree}
:hidden:

check-records/channeling_overflow_runs/initial/README
check-records/planar_fiber_runs/README
```
