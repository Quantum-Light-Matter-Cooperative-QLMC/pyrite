# Persistence and storage

`pyrite.storage` owns supported checkpoint, observation and worker-artifact
persistence operations. Scientific outputs belong to
[`pyrite.results`](results.md), while measurement requests belong to
[`pyrite.observations`](observations.md).

Consult [result/storage contracts](../../repo-design/result-storage-contracts.md)
for artifact identities and format guarantees, and
[trajectory workflows](../trajectory-workflows.md) for persisted captures.

[Distributed worker artifacts](../distributed-artifacts.md) specify publication,
integrity checks and coordinator-owned checkpoint integration.

## Component checkpoints

Resolve checkpoint locations and inspect or load persisted components.

Run `pyrite run trajectory_demo -m hopg` to create a single-case checkpoint.
The `done ->` line shows the checkpoint directory, whose final path segment is
the dataset stem. Copy that whole segment, including the profile name and hash,
and use it in Python from the same workspace:

```python
from pyrite.results import records
from pyrite.storage import load_checkpoint

stem = "hopg@trajectory_demo-c9ad7f0145be"
first_record = next(iter(records(load_checkpoint(stem))))
print(first_record["case"]["E0_keV"])
```

If you ran with `--checkpoint-dir DIR`, pass the same parent directory as
`checkpoint_dir=DIR` to {py:func}`pyrite.storage.load_checkpoint`.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.storage.checkpoint_manifest
   pyrite.storage.checkpoint_path_for
   pyrite.storage.default_checkpoint_dir
   pyrite.storage.load_checkpoint
```

## Saved trajectories

Save a {py:class}`pyrite.transport.Trajectories` as the trajectory artifact
`pyrite run --trajectories` writes, and reopen either kind for
{py:func}`pyrite.score_spectra`. See
[simulate once, score many times](../trajectory-workflows.md#simulate-once-score-many-times).

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.storage.save_trajectories
   pyrite.storage.load_trajectories
```

## Stored observations

Persist measurement observations separately from simulation results.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.storage.ObservationStore
   pyrite.storage.ObservationStoreError
   pyrite.storage.StoredObservation
   pyrite.storage.default_observation_root
   pyrite.storage.observation_from_result
```

## Advanced worker artifacts

Publish and verify immutable worker artifacts and load directional reductions.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.storage.ArtifactIntegrityError
   pyrite.storage.CaseArtifactRef
   pyrite.storage.CaseArtifactStore
   pyrite.storage.DirectionalArtifactRef
   pyrite.storage.directional_content_key
   pyrite.storage.load_directional_result
```
