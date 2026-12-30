# Reference

Browse the {ref}`alphabetical index <genindex>` for commands, tutorial topics and API objects.

## Interfaces

- **[Python API](python-api/index.md)** — look up a
  [simulation entry point](python-api/core.md), [beam](python-api/beams.md),
  [target](python-api/geometry.md) or [detector](python-api/detectors.md).
- **[Command-line interface](cli/index.md)** — find
  [commands and flags](../repo-design/cli/cli-reference.md),
  [output formats](../repo-design/cli/cli-output.md) and
  [deprecated commands](../repo-design/cli/cli-deprecations.md).

## Inputs and outputs

- **[Configuration, materials and execution](configuration/index.md)** —
  check [profile fields and units](../repo-design/profile-settings.md),
  [which setting wins](../repo-design/configuration-resolution.md),
  [catalogs and workspaces](catalogs-and-workspaces.md) or
  [execution settings](configuration/index.md#execution-and-reproducibility).
- **[Results, storage and applications](results/index.md)** —
  inspect [checkpoint contents](results-and-apps.md),
  [result objects](python-api/results.md) or
  [trajectory files](trajectory-workflows.md).

## Versions and citations

```{index} ! citing PyRITE, ! citation, ! release notes
```

Check your installation with `pyrite --version`. Use
[stable](https://pyrite.readthedocs.io/en/stable/) for the current release
and [latest](https://pyrite.readthedocs.io/en/latest/) for development on
`main`. For changes between versions, read the
[release notes](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/releases).
For a paper, [cite the version you ran](../project-readme.md#citing-pyrite).

## Scientific sources

Use the [bibliography](../references.md) to find a publication and the
[validation ledger](../validation/physics-validation-ledger.md) to see
which claim it supports. For explanations, see the
[physical models](../physics/index.md). For procedures, see the
[how-to guides](../guides/index.md).

```{toctree}
:hidden:

python-api/index
cli/index
configuration/index
results/index
../references
```
