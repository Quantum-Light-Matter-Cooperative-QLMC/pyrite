# Configuration, materials, and execution

```{index} ! configuration
```

Find profile precedence, accepted configuration fields, catalog contracts, and
execution configuration here. For concise task recipes use the
[How-to Guides](../../guides/index.md). For sampling uncertainty and convergence,
see [Numerical and statistical methods](../../physics/numerical-methods/index.md).

```{toctree}
:maxdepth: 1

../campaign-configuration
../configuration-app
../../repo-design/profile-settings
../../repo-design/configuration-resolution
../catalogs-and-workspaces
../material-authoring
../cluster-execution
../optimization-studies
```

## Execution and reproducibility

These contracts cover backend and transport-core selection, resource admission,
precision, and random streams. They document supported runtime behavior; kernel
implementation history and benchmarks belong in
[Development](../../development/index.md).

```{toctree}
:maxdepth: 1

../../computation/execution-and-acceleration
../../computation/memory-and-scheduling
../../computation/precision-and-tolerances
../../computation/random-streams
```
