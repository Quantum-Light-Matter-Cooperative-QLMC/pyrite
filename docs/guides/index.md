# How-to Guides

```{index} ! how to guides
```

Already have a goal? [Run a scene in Python](../reference/python-scene-recipes.md#run-one-scene-in-memory),
[edit a campaign](configuration-cookbook.md) or [open saved results](working-with-results.md).
If a command fails, start with [troubleshooting](troubleshooting.md).

## Choose a workflow

- **[Configure a campaign](campaigns.md).** Use the [terminal editor](configuration-terminal.md)
  or [configuration app](configuration-notebook.md), resolve missing tables
  or optimize a design.
- **[Prepare inputs](inputs.md).** [Add a material](adding-materials.md),
  [import a beam](gpt-gdf-beams.md) or use physical units in a script.
- **[Analyze results and model detectors](results-and-detectors.md).**
  [Inspect trajectories](saved-trajectories.md), plot the directional source,
  add filters or [predict pixel counts](detector-observations.md).
- **[Run and tune simulations](execution.md).** [Submit a cluster job](running-on-a-cluster.md),
  investigate slow runs or limit memory.
- **[Use specialist models](specialist-workflows.md).** Work with channeling,
  transition radiation, Cherenkov observations or bunch diagnostics.

## Other starting points

To learn from a worked example, use [Getting Started](getting-started.md)
or the [Interactive Tutorials](../notebooks/index.md). Look up signatures,
command options and file formats in [Reference](../reference/index.md).
For assumptions and limits, see [Physical Models](../physics/index.md)
and [Physics Validation](../validation/index.md).

```{toctree}
:hidden:

Python scene recipes <../reference/python-scene-recipes>
campaigns
inputs
results-and-detectors
execution
specialist-workflows
troubleshooting
```
