# Configure a campaign

Use a named profile when you need to rerun a set of cases or resume a
checkpoint. To build a scene directly in a script, use the
[Python recipes](../reference/python-scene-recipes.md).

## Choose an editor

The configuration guide shows the commands you can repeat in a script.
For an interactive session, the terminal editor ships with the base
installation. The browser editor needs the `apps` extra.

```{toctree}
:maxdepth: 1

Configure and inspect a profile with the CLI <configuration-cookbook>
Edit and run in the terminal <configuration-terminal>
Edit in the configuration app <configuration-notebook>
```

## Before a sweep

[Check the required data](troubleshooting.md#missing-reference-tables)
before changing a physics model. To compare designs, choose the physical
quantity to optimize and keep the computational budget comparable.
[Tuning CUDA settings](batch-chunk-tuning.md) is a separate task.

```{toctree}
:maxdepth: 1

Choose how to handle missing physics tables <physics-fallbacks>
Optimize tilt and thickness (experimental) <optimization-studies>
```
