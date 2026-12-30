(configuration-cookbook)=
# Configure and inspect a campaign

Clone a bundled campaign, attach a narrower beam, and inspect a two-energy HOPG
scan before computing. This Linux shell exercise uses an installed `pyrite`;
it needs no reference tables, downloads, or simulation.

For an editable Python parameter study, start with
[Parameter sweeps](../notebooks/designing/08-parameter-sweeps.ipynb). Use this
recipe when the scan needs a reusable named CLI profile; the
[campaign reference](../reference/campaign-configuration.md) owns its settings.
For interactive editing, see [Configure and run a campaign in the terminal](configuration-terminal.md).

(select-defaults-for-this-machine)=
(choose-an-output-home)=
(create-and-inspect-a-campaign)=
(reuse-a-named-beam)=
(change-one-material-safely)=
(derive-missing-photon-grids)=
(diagnose-precedence)=
## Create and inspect

Run the block in a subshell with `sh`, or download
{download}`configuration_cookbook.sh <../examples/configuration_cookbook.sh>`.
It isolates configuration, catalog edits and workspace in a temporary directory,
then removes the exercise on exit. Your existing defaults stay intact.

```{literalinclude} ../examples/configuration_cookbook.sh
:language: bash
```

Actual captured command output:

```{literalinclude} ../examples/data/configuration_cookbook.txt
:language: text
```

The scan keeps the demo's explicit `example`-derived beam, `reference` scalar
detector and adaptive sampling policy. It now selects 30 and 60 keV, with a
5 µm target (`50000` Å). SOURCE `profile` means a range comes from the profile;
`material` would identify a material-specific replacement (see the
[CLI output vocabulary](../repo-design/cli/cli-output.md)). Inspect effective
ranges after edits: those resolved inputs determine checkpoint identity.

## Keep a laboratory setup

For persistent work, create your own profile with the same commands outside
the disposable exercise. Bundled names are read-only; user objects go into
the user catalog layer. Clone a single-material profile when one target needs
different ranges. Set `workspace.root` to your desired output directory
with `pyrite config set workspace.root PATH`. A complete, separately versioned
catalog is useful when the whole laboratory configuration must travel together;
follow [catalog setup](../reference/catalogs-and-workspaces.md#copy-a-complete-catalog).

Before running `pyrite run lab-scan`, [fetch the reference tables](getting-started.md#fetch-reference-data).
PyRITE shares these inputs across workspaces. Changing `workspace.root`
changes where the results go. To relocate the inputs, set `PYRITE_DATA_DIR`
and [verify the shared data](../reference/catalogs-and-workspaces.md#input-tables-in-a-workspace).

Use [profile fields](../repo-design/profile-settings.md) for units and setters,
[campaign contracts](../reference/campaign-configuration.md) for sampling,
beams and detectors, and [configuration precedence](../repo-design/configuration-resolution.md)
to diagnose which value wins. [Catalogs and workspaces](../reference/catalogs-and-workspaces.md)
owns output directories, input tables and catalog selection.

## Compare HOPG mosaic grades

Clone the single-case `trajectory_demo` profile. Create
`targets/hopg-mosaic.toml` in the user catalog with the same HOPG slab geometry
as the demo and enable the target's mosaic spread.

```toml
kind = "slab"
material = "hopg"
thickness_ang = 20000.0
tilt_deg = 45.0
tilt_azim_deg = 180.0
mosaic = true
```

```sh
pyrite profile create hopg-grade --from trajectory_demo
pyrite target attach hopg-grade hopg-mosaic
pyrite material show hopg
pyrite profile numerics set hopg-grade --mosaic-route mc --mosaic-nodes 3

for grade in ZYA ZYB ZYH; do
  pyrite profile set hopg-grade --mosaic-grade "$grade"
  pyrite profile show hopg-grade
  pyrite run hopg-grade -m hopg --workers 0
done
```

Each run holds the crystal, geometry, transport, and detector fixed. The
catalog's nominal rocking-curve FWHMs are 0.4°, 0.8°, and 3.5°, respectively.
ZYB is the catalog default. The HAPG row is a separate measured-film reference.
Use `--mosaic-fwhm-deg` when you have your own measurement, or
`--mosaic-grade none` to restore the catalog default.

Use the dataset stems printed by the runs to read each checkpoint. Measure the
same peak on each record's `E_grid` and `spec` arrays to obtain the source
linewidth in eV. The demo's 100 histories and three mosaic nodes make this a
workflow check. For a quantitative comparison, check convergence with more
histories and mosaic nodes.
[Checkpoint loading](../reference/python-api/storage.md) ·
[Python comparison and linewidth measurement](../reference/python-scene-recipes.md#compare-hopg-mosaic-grades)
