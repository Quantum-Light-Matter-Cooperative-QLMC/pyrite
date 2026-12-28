# Configure and run a campaign in the terminal

Use `pyrite tui` to choose a saved profile, change a sweep or its instruments,
and review a local run. **Saving and running are separate actions.** Browsing
and editing need no simulation or data download.

Every [PyRITE install](getting-started.md#install-pyrite-on-cpu) includes the
editor. From a development checkout, use
`pixi run --locked pyrite tui quickstart`.

<!-- verify: skip (interactive terminal session) -->
```bash
pyrite tui quickstart
```

Use a terminal with interactive input, output and error streams. On SSH,
allocate a terminal. At narrow widths the summary moves below the list.
Set `NO_COLOR=1` or use `pyrite --color never tui` for monochrome display.
For scripts, follow the [CLI configuration recipe](configuration-cookbook.md).

## Save a two-energy HOPG scan

1. With `quickstart` highlighted, press **Enter** to inspect its saved TOML,
   then **Esc** to return. Press **C** to clone it and type a new name such
   as `hopg_pair`. The clone keeps the beam and detector. As in
   `pyrite profile create --from`, it omits per-material overrides.
2. Press **F2** to inspect the beam and detector. **Tab** moves forward and
   **Shift+Tab** moves back. Press **Enter** to open a choice, type to
   find a name or use the arrows, then press **Enter** to choose it.
   Keep `example`, `reference` and the single checked material `hopg`.
   **Space** toggles a material. Selecting all catalog materials also
   includes future additions.
3. Press **F3** and enter `30 keV,40 keV` for energy. Keep the other axes.
   A bare number uses the unit on its label. For a list or a
   `start:stop:step` range, give every number a unit or use bare numbers
   throughout. A named target overrides thickness and both tilt angles for
   the material it names. Check the resolved grid before launching.
   See [physical quantities](physical-quantities.md).
4. Press **F4** to inspect sampling. Keep the inherited policy for this
   example. To set fixed counts instead, select **Fixed counts** and enter
   positive integers for CXR and bremsstrahlung. An adaptive target relative
   standard error is a fraction, so `0.05` means 5%.
5. Press **Ctrl+R** to validate. Press **F1** for the full text of any error.
   Check the destination and scroll through the
   summary and TOML diff with **Page Down**. **Esc** returns to the form with
   your changes intact. Press **Esc** again to discard them, or return to
   review and press **Ctrl+S** to save.

The bundled catalog is read-only. By default, new objects go to your user
catalog. Press **I** from the profiles list to inspect the catalog, writable
location, machine defaults and output workspace. Choosing a profile here
leaves `profile.current` unchanged. An explicit complete catalog such as
`pyrite --catalog ./lab-catalog tui` is edited in place. The command-line
catalog takes precedence over `PYRITE_CATALOG` and `catalog.path`.
If a file or the writable layer changes while you edit, cancel the draft,
press **Ctrl+L** to reload and reapply your changes.

## Choose a different instrument

From the profiles list, **B** opens beams and **D** opens detectors.
Press **C** to copy an existing object, **N** to create one or **E** to edit
a writable entry. Changing a shared entry affects every profile that names it.
For a private change, save a copy first, return with **Esc**, then edit your
profile and select the new name under **F2**.

- For a scalar detector, supply observation angle and full polar acceptance
  in degrees and solid angle in steradians. A run requires all three.
- For a planar detector, supply the distance, for example `40 cm`.
  Enter pixel counts as rows then columns, such as `48 64`. Pitch is in
  Y then X order, for example `55 um,65 um`. Review the equivalent
  `pyrite detector` commands below the diff.
- The beam form edits common analytic parameters. Structured source settings
  survive other edits. Use `pyrite beam` for particle-file sources and
  `pyrite profile detector` to add, remove or migrate detector IDs.

## Review and launch

[Fetch reference data](getting-started.md#fetch-reference-data) before running.
Highlight a **saved** profile and press **R**. Choose all profile materials
or one member. Leave workers blank for automatic selection or enter `0` for
serial execution. The optional time budget is in minutes.

Trajectory capture and detectors with a counting acquisition require fixed
history counts. For [trajectory capture](../reference/trajectory-workflows.md),
start from `trajectory_demo` or set fixed counts with **F4**. Enter a new
trajectory directory to enable compact capture for new transports. These
files can use substantial storage.

Press **Ctrl+R**. Check each material's grid and sampling policy, which can
differ from the profile defaults. Check the instruments, backend request,
checkpoint directory and equivalent command. The grid count per
detector sums energy × thickness × polar × azimuth combinations across the
chosen materials. Different history counts and cached results can change
the work required. **Esc** backs out.
**Ctrl+G** confirms the run, closes the editor and gives the terminal to the
ordinary foreground runner. It can reuse compatible checkpoints and cache
entries. The default workspace may relocate legacy outputs into
`pyrite-output/`. A budget pause returns exit status `75`. Repeat the reviewed
command in the same environment to resume. **Ctrl+C** interrupts.
The runner uses the same [live dashboard and keyboard controls](performance-profile-analysis.md#interpret-progress-and-phase-summaries)
as `pyrite run`. To choose a Dask execution profile, use the
[cluster guide](running-on-a-cluster.md#preview-then-run) with the saved profile.

## Other starting points

Without a profile argument, the editor highlights `PYRITE_PROFILE`, then
`profile.current`, then `quickstart` when available. **N** starts a profile
from the larger standard sweep. Review its membership before launching.
**?** or **F1** opens keyboard help. **Q** quits from the profiles list.

This prototype supports ordinary local campaigns. Use the
[run command](../repo-design/cli/cli-reference-run.md) for special execution
modes and photon-aperture profiles, the
[cluster guide](running-on-a-cluster.md) for remote submission, and
[the configuration notebook](configuration-notebook.md) for interactive
plots and more detailed scene controls. The
[campaign reference](../reference/campaign-configuration.md) describes the
saved settings.
