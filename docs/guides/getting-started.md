# Getting started

```{index} ! installation, ! usage, ! HOPG
```

Run one CPU simulation of highly oriented pyrolytic graphite (HOPG) and
find its saved spectrum. You need Python **3.13 or newer** and an internet
connection for setup. No GPU is required.

For a Python script, [run one scene in memory](../reference/python-scene-recipes.md#run-one-scene-in-memory).
For other hardware, see [Ferrite](#add-ferrite-cpu-acceleration) or
[GPU support and other extras](#add-gpu-support-or-other-extras).

(install-and-fetch-reference-data)=

## Install PyRITE on CPU

Choose **uv** for a standalone command or **pip** to use the same installation
for commands, Python scripts and notebooks. Both examples include the optional
analysis viewer. For the CLI alone, replace `pyrite-mc[apps]` with `pyrite-mc`.

::::{tab-set}
:sync-group: installer

:::{tab-item} uv
:sync: uv
:selected:

With [uv](https://docs.astral.sh/uv/) installed, run

<!-- verify: skip (external installer; creates a user environment) -->
```bash
uv tool install "pyrite-mc[apps]"
```

If the shell cannot find `pyrite`, run `uv tool update-shell` and open a
new terminal. The tool has its own Python environment. Choose the pip tab
if you also need `import pyrite` in your project.

:::

:::{tab-item} pip
:sync: pip

In an active Python environment, run only the last command. To start a new
environment in bash or zsh, run all three.

<!-- verify: skip (external installer; creates a user environment) -->
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "pyrite-mc[apps]"
```

In Windows PowerShell, replace the activation line with
`.\.venv\Scripts\Activate.ps1`.

:::
::::

## Fetch reference data

```{index} ! reference tables
```

```bash
pyrite --version
pyrite tables fetch
pyrite tables verify
```

The first fetch downloads pinned reference data. Later runs reuse verified
files across projects. `pyrite tables verify` checks the required inputs
and reports missing or damaged files. If it fails, follow the reported fix
or see [missing tables](troubleshooting.md#missing-reference-tables).
For offline installation, use [local archives](../repo-design/cli/cli-reference-tables.md#pyrite-tables-fetch).

## Run the quickstart profile

Create a **results** directory and preview the profile before you run it.
Keep this terminal open to inspect the output.

::::{tab-set}
:sync-group: shell

:::{tab-item} bash or zsh
:sync: posix
:selected:

```bash
mkdir -p pyrite-demo
cd pyrite-demo
export PYRITE_HOME="$PWD"
pyrite profile show quickstart
PYRITE_MC_BACKEND=cpu pyrite run quickstart
```

:::

:::{tab-item} PowerShell
:sync: powershell

```powershell
New-Item -ItemType Directory -Force pyrite-demo
Set-Location pyrite-demo
$env:PYRITE_HOME = $PWD.Path
pyrite profile show quickstart
$env:PYRITE_MC_BACKEND = "cpu"
pyrite run quickstart
```

:::
::::

The profile sends **30 keV** electrons through **2 µm** (20,000 Å) of HOPG
at **45°** tilt, with a scalar detector at **90°** to the beam. It estimates
[crystal lines](../physics/radiation-physics/coherent-radiation.md),
characteristic radiation and bremsstrahlung with adaptive sampling.
The first run can take longer while PyRITE compiles CPU kernels.

`PYRITE_HOME` selects the output workspace. The shared input directory is
separate (`PYRITE_DATA_DIR`). To check either location, run `pyrite config paths`.
See [catalogs and workspaces](../reference/catalogs-and-workspaces.md#files-pyrite-writes)
for the defaults.

## Locate and inspect the result

```bash
pyrite checkpoint list
```

Look for **quickstart** in the profile column and **1** in the records column.
This is the inventory from a completed CPU run.

```{literalinclude} ../examples/data/getting_started.txt
:language: text
```

The full name in the **CHECKPOINT** column identifies the dataset under `pyrite-output/checkpoints/`. The suffix
and size can vary with inputs and software. Repeating the same command
resumes a compatible run. If the list is empty,
[check the output location](troubleshooting.md#analysis-cannot-find-output).

With `apps` installed, open the viewer.

```bash
pyrite app analysis launch hopg
```

In **Checkpoint**, select the entry for **quickstart**. Open **Spectra**
and compare the line and continuum components before applying detector
response. To see a sample figure or plot your saved data in Python, follow
[Working with results](working-with-results.md#plot-one-saved-case).

The {download}`captured run metadata <../examples/data/getting_started.json>`
and {download}`capture script <../examples/getting_started.py>` document the
example. A completed run confirms the workflow. Before quantitative use,
check [model limits](../physics/capabilities.md) and
[validation status](../validation/status-summary.md).

## Continue with Python

The CLI saves a checkpoint. Use the [Python loader](../reference/python-api/storage.md#component-checkpoints)
to reopen it. For a new in-memory calculation, follow
[Your first X-ray spectrum](../notebooks/fundamentals/01-first-spectrum.ipynb).
That notebook uses a different target thickness and geometry.

(install-completion-optional)=
(backend-setup-optional)=

## Choose the next workflow

- [Edit the quickstart in a terminal](configuration-terminal.md) with `pyrite tui quickstart`.
- [Configure a campaign](configuration-cookbook.md) to change inputs or save a profile.
- [Follow the simulation stages](../physics/how-pyrite-works.md) from beam to detector.
- [Install shell completion](../repo-design/cli/cli-reference-config.md#pyrite-config-completion-install)
  or [choose a compute backend](../repo-design/cli/cli-reference-config.md#pyrite-config-setup).
- [Run on a cluster](running-on-a-cluster.md) for larger sweeps and GPU jobs.

## Add Ferrite CPU acceleration

The `ferrite` extra installs a prebuilt native CPU extension for supported
workloads. The wheel targets are standard CPython 3.13 and 3.14 on glibc
Linux x86-64 (glibc 2.28+) and Windows x86-64. macOS arm64 wheels ship
separately. On Apple silicon, use plain `pyrite-mc` with Python and Numba
until the pinned release includes a `macosx_11_0_arm64` wheel.

To install or upgrade in a Python environment, run

<!-- verify: skip (external installer; optional native CPU wheel) -->
```bash
python -m pip install --upgrade --only-binary=pyrite-ferrite "pyrite-mc[ferrite]"
pyrite doctor
```

For an isolated CLI, run `uv tool install --upgrade --no-build-package pyrite-ferrite "pyrite-mc[ferrite]"`.
Use `pyrite-mc[apps,ferrite]` to keep the analysis app. Run `pyrite doctor` from
the environment or isolated CLI you plan to use. It shows the installed
versions, ABI, selected backend, CPU kernel overrides, and fallback reasons.
An eligible kernel runs only when the workload meets its dispatch conditions.

If the installer reports that a matching Ferrite wheel is unavailable, install
`pyrite-mc` (or `pyrite-mc[apps]`) in that environment. PyRITE can use NumPy and
Numba without Ferrite. If a wheel is present but cannot load, upgrade via the
extra to align versions. To opt out of native Philox for a run, set
`PYRITE_FERRITE_RNG=0`. Set `PYRITE_FERRITE_BIN_MEAN=0` to use Numba for
host near/far CXR bin means. Leave experimental `PYRITE_FERRITE_*` overrides unset
to use their defaults. To remove Ferrite from a regular Python environment,
run `python -m pip uninstall pyrite-ferrite`. For an isolated CLI, reinstall
using the same command and extras with `ferrite` omitted and `--force` added.

## Add GPU support or other extras

```{index} ! GPU
```

For an NVIDIA GPU with a compatible driver, install the `nvidia` extra into
the same environment. Include `apps` to keep the analysis viewer.

::::{tab-set}
:sync-group: installer

:::{tab-item} uv
:sync: uv
:selected:

<!-- verify: skip (external installer; optional GPU dependencies) -->
```bash
uv tool install "pyrite-mc[nvidia,apps]"
```

:::

:::{tab-item} pip
:sync: pip

<!-- verify: skip (external installer; optional GPU dependencies) -->
```bash
python -m pip install "pyrite-mc[nvidia,apps]"
```

:::
::::

Combine extras with commas in one set of brackets, for example
`"pyrite-mc[nvidia,apps,optimization]"`. Choose only one of `amd` and
`nvidia` per environment because they install different builds of CuPy.

| Extra | Adds |
| --- | --- |
| `plots` | Python plotting and figure export. |
| `apps` | Interactive marimo apps and everything in `plots`. |
| `ferrite` | [Native CPU acceleration](#add-ferrite-cpu-acceleration) on supported systems. |
| `nvidia` | NVIDIA CUDA acceleration with CuPy and a compatible driver. |
| `amd` | [ROCm acceleration](../computation/execution-and-acceleration.md#rocm) with CuPy built from source using `CUPY_INSTALL_USE_HIP=1`. |
| `intel` | [SYCL spectrum calculations](../computation/execution-and-acceleration.md#backend-resolution) on devices with native `float64` support. |
| `dask` | Experimental Dask distributed execution. |
| `optimization` | Optuna parameter studies and batch/chunk tuning. |
| `openpmd` | [BeamPhysics electron bunches](../reference/python-api/beams.md#openpmd-beams) from Python or HDF5. |

GPU extras install the backend dependencies. See
[backend setup](../repo-design/cli/cli-reference-config.md#pyrite-config-setup)
to select a device. The quickstart above selects CPU. If you used PowerShell, run
`Remove-Item Env:PYRITE_MC_BACKEND` in that shell before selecting a GPU.
