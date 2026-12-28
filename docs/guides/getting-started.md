# Getting started

Install PyRITE, run one CPU simulation, and open its saved spectrum.
You need Python **3.13 or newer**. Choose [uv](https://docs.astral.sh/uv/)
(recommended) or pip below; both install into a virtual environment that also
supports Python and notebook use. If you already have an active environment,
run only the install command.

(install-and-fetch-reference-data)=

## Install PyRITE on CPU

The `apps` extra includes the analysis app used below. Install `pyrite-mc`
without extras if you only need the core library and CLI.

::::{tab-set}
:sync-group: installer

:::{tab-item} uv
:sync: uv
:selected:

<!-- verify: skip (external installer; creates a user environment) -->
```bash
uv tool install "pyrite-mc[apps]"
uv tool update-shell
```

:::

:::{tab-item} pip
:sync: pip

Use a Python 3.13+ interpreter:

<!-- verify: skip (external installer; creates a user environment) -->
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "pyrite-mc[apps]"
```

:::
::::

These activation commands are for bash/zsh on Linux or macOS. In Windows
PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

## Add Ferrite CPU acceleration

The `ferrite` extra installs a prebuilt native CPU extension for supported
workloads. The wheel targets are standard CPython 3.13 and 3.14 on glibc
Linux x86-64 (glibc 2.28+) and Windows x86-64. macOS arm64 wheels ship
separately. On Apple silicon, use plain `pyrite-mc` with Python and Numba
until the pinned release includes a `macosx_11_0_arm64` wheel.

In a Python environment, install or upgrade with:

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

For an NVIDIA GPU with a compatible driver, install the `nvidia` extra into
the same environment. The combined requirement keeps the analysis app:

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

Combine any extras with commas in the same brackets:

| Extra | Adds |
| --- | --- |
| `nvidia` | NVIDIA CUDA/CuPy acceleration; requires a compatible GPU and driver. |
| `apps` | Interactive Marimo apps, including the plotting dependencies. |
| `tui` | [Terminal editor and local runner](configuration-terminal.md) for campaign profiles. |
| `plots` | Python plotting and figure export without the full app stack. |
| `dask` | Experimental Dask distributed execution. |
| `optimization` | Optuna parameter studies and batch/chunk tuning. |
| `openpmd` | [BeamPhysics electron bunches](../reference/python-api/beams.md#openpmd-beams) from Python or HDF5. |
| `external-db` | Materials Project database access. |

For example, use `"pyrite-mc[nvidia,apps,optimization]"` with either installer.
GPU extras install dependencies; the quickstart below explicitly selects CPU.
Intel and ROCm remain untested; consult
[backend setup](../repo-design/cli/cli-reference-config.md#pyrite-config-setup)
for backend configuration and limitations.

## Fetch reference data

Keep the environment active, choose a workspace, and fetch PyRITE's pinned
cross-section and atomic reference data:

```bash
mkdir -p pyrite-demo
cd pyrite-demo
export PYRITE_HOME="$PWD"
pyrite --version
pyrite tables fetch
```

Keep this shell for the remaining commands. The fetch verifies the downloads
and installs them in the selected workspace. For offline archives or individual
datasets, see the [tables reference](../repo-design/cli/cli-reference-tables.md).

## Run the quickstart profile

```bash
pyrite profile show quickstart
PYRITE_MC_BACKEND=cpu pyrite run quickstart
```

This runs **30 keV electrons through 2 µm (20,000 Å) of HOPG at 45° tilt**,
with a scalar detector at **90°** to the beam. The profile scores incoherent
PXR/CBS, characteristic radiation and bremsstrahlung. It resolves a line-energy
grid automatically and uses adaptive sampling. Allow roughly a minute on CPU,
plus first-use compilation; the captured run below took 36 seconds.

## Locate and inspect the result

```bash
pyrite checkpoint list
```

Actual inventory from a completed CPU quickstart:

```{literalinclude} ../examples/data/getting_started.txt
:language: text
```

One record means the single profile case was saved. Its component files,
including `line.h5`, `brem.h5` and `characteristic.h5`, are beneath
`pyrite-output/checkpoints/<dataset>/` in your workspace. The dataset's identity
suffix can vary with resolved inputs and software. Repeating the run resumes
compatible saved cases. The {download}`captured output and run metadata <../examples/data/getting_started.json>`
and {download}`capture script <../examples/getting_started.py>` make this example
reviewable; the script reuses installed tables and isolates checkpoint writes.

Open the saved spectra:

```bash
pyrite app analysis launch hopg
```

Select the **quickstart** dataset in the app's **Checkpoint** picker, then use
**Spectra** to inspect the line and continuum components. The app reads saved
output without rerunning transport. This is simulated emission, not measured
data; display scaling and detector response affect the plotted observable.
[Working with results](working-with-results.md) explains the plots, units and
normalization.

## Continue with Python

For environment setup and a guided Python simulation, start with
[Your first spectrum](../notebooks/fundamentals/01-first-spectrum.ipynb).
The CLI quickstart writes a checkpoint. For an in-memory call from an existing
Python session, use the [one-scene recipe](../reference/python-scene-recipes.md#run-one-scene-in-memory).

(install-completion-optional)=
(backend-setup-optional)=

## Choose the next workflow

- [How PyRITE works](../physics/how-pyrite-works.md): simulation stages and observables.
- [Configure a campaign](configuration-cookbook.md): change inputs or the output home.
- [Completion](../repo-design/cli/cli-reference-config.md#pyrite-config-completion-install) and [backend setup](../repo-design/cli/cli-reference-config.md#pyrite-config-setup): optional machine setup. NVIDIA CUDA is supported; Intel and ROCm remain untested.
- [Running on a cluster](running-on-a-cluster.md): larger sweeps and GPU jobs.

A successful run demonstrates the workflow. Check the
[capabilities and limitations](../physics/capabilities.md) and
[validation status](../validation/status-summary.md) before quantitative use.
