"""Inspect the installed backend and native CPU capabilities."""

from importlib.metadata import PackageNotFoundError, version

import click

from ... import __version__, _native_cpu
from ..._util.env import env_value
from ...console.config import resolve


def _ferrite_version() -> str:
    if _native_cpu._BUNDLE_VERSION.is_file():
        return _native_cpu._BUNDLE_VERSION.read_text(encoding="utf-8").strip() + " (bundled)"
    try:
        return version("pyrite-ferrite")
    except PackageNotFoundError:
        return "not installed"


def _report_route(label, setting, loader, *, cpu, fallback=None):
    default = "prefer" if fallback else "off"
    override = env_value(setting)
    mode = f"default {default}" if override is None else f"{setting}={override!r}"
    failed = False
    if not cpu:
        status = "CPU route unavailable on the selected backend"
    else:
        try:
            native = loader()
        except RuntimeError as exc:
            status = str(exc)
            failed = True
        else:
            if native is not None:
                status = "eligible for supported workloads"
            elif override is None and fallback:
                status = f"{fallback}; wheel or capability unavailable"
            else:
                status = "disabled"
    click.echo(f"{label} ({mode}): {status}")
    return failed


def _report_parallel_gather(wheel, *, cpu) -> bool:
    setting = "PYRITE_FERRITE_CXR_RAYON"
    override = env_value(setting)
    mode = "default off" if override is None else f"{setting}={override!r}"
    active = cpu and override == "1" and env_value("PYRITE_FERRITE_CXR") == "1"
    available = _native_cpu._has_kernels(wheel, ("line_gather_parallel",))
    status = "binding available" if available else "binding unavailable"
    if active and wheel is not None:
        try:
            _native_cpu.require_parallel_cxr_gather(wheel)
        except RuntimeError as exc:
            click.echo(f"Parallel CXR gather ({mode}): {exc}")
            return True
        status = "eligible for supported FP64 CXR workloads"
    click.echo(f"Parallel CXR gather ({mode}): {status}. Requires eligible FP64 CXR interpolation.")
    return False


@click.command()
def command() -> None:
    """Report backend and Ferrite kernel availability before running a workload.

    Exit 1 if backend selection fails or a reported CPU kernel is forced but
    unavailable. Optional fallback is a successful diagnostic. Requires no
    reference tables or simulation.
    """
    backend_config = resolve("backend.default")
    click.echo(f"PyRITE: {__version__}")
    click.echo(f"pyrite-ferrite: {_ferrite_version()}")
    click.echo(f"Backend request: {backend_config.value} ({backend_config.source})")
    try:
        from ..._backend import BACKEND
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Selected backend: {BACKEND.name}")
    if BACKEND.fallback_reason:
        click.echo(f"Backend fallback: {BACKEND.fallback_reason}")

    try:
        wheel = _native_cpu.load_native_cpu(force=True)
    except RuntimeError as exc:
        wheel = None
        click.echo(f"Ferrite: {exc.__cause__ or exc}")
        if exc.__cause__ is not None:
            click.echo(
                "Install or repair the matching 'pyrite-mc[ferrite]' extra to enable Ferrite."
            )
    else:
        assert wheel is not None
        click.echo(f"Ferrite: loadable (native ABI {wheel.abi_version()})")

    click.echo(f"Expected native ABI: {_native_cpu._NATIVE_ABI}")
    cpu = BACKEND.name == "cpu"
    failures = [
        _report_route(
            "Philox",
            "PYRITE_FERRITE_RNG",
            _native_cpu.load_philox_cpu,
            cpu=cpu,
            fallback="using NumPy/Numba when CPU Philox is needed",
        ),
        _report_route("Counter streams", "PYRITE_FERRITE_RNG", _native_cpu.load_rng_cpu, cpu=cpu),
        _report_route("CXR interpolation", "PYRITE_FERRITE_CXR", _native_cpu.load_cxr_cpu, cpu=cpu),
        _report_route(
            "CXR near/far bin means",
            "PYRITE_FERRITE_BIN_MEAN",
            _native_cpu.load_bin_mean_cpu,
            cpu=cpu,
            fallback="using Numba for host near/far bin means",
        ),
    ]
    failures.append(_report_parallel_gather(wheel, cpu=cpu))
    click.echo("Eligibility is evaluated per workload. This command executes no kernels.")
    if any(failures):
        raise click.ClickException(
            "A forced Ferrite route is unavailable. Check the wheel or clear the override."
        )
