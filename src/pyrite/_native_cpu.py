"""Load the optional CPU extension for qualified kernels and explicit pilots."""

from importlib import import_module
from pathlib import Path
from types import ModuleType

from ._util.env import env_value

# A platform wheel owns its private copy independently of a previous extra.
_BUNDLE_VERSION = Path(__file__).with_name("_pyrite_ferrite") / "VERSION"
_NATIVE_MODULE = "pyrite._pyrite_ferrite" if _BUNDLE_VERSION.is_file() else "_pyrite_ferrite"
_NATIVE_ABI = 1
_CXR_KERNELS = ("line_bracket", "line_gather")
_RNG_KERNELS = ("stream_keys", "daughter_keys", "keyed_uniforms")


def _has_kernels(native: ModuleType | None, names: tuple[str, ...]) -> bool:
    return all(callable(getattr(native, name, None)) for name in names)


def _has_philox(native: ModuleType | None) -> bool:
    return callable(getattr(native, "philox_flight", None)) and callable(
        getattr(getattr(native, "NumpyGenerator", None), "philox", None)
    )


def load_native_cpu(*, force: bool = False) -> ModuleType | None:
    """Return the required native module, or select Python by default."""
    return _import_native_cpu(required=True) if force else None


def _import_native_cpu(*, required: bool) -> ModuleType | None:
    """Probe the wheel and ABI, failing closed when native execution is forced."""
    try:
        native = import_module(_NATIVE_MODULE)
    except (ImportError, OSError) as exc:
        if not required:
            return None
        raise RuntimeError(
            "Forced native CPU execution requires a loadable pyrite-ferrite wheel."
        ) from exc

    abi_version = getattr(native, "abi_version", None)
    actual_abi = abi_version() if callable(abi_version) else None
    if actual_abi != _NATIVE_ABI:
        if not required:
            return None
        raise RuntimeError(
            f"Incompatible pyrite-ferrite wheel. Expected native CPU ABI {_NATIVE_ABI}, "
            f"found {actual_abi!r}. Install the matching pyrite-mc[ferrite] extra."
        )

    return native


def load_cxr_cpu() -> ModuleType | None:
    """Require the Ferrite CXR kernels when the CPU pilot is enabled."""
    if env_value("PYRITE_FERRITE_CXR") != "1":
        return None

    native = load_native_cpu(force=True)
    if not _has_kernels(native, _CXR_KERNELS):
        raise RuntimeError("PYRITE_FERRITE_CXR=1 requires a pyrite-ferrite wheel with CXR kernels.")
    return native


def load_bin_mean_cpu() -> ModuleType | None:
    """Prefer the tiled host reduction only on wheels that accept the worker budget."""
    mode = env_value("PYRITE_FERRITE_BIN_MEAN")
    if mode not in (None, "1"):
        return None
    native = _import_native_cpu(required=mode == "1")
    if callable(getattr(native, "spectrum_near_far_bins_parallel", None)):
        return native
    if mode == "1":
        raise RuntimeError(
            "PYRITE_FERRITE_BIN_MEAN=1 requires a wheel with spectrum_near_far_bins_parallel."
        )
    return None


def require_parallel_cxr_gather(native: ModuleType):
    """Return the Rayon gather binding for an eligible, explicitly enabled route."""
    gather = getattr(native, "line_gather_parallel", None)
    if not callable(gather):
        raise RuntimeError(
            "PYRITE_FERRITE_CXR_RAYON=1 requires a Ferrite wheel with parallel CXR gather."
        )
    return gather


def load_rng_cpu() -> ModuleType | None:
    """Require Ferrite's counter streams when explicitly enabled on CPU."""
    if env_value("PYRITE_FERRITE_RNG") != "1":
        return None

    from ._backend import BACKEND

    if BACKEND.name != "cpu":
        return None

    native = load_native_cpu(force=True)
    if not _has_kernels(native, _RNG_KERNELS):
        raise RuntimeError("PYRITE_FERRITE_RNG=1 requires a pyrite-ferrite wheel with RNG kernels.")
    return native


def load_philox_cpu() -> ModuleType | None:
    """Prefer compatible CPU Philox kernels unless disabled, or require them with 1."""
    mode = env_value("PYRITE_FERRITE_RNG")
    if mode not in (None, "1"):
        return None

    from ._backend import BACKEND

    if BACKEND.name != "cpu":
        return None

    native = _import_native_cpu(required=mode == "1")
    if _has_philox(native):
        return native
    if mode == "1":
        raise RuntimeError("PYRITE_FERRITE_RNG=1 requires a pyrite-ferrite wheel with Philox.")
    return None
