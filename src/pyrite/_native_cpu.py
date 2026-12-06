"""Load the optional CPU extension for explicit native qualification."""

from importlib import import_module
from types import ModuleType

from ._util.env import env_value

_NATIVE_MODULE = "_pyrite_ferrite"
_NATIVE_ABI = 1


def load_native_cpu(*, force: bool = False) -> ModuleType | None:
    """Return the required native module, or select Python by default."""
    if not force:
        return None

    try:
        native = import_module(_NATIVE_MODULE)
    except ImportError as exc:
        raise RuntimeError(
            "Forced native CPU execution requires a loadable pyrite-ferrite wheel."
        ) from exc

    abi_version = getattr(native, "abi_version", None)
    if not callable(abi_version) or abi_version() != _NATIVE_ABI:
        raise RuntimeError(
            f"Incompatible pyrite-ferrite wheel. Expected native CPU ABI {_NATIVE_ABI}."
        )

    return native


def load_cxr_cpu() -> ModuleType | None:
    """Require the Ferrite CXR kernels when the CPU pilot is enabled."""
    if env_value("PYRITE_FERRITE_CXR") != "1":
        return None

    native = load_native_cpu(force=True)
    if native is None or not all(
        callable(getattr(native, name, None)) for name in ("line_bracket", "line_gather")
    ):
        raise RuntimeError("PYRITE_FERRITE_CXR=1 requires a pyrite-ferrite wheel with CXR kernels.")
    return native


def load_rng_cpu() -> ModuleType | None:
    """Require Ferrite's counter streams when explicitly enabled on CPU."""
    if env_value("PYRITE_FERRITE_RNG") != "1":
        return None

    from ._backend import BACKEND

    if BACKEND.name != "cpu":
        return None

    native = load_native_cpu(force=True)
    if native is None or not all(
        callable(getattr(native, name, None))
        for name in ("stream_keys", "daughter_keys", "keyed_uniforms")
    ):
        raise RuntimeError("PYRITE_FERRITE_RNG=1 requires a pyrite-ferrite wheel with RNG kernels.")
    return native
