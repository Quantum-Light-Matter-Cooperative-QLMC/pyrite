"""Load the optional CPU extension for explicit native qualification."""

from importlib import import_module
from types import ModuleType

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
