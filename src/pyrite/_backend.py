"""Portable array-backend selection for every device-dispatching kernel.

Selection is controlled by ``PYRITE_MC_BACKEND=auto|gpu|cpu|cuda|rocm|sycl``.
Automatic selection probes CUDA/ROCm CuPy, then Intel SYCL through dpnp, and
finally NumPy. The gpu request requires an accelerator. Explicit accelerator
requests fail instead of changing device.

This sits at the package root rather than under ``montecarlo`` because the
physics core dispatches on it too: ``materials.attenuation`` returns absorption
on the same device as its input. Nothing here is Monte Carlo specific, and
keeping it below the domain packages is what lets ``materials`` stay out of the
``montecarlo`` import cycle. Importing this module runs the accelerator probe,
so callers that must stay cheap at import time reach for it inside the function
that needs a device.
"""

import logging
import os
import warnings
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np

from ._compute import AUTO_GPU, BACKEND_REQUESTS
from ._device_access import require_device_access
from ._util.env import env_value

logger = logging.getLogger(__name__)


class BackendError(RuntimeError):
    """Base error for backend selection and execution."""


class BackendUnavailableError(BackendError):
    """Requested accelerator backend is unavailable or incompatible."""


class BackendResourceError(BackendError):
    """Resolved backend cannot safely admit the requested work."""


@dataclass(frozen=True)
class DeviceInfo:
    """Stable device identity and capabilities used by runtime planning."""

    backend: str
    vendor: str
    name: str
    total_memory_bytes: int | None
    supports_fp64: bool


class ArrayBackend:
    """Small adapter contract consumed by device spectrum kernels."""

    name = "cpu"
    vendor = "numpy"
    xp: Any = np
    array_type: type[Any] = np.ndarray
    oom_exceptions: tuple[type[BaseException], ...] = ()

    def __init__(self, device: DeviceInfo, *, fallback_reason: str | None = None):
        self.device = device
        self.fallback_reason = fallback_reason

    def to_cpu(self, value: Any) -> np.ndarray:
        return np.asarray(value)

    def memory_limit_bytes(self) -> int | None:
        """The device pool's byte cap (0: none), or None without a device pool."""
        return None

    def set_memory_limit_bytes(self, size: int) -> None:
        return None

    def device_bytes_outside_pool(self) -> int | None:
        """Device memory in use beyond the pool's reservation, or None without a device pool."""
        return None

    def is_array(self, value: Any) -> bool:
        return isinstance(value, self.array_type)

    def is_oom_error(self, error: BaseException) -> bool:
        """Return whether *error* is an allocation failure for this backend."""
        return isinstance(error, self.oom_exceptions)

    def synchronize(self) -> None:
        return None

    def set_memory_limit(self, fraction: float) -> None:
        return None

    def release_memory(self) -> None:
        return None

    def allocator_stats(self) -> dict[str, float | None]:
        return {"used_mib": None, "reserved_mib": None, "peak_mib": None}


class NumPyBackend(ArrayBackend):
    def __init__(self, *, fallback_reason: str | None = None):
        super().__init__(
            DeviceInfo(
                backend="cpu",
                vendor="numpy",
                name="host CPU",
                total_memory_bytes=None,
                supports_fp64=True,
            ),
            fallback_reason=fallback_reason,
        )


def _configure_cuda_pch(module: ModuleType) -> None:
    """Enable native NVRTC PCH on CUDA 12.8+, preserving explicit overrides.

    Called only after selecting a usable CuPy device. A missing NVRTC library
    or an older/ROCm installation keeps its existing compilation policy.
    """
    if "CUPY_NVRTC_USE_PCH" in os.environ or module.cuda.runtime.is_hip:
        return
    try:
        version = module.cuda.nvrtc.getVersion()
    except Exception:  # noqa: BLE001 - optional optimization must not disable the backend
        logger.debug("NVRTC PCH version probe unavailable", exc_info=True)
        return
    if version >= (12, 8):
        # CuPy 14 captures this flag when its compiler module imports, before
        # device selection. Keep that native flag in sync with our late default.
        compiler = getattr(module.cuda, "compiler", None)
        if compiler is not None and hasattr(compiler, "_use_pch"):
            compiler._use_pch = True
            os.environ.setdefault("CUPY_NVRTC_USE_PCH", "1")


class CuPyBackend(ArrayBackend):
    """CuPy adapter for either CUDA or a ROCm/HIP build."""

    def __init__(self, module: ModuleType, *, expected: str | None = None):
        require_device_access("initialize a CuPy device")
        self.cp = module
        is_hip = bool(getattr(module.cuda.runtime, "is_hip", False))
        self.name = "rocm" if is_hip else "cuda"
        self.vendor = "amd" if is_hip else "nvidia"
        if expected is not None and self.name != expected:
            raise BackendUnavailableError(
                f"PYRITE_MC_BACKEND={expected} requested, but installed CuPy targets {self.name}; "
                f"install pyrite-mc[{('amd' if expected == 'rocm' else 'nvidia')}] "
                "in a clean environment"
            )
        if module.cuda.runtime.getDeviceCount() < 1:
            raise BackendUnavailableError(f"no usable {self.name} device")
        props = module.cuda.runtime.getDeviceProperties(0)
        raw_name = props.get("name", f"{self.name} device")
        if isinstance(raw_name, bytes):
            raw_name = raw_name.decode(errors="replace")
        total = int(module.cuda.runtime.memGetInfo()[1])
        super().__init__(
            DeviceInfo(
                backend=self.name,
                vendor=self.vendor,
                name=str(raw_name),
                total_memory_bytes=total,
                supports_fp64=True,
            )
        )
        self.xp = module
        self.array_type = module.ndarray
        self.oom_exceptions = (module.cuda.memory.OutOfMemoryError,)
        self._runtime_memory_status = getattr(module.cuda.runtime, "errorMemoryAllocation", 2)
        self._peak_bytes = 0
        _configure_cuda_pch(module)
        if (
            os.environ.get("PYRITE_PACK_PREFIX")
            or os.environ.get("PYRITE_GPU_KERNEL_BUNDLE")
            or (is_hip and os.environ.get("PYRITE_ROCM_KERNEL_BUNDLE"))
        ):
            from ._gpu_kernel_bundle import install_bundle

            install_bundle(module, props)

    def to_cpu(self, value: Any) -> np.ndarray:
        if self.is_array(value):
            require_device_access("download a device array")
            return self.cp.asnumpy(value)
        return np.asarray(value)

    def is_oom_error(self, error: BaseException) -> bool:
        """Recognize pool OOMs and delayed CUDA/HIP allocation failures.

        CuPy normally raises ``cuda.memory.OutOfMemoryError`` while allocating
        an array. Device work is asynchronous, however, so an allocation
        failure inside an already-launched operation can first surface at a
        later stream synchronization as ``CUDARuntimeError``. Only the runtime
        memory-allocation status/message is promoted to a retryable OOM; other
        CUDA runtime failures remain hard errors.
        """
        if super().is_oom_error(error):
            return True
        error_type = type(error)
        runtime_error = error_type.__name__ in {"CUDARuntimeError", "HIPRuntimeError"} and (
            error_type.__module__.startswith("cupy")
            or error_type is getattr(self.cp.cuda.runtime, "CUDARuntimeError", None)
        )
        if not runtime_error:
            return False
        if getattr(error, "status", None) == self._runtime_memory_status:
            return True
        message = str(error).lower().replace("_", "")
        return "errormemoryallocation" in message or "out of memory" in message

    def synchronize(self) -> None:
        require_device_access("synchronize the GPU stream")
        self.cp.cuda.get_current_stream().synchronize()

    def set_memory_limit(self, fraction: float) -> None:
        require_device_access("change the GPU pool limit")
        if fraction > 0:
            self.cp.get_default_memory_pool().set_limit(fraction=fraction)

    def release_memory(self) -> None:
        require_device_access("release the GPU pool")
        self.cp.get_default_memory_pool().free_all_blocks()

    def memory_limit_bytes(self) -> int | None:
        require_device_access("query the GPU pool limit")
        return int(self.cp.get_default_memory_pool().get_limit())

    def set_memory_limit_bytes(self, size: int) -> None:
        require_device_access("change the GPU pool limit")
        self.cp.get_default_memory_pool().set_limit(size=int(size))

    def device_bytes_outside_pool(self) -> int | None:
        require_device_access("query device memory")
        free, total = self.cp.cuda.runtime.memGetInfo()
        return max(0, int(total - free) - int(self.cp.get_default_memory_pool().total_bytes()))

    def allocator_stats(self) -> dict[str, float | None]:
        require_device_access("query the GPU allocator")
        pool = self.cp.get_default_memory_pool()
        used = int(pool.used_bytes())
        reserved = int(pool.total_bytes())
        self._peak_bytes = max(self._peak_bytes, reserved)
        return {
            "used_mib": used / (1 << 20),
            "reserved_mib": reserved / (1 << 20),
            "peak_mib": self._peak_bytes / (1 << 20),
        }


class _SyclNamespace:
    """dpnp namespace wrapper pinning array creation to one SYCL queue."""

    _CREATORS = frozenset(
        {
            "array",
            "arange",
            "asarray",
            "empty",
            "empty_like",
            "eye",
            "full",
            "full_like",
            "linspace",
            "logspace",
            "ones",
            "ones_like",
            "zeros",
            "zeros_like",
        }
    )

    def __init__(self, module: ModuleType, queue: Any):
        self._module = module
        self._queue = queue

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._module, name)
        if name not in self._CREATORS:
            return value

        def create(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("sycl_queue", self._queue)
            return value(*args, **kwargs)

        return create


class SyclBackend(ArrayBackend):
    """Intel dpnp/dpctl adapter with queue-pinned device allocations."""

    name = "sycl"
    vendor = "intel"

    def __init__(self, dpnp: ModuleType, dpctl: ModuleType):
        selector = env_value("PYRITE_MC_SYCL_DEVICE")
        try:
            if selector:
                devices = [dpctl.SyclDevice(selector)]
            else:
                devices = [
                    device
                    for device in dpctl.get_devices(device_type="gpu")
                    if str(device.backend).endswith("level_zero")
                ]
                if not devices:
                    devices = list(dpctl.get_devices(device_type="gpu"))
            if not devices:
                raise BackendUnavailableError("no usable SYCL GPU")
            # Prefer compute units before reported memory: integrated adapters
            # report host RAM as global memory, while the Arc reports real VRAM.
            device = max(
                devices,
                key=lambda item: (
                    int(getattr(item, "max_compute_units", 0)),
                    int(getattr(item, "global_mem_size", 0)),
                    str(item),
                ),
            )
            queue = dpctl.SyclQueue(device)
        except BackendUnavailableError:
            raise
        except Exception as error:
            raise BackendUnavailableError(f"cannot create SYCL GPU queue: {error}") from error
        supports_fp64 = bool(getattr(device, "has_aspect_fp64", False))
        super().__init__(
            DeviceInfo(
                backend="sycl",
                vendor="intel",
                name=str(getattr(device, "name", device)),
                total_memory_bytes=int(getattr(device, "global_mem_size", 0)) or None,
                supports_fp64=supports_fp64,
            )
        )
        self.dpnp = dpnp
        self.queue = queue
        self.xp = _SyclNamespace(dpnp, queue)
        self.array_type = dpnp.ndarray
        # dpctl/dpnp do not expose one stable portable allocation exception.
        self.oom_exceptions = (MemoryError,)

    def to_cpu(self, value: Any) -> np.ndarray:
        return self.dpnp.asnumpy(value) if self.is_array(value) else np.asarray(value)

    def synchronize(self) -> None:
        self.queue.wait()


def _load_cupy(expected: str | None = None) -> CuPyBackend:
    require_device_access("probe a CuPy device")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*CUDA path could not be detected.*")
            import cupy

        return CuPyBackend(cupy, expected=expected)
    except BackendUnavailableError:
        raise
    except Exception as error:
        raise BackendUnavailableError(f"CuPy {expected or 'GPU'} probe failed: {error}") from error


def _load_sycl() -> SyclBackend:
    require_device_access("probe a SYCL device")
    try:
        dpctl = import_module("dpctl")
        dpnp = import_module("dpnp")

        return SyclBackend(dpnp, dpctl)
    except BackendUnavailableError:
        raise
    except Exception as error:
        raise BackendUnavailableError(f"Intel SYCL probe failed: {error}") from error


def backend_request() -> str:
    """Return the configured intent using the standard environment precedence."""
    from .console.config import resolve

    return resolve("backend.default").value.strip().lower()


def select_backend(requested: str | None = None) -> ArrayBackend:
    """Resolve requested backend; ``auto`` alone may fall back to NumPy."""
    requested = backend_request() if requested is None else requested.strip().lower()
    if requested not in BACKEND_REQUESTS:
        raise BackendUnavailableError(
            f"PYRITE_MC_BACKEND must be one of {', '.join(BACKEND_REQUESTS)}; got {requested!r}"
        )
    if requested == "cpu":
        return NumPyBackend()
    if requested in ("cuda", "rocm"):
        backend = _load_cupy(requested)
    elif requested == "sycl":
        backend = _load_sycl()
    else:
        backend = None
        failures = []
        for loader in (_load_cupy, _load_sycl):
            try:
                backend = loader()
                break
            except BackendUnavailableError as error:
                failures.append(str(error))
                logger.debug("accelerator probe skipped: %s", error)
        if backend is None:
            reason = "; ".join(failures)
            if requested == AUTO_GPU:
                raise BackendUnavailableError(
                    f"PYRITE_MC_BACKEND=gpu requires a usable GPU: {reason}"
                )
            return NumPyBackend(fallback_reason="accelerator_unavailable: " + reason)
    # Device kernels still accumulate some sums in float64 even when REAL is
    # float32, so a device without native fp64 fails mid-run. Refuse it before
    # any kernel launch until those sites move off device (issue #224).
    if not backend.device.supports_fp64:
        if requested == "auto":
            logger.warning(
                "%s device %r lacks native fp64, which PyRITE device kernels require; "
                "using CPU NumPy",
                backend.name,
                backend.device.name,
            )
            return NumPyBackend(fallback_reason=f"unsupported_fp64: {backend.device.name}")
        raise BackendUnavailableError(
            f"PYRITE_MC_BACKEND={backend.name} device {backend.device.name!r} lacks fp64 "
            "(no native float64 support), which PyRITE device kernels require; "
            "select PYRITE_MC_BACKEND=cpu, or auto to fall back to CPU"
        )
    return backend


CUPY_BACKENDS = ("cuda", "rocm")
"""Backend names served by CuPy, whose ``cupyx.jit`` device kernels run unchanged on both."""


def select_cupy_backend() -> CuPyBackend:
    """Resolve the CuPy device for a path that explicitly requests ``"cuda"``.

    Device paths name their option ``"cuda"`` for history, but they are written
    against CuPy, and a ROCm/HIP build of CuPy compiles the same ``cupyx.jit``
    and ``RawKernel`` sources (#888). This admits either vendor and, like any
    explicit request, never falls back to NumPy.
    """

    return _load_cupy()


def exact_rawkernel_options(module: ModuleType) -> tuple[str, ...]:
    """C++17 with floating-point contraction off, spelled for the module's compiler.

    Exact kernels compare bitwise with their host references, so ``a * b + c``
    must not fuse into an FMA. NVRTC spells that ``--fmad=false``; hipRTC
    rejects that flag and takes clang's ``-ffp-contract=off`` (#888).
    """

    if getattr(module.cuda.runtime, "is_hip", False):
        return ("-std=c++17", "-ffp-contract=off")
    return ("--std=c++17", "--fmad=false")


def rawkernel_options(
    module: ModuleType, math: str | None = None, *, fast: tuple[str, ...] = ()
) -> tuple[str, ...]:
    """Compile options for a device kernel under a math mode (#1468).

    ``"reproducible"`` returns exactly :func:`exact_rawkernel_options`.
    ``"fast"`` permits FMA contraction (``--fmad=true`` / ``-ffp-contract=fast``)
    and appends the owner's validated ``fast`` flags (for example
    ``--use_fast_math`` or ``-ffast-math``). ``None`` reads
    :func:`pyrite._math_mode.active_math_mode`. A kernel builder that caches
    its module must key that cache on the mode; CuPy's own cache already
    separates option sets.
    """
    from ._math_mode import active_math_mode, validate_math_mode

    mode = active_math_mode() if math is None else validate_math_mode(math)
    if mode == "reproducible":
        return exact_rawkernel_options(module)
    if getattr(module.cuda.runtime, "is_hip", False):
        return ("-std=c++17", "-ffp-contract=fast", *fast)
    return ("--std=c++17", "--fmad=true", *fast)


BACKEND = select_backend()
xp = BACKEND.xp
cp: ModuleType | None = BACKEND.cp if isinstance(BACKEND, CuPyBackend) else None
_GPU = BACKEND.name != "cpu"
REAL = xp.float32 if (_GPU and env_value("PYRITE_FP64") != "1") else xp.float64


def _to_cpu(value: Any) -> np.ndarray:
    """Move an active-backend array to NumPy."""

    return BACKEND.to_cpu(value)


def is_device_array(value: Any) -> bool:
    """Return whether *value* belongs to the selected accelerator backend."""

    return _GPU and BACKEND.is_array(value)


def array_namespace(*values: Any) -> Any:
    """Array module that OWNS *values*, not the module-global one.

    ``xp`` names the SELECTED backend, which is the right namespace for a
    kernel fed by the staged device copy of a case. It is the wrong one for a
    namespace-neutral leaf helper -- pure gather/blend algebra with no device
    state -- called on host arrays while an accelerator is selected: CuPy's
    ufuncs reject NumPy operands rather than uploading them, so the helper
    would fail on data that never needed a device at all. Resolving the
    namespace from the operands keeps such a helper exact on either kind of
    input and performs no transfer in either direction; host arrays stay on the
    host and device arrays stay on the device.

    Mixed operands still resolve to the accelerator and still raise there. That
    is deliberate: a caller holding one host and one device array has an
    unstaged seam, and hiding it behind an implicit upload is what this returns
    a namespace to avoid.
    """

    return xp if any(is_device_array(value) for value in values) else np
