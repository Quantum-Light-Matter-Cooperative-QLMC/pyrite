"""Private CPU kernel-backend selector: Numba cores or the Rust transport core.

``PYRITE_KERNEL_BACKEND`` picks the implementation behind the CPU transport
dispatch points. It is orthogonal to the *kind* of core chosen by
:func:`.batching.resolve_transport_core` / ``PYRITE_MC_TRANSPORT_CORE``
(lockstep, per-electron, CUDA) and applies to CPU cores only; the CUDA paths
ignore it. The backend stays outside physical identity (ADR-0025): both
backends produce bit-identical output on the ported axes, as pinned by
``tests/montecarlo/transport/test_kernel_backend.py`` and
``test_native_transport_core_parity.py``.

Every CPU core specialization is ported: the plain, LUT, shell-inelastic and
LUT+shell cores (per-electron and lockstep), the coupled radiative cores (with
and without shell mode, per-electron and lockstep), the grooved cores
(per-electron and lockstep), and the cone-split and mixed-elastic per-electron
cores (each with inelastic and radiative on or off). The supported set lives
in the single table ``_NATIVE_CPU_CORES``: porting another axis adds one line.
"""

from functools import cache

from ..._util.env import env_value
from ..._util.kernel_backend import KERNEL_BACKENDS, kernel_backend

__all__ = ["KERNEL_BACKENDS", "kernel_backend", "native_cpu_core", "select_cpu_core"]

#: Axis key ``(grooved, per_electron, lut, inelastic, radiative, cone_split,
#: mixed)`` -> name of the ``pyrite._native`` function whose positional
#: signature and return value match the Numba core from
#: ``cores.make_cpu_transport_core`` for those axes. Extend one line per ported
#: specialization. The LUT cores take a ``lut_args`` argument instead of
#: ``mott``, the grooved cores a ``groove`` one, and the cone-split/mixed cores
#: a trailing ``split_args``/``mixed_args``, so their wrappers reproduce those
#: different signatures.
_NATIVE_CPU_CORES = {
    # Grooved (lockstep and per-electron; no LUT/inelastic/radiative/split/mixed).
    (True, False, False, False, False, False, False): "transport_core_lockstep_grooved",
    (True, True, False, False, False, False, False): "transport_core_per_electron_grooved",
    # Exact ungrooved plain, shell soft/hard inelastic, and coupled radiative
    # (each alone or combined), lockstep and per-electron.
    (False, False, False, False, False, False, False): "transport_core_lockstep",
    (False, True, False, False, False, False, False): "transport_core_per_electron",
    (False, False, False, True, False, False, False): "transport_core_lockstep",
    (False, True, False, True, False, False, False): "transport_core_per_electron",
    (False, False, False, False, True, False, False): "transport_core_lockstep",
    (False, True, False, False, True, False, False): "transport_core_per_electron",
    (False, False, False, True, True, False, False): "transport_core_lockstep",
    (False, True, False, True, True, False, False): "transport_core_per_electron",
    # LUT (with and without shell soft/hard inelastic), lockstep and per-electron.
    (False, False, True, False, False, False, False): "transport_core_lockstep_lut",
    (False, False, True, True, False, False, False): "transport_core_lockstep_lut",
    (False, True, True, False, False, False, False): "transport_core_per_electron_lut",
    (False, True, True, True, False, False, False): "transport_core_per_electron_lut",
    # Detector-cone splitting (per-electron, inelastic and radiative on or off).
    (False, True, False, False, False, True, False): "transport_core_per_electron_cone_split",
    (False, True, False, True, False, True, False): "transport_core_per_electron_cone_split",
    (False, True, False, False, True, True, False): "transport_core_per_electron_cone_split",
    (False, True, False, True, True, True, False): "transport_core_per_electron_cone_split",
    # Mixed elastic (per-electron, inelastic and radiative on or off).
    (False, True, False, False, False, False, True): "transport_core_per_electron_mixed",
    (False, True, False, True, False, False, True): "transport_core_per_electron_mixed",
    (False, True, False, False, True, False, True): "transport_core_per_electron_mixed",
    (False, True, False, True, True, False, True): "transport_core_per_electron_mixed",
}


def native_cpu_core(
    *,
    grooved=False,
    per_electron=False,
    lut=False,
    inelastic=False,
    radiative=False,
    cone_split=False,
    mixed=False,
):
    """The ``pyrite._native`` core for these axes, or ``None`` when unported.

    The returned callable has the exact signature and return value of the
    matching Numba core and forwards to ``pyrite._native`` with
    ``lazy_cutoff=True``. Per-electron cores also read
    ``PYRITE_NATIVE_THREADS`` at call time. The extension is imported lazily.
    """
    key = (
        bool(grooved),
        bool(per_electron),
        bool(lut),
        bool(inelastic),
        bool(radiative),
        bool(cone_split),
        bool(mixed),
    )
    return _native_core_for(key)


@cache
def _native_core_for(key):
    name = _NATIVE_CPU_CORES.get(key)
    if name is None:
        return None
    grooved, per_electron, lut, _inelastic, _radiative, cone_split, mixed = key

    def native(*args):
        from pyrite import _native

        binding = getattr(_native, name)
        if per_electron:
            return binding(*args, lazy_cutoff=True, threads=_native_threads())
        return binding(*args, lazy_cutoff=True)

    if grooved and per_electron:

        def core(
            run,
            control,
            geometry,
            groove,
            materials,
            mott,
            state,
            segments,
            pe_out,
            straggling,
        ):
            return native(
                run,
                control,
                geometry,
                groove,
                materials,
                mott,
                state,
                segments,
                pe_out,
                straggling,
            )

    elif grooved:

        def core(
            Ne,
            rng,
            control,
            geometry,
            groove,
            materials,
            mott,
            state,
            segments,
            straggling,
        ):
            return native(
                Ne,
                rng,
                control,
                geometry,
                groove,
                materials,
                mott,
                state,
                segments,
                straggling,
            )

    elif cone_split:

        def core(
            run,
            control,
            geometry,
            materials,
            mott,
            state,
            segments,
            pe_out,
            straggling,
            inelastic_args,
            radiative_args,
            split_args,
        ):
            return native(
                run,
                control,
                geometry,
                materials,
                mott,
                state,
                segments,
                pe_out,
                straggling,
                inelastic_args,
                radiative_args,
                split_args,
            )

    elif mixed:

        def core(
            run,
            control,
            geometry,
            materials,
            mott,
            state,
            segments,
            pe_out,
            straggling,
            inelastic_args,
            radiative_args,
            mixed_args,
        ):
            return native(
                run,
                control,
                geometry,
                materials,
                mott,
                state,
                segments,
                pe_out,
                straggling,
                inelastic_args,
                radiative_args,
                mixed_args,
            )

    elif lut and per_electron:

        def core(
            run,
            control,
            geometry,
            lut_args,
            materials,
            state,
            segments,
            pe_out,
            straggling,
            inelastic_args=(),
        ):
            return native(
                run,
                control,
                geometry,
                lut_args,
                materials,
                state,
                segments,
                pe_out,
                straggling,
                inelastic_args,
            )

    elif lut:

        def core(
            Ne,
            rng,
            control,
            geometry,
            lut_args,
            materials,
            state,
            segments,
            straggling,
            inelastic_args=(),
        ):
            return native(
                Ne,
                rng,
                control,
                geometry,
                lut_args,
                materials,
                state,
                segments,
                straggling,
                inelastic_args,
            )

    elif per_electron:

        def core(
            run,
            control,
            geometry,
            materials,
            mott,
            state,
            segments,
            pe_out,
            straggling,
            inelastic_args=(),
            radiative_args=None,
        ):
            return native(
                run,
                control,
                geometry,
                materials,
                mott,
                state,
                segments,
                pe_out,
                straggling,
                inelastic_args,
                radiative_args,
            )

    else:

        def core(
            Ne,
            rng,
            control,
            geometry,
            materials,
            mott,
            state,
            segments,
            straggling,
            inelastic_args=(),
            radiative_args=None,
        ):
            return native(
                Ne,
                rng,
                control,
                geometry,
                materials,
                mott,
                state,
                segments,
                straggling,
                inelastic_args,
                radiative_args,
            )

    return core


def _native_threads():
    """Read the opt-in thread count for Rust per-electron transport."""
    raw = env_value("PYRITE_NATIVE_THREADS", "1")
    message = f"PYRITE_NATIVE_THREADS must be a positive integer; got {raw!r}"
    try:
        threads = int(raw.strip() or "1")
    except ValueError as error:
        raise ValueError(message) from error
    if threads < 1:
        raise ValueError(message)
    return threads


def select_cpu_core(numba_core, **axes):
    """Pick the CPU core for ``axes`` under the current backend.

    Returns the ``pyrite._native`` core when :func:`kernel_backend` is
    ``"rust"`` and the Rust core implements those axes; otherwise the Numba
    core, unchanged (the same object). ``axes`` are the keyword axes of
    :func:`native_cpu_core`.
    """
    if kernel_backend() != "rust":
        return numba_core
    native = native_cpu_core(**axes)
    return numba_core if native is None else native
