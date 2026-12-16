"""Call-signature adapters for the axis-specialized CPU transport body.

These wrappers only arrange kernel arguments. Numerical steps and all RNG
operations remain in ``cores.make_cpu_transport_core``'s compiled body.
"""

from numba import njit

from ..._jit_cache import stabilize_closure_cache


def validate_core_axes(grooved, per_electron, lut, inelastic, radiative, cone_split, mixed):
    """Refuse axis combinations that have no CPU core specialization."""
    if grooved and lut:
        raise ValueError("grooved transport has no LUT specialization")
    if grooved and inelastic:
        raise ValueError("shell soft/hard inelastic transport has no grooved specialization")
    if radiative and lut:
        raise ValueError("coupled radiative transport requires an exact core")
    if cone_split and (grooved or lut or not per_electron):
        raise ValueError("detector-cone splitting has only exact per-electron specializations")
    if mixed and (grooved or lut or cone_split or not per_electron):
        raise ValueError("mixed elastic transport has only exact per-electron specializations")


def adapt_cpu_transport_core(body, *, per_electron, lut, grooved, cone_split, mixed=False):
    """Expose the existing lockstep/per-electron/LUT/split kernel signatures."""
    if per_electron and lut:

        @njit(cache=True, nogil=True)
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
            return body(
                run,
                0,
                control,
                geometry,
                (),
                materials,
                (),
                lut_args,
                state,
                segments,
                pe_out,
                straggling,
                inelastic_args,
            )
    elif per_electron and mixed:

        @njit(cache=True, nogil=True)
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
            return body(
                run,
                0,
                control,
                geometry,
                (),
                materials,
                mott,
                (),
                state,
                segments,
                pe_out,
                straggling,
                inelastic_args,
                radiative_args,
                None,
                mixed_args,
            )
    elif per_electron and cone_split:

        @njit(cache=True, nogil=True)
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
            return body(
                run,
                0,
                control,
                geometry,
                (),
                materials,
                mott,
                (),
                state,
                segments,
                pe_out,
                straggling,
                inelastic_args,
                radiative_args,
                split_args,
            )
    elif per_electron and grooved:

        @njit(cache=True, nogil=True)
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
            inelastic_args=(),
            radiative_args=None,
        ):
            """Exact grooved history with per-electron rows and vacuum slots.

            ``pe_out`` adds a per-batch vacuum-count array. Overflow is
            reported through the count for capacity replay.
            """
            return body(
                run,
                0,
                control,
                geometry,
                groove,
                materials,
                mott,
                (),
                state,
                segments,
                pe_out,
                straggling,
                inelastic_args,
                radiative_args,
            )
    elif per_electron:

        @njit(cache=True, nogil=True)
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
            return body(
                run,
                0,
                control,
                geometry,
                (),
                materials,
                mott,
                (),
                state,
                segments,
                pe_out,
                straggling,
                inelastic_args,
                radiative_args,
            )
    elif grooved:

        @njit(cache=True, nogil=True)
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
            radiative_args=None,
        ):
            return body(
                Ne,
                rng,
                control,
                geometry,
                groove,
                materials,
                mott,
                (),
                state,
                segments,
                (),
                straggling,
                (),
                radiative_args,
            )
    elif lut:

        @njit(cache=True, nogil=True)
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
            return body(
                Ne,
                rng,
                control,
                geometry,
                (),
                materials,
                (),
                lut_args,
                state,
                segments,
                (),
                straggling,
                inelastic_args,
            )
    else:

        @njit(cache=True, nogil=True)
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
            return body(
                Ne,
                rng,
                control,
                geometry,
                (),
                materials,
                mott,
                (),
                state,
                segments,
                (),
                straggling,
                inelastic_args,
                radiative_args,
            )

    return core


def finish_cpu_core(body, flags, cells, cache_key):
    """Adapt the event loop, preserving the cache key for compiled specializations."""
    grooved, per_electron, lut, _, _, _, cone_split, mixed = flags
    # Arbitrary prepared navigators use Python predicates (including exact
    # rational mesh intersections). Run the same event loop without JIT.
    reference = cells in ("ray", "scene")
    core = adapt_cpu_transport_core(
        getattr(body, "py_func", body) if reference else body,
        per_electron=per_electron,
        lut=lut,
        grooved=grooved,
        cone_split=cone_split,
        mixed=mixed,
    )
    if reference:
        return getattr(core, "py_func", core)
    stabilize_closure_cache(core, body, cache_key)
    return core
