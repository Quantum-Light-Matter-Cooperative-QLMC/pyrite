"""Bind an executor's admitted numerical realization before case identity."""


def _check_imported_beam(case):
    # An executor may serialize just the compact case metadata. Particle
    # buffers are runtime-only until external staging is supported.
    source = case.get("gdf_source")
    if source and source.get("format") == "openpmd-beamphysics":
        raise ValueError("openPMD beams require local execution without an explicit executor")


def prepare_executor_case(executor, case):
    """Preserve ordinary cases; bind an opt-in core before any key is read."""
    if executor is not None:
        _check_imported_beam(case)
    realization = getattr(executor, "transport_realization", None)
    if realization is None:
        return case
    from ..montecarlo.realization import bind_realization

    return bind_realization(case, realization)


def prepare_executor_cases(executor, cases):
    """Preserve the ordinary batch; bind opt-in cases before resume/admission."""
    if executor is None:
        return cases
    if getattr(executor, "transport_realization", None) is None:
        for case in cases:
            _check_imported_beam(case)
        return cases
    return [prepare_executor_case(executor, case) for case in cases]
