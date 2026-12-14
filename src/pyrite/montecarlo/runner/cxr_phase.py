"""Case line scoring and its diagnostic and allocation boundaries."""

from .. import runner as _pkg
from ..progress_spans import tracked
from ..spectrum.cxr._coverage import collect_line_data_coverage
from .cxr_grid import check_cxr_truncation
from .oom import _SpectrumPhaseOOM


def _stokes_record(incoherent, coherent):
    output = {"spec_stokes": incoherent.stokes}
    if coherent is not None:
        output["spec_coherent_stokes"] = coherent.stokes
    return output


def _line_phase(
    case,
    emission,
    batch,
    E_grid,
    Ne_lines,
    want_coherent,
    temporal_profiles,
    truncation_audit,
    coherent_audit,
    Ne_brem=None,
    pruning=None,
):
    """Score the line spectra and run their audits; tag an allocator OOM by phase.

    A case with ``reflection_selection`` scores its incoherent lines shell by
    shell on ``E_grid`` and returns the selection record. Its net metric
    scores the continuum share on the ``Ne_brem`` continuum electrons, as the
    corrected continuum removes it.

    An absorption-pruning record with ``lines`` (#1600) prunes only the final
    incoherent evaluation and merges its diagnostics into ``pruning``.

    Validation: reflection-yield-tolerance-selector
    """
    from dataclasses import replace as batch_replace

    from .absorption_pruning import final_lines, line_pruning_session

    temporal, temporal_coherent = temporal_profiles
    spec_coherent = selection = pruned_case = None
    stokes = {}
    coherent = None
    if case.get("reflection_selection") is not None:
        if want_coherent or temporal is not None:
            raise ValueError(
                "reflection_selection scores incoherent lines only; it refuses coherent "
                "emission and temporal profiles"
            )
        from .reflection_cutoff import selected_batch_spectrum
    with (
        _pkg._nsys_range("pyrite.lines"),
        collect_line_data_coverage() as line_coverage,
        line_pruning_session(case, pruning),
    ):
        evaluate = tracked(emission.cxr.evaluate, 1 + want_coherent, "line spectra")
        try:
            if case.get("reflection_selection") is None:
                with final_lines():
                    incoherent = evaluate(batch, "spec")
                    spec = incoherent.values
            else:
                spec, selection, pruned_case = selected_batch_spectrum(emission, batch, Ne_brem)

            if want_coherent:
                coherent = evaluate(
                    batch_replace(
                        batch,
                        coherent=True,
                        temporal=temporal_coherent,
                        coefficient_capture=None
                        if coherent_audit is None
                        else coherent_audit.capture,
                    ),
                    "spec_coherent",
                )
                spec_coherent = coherent.values
            if batch.stokes:
                stokes = _stokes_record(incoherent, coherent)
        except Exception as error:
            if not _pkg._is_gpu_oom(error):
                raise
            raise _SpectrumPhaseOOM("line", error) from error
    # Refuse a truncating measured bandwidth before the other components run.
    truncation_record = (
        None if truncation_audit is None else check_cxr_truncation(case, truncation_audit)
    )
    coherent_yield_record = (
        None if coherent_audit is None else coherent_audit.check(E_grid, spec_coherent, Ne_lines)
    )
    return (
        spec,
        spec_coherent,
        line_coverage,
        truncation_record,
        coherent_yield_record,
        temporal,
        temporal_coherent,
        selection,
        pruned_case,
        stokes,
    )
