"""Private #1901 path statistics for device-resident primary transport."""

from typing import Any, NamedTuple

import numpy as np

from ..._backend import BACKEND
from .precision import resolve_transport_precision

# The archived smooth #1901 proxy has half weight at 18 degrees.
SMOOTH_PATH_WIDTH = 1.0 - np.cos(np.deg2rad(18.0))


class PathStatistics(NamedTuple):
    """Device arrays indexed by original block-local primary (including misses)."""

    smooth_path_ang: Any
    physical_rows: Any


def validate_path_statistics_request(p):
    """Reject unsupported requests before cascade or split transport can start."""
    config = p.per_electron_config
    cont = config.continuation
    if cont is None or cont._path_proxy_direction is None:
        return
    unsupported = (
        BACKEND.name != "cuda",
        p.transport_core != "cuda",
        config.schedule == "full-history",
        p.energy_model != "midpoint",
        p.radiative_model != "bremslib-soft-hard",
        not p.keep_segments_on_device,
        p._complete_hard_photons,
        p._secondary is not None,
        p.secondary_threshold_eV is not None,
        p.pair_production_model is not None,
        p.positron_transport,
        p._cone_split is not None,
        p.groove is not None,
        p.gdf_source is not None,
        p.mixed_elastic is not None,
        p._electron_radiative_layers is not None,
        p.collect_diagnostics,
        resolve_transport_precision(p.transport_precision, exact_cuda=True) != "fp64",
    )
    if any(unsupported):
        raise ValueError(
            "path statistics require device-resident exact CUDA FP64 midpoint primary "
            "continuation with BremsLib transport and deferred photon directions"
        )


def validate_path_statistics_core(p, config, *, lut, radiative):
    """Check the actual transport route after policy and table resolution."""
    requested = p.per_electron_config.continuation
    if requested is not None and requested._path_proxy_direction is not None:
        if config.continuation is None or lut or not radiative:
            raise ValueError("path statistics require actual exact CUDA BremsLib continuation")


def assemble_path_statistics(t, o):
    """Return compact device arrays and population diagnostics with provenance."""
    from .hard_radiative import radiative_result_identity
    from .radiative_moment_transport import add_moment_identity

    p, c = t.inputs, t.controls
    result = {
        "Ne": t.inputs.Ne,
        "_electron_start": t.inputs._electron_start,
        "_smooth_path_ang": o.dev_segs.smooth_path_ang,
        "_physical_rows_by_electron": o.dev_segs.physical_rows,
        "n_backscattered": o.n_back,
        "n_transmitted": o.n_trans,
        "n_side_exited": o.n_side,
        "n_missed": t.entry.n_missed,
        "n_cutoff_stopped": int(o.n_cutoff),
        "n_step_limited": 0,
        "n_stopped": int(o.n_cutoff),
        "radiative": radiative_result_identity(
            p.bremslib_tables, c.radiative_cutoff_eV, t.radiative_args[-1][: len(c.layers)]
        ),
    }
    add_moment_identity(result, t.radiative_args, p._radiative_moment_policy, candidate=False)
    return result


def smooth_path_reference(rows, direction):
    """Archived full-row #1901 smooth tally and physical row counts by primary."""
    ids = np.asarray(BACKEND.to_cpu(rows["electron_id"]), dtype=np.intp)
    lengths = np.asarray(BACKEND.to_cpu(rows["L_ang"]), dtype=np.float64)
    directions = np.asarray(BACKEND.to_cpu(rows["v_hat"]), dtype=np.float64)
    roots = int(rows["Ne"])
    if np.any(ids < 0) or np.any(ids >= roots):
        raise ValueError("path statistics require block-local primary IDs")
    cosines = np.clip(directions @ direction, -1.0, 1.0)
    weight = np.exp2((cosines - 1.0) / SMOOTH_PATH_WIDTH)
    return PathStatistics(
        np.bincount(ids, weights=lengths * weight, minlength=roots).astype(np.float64, copy=False),
        np.bincount(ids, minlength=roots),
    )
