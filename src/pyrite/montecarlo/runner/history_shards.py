"""History shards: one fixed-count case's electrons split across processes (#1387).

A shard is an electron range ``[start, stop)`` of one case, transported in
another process by the electron-block driver (:mod:`.block_transport`) and
returned as raw, unfinalized segment rows. The joining process concatenates
the shards in electron order, redoes the two population-wide host steps once
(bunch centroid timing, hard-photon direction completion), and continues as
the fixed-count case: line grid, spectra and outputs are the single
``[0, N)`` run's, bit for bit.

Raw rows, not per-shard spectra, cross process boundaries: spectra add only to
summation order, and several spectrum-phase steps (automatic line grids,
reflection selection, coherent sums) read the whole population. Per-electron
streams permit any cuts. Lockstep shards contain complete canonical blocks,
with a short final block only at the end of the population.

Supported: fixed-count per-electron and lockstep CPU cases. Refused before
work: the CUDA core (GPU
transport shards are out of scope; a ``scoring="gpu"`` realization scores the
join on the device instead), adaptive electron counts, secondary cascades,
channeling, transition radiation, photon transport, GDF beams and
detector-cone splitting.
"""

from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

from .block_transport import ElectronShard, ShardJoin, electron_blocks

#: Counter-addressed default and the core required by the Dask shard policy.
SHARD_TRANSPORT_CORE = "per-electron"


def shard_ranges(
    case, shard_electrons: int, *, transport_core: str = SHARD_TRANSPORT_CORE
) -> list[tuple[int, int]]:
    """Half-open electron ranges of ``case``'s transport population, ``shard_electrons`` each.

    The population is ``max(Ne, Ne_brem)``; the last shard is short when the
    size does not divide it. Round lockstep cuts down to full blocks.
    """
    from .adaptive import case_transport_core
    from .stream_sizing import lockstep_limit

    total = max(int(case["Ne"]), int(case["Ne_brem"]))
    if total and case_transport_core(case, transport_core) == "lockstep":
        shard_electrons = lockstep_limit(shard_electrons, total)
    return electron_blocks(total, shard_electrons)


def refuse_unshardable(case, transport_core: str = SHARD_TRANSPORT_CORE) -> str:
    """Return the core ``case`` shards on, or raise before any transport.

    ``transport_core`` is resolved as ``run_case`` resolves it (including a
    ``PYRITE_MC_TRANSPORT_CORE`` pin). Only CPU transport can be sharded.
    """
    from .adaptive import case_transport_core
    from .transport_options import _check_opt_in_transport

    if case.get("adaptive_precision") is not None:
        raise ValueError("history shards need a fixed electron count, not adaptive precision")
    if case.get("secondary_threshold_eV") is not None:
        raise ValueError("history shards do not support secondary cascades")
    if "gdf_source" in case:
        raise ValueError("history shards do not support GDF beams")
    if case.get("cone_split") is not None:
        # The join concatenates raw rows; the split copy record is not carried (#379).
        raise ValueError("history shards do not support detector-cone splitting")
    core = case_transport_core(case, transport_core)
    if core not in (SHARD_TRANSPORT_CORE, "lockstep"):
        raise ValueError(
            f"history shards need a CPU transport core; {transport_core!r} resolved to {core!r}"
        )
    # Channeling, transition radiation and photon transport refuse blocks here.
    _check_opt_in_transport(case, None, 1, transport_core=core)
    return core


def transport_history_shard(
    case,
    start: int,
    stop: int,
    *,
    transport_core: str = SHARD_TRANSPORT_CORE,
    block_electrons: int | None = None,
) -> dict[str, Any]:
    """Transport electrons ``[start, stop)`` of ``case``; return the shard's raw rows.

    ``block_electrons`` bounds the rows held at once inside the shard (default:
    the whole shard as one block); it never changes the rows.
    """
    from .. import runner

    core = refuse_unshardable(case, transport_core)
    rows: list[dict[str, Any]] = []
    # The consumer receives the shard's rows once; the spectrum inputs that
    # _transport_case still prepares skip the population-wide line grid.
    shard = ElectronShard(int(start), int(stop), int(block_electrons or (stop - start)))
    runner._transport_case(
        case, transport_core=core, block_electrons=shard, block_consumer=rows.append
    )
    (segments,) = rows
    return segments


def run_case_from_shards(
    case,
    shards: Sequence[dict[str, Any]],
    *,
    transport_core: str = SHARD_TRANSPORT_CORE,
    record_timing: bool = False,
    drain=None,
) -> dict[str, Any]:
    """``run_case``'s output for ``case`` from its shards, in electron order.

    ``shards`` must cover the transport population ``[0, max(Ne, Ne_brem))``
    contiguously, as :func:`transport_history_shard` returned them. The spectrum
    phase runs as the serial scheduler runs it, on the backend a marked case's
    realization names (``scoring``: CPU by default, or the process's GPU);
    untimed private metrics are dropped exactly as there.

    A ``shards`` list is emptied: once the join has concatenated their rows,
    the shard rows are released before the spectrum phase (#1961), provided
    the caller holds no other reference. An optional coordinator drain
    retains the upload source through the last device reader on every exit.
    """
    from .. import runner
    from ..realization import case_realization, realization_context
    from .recovery import _spectrum_with_recovery
    from .scheduling import _UNTIMED_OUTPUT_KEYS

    core = refuse_unshardable(case, transport_core)
    # A marked case's realization names the spectrum backend ("cpu" or "gpu").
    marked = case_realization(case) is not None
    join = ShardJoin(tuple(shards))
    if isinstance(shards, list):
        shards.clear()
    with realization_context(case) if marked else _unmarked_cpu_scope():
        transport = None
        try:
            transport = runner._transport_case(
                case, record_timing, transport_core=core, block_electrons=join
            )
            del join  # the joined rows own copies; retire the shards before scoring
            out = _spectrum_with_recovery(case, transport, record_timing)
        except BaseException as error:
            if drain is not None:
                drain(transport, error)
            raise
        if drain is not None:
            drain(transport, None)
    if not record_timing:
        for key in _UNTIMED_OUTPUT_KEYS:
            out.pop(key, None)
    return out


@contextmanager
def _unmarked_cpu_scope():
    """An unmarked join scores on CPU, as the serial CPU scheduler does."""
    from .chunking import _RESOURCE_POLICY, _cpu_spectrum_backend
    from .recovery import recovery_engine

    with recovery_engine("cpu"), _cpu_spectrum_backend() if _RESOURCE_POLICY.gpu else nullcontext():
        yield
