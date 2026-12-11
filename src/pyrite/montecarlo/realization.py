"""Opt-in numerical transport identity; absent cases retain historical semantics."""

from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from typing import Any

_SCHEMA = "pyrite.transport-realization.v1"
_FERRITE_COPY_CORE = "per-electron-ferrite-copy-v1"
#: Spectrum-phase backends a realization may require (#1387). ``"cpu"`` is the
#: original v1 record and stays implicit, so its serialized form and every
#: identity derived from it are unchanged; ``"gpu"`` scores on the process's
#: CuPy backend and is recorded, giving a distinct case identity.
_SCORING = ("cpu", "gpu", "mixed-gpu")
#: Spectrum reductions (#1395). ``"joined"`` scores the joined population once
#: and stays implicit; ``"shard-sum"`` scores each ``shard_electrons`` history
#: shard against one frozen plan and adds the spectra in shard order. It is
#: recorded with its shard size, which fixes the FP64 summation order.
_REDUCTIONS = ("joined", "shard-sum")
_CORE = ContextVar[str | None]("transport_realization_core", default=None)
#: Per-context replacement for the pool's automatic ``PYRITE_MC_TRANSPORT_CORE``
#: pin (#1423). It stays out of ``os.environ`` so concurrent cases in one
#: process cannot observe, or restore over, each other's core.
_CORE_PIN = ContextVar[str | None]("transport_core_pin", default=None)


def effective_core_pin() -> str:
    """The concrete transport-core pin from the context or environment, or empty."""
    from .._util.env import env_value

    pin = _CORE_PIN.get()
    if pin is None:
        pin = env_value("PYRITE_MC_TRANSPORT_CORE", "").strip().lower()
    return "" if pin == "auto" else pin


@contextmanager
def core_pin_override(core: str) -> Generator[None]:
    """Pin ``core`` for this context only, shadowing ``PYRITE_MC_TRANSPORT_CORE``."""
    token = _CORE_PIN.set(core)
    try:
        yield
    finally:
        _CORE_PIN.reset(token)


@dataclass(frozen=True, slots=True)
class TransportRealization(Mapping[str, str | int]):
    """Immutable identity of the admitted counter-addressed CPU transport realization.

    ``scoring`` names the spectrum-phase backend: ``"cpu"`` (default, implicit
    in the mapping) or ``"gpu"`` (recorded; device-scored results are exact
    only against device-scored runs on the same device). ``"mixed-gpu"``
    records FP64 CUDA planning and merging with alternating CUDA and ROCm
    score shards.

    ``reduction`` names how spectra are reduced (#1395): ``"joined"``
    (default, implicit) or ``"shard-sum"``, which scores every
    ``shard_electrons`` electron range separately and sums the spectra in
    shard order. A shard-sum result is deterministic for its record and lies
    within the FP64 reordering bound of the joined one, so it has its own
    identity; the record then always names ``scoring`` too.
    """

    schema: str = _SCHEMA
    core: str = "per-electron"
    scoring: str = "cpu"
    reduction: str = "joined"
    shard_electrons: int | None = None

    def __post_init__(self) -> None:
        if self.schema != _SCHEMA or self.core not in ("per-electron", _FERRITE_COPY_CORE):
            raise ValueError("transport_realization requires a v1 per-electron core")
        if self.scoring not in _SCORING:
            raise ValueError(f"transport_realization scoring must be one of {_SCORING}")
        if self.reduction not in _REDUCTIONS:
            raise ValueError(f"transport_realization reduction must be one of {_REDUCTIONS}")
        size = self.shard_electrons
        if self.reduction == "joined":
            if self.scoring == "mixed-gpu":
                raise ValueError("mixed-gpu scoring requires reduction='shard-sum'")
            if size is not None:
                raise ValueError("shard_electrons belongs to reduction='shard-sum' only")
        elif isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("reduction='shard-sum' needs a positive integer shard_electrons")

    def __getstate__(self) -> list[str | int]:
        # CPU markers keep the original two-field pickle state (a list, as the
        # generated slots ``__getstate__`` wrote it), so their bytes are unchanged.
        return [getattr(self, key) for key in self._keys()]

    def __setstate__(self, state: Sequence[str | int]) -> None:
        schema, core, *rest = state
        defaults = ["cpu", "joined", None]
        scoring, reduction, size = [*rest, *defaults[len(rest) :]]
        values = {
            "schema": schema,
            "core": core,
            "scoring": scoring,
            "reduction": reduction,
            "shard_electrons": size,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def _keys(self) -> tuple[str, ...]:
        if self.reduction != "joined":
            return ("schema", "core", "scoring", "reduction", "shard_electrons")
        return ("schema", "core") if self.scoring == "cpu" else ("schema", "core", "scoring")

    def __getitem__(self, key: str) -> str | int:
        if key not in self._keys():
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys())

    def __len__(self) -> int:
        return len(self._keys())


_FIELDS = {"schema", "core", "scoring", "reduction", "shard_electrons"}


def normalize_realization(value: Any) -> TransportRealization:
    if not isinstance(value, Mapping) or not ({"schema", "core"} <= set(value) <= _FIELDS):
        raise ValueError(
            "transport_realization requires schema, core and optional scoring/reduction"
        )
    size = value.get("shard_electrons")
    return TransportRealization(
        schema=str(value["schema"]),
        core=str(value["core"]),
        scoring=str(value.get("scoring", "cpu")),
        reduction=str(value.get("reduction", "joined")),
        shard_electrons=None if size is None else _integer(size),
    )


def _integer(value: Any) -> int:
    """``value`` as an exact Python int (HDF5 round trips return NumPy integers)."""
    import numbers

    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError("transport_realization shard_electrons must be an integer")
    return int(value)


def case_reduction(case: Mapping[str, Any]) -> TransportRealization | None:
    """A marked case's realization when it reduces spectra by shard sums, else ``None``."""
    realization = case_realization(case)
    return realization if realization is not None and realization.reduction != "joined" else None


def case_scoring(case: Mapping[str, Any]) -> str | None:
    """The spectrum backend a marked case requires, or ``None`` when unmarked."""
    realization = case_realization(case)
    return None if realization is None else realization.scoring


@contextmanager
def scoring_scope(scoring: str):
    """Run the spectrum phase on the backend a realization requires.

    ``"cpu"`` switches every spectrum binding to NumPy. Device scoring keeps the
    process's device backend and disables the out-of-memory CPU rescoring
    fallback, which would change the numbers; transport (CPU per-electron)
    still runs in a CPU-only process, and :func:`require_scoring_backend`
    refuses the spectrum phase there.
    """
    from .runner.chunking import _cpu_spectrum_backend
    from .runner.recovery import recovery_engine

    if scoring == "cpu":
        with recovery_engine("cpu"), _cpu_spectrum_backend():
            yield
        return
    with recovery_engine("gpu"):
        yield


def require_scoring_backend(case: Mapping[str, Any]) -> None:
    """Refuse device scoring outside a GPU process."""
    from .runner.chunking import _RESOURCE_POLICY

    scoring = case_scoring(case)
    if scoring in ("gpu", "mixed-gpu") and not _RESOURCE_POLICY.gpu:
        raise ValueError(
            f"transport_realization scoring={scoring!r} needs a GPU process (CUDA or ROCm)"
        )


def case_realization(case: Mapping[str, Any]) -> TransportRealization | None:
    return (
        normalize_realization(case["transport_realization"])
        if "transport_realization" in case
        else None
    )


def bind_realization(case, realization):
    """Copy an unmarked case, or validate an already bound case idempotently."""
    from .case import Case

    current = case_realization(case)
    if realization is None:
        return case
    required = normalize_realization(realization)
    required_core(realization=required)
    if current is not None and current != required:
        raise ValueError("conflicting transport_realization")
    if isinstance(case, Case):
        return case if current is not None else replace(case, transport_realization=required)
    return {**case, "transport_realization": required}


def common_realization(cases: Sequence[Mapping[str, Any]]) -> TransportRealization | None:
    identities = {case_realization(case) for case in cases}
    if len(identities) > 1:
        raise ValueError("cannot mix transport_realization values in one checkpoint")
    return next(iter(identities), None)


def require_matching_realization(expected, actual) -> None:
    """Reject absent-versus-marked records symmetrically, before cache adoption."""
    left = None if expected is None else normalize_realization(expected)
    right = None if actual is None else normalize_realization(actual)
    if left != right:
        raise ValueError("transport_realization mismatch; use a separate checkpoint or recompute")


def required_core(requested="auto", *, realization=None):
    """Resolve only an opt-in requirement; never reinterpret an ordinary pin."""
    core = _CORE.get() if realization is None else normalize_realization(realization).core
    if core is None:
        return None
    if core == _FERRITE_COPY_CORE:
        core = "per-electron"
    pinned = effective_core_pin()
    if requested not in ("auto", core) or pinned not in ("", core):
        raise ValueError(
            "transport_realization conflicts with requested/environment transport core: "
            f"requested={requested!r}, PYRITE_MC_TRANSPORT_CORE={pinned!r}"
        )
    return core


def required_transport_implementation() -> str | None:
    """Return the exact marked producer, or None for an unmarked call."""
    return _CORE.get()


@contextmanager
def realization_context(case):
    realization = case_realization(case)
    core = None if realization is None else realization.core
    if realization is not None:
        required_core(realization=realization)
    outer_core = _CORE.get()
    token = _CORE.set(core)
    try:
        if realization is not None and core is not None and core != outer_core:
            with scoring_scope(realization.scoring):
                yield
        else:
            yield
    finally:
        _CORE.reset(token)


@contextmanager
def shard_thread_realization(case):
    """Bind ``case``'s core for a transport-only shard thread (#1961).

    The nested :func:`realization_context` then sees its core already bound and
    leaves the process-wide spectrum backend alone: a shard never scores, and
    other threads (the coordinator included) share that backend.
    """
    realization = case_realization(case)
    if realization is not None:
        required_core(realization=realization)
    token = _CORE.set(None if realization is None else realization.core)
    try:
        yield
    finally:
        _CORE.reset(token)


def with_realization(function):
    """Carry a case's core requirement through nested transport dispatchers."""

    @wraps(function)
    def call(case, *args, **kwargs):
        with realization_context(case):
            return function(case, *args, **kwargs)

    return call
