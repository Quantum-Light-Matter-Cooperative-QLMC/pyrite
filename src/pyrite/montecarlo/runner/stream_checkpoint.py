"""Private, opt-in block restart for live streamed runs (#1527).

Only successful whole-electron commits advance the durable prefix. Files are
local trusted restart state, not exchange artifacts or completed checkpoints.
An exact implementation/input/backend fingerprint prevents mixing populations.
"""

import hashlib
import os
import pickle
import shutil
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

_RUN = ContextVar("stream_checkpoint_run", default=None)
_PASS = ContextVar("stream_checkpoint_pass", default=None)


@dataclass(frozen=True)
class _DeviceArray:
    """Host payload with its original device residency retained."""

    array: np.ndarray


def _host(value):
    from ..._backend import _to_cpu, is_device_array

    if is_device_array(value):
        return _DeviceArray(_to_cpu(value))
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{f.name: _host(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, dict):
        return {key: _host(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_host(item) for item in value)
    if isinstance(value, list):
        return [_host(item) for item in value]
    return value


def _restore_devices(value):
    from ..._backend import BACKEND

    if isinstance(value, _DeviceArray):
        return BACKEND.xp.asarray(value.array)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value, **{f.name: _restore_devices(getattr(value, f.name)) for f in fields(value)}
        )
    if isinstance(value, dict):
        return {key: _restore_devices(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_restore_devices(item) for item in value)
    if isinstance(value, list):
        return [_restore_devices(item) for item in value]
    return value


def _key(value):
    return hashlib.sha256(pickle.dumps(_ordered(value), protocol=5)).hexdigest()


def _ordered(value):
    if isinstance(value, dict):
        return {key: _ordered(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return tuple(_ordered(item) for item in value)
    return value


@lru_cache(maxsize=1)
def _implementation():
    # Also invalidates uncommitted code edits; version/model tags alone cannot.
    package = Path(__file__).parents[2]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def atomic_state(path, value):
    """Replace one trusted restart record, retaining the old one on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".restart-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            pickle.dump(_host(value), stream, protocol=5)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_state(path):
    with Path(path).open("rb") as stream:
        return _restore_devices(pickle.load(stream))  # trusted local restart files only


@contextmanager
def checkpoint_run(case, block_electrons, transport_core, directory=None):
    """Scope restart state; disabled unless a directory or environment override is set."""
    directory = directory or os.environ.get("PYRITE_STREAM_CHECKPOINT_DIR")
    if directory is None:
        yield
        return
    from ..._backend import BACKEND, REAL
    from ..._math_mode import active_math_mode, math_provenance
    from ..spectrum.cxr._history_tuning import history_execution_identity
    from ._streamed_spacing import DEFAULT_SPACING_MODE
    from .case_tables import case_table_markers
    from .streamed_adaptive import adaptive_route
    from .transport_options import spectrum_launch_overrides, tuned_transport_kwargs

    # These owners have additional mutable/prefix state outside snapshot().
    unsupported = ("reflection_selection", "line_roulette", "secondary_threshold_eV")
    if any(case.get(key) is not None for key in unsupported):
        raise ValueError(
            "block restart requires fixed reflections without line-scoring roulette or cascades"
        )
    if case.get("adaptive_precision") is not None and adaptive_route(case) != "measure":
        raise ValueError("adaptive block restart currently requires a line_grid_policy")
    sizing = (
        block_electrons
        if isinstance(block_electrons, int)
        else (block_electrons.target_bytes, block_electrons.transport)
    )
    identity = (
        "stream-restart-v1",
        case,
        sizing,
        transport_core,
        BACKEND.name,
        str(REAL),
        np.__version__,
        os.environ.get("PYRITE_BOUNDED_SINC_SPACING", DEFAULT_SPACING_MODE),
        history_execution_identity(),
        _implementation(),
        case_table_markers(case),
        tuned_transport_kwargs(),
        spectrum_launch_overrides(),
        BACKEND.device,
        math_provenance(active_math_mode()),
    )
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / _key(identity)
    # One writer per population, including across independent processes.
    with (root / f"{path.name}.lock").open("a+b") as lock:
        try:
            _lock(lock)
        except OSError as error:
            raise RuntimeError(f"stream restart is already in use: {path}") from error
        path.mkdir(parents=True, exist_ok=True)
        token = _RUN.set(path)
        try:
            yield
        except BaseException:
            raise
        else:
            shutil.rmtree(path)
        finally:
            _RUN.reset(token)


def _lock(stream):
    if os.name == "nt":
        import msvcrt

        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


class SnapshotState:
    """Adapt the scorer's existing transaction state to durable restart."""

    def __init__(self, snapshot, restore):
        self.snapshot, self.restore = snapshot, restore

    def checkpoint_state(self, directory, sequence):
        return self.snapshot()

    def restore_checkpoint(self, state, directory, sequence):
        self.restore(state)


class PassCheckpoint:
    def __init__(self, path, owner):
        self.path, self.owner = path, owner
        self.state = read_state(path / "state.pkl") if (path / "state.pkl").exists() else None
        self.sequence = 0 if self.state is None else self.state["sequence"]

    def resume(self, counts, plan=None, monitor=None):
        if self.state is None:
            return 0
        state = self.state
        self.owner.restore_checkpoint(state["owner"], self.path, self.sequence)
        counts.update(state["counts"])
        if plan is not None:
            from .stream_sizing import MemoryBlockSizer

            saved_plan = state["plan"]
            live_limit = getattr(plan, "block_limit", None)
            if isinstance(live_limit, MemoryBlockSizer):
                # The next grid/scoring pass shares this original sizer.
                # Unpickling the plan must not detach it from the caller.
                live_limit.__dict__.update(vars(saved_plan["block_limit"]))
                saved_plan = dict(saved_plan, block_limit=live_limit)
            plan.__dict__.update(saved_plan)
        if monitor is not None:
            monitor.restore_checkpoint(state["monitor"])
        return int(state["stop"])

    def commit(self, stop, counts, plan=None, monitor=None):
        sequence = self.sequence + 1
        owner = self.owner.checkpoint_state(self.path, sequence)
        state = dict(
            sequence=sequence,
            stop=stop,
            counts=counts,
            owner=owner,
            plan=None if plan is None else vars(plan),
            monitor=None if monitor is None else monitor.checkpoint_state(),
        )
        atomic_state(self.path / "state.pkl", state)
        self.sequence = sequence


@contextmanager
def checkpoint_pass(case, label, owner):
    root = _RUN.get()
    checkpoint = None if root is None else PassCheckpoint(root / _key((label, case)), owner)
    token = _PASS.set(checkpoint)
    try:
        yield
    finally:
        _PASS.reset(token)


def current_pass():
    """The active pass; transport drivers resume and commit only at block boundaries."""
    return _PASS.get()


def checkpointing() -> bool:
    """Whether a :func:`checkpoint_run` with restart state is active."""
    return _RUN.get() is not None


class CheckpointCursor:
    """Optional monitored-prefix lifecycle shared by retained and streamed drivers."""

    def __init__(self, counts, plan, monitor, *, enabled):
        self.checkpoint = current_pass() if enabled else None
        self.counts, self.plan, self.monitor = counts, plan, monitor
        self.start = 0 if self.checkpoint is None else self.checkpoint.resume(counts, plan, monitor)
        self.finished = self.start > 0 and monitor.realized == self.start

    def commit(self, stop):
        if self.checkpoint is not None:
            self.checkpoint.commit(stop, self.counts, self.plan, self.monitor)


@contextmanager
def checkpoint_segment(label):
    """Separate energy-range rechecks from the original monitored population."""
    parent = _PASS.get()
    checkpoint = None if parent is None else PassCheckpoint(parent.path / _key(label), parent.owner)
    token = _PASS.set(checkpoint)
    try:
        yield
    finally:
        _PASS.reset(token)
