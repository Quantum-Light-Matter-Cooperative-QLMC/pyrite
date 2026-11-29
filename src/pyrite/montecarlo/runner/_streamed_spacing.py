"""Opt-in streamed sinc-spacing evidence and its independent replay (#1527)."""

import os

from ..spectrum._bounded_spacing import (
    BracketSamples,
    SpacingRefusal,
    WidthHistogram,
    exact_spacing_by_replay,
)

# Conservative planning heuristic: one FP64 width/weight pair per CXR history.
# This is not a bound on valid segment count. A 64 MiB crossover avoids paying
# a replay for small cases; an explicit smaller spill threshold can lower it.
AUTO_MIN_SAMPLE_BYTES = 64 << 20
AUTO_MIN_WORKING_BYTES = 8 << 20


class RetryRetainedSpacing(Exception):
    """Internal request to retry automatic spacing with node-local line refinement."""

    def __init__(self, reason: str, transports: int):
        super().__init__(reason)
        self.transports = transports


def spacing_mode(case, *, spill=None, feed=None, keep_lines=False):
    """Return 0 (retained), 1 (strict bounded), or auto (size-based routing)."""
    mode = os.environ.get("PYRITE_BOUNDED_SINC_SPACING", "0")
    if mode not in ("0", "1", "auto"):
        raise ValueError("PYRITE_BOUNDED_SINC_SPACING must be 0, 1 or auto")
    if case.get("cxr_fiber") is None or feed is not None or keep_lines:
        return "0"
    if mode != "auto":
        return mode
    threshold = None if spill is None else spill.threshold_bytes
    cutoff = AUTO_MIN_SAMPLE_BYTES
    if threshold is not None:
        cutoff = min(cutoff, max(AUTO_MIN_WORKING_BYTES, threshold))
    return "auto" if 16 * int(case["Ne"]) >= cutoff else "0"


class BoundedSpacingEvidence:
    """Keep a histogram until policy resolution requests the exact quantile."""

    def __init__(self):
        from ..transport.host_memory import admit_host_allocation

        # Histograms, transactional copy, replay bracket and sorting scratch.
        # The live transport block and its sample arrays have separate sizing.
        admit_host_allocation(8 << 20, "bounded sinc spacing evidence")
        self.histogram = WidthHistogram()
        self.bracket_bytes = 0
        self.bracket_rows = 0
        self.replays = 0
        self.exact_replays = 0

    @property
    def nbytes(self):
        return self.histogram.nbytes + self.bracket_bytes

    def add(self, width, weight):
        previous = self.histogram.snapshot()
        try:
            self.histogram.add(width, weight)
        except BaseException:
            self.histogram = WidthHistogram.restore(previous)
            raise

    def snapshot(self):
        return self.histogram.snapshot()

    def restore(self, state):
        self.histogram = WidthHistogram.restore(state)

    def resolve(self, limit, replay, replay_exact=None):
        if replay is None:
            raise SpacingRefusal("bounded spacing requires a deterministic replay source")
        try:
            plan = self.histogram.bracket(limit)
            self.bracket_rows = plan.kept
            self.bracket_bytes = plan.kept * 16
            self.replays += 1
            return replay(plan).resolve()
        except SpacingRefusal:
            if replay_exact is None:
                raise

        def counted(consume):
            self.exact_replays += 1
            self.replays += 1
            replay_exact(consume)

        return exact_spacing_by_replay(counted, self.histogram.rows, limit)

    def record(self):
        return {
            "spacing_evidence_mode": "bounded-exact" if self.exact_replays else "bounded-bracket",
            "spacing_exact_replays": self.exact_replays,
            "spacing_histogram_bytes": self.histogram.nbytes,
            "spacing_bracket_rows": self.bracket_rows,
            "spacing_bracket_bytes": self.bracket_bytes,
            "spacing_replays": self.replays,
            "spacing_sample_rows": self.histogram.rows,
        }


def replay_spacing(case, block_electrons, plan, *, transport_core, n_hat):
    """Regenerate only width/weight samples, with an independently committed prefix."""
    from . import _announce_transport_pass, _transport_case
    from .stream_checkpoint import SnapshotState, checkpoint_pass
    from .streamed_line_grid import _block_sinc_samples

    samples = BracketSamples(plan)

    def consume(segs):
        width, weight = _block_sinc_samples(segs, n_hat, case["Ne"])
        samples.add(width, weight)

    def restore(state):
        nonlocal samples
        samples = BracketSamples.restore(state)

    # Bind the exact bracket and the case to this replay, separately from the
    # first grid pass and tail-search refinement. A restart skips committed rows.
    owner = SnapshotState(lambda: samples.snapshot(), restore)
    _announce_transport_pass("spacing refinement")
    with checkpoint_pass((case, plan), "spacing-refinement", owner):
        _transport_case(
            case,
            transport_core=transport_core,
            block_electrons=block_electrons,
            block_consumer=consume,
            keep_segments_on_device=True,
        )
    return samples


def replay_exact_spacing(case, block_electrons, consume, *, transport_core, n_hat):
    """Replay one sort batch without creating per-batch restart files."""
    from . import _announce_transport_pass, _transport_case
    from .streamed_line_grid import _block_sinc_samples

    def add(segs):
        consume(*_block_sinc_samples(segs, n_hat, case["Ne"]))

    _announce_transport_pass("exact spacing refinement")
    _transport_case(
        case,
        transport_core=transport_core,
        block_electrons=block_electrons,
        block_consumer=add,
        keep_segments_on_device=True,
    )
