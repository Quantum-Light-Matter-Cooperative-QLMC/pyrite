"""Opt-in streamed sinc-spacing evidence and its independent replay (#1527)."""

from ..spectrum._bounded_spacing import BracketSamples, SpacingRefusal, WidthHistogram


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

    def resolve(self, limit, replay):
        if replay is None:
            raise SpacingRefusal("bounded spacing requires a deterministic replay source")
        plan = self.histogram.bracket(limit)
        self.bracket_rows = plan.kept
        self.bracket_bytes = plan.kept * 16
        self.replays += 1
        return replay(plan).resolve()

    def record(self):
        return {
            "spacing_evidence_mode": "bounded-bracket",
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
