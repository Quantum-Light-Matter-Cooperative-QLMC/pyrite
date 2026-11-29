"""Force small adaptive transport chunks; chunking never changes decisions or output."""

from pyrite.montecarlo.runner import stream_sizing


def set_chunk_floor(monkeypatch, floor):
    """Set the adaptive transport-chunk floor, in histories, on every core."""
    for name in ("HOST_MIN_CHUNK", "CUDA_FILL_HISTORIES"):
        monkeypatch.setattr(stream_sizing, name, floor)
