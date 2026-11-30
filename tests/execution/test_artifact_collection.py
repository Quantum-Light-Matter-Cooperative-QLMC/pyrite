"""Scheduler-independent coordinator delivery contracts."""

import pytest

from pyrite.execution._collection import ArtifactCollection
from pyrite.execution.artifacts import (
    ArtifactIntegrityError,
    CaseArtifactStore,
    DirectionalArtifactRef,
    directional_content_key,
    directional_store,
)


@pytest.mark.parametrize("keep_results", [True, False])
def test_partial_unit_recovery_and_duplicate_identity(tmp_path, keep_results):
    store = CaseArtifactStore(tmp_path)
    keys = [f"{i:064x}" for i in (1, 2, 1)]
    cases = [{"crystal": "hopg", "index": i} for i in range(3)]
    directions = [[1.0, 0.0, 0.0]]
    delivered = []

    def callback(index, case, ref):
        assert case is cases[index]
        delivered.append((index, ref))

    collection = ArtifactCollection(
        store,
        cases,
        keys,
        2,
        2,
        callback=callback,
        expected_directions=[None, directions, None],
        keep_results=keep_results,
    )
    scalar = store.publish("hopg", keys[0], {"value": 1})
    store.publish("hopg", keys[1], {"value": 2})
    collection.failures[0] = "incomplete unit"
    assert not collection.deliver(0)
    assert collection.delivered == {0}
    assert collection.in_flight == 2
    assert collection.completed_units == 0
    assert collection.failures == {0: "incomplete unit"}

    # The second unit has a different case index with the same content key.
    assert collection.deliver(1)
    assert collection.pending_units() == [0]
    collection.pending_units().clear()  # callers receive a snapshot
    assert collection.pending_units() == [0]
    assert collection.completed_units == 1
    assert not collection.complete

    direction = directional_store(store).publish(
        "hopg", directional_content_key(keys[1], directions), {"directional": {"value": 3}}
    )
    assert collection.deliver(0)
    assert collection.deliver(1)  # repeat recovery cannot redeliver completed indexes
    assert collection.deliver(0)
    assert collection.complete
    assert collection.completed_units == 2
    assert collection.in_flight == 0
    assert not collection.failures
    assert not collection.pending_units()
    assert [index for index, _ in delivered] == [0, 2, 1]
    pair = delivered[-1][1]
    assert isinstance(pair, DirectionalArtifactRef)
    assert pair.directional == direction
    assert collection.results == ([scalar, pair, scalar] if keep_results else [None] * 3)


def test_corrupt_scalar_is_rejected_before_missing_direction(tmp_path):
    store = CaseArtifactStore(tmp_path)
    key = "1" * 64
    store.publish("hopg", key, {"value": 1})
    with store.path_for("hopg", key).open("ab") as stream:
        stream.write(b"tampered")
    callbacks = []
    collection = ArtifactCollection(
        store,
        [{"crystal": "hopg"}],
        [key],
        1,
        1,
        callback=lambda *args: callbacks.append(args),
        expected_directions=[[[1.0, 0.0, 0.0]]],
        keep_results=True,
    )
    with pytest.raises(ArtifactIntegrityError, match="digest or length mismatch"):
        collection.deliver(0)
    assert not callbacks
    assert collection.pending_units() == [0]
    assert collection.results == [None]


def test_callback_failure_does_not_mark_case_delivered(tmp_path):
    store = CaseArtifactStore(tmp_path)
    key = "1" * 64
    store.publish("hopg", key, {"value": 1})

    def fail(*_args):
        raise RuntimeError("callback failed")

    collection = ArtifactCollection(
        store,
        [{"crystal": "hopg"}],
        [key],
        1,
        1,
        callback=fail,
        expected_directions=[None],
        keep_results=True,
    )
    with pytest.raises(RuntimeError, match="callback failed"):
        collection.deliver(0)
    assert not collection.delivered
    assert collection.pending_units() == [0]
    assert collection.results == [None]
    assert store.reference("hopg", key) is not None
