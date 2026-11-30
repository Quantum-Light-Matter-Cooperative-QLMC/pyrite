"""Directional collection avoids duplicate reads without relaxing integrity."""

import pytest

from pyrite.execution._collection import ArtifactCollection
from pyrite.execution.artifacts import (
    ArtifactIntegrityError,
    CaseArtifactStore,
    DirectionalArtifactRef,
    directional_content_key,
    directional_store,
    load_directional_result,
)

_KEY = "1" * 64
_DIRECTIONS = [[1.0, 0.0, 0.0]]


def _collection(store, callback):
    return ArtifactCollection(
        store,
        [{"crystal": "hopg"}],
        [_KEY],
        1,
        1,
        callback=callback,
        expected_directions=[_DIRECTIONS],
        keep_results=True,
    )


def _publish_direction(store, payload):
    return directional_store(store).publish(
        "hopg", directional_content_key(_KEY, _DIRECTIONS), payload
    )


def test_directional_delivery_loads_each_half_once(tmp_path, monkeypatch):
    store = CaseArtifactStore(tmp_path)
    scalar = store.publish("hopg", _KEY, {"value": 7})
    direction = _publish_direction(store, {"directional": {"value": 9}})
    original_load = CaseArtifactStore.load
    reads = []
    callbacks = []

    def tracked_load(self, ref, **kwargs):
        reads.append((self.root, ref, kwargs))
        return original_load(self, ref, **kwargs)

    monkeypatch.setattr(CaseArtifactStore, "load", tracked_load)
    collection = _collection(store, lambda *args: callbacks.append(args))
    assert collection.deliver(0)
    assert collection.deliver(0)
    assert len(callbacks) == 1
    pair = DirectionalArtifactRef(scalar, direction)
    assert collection.results == [pair]
    expected = [
        (store.root, scalar, {"expected_material": "hopg", "expected_content_key": _KEY}),
        (
            directional_store(store).root,
            direction,
            {"expected_material": "hopg", "expected_content_key": direction.content_key},
        ),
    ]
    assert reads == expected

    # Public loading remains independent: callbacks can obtain fresh data and
    # both halves are checked again, using the caller's expected identities.
    assert load_directional_result(
        store, pair, material="hopg", case_key=_KEY, directions=_DIRECTIONS
    ) == {"value": 7, "directional": {"value": 9}}
    assert reads == expected * 2


def test_scalar_is_revalidated_on_retry(tmp_path):
    store = CaseArtifactStore(tmp_path)
    store.publish("hopg", _KEY, {"value": 7})
    callbacks = []
    collection = _collection(store, lambda *args: callbacks.append(args))
    assert not collection.deliver(0)
    _publish_direction(store, {"directional": {"value": 9}})
    with store.path_for("hopg", _KEY).open("ab") as stream:
        stream.write(b"tampered after initial recovery")
    with pytest.raises(ArtifactIntegrityError, match="digest or length mismatch"):
        collection.deliver(0)
    assert not callbacks
    assert collection.pending_units() == [0]
    assert collection.results == [None]


@pytest.mark.parametrize("payload", [{"wrong": 9}, {"directional": 9}])
def test_both_loading_paths_reject_invalid_directional_payload(tmp_path, payload):
    store = CaseArtifactStore(tmp_path)
    scalar = store.publish("hopg", _KEY, {"value": 7})
    direction = _publish_direction(store, payload)
    callbacks = []
    collection = _collection(store, lambda *args: callbacks.append(args))
    with pytest.raises(ArtifactIntegrityError, match="invalid directional artifact payload"):
        collection.deliver(0)
    assert not callbacks
    assert collection.pending_units() == [0]
    pair = DirectionalArtifactRef(scalar, direction)
    with pytest.raises(ArtifactIntegrityError, match="invalid directional artifact payload"):
        load_directional_result(store, pair, material="hopg", case_key=_KEY, directions=_DIRECTIONS)
