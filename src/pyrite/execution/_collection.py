"""Scheduler-independent discovery, validation and delivery of case artifacts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .artifacts import (
    CaseArtifactRef,
    CaseArtifactStore,
    DirectionalArtifactRef,
    _load_directional_payload,
    directional_content_key,
    directional_store,
)


class ArtifactCollection:
    """Coordinator-owned delivery state shared by distributed schedulers.

    A completed worker is not proof of a committed case. Discover receipts and
    validate their contents before invoking the callback. Keep failures as
    opaque scheduler messages until the entire unit has been delivered.
    """

    def __init__(
        self,
        store: CaseArtifactStore,
        cases: Sequence[Any],
        expected_keys: list[str],
        cases_per_task: int,
        unit_count: int,
        *,
        callback: Any,
        expected_directions: Any,
        keep_results: bool,
    ) -> None:
        self.store = store
        self.cases = cases
        self.expected_keys = expected_keys
        self.cases_per_task = cases_per_task
        self.unit_count = unit_count
        self.callback = callback
        self.expected_directions = expected_directions
        self.keep_results = keep_results
        self.results: list[Any] = [None] * len(cases)
        self.delivered: set[int] = set()
        self._pending = dict.fromkeys(range(unit_count))
        self.failures: dict[int, str] = {}

    @property
    def in_flight(self) -> int:
        return len(self.results) - len(self.delivered)

    @property
    def complete(self) -> bool:
        return not self._pending

    @property
    def completed_units(self) -> int:
        return self.unit_count - len(self._pending)

    def pending_units(self) -> list[int]:
        """Return a fresh ordered snapshot, safe to expose to activity callbacks."""
        return list(self._pending)

    def _validated_reference(self, index: int) -> CaseArtifactRef | DirectionalArtifactRef | None:
        key = self.expected_keys[index]
        material = self.cases[index]["crystal"]
        ref = self.store.reference(material, key)
        if ref is None:
            return None
        # Worker status alone is never sufficient proof. Validate scalar even
        # when a requested directional artifact has not yet arrived.
        self.store.load(ref, expected_material=material, expected_content_key=key)
        if self.expected_directions is None or self.expected_directions[index] is None:
            return ref
        directions = self.expected_directions[index]
        d_key = directional_content_key(key, directions)
        d_ref = directional_store(self.store).reference(material, d_key)
        if d_ref is None:
            return None
        # The scalar was already validated above. Only the directional half
        # remains to be checked; do not decode or hash the scalar a second time.
        _load_directional_payload(self.store, d_ref, material=material, direction_key=d_key)
        return DirectionalArtifactRef(ref, d_ref)

    def deliver(self, unit_index: int) -> bool:
        """Validate before callback; notify at most once per case across retries."""
        start = unit_index * self.cases_per_task
        stop = min(start + self.cases_per_task, len(self.results))
        for index in range(start, stop):
            if index in self.delivered:
                continue
            ref = self._validated_reference(index)
            if ref is None:
                continue
            if self.callback is not None:
                self.callback(index, self.cases[index], ref)
            if self.keep_results:
                self.results[index] = ref
            self.delivered.add(index)
        complete = all(i in self.delivered for i in range(start, stop))
        if complete:
            self._pending.pop(unit_index, None)
            self.failures.pop(unit_index, None)
        return complete
