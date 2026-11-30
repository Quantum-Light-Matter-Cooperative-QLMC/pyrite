"""Shared worker-side recovery and publication for immutable staged cases."""

from collections.abc import Mapping
from typing import Any

from .artifacts import CaseArtifactRef, CaseArtifactStore, directional_store


def recover_worker_case(
    store: CaseArtifactStore, record: Mapping[str, Any]
) -> CaseArtifactRef | None:
    """Validate both committed survivors, including a directional-only survivor."""
    prior = store.reference(record["case"]["crystal"], record["content_key"])
    d_key = record.get("direction_key")
    d_ref = (
        directional_store(store).reference(record["case"]["crystal"], d_key)
        if d_key is not None
        else None
    )
    if prior is not None:
        store.load(
            prior, expected_material=prior.material, expected_content_key=record["content_key"]
        )
    if d_ref is not None:
        directional_store(store).load(
            d_ref, expected_material=d_ref.material, expected_content_key=d_key
        )
    if prior is not None and (d_key is None or d_ref is not None):
        return prior
    return None


def publish_worker_case(
    store: CaseArtifactStore,
    record: Mapping[str, Any],
    case: Mapping[str, Any],
    output: dict[str, Any],
    *,
    missing_directional_error: str,
) -> CaseArtifactRef:
    """Publish scalar first; a missing directional output must leave it committed."""
    ref = store.publish(
        case["crystal"],
        record["content_key"],
        {key: value for key, value in output.items() if key != "directional"},
    )
    if record.get("direction_key") is not None:
        if "directional" not in output:
            raise RuntimeError(missing_directional_error)
        directional_store(store).publish(
            case["crystal"], record["direction_key"], {"directional": output["directional"]}
        )
    return ref
