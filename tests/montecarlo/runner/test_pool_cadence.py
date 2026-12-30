"""CuPy release schedules and the automatic small-pool exception."""

from types import SimpleNamespace

import pytest

from pyrite.montecarlo.runner import _should_free, chunking, oom

MB = 1 << 20


def test_per_case_override_always_frees():
    assert _should_free(1, 1, 0, 0)


@pytest.mark.parametrize("cases_since,expected", [(1, False), (3, False), (4, True), (8, True)])
def test_cadence_frees_only_on_the_nth_case(cases_since, expected):
    assert _should_free(cases_since, 4, 0, 0) is expected


def test_watermark_off_never_triggers_on_bytes():
    # watermark 0 = off: even a huge reserved pool does not force an early free.
    assert _should_free(1, 8, 999 * MB, 0) is False


def test_watermark_forces_free_before_cadence():
    # reserved pool over the watermark frees even though only 1/8 cases elapsed.
    assert _should_free(1, 8, 513 * MB, 512) is True


def test_watermark_not_tripped_under_limit():
    assert _should_free(1, 8, 500 * MB, 512) is False


@pytest.fixture
def card(monkeypatch):
    for key in ("RESOURCE_POLICY", "FREE_EVERY", "FREE_WATERMARK_MB", "GPU_SHARE", "GPU_POOL_FRAC"):
        monkeypatch.delenv(f"PYRITE_MC_{key}", raising=False)
    device = SimpleNamespace(total_memory_bytes=16 << 30)
    backend = SimpleNamespace(
        name="cuda",
        device=device,
        oom_exceptions=(MemoryError,),
        reserved=512,
        outside=MB,
        releases=[],
        limit=10 << 30,
    )
    backend.allocator_stats = lambda: {"reserved_mib": backend.reserved}
    backend.device_bytes_outside_pool = lambda: backend.outside
    backend.memory_limit_bytes = lambda: backend.limit
    backend.release_memory = lambda: backend.releases.append(backend.reserved)
    monkeypatch.setattr(chunking, "BACKEND", backend)
    monkeypatch.setattr(chunking, "_GPU", True)
    monkeypatch.setattr(oom, "BACKEND", backend)
    return backend


@pytest.mark.parametrize(
    ("name", "gib", "key", "value", "interval"),
    [
        ("cuda", 16, "FREE_EVERY", 1, 1),
        ("cuda", 16, "FREE_EVERY", 8, 8),
        ("cuda", 16, "FREE_WATERMARK_MB", 100, 1),
        ("cuda", 16, "GPU_SHARE", 2, 8),
        ("cuda", 16, "GPU_POOL_FRAC", 0.5, 8),
        ("cuda", 16, "RESOURCE_POLICY", "balanced", 8),
        ("cuda", 16, "RESOURCE_POLICY", "throughput", 16),
        ("cuda", 4, "RESOURCE_POLICY", "auto", 4),
        ("cuda", None, "RESOURCE_POLICY", "auto", 8),
        ("rocm", 16, "RESOURCE_POLICY", "auto", 8),
        ("sycl", 16, "RESOURCE_POLICY", "auto", 8),
    ],
)
def test_custom_and_other_pool_cadences_are_unchanged(
    card, monkeypatch, name, gib, key, value, interval
):
    card.name = name
    card.device.total_memory_bytes = None if gib is None else gib << 30
    monkeypatch.setenv(f"PYRITE_MC_{key}", str(value))
    policy = chunking._resolve_runner_resource_policy()
    monkeypatch.setattr(oom, "_RESOURCE_POLICY", policy)
    assert policy.reuse_pool_bytes == 0
    for _ in range(interval - 1):
        oom._maybe_free_pool()
    assert not card.releases
    oom._maybe_free_pool()
    assert card.releases == [512] and policy.cases_since_free == 0


def test_auto_reuse_has_a_hard_case_limit_and_tracks_reserved_bytes(card, monkeypatch):
    policy = chunking._resolve_runner_resource_policy()
    monkeypatch.setattr(oom, "_RESOURCE_POLICY", policy)
    assert policy.reuse_pool_bytes == 1024 * MB
    card.reserved = 1024
    for _ in range(63):
        oom._maybe_free_pool()
    assert not card.releases and policy.pool_peak_bytes == 1024 * MB
    oom._maybe_free_pool()
    assert card.releases == [1024] and policy.cases_since_free == 0
    card.reserved = 1100
    for _ in range(8):
        oom._maybe_free_pool()
    assert card.releases == [1024, 1100] and policy.pool_peak_bytes == 1100 * MB


@pytest.mark.parametrize("change", ["growth", "busy", "unknown", "scoped"])
def test_auto_reuse_rechecks_headroom_after_deferral(card, monkeypatch, change):
    card.device.total_memory_bytes = 8 << 30
    policy = chunking._resolve_runner_resource_policy()
    monkeypatch.setattr(oom, "_RESOURCE_POLICY", policy)
    assert policy.reuse_pool_bytes == policy.device_budget_bytes // 8 < 1024 * MB
    policy.pool_limit_bytes = card.limit
    card.outside = policy.device_reserve_bytes
    for _ in range(8):
        oom._maybe_free_pool()
    assert not card.releases
    if change == "growth":
        card.reserved = 800
    elif change == "busy":
        card.outside += 1
    elif change == "unknown":
        card.outside = None
    else:
        card.limit //= 2
    oom._maybe_free_pool()
    assert card.releases == [card.reserved] and policy.cases_since_free == 0
