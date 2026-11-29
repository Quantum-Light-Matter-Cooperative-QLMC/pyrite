"""Build-local shell preparation reuse without scientific changes."""

from dataclasses import fields
from functools import wraps

import numpy as np
import pytest

from pyrite.montecarlo import shell_configuration
from pyrite.montecarlo.transport import shell_rates, shell_transport
from pyrite.montecarlo.transport._shell_preparation import (
    _scope_cached,
    _shell_preparation_scope,
)
from pyrite.montecarlo.transport.stopping import prepare_sbethe_stopping_table
from pyrite.xsgen.sbethe.catalog import resolve_catalog_table
from tests.helpers.positron_tables import require_positron_sbethe_tables


def test_scope_reuses_successful_calls_and_restores_outer_state():
    calls = []

    @_scope_cached
    def prepare(key, *, projectile):
        calls.append((key, projectile))
        return object()

    with _shell_preparation_scope():
        first = prepare("si", projectile="electron")
        assert prepare("si", projectile="electron") is first
        assert prepare("si", projectile="positron") is not first
        with _shell_preparation_scope():
            assert prepare("si", projectile="electron") is not first
        assert prepare("si", projectile="electron") is first
    assert len(calls) == 3
    assert prepare("si", projectile="electron") is not first
    assert len(calls) == 4


def test_scope_resets_on_exception():
    @_scope_cached
    def prepare():
        return object()

    def fail():
        with _shell_preparation_scope():
            value = prepare()
            assert prepare() is value
            raise RuntimeError("failed build")

    with pytest.raises(RuntimeError, match="failed build"):
        fail()
    assert prepare() is not prepare()


@pytest.mark.parametrize("projectile", ["electron", "positron"])
@pytest.mark.parametrize("materials", [("silicon",), ("silicon", "hopg")])
def test_build_scoped_inputs_match_unscoped_table_bytes(monkeypatch, projectile, materials):
    if not shell_configuration._default_path().is_file():
        pytest.skip("pinned SBETHE reference data have not been fetched")
    if projectile == "positron":
        require_positron_sbethe_tables()
    prepared = [
        prepare_sbethe_stopping_table(resolve_catalog_table(key, projectile=projectile).arrays())
        for key in materials
    ]
    build = shell_transport.build_shell_inelastic_tables
    calls = []
    original = shell_rates.resolve_catalog_table

    @wraps(original)
    def counted(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(shell_rates, "resolve_catalog_table", counted)
    try:
        shell_transport._node_moments.cache_clear()
        expected = build.__wrapped__(materials, 50.0, prepared, 5.0, 30.0, projectile=projectile)
        uncached_calls = len(calls)
        calls.clear()
        shell_transport._node_moments.cache_clear()
        actual = build(materials, 50.0, prepared, 5.0, 30.0, projectile=projectile)
        assert len(calls) == len(set(materials)) < uncached_calls
    finally:
        shell_transport._node_moments.cache_clear()
    for field in fields(actual):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(left, np.ndarray):
            assert left.dtype == right.dtype
            assert left.shape == right.shape
            assert left.tobytes() == right.tobytes()
        elif field.name == "soft_stopping_tables":
            for a, b in zip(left, right, strict=True):
                for x, y in zip(a, b, strict=True):
                    assert x.dtype == y.dtype
                    assert x.shape == y.shape
                    assert x.tobytes() == y.tobytes()
        else:
            assert left == right
