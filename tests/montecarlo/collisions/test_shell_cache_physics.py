"""Compare real cached tables against fresh electron and positron builds."""

import os

import numpy as np
import pytest

from pyrite.montecarlo import shell_configuration as config
from pyrite.montecarlo.transport import shell_transport as st
from pyrite.montecarlo.transport.stopping import prepare_sbethe_stopping_table
from pyrite.xsgen.sbethe.catalog import resolve_catalog_table
from tests.helpers.positron_tables import require_positron_sbethe_tables


@pytest.mark.skipif(os.name != "posix", reason="POSIX cache pilot")
@pytest.mark.parametrize("projectile", ["electron", "positron"])
@pytest.mark.parametrize("materials", [("silicon",), ("silicon", "silicon")])
def test_real_shell_cache(tmp_path, monkeypatch, projectile, materials):
    if not config._default_path().is_file():
        pytest.skip("pinned SBETHE reference data have not been fetched")
    if projectile == "positron":
        require_positron_sbethe_tables()
    stopping = [
        prepare_sbethe_stopping_table(resolve_catalog_table(key, projectile=projectile).arrays())
        for key in materials
    ]
    args = (materials, 50.0, stopping, 5.0, 30.0)
    # An earlier test's in-process hit would skip the disk publication under test.
    monkeypatch.setattr(st, "_table_cache", type(st._table_cache)())
    monkeypatch.setenv("PYRITE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("PYRITE_PREPARED_SHELL_CACHE", "")
    expected = st.cached_shell_inelastic_tables(*args, projectile=projectile)
    root = tmp_path / "prepared-tables" / "shell"
    assert not root.exists()

    monkeypatch.delenv("PYRITE_PREPARED_SHELL_CACHE")
    st.cached_shell_inelastic_tables(*args, projectile=projectile)
    assert list(root.glob("*/manifest.json"))
    with st._table_cache_lock:
        st._table_cache.clear()

    def unexpected(*_args, **_kwargs):
        pytest.fail("warm cache unexpectedly rebuilt shell table")

    monkeypatch.setattr(st, "build_shell_inelastic_tables", unexpected)
    actual = st.cached_shell_inelastic_tables(*args, projectile=projectile)
    assert actual.channels == expected.channels
    assert actual.materials == expected.materials
    assert actual.projectile == expected.projectile
    for name in st.ShellInelasticTables.__dataclass_fields__:
        a, b = getattr(expected, name), getattr(actual, name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert a.tobytes() == b.tobytes()
    for a, b in zip(expected.soft_stopping_tables, actual.soft_stopping_tables, strict=True):
        for x, y in zip(a, b, strict=True):
            assert x.tobytes() == y.tobytes()
