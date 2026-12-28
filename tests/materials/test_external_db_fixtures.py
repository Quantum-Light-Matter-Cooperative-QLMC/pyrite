import importlib.util
import sys
from pathlib import Path

import pytest

from tests.helpers.external_db_fixtures import (
    MPQueryError,
    fetch_external,
    fetch_mp_candidate_lattices,
    fetch_mp_lattice,
    resolve_mp_api_key,
)


def test_resolve_mp_api_key_reads_local_dotenv(tmp_path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("# local only\nexport MP_API_KEY='dotenv-key'\n")

    assert resolve_mp_api_key(environ={}, dotenv_path=dotenv) == "dotenv-key"


def test_resolve_mp_api_key_prefers_exported_value(tmp_path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("MP_API_KEY=dotenv-key\n")

    assert (
        resolve_mp_api_key(environ={"MP_API_KEY": "exported-key"}, dotenv_path=dotenv)
        == "exported-key"
    )


def test_mp_only_fetch_without_key_skips(monkeypatch) -> None:
    monkeypatch.delenv("MP_API_KEY", raising=False)
    monkeypatch.setattr("tests.helpers.external_db_fixtures._REPO_ROOT", Path("/nonexistent"))

    assert fetch_external(None, "mp-149") is None


def test_missing_mp_client_points_to_the_checkout_environment(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "mp_api.client", None)
    with pytest.raises(MPQueryError, match=r"mp-api.*pixi run --locked"):
        fetch_mp_lattice("mp-149", "test-key")


def test_fetch_mp_lattice_uses_supported_client_contract() -> None:
    calls: list[str] = []

    class Lattice:
        abc = (5.43, 5.43, 5.43)
        angles = (90.0, 90.0, 90.0)

    class Structure:
        lattice = Lattice()

    class Rester:
        def __init__(self, api_key: str) -> None:
            calls.append(api_key)

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def get_structure_by_material_id(self, material_id: str) -> Structure:
            assert material_id == "mp-149"
            return Structure()

    assert fetch_mp_lattice("mp-149", "test-key", rester_factory=Rester) == (
        5.43,
        5.43,
        5.43,
        90.0,
        90.0,
        90.0,
    )
    assert calls == ["test-key"]


def test_fetch_mp_candidate_lattices_includes_prerelaxation_cells() -> None:
    class Lattice:
        def __init__(self, a: float) -> None:
            self.abc = (a, a, a)
            self.angles = (90.0, 90.0, 90.0)

    class Structure:
        def __init__(self, a: float) -> None:
            self.lattice = Lattice(a)

    class Rester:
        def __init__(self, _api_key: str) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def get_structure_by_material_id(self, material_id: str, final: bool = True):
            assert material_id == "mp-149"
            return Structure(5.43) if final else [Structure(5.5), Structure(5.6)]

    assert fetch_mp_candidate_lattices("mp-149", "test-key", rester_factory=Rester) == [
        (5.43, 5.43, 5.43, 90.0, 90.0, 90.0),
        (5.5, 5.5, 5.5, 90.0, 90.0, 90.0),
        (5.6, 5.6, 5.6, 90.0, 90.0, 90.0),
    ]


def test_fetch_mp_lattice_surfaces_configured_key_failure_without_secret() -> None:
    class FailingRester:
        def __init__(self, _api_key: str) -> None:
            pass

        def __enter__(self):
            raise PermissionError("denied")

        def __exit__(self, *_args) -> None:
            return None

    with pytest.raises(MPQueryError, match=r"mp-149 .*PermissionError") as error:
        fetch_mp_lattice("mp-149", "secret-value", rester_factory=FailingRester)
    assert "secret-value" not in str(error.value)


def test_refresh_retains_cached_entry_after_configured_mp_failure(monkeypatch) -> None:
    script_path = Path(__file__).parents[2] / "scripts" / "refresh_external_cif.py"
    spec = importlib.util.spec_from_file_location("refresh_external_cif_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cached = {"hfte2": {"source": "mp:mp-32887"}}
    written: list[dict[str, dict[str, object]]] = []

    monkeypatch.setattr(module, "iter_specs_sorted", lambda: iter([("hfte2", None, "mp-32887")]))
    monkeypatch.setattr(module, "load_cached_lattices", lambda: cached)
    monkeypatch.setattr(
        module, "write_cached_lattices", lambda entries: written.append(entries.copy())
    )

    def fail_fetch(_cod_id, _mp_id):
        raise MPQueryError("Materials Project query failed for mp-32887 (HTTPError)")

    monkeypatch.setattr(module, "fetch_external", fail_fetch)

    assert module.main() == 1
    assert written == [cached]


class _CifResponse:
    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def read(self) -> bytes:
        return b"data_x\n"


def _scripted_urlopen(monkeypatch, outcomes: list) -> list[str]:
    import urllib.request

    calls: list[str] = []

    def urlopen(url, timeout):
        calls.append(url)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _CifResponse()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return calls


def test_cod_fetch_retries_transient_failures(monkeypatch) -> None:
    from urllib.error import HTTPError, URLError

    from tests.helpers import external_db_fixtures as module

    calls = _scripted_urlopen(
        monkeypatch,
        [URLError(ConnectionResetError(104, "reset")), HTTPError("u", 503, "busy", {}, None), "ok"],
    )
    delays: list[float] = []
    assert module._fetch_cod_cif(1, sleep=delays.append) == "data_x\n"
    assert len(calls) == 3
    assert delays == [module.COD_BACKOFF_S, 2 * module.COD_BACKOFF_S]


def test_cod_fetch_reports_persistent_unavailability(monkeypatch) -> None:
    from urllib.error import URLError

    from tests.helpers import external_db_fixtures as module

    outcomes = [URLError(ConnectionRefusedError(111, "refused"))] * module.COD_ATTEMPTS
    calls = _scripted_urlopen(monkeypatch, list(outcomes))
    with pytest.raises(module.ExternalDBUnavailableError, match="unreachable"):
        module._fetch_cod_cif(1, sleep=lambda _s: None)
    assert len(calls) == module.COD_ATTEMPTS


def test_cod_fetch_does_not_retry_missing_entry(monkeypatch) -> None:
    from urllib.error import HTTPError

    from tests.helpers import external_db_fixtures as module

    calls = _scripted_urlopen(monkeypatch, [HTTPError("u", 404, "missing", {}, None)])
    with pytest.raises(HTTPError):
        module._fetch_cod_cif(1, sleep=lambda _s: None)
    assert len(calls) == 1
