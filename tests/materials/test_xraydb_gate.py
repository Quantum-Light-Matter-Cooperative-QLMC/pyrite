"""xraydb's shared database session is entered only through one lock (#2013).

xraydb 4.6.2 runs every query on one process-wide SQLAlchemy Session without
locking. Concurrent first-use queries from free-threaded scoring lanes raised
inside ``chantler_energies``, and a blanket ``except`` in the line tabulation
grid turned that into a silently different CXR spectrum.
"""

import ast
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

import pyrite
from pyrite.materials import _xraydb, atomic
from pyrite.montecarlo.spectrum.cxr import _tabulation_mesh

SOURCE = Path(pyrite.__file__).parent
THREADS = 8
ELEMENTS = ("C", "N", "B", "Si", "Mo", "S", "Cu", "W")


def _imports_xraydb(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "xraydb" for alias in node.names):
                yield node.lineno
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split(".")[0] == "xraydb":
                yield node.lineno


def test_only_the_gate_imports_xraydb():
    offenders = [
        f"{path.relative_to(SOURCE)}:{line}"
        for path in sorted(SOURCE.rglob("*.py"))
        if path.name != "_xraydb.py"
        for line in _imports_xraydb(ast.parse(path.read_text(), str(path)))
    ]
    assert offenders == [], "use pyrite.materials._xraydb.xraydb_locked()"


@pytest.fixture
def _cold_memos():
    """Clear PyRITE's memos so each round reaches the database again."""

    def clear():
        atomic.load_henke.cache_clear()
        atomic._chantler_bounds.cache_clear()
        atomic._scalar_f0.cache_clear()

    clear()
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield clear
    sys.setswitchinterval(previous)
    clear()


def _first_use(element):
    energies = atomic.chantler_native_energies(element)
    return energies, atomic._chantler_bounds(element), atomic._scalar_f0(element, 1.5)


def _race(elements):
    start = threading.Barrier(THREADS, timeout=30)
    errors: list[BaseException] = []
    results: list[tuple] = []

    def work(offset):
        start.wait()
        try:
            for k in range(len(elements)):
                element = elements[(k + offset) % len(elements)]
                results.append((element, _first_use(element)))
        except BaseException as error:  # noqa: BLE001 - the test reports any failure
            errors.append(error)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    return errors, results


def test_concurrent_first_use_queries_match_serial(_cold_memos):
    expected = {element: _first_use(element) for element in ELEMENTS}
    for _round in range(6):
        _cold_memos()
        errors, results = _race(ELEMENTS)
        assert errors == []
        assert len(results) == THREADS * len(ELEMENTS)
        for element, (energies, bounds, f0) in results:
            want = expected[element]
            assert energies.tobytes() == want[0].tobytes()
            assert bounds == want[1] and f0 == want[2]


def test_gate_is_reentrant():
    with _xraydb.xraydb_locked() as outer, _xraydb.xraydb_locked() as inner:
        assert outer is inner


def test_missing_chantler_table_is_the_only_skipped_element():
    assert atomic.chantler_native_energies("Np") is None  # Z = 93: no Chantler row
    assert atomic.chantler_native_energies("C").size > 0


def test_tabulation_grid_surfaces_database_failures(monkeypatch):
    def broken(element):
        raise RuntimeError("database session failure")

    monkeypatch.setattr(atomic, "load_henke", broken)
    info = {"basis": [("C", np.zeros(3))]}
    with pytest.raises(RuntimeError, match="database session failure"):
        _tabulation_mesh._cxr_tabulation_grid(info, [], 2000.0, 9000.0)
