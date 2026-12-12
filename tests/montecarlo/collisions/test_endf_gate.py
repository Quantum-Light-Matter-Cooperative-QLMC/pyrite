"""endf-parserpy tapes are opened only through one shared parser and lock (#2013).

endf-parserpy 0.19 creates and later unregisters one logging logger per
parser without logging's lock. A cold two-lane free-threaded run crashed in
logging's cache clear while lanes loaded EEDL bremsstrahlung tables at once.
"""

import ast
import logging
import pickle
import sys
import threading
from pathlib import Path

import pytest

import pyrite
from pyrite.montecarlo import _endf
from pyrite.montecarlo.eadl_relaxation import _load_eadl_relaxation, load_eadl_relaxation
from pyrite.montecarlo.spectrum.brem import (
    _parse_bremsstrahlung_file,
    load_bremsstrahlung_cross_sections,
)

SOURCE = Path(pyrite.__file__).parent
THREADS = 6
ELEMENTS = ("C", "Si")


def _imports_endf_parserpy(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "endf_parserpy" for alias in node.names):
                yield node.lineno
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split(".")[0] == "endf_parserpy":
                yield node.lineno


def test_only_the_gate_imports_endf_parserpy():
    offenders = [
        f"{path.relative_to(SOURCE)}:{line}"
        for path in sorted(SOURCE.rglob("*.py"))
        if path.name != "_endf.py"
        for line in _imports_endf_parserpy(ast.parse(path.read_text(), str(path)))
    ]
    assert offenders == [], "use pyrite.montecarlo._endf.endf_tape()"


def test_gate_is_reentrant():
    acquired = []
    with _endf._LOCK, _endf._LOCK:
        acquired.append(True)
    assert acquired == [True]


def _parser_loggers():
    return {name for name in logging.Logger.manager.loggerDict if name.startswith("EndfParserPy")}


def _clear():
    _parse_bremsstrahlung_file.cache_clear()
    _load_eadl_relaxation.cache_clear()


def _first_use(element):
    """Pickled tables: every array's bytes, dtype and shape."""
    return pickle.dumps(
        (load_bremsstrahlung_cross_sections(element), load_eadl_relaxation(element))
    )


def _race():
    start = threading.Barrier(THREADS, timeout=30)
    errors: list[BaseException] = []
    results: list[tuple] = []

    def work(offset):
        start.wait()
        try:
            for k in range(len(ELEMENTS)):
                element = ELEMENTS[(k + offset) % len(ELEMENTS)]
                results.append((element, _first_use(element)))
        except BaseException as error:  # noqa: BLE001 - the test reports any failure
            errors.append(error)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(300)
    return errors, results


@pytest.fixture
def cold_tables():
    try:
        expected = {element: _first_use(element) for element in ELEMENTS}
    except Exception as error:  # noqa: BLE001 - absent fetched datasets skip
        if type(error).__name__ == "DatasetNotFoundError":
            pytest.skip(str(error))
        raise
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield expected
    sys.setswitchinterval(previous)


def test_tapes_reuse_one_parser(cold_tables):
    loggers = _parser_loggers()
    for _round in range(3):
        _clear()
        for element in ELEMENTS:
            _first_use(element)
    assert _parser_loggers() == loggers
    assert _endf._PARSER is not None


def test_concurrent_cold_loads_match_serial(cold_tables):
    for _round in range(2):
        _clear()
        errors, results = _race()
        assert errors == []
        assert len(results) == THREADS * len(ELEMENTS)
        for element, got in results:
            assert got == cold_tables[element]
