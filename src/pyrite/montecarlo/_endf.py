"""The one gate to endf-parserpy tapes (#2013).

endf-parserpy 0.19 builds a parser for every ``EndfFile`` opened without one.
Each Python parser registers a uniquely named ``logging`` logger, then removes
it from ``logging.Logger.manager.loggerDict`` by ``weakref.finalize`` without
taking the logging lock. Under free-threaded scoring lanes, a parser freed on
one lane while another lane's new parser called ``Logger.setLevel`` made
logging's cache clear raise ``RuntimeError: dictionary changed size during
iteration`` (King job 22656, a cold two-lane bremsstrahlung load). The parser's
instance counter and the slow-parser warning are unlocked process state too.

PyRITE opens every tape through :func:`endf_tape`. It reuses one process-wide
parser that is never freed and holds :data:`_LOCK` for the whole ``with``
body, because parsing a section mutates that parser. Every caller memoizes
its parsed tables per file revision, so the lock is taken once per new
element and tape, never per block. ``tests/montecarlo/collisions/test_endf_gate.py``
keeps every other module from importing endf-parserpy.
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from os import PathLike
from typing import Any

from endf_parserpy import EndfFile, EndfParserFactory

# Reentrant: a locked loader may reach another locked loader.
_LOCK = threading.RLock()
_PARSER: Any = None


@contextmanager
def endf_tape(path: str | PathLike[str], **options: Any) -> Generator[EndfFile]:
    """Open ``path`` with the shared parser and exclusive use of it.

    Read every section the caller needs inside the ``with`` body: lazy
    section access after it exits would parse without the lock.
    """
    global _PARSER
    with _LOCK:
        if _PARSER is None:
            _PARSER = EndfParserFactory.create(select="fastest")
        with EndfFile(path, parser=_PARSER, **options) as tape:
            yield tape
