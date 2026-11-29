"""Build-local memoization of immutable shell preparation inputs.

Only scalar-keyed private host preparation calls use this cache. It is empty
for each table build, including nested builds, and discarded on exceptions.
No cache entries persist across builds or catalog refreshes. Existing outer
shell-table and node caches retain their original behavior.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import cast

_PREPARATION: ContextVar[dict[tuple[object, ...], object] | None] = ContextVar(
    "shell_preparation", default=None
)


@contextmanager
def _shell_preparation_scope() -> Generator[None]:
    """Limit input reuse to a single synchronous shell-table construction."""
    token = _PREPARATION.set({})
    try:
        yield
    finally:
        _PREPARATION.reset(token)


def _scope_cached[**P, T](function: Callable[P, T]) -> Callable[P, T]:
    """Memoize successful preparation calls only inside the current build."""

    @wraps(function)
    def call(*args: P.args, **kwargs: P.kwargs) -> T:
        memo = _PREPARATION.get()
        if memo is None:
            return function(*args, **kwargs)
        key = (function, args, tuple(sorted(kwargs.items())))
        if key not in memo:
            memo[key] = function(*args, **kwargs)
        return cast("T", memo[key])

    return call
