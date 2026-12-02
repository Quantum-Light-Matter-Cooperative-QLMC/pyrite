"""Bound retained BremsLib speculation to one pending shell."""

from functools import partial

import numpy as np

from ..._backend import BACKEND, REAL, xp
from ..spectrum._selection_share_batch import (
    ShareBatchRefused,
    pairing_enabled,
    share_batch_scope,
    share_stats,
)
from ._selection_profile import selection_call
from .lattice_share import SelectionContinuum


def shell_share_callbacks(continuum, layer, shells):
    """Pair shell shares on a retained FP64 single-slab device selection.

    Every other route, including streamed selection, scores shells one at a time.
    """
    share = partial(continuum.share, layer)
    if not pairing_enabled() or xp.__name__ != "cupy" or REAL != np.float64:
        return shells, share
    if not isinstance(continuum, SelectionContinuum) or continuum._parts is not None:
        return shells, share
    segments, _, abs_layers, groove, _ = continuum._scene
    if (
        int(segments.get("n_layers", 1)) != 1
        or abs_layers is not None
        or groove is not None
        or segments.get("cone_split") is not None
        or continuum.case.get("radiative_model") not in (None, "bremslib-soft-hard")
    ):
        return shells, share
    pair = _ShellShareLookahead(
        shells,
        partial(continuum._share_tables, layer),
        partial(continuum._yield, layer, tabled_only=True),
        share_stats(),
    )
    return pair, pair.share


class _ShellShareLookahead:
    def __init__(self, shells, tables, score, stats):
        self.shells = iter(shells)
        self.tables = tables
        self.score = score
        self.stats = stats
        self.pending = None
        self.pending_yield = None
        self.enumeration_error = None

    def __iter__(self):
        return self

    def __next__(self):
        if self.enumeration_error is not None:
            error, self.enumeration_error = self.enumeration_error, None
            raise error
        if self.pending is None:
            return next(self.shells)
        shell, self.pending = self.pending, None
        return shell

    def _extra_tables(self):
        try:
            self.pending = next(self.shells, None)
        except Exception as error:
            # A converged selection never observes an error from its next shell.
            self.enumeration_error = error
        if self.pending is None:
            return None
        try:
            return self.tables(self.pending[1])
        except Exception:
            # If selected, this shell's ordinary path will stage it and report
            # any failure at the same point as serial scoring.
            return None

    def share(self, hkls):
        if self.pending_yield is not None:
            value, self.pending_yield = self.pending_yield, None
            return value
        tables = self.tables(hkls)
        if tables is None:
            return 0.0
        try:
            with share_batch_scope(self._extra_tables, self.stats):
                result = selection_call("share_scoring", self.score, tables)
        except ShareBatchRefused as error:
            if error.__cause__ is not None:
                from .. import runner

                runner._is_gpu_oom(error.__cause__)
                error.__cause__.__traceback__ = None
                error.__traceback__ = None
                BACKEND.release_memory()
            self.stats["retries"] += 1
        else:
            if np.ndim(result) == 0:
                return result
            value, self.pending_yield = result
            self.stats["batches"] += 1
            return value
        return selection_call("share_scoring", self.score, tables)
