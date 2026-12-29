"""Pair the previous fast reducer with production, plus optional audit variants."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import numpy as np

from pyrite.montecarlo.spectrum import _brem_cpu_fast as photons
from pyrite.montecarlo.spectrum import _fast_scoring as scoring
from pyrite.montecarlo.spectrum.cxr import _fast_dense as dense
from pyrite.montecarlo.spectrum.cxr import _fast_lines as lines
from pyrite.montecarlo.spectrum.cxr import _node_window as window

from .continuum import smooth

# Non-default configurations are confined to this check.
_WINGS = {"direct": (-1.0, 0.0), "plain": (100.0, 0.0), "short": (25.0, 0.0)}
_BLOCKS = {
    "tight": (24, 64, 4.0, 0.5, False),
    "wide": (12, 32, 8.0, 1.0, False),
    "low_poly": (8, 16, 4.0, 0.5, True),
}


def _observe_rows(original, calls):
    def observe(centres, slopes, weights, grid, tail, target):
        keep = original(centres, slopes, weights, grid, tail, target)
        if keep is not None:
            _, lo, hi, *_ = window.row_window_plan(tail, centres, slopes)
            cells = np.maximum(0, hi - lo + 1)
            calls.append(
                dict(
                    n=len(grid),
                    rows=len(slopes),
                    eligible=keep.sum(),
                    old_sinc=cells.sum(),
                    converted_cells=cells[keep].sum(),
                )
            )
        return keep

    return observe


def _observe_photons(original, calls):
    def observe(rows, weights, energy, mu, table, out):
        with patch.object(photons, "_sample", wraps=photons._sample) as sample:
            used = original(rows, weights, energy, mu, table, out)
        if used:
            ids = np.concatenate([call.args[0] for call in sample.call_args_list])
            calls.append(dict(n=len(energy), rows=len(rows[0]), used=len(ids)))
        return used

    return observe


class FastMath:
    def __init__(self, *, coarse="guarded", order="medium_poly", continuum="focus8"):
        self.coarse = coarse
        self.order = order
        self.continuum = continuum
        self.calls = {"coarse": [], "dense": [], "continuum": []}

    def work(self):
        return self.calls

    @contextmanager
    def scope(self, arm, *, observe=False, previous=True):
        if arm == "base":
            # Keep fast FMA, case identity, scheduling and all decisions
            # when reproducing the previous fast mode.
            if previous:
                with patch.object(scoring, "enabled", lambda kind: False):
                    yield
            else:
                yield
            return
        with ExitStack() as stack:
            if self.coarse != "guarded":
                stack.enter_context(patch.object(lines, "_WING", _WINGS[self.coarse]))
            if self.order != "medium_poly":
                stack.enter_context(patch.object(dense, "_BLOCK", _BLOCKS[self.order]))
            if self.continuum == "original":
                stack.enter_context(patch.object(photons, "try_spectrum", lambda *args: False))
            elif self.continuum != "focus8":
                variant = partial(smooth, anchors=self.continuum == "knots_focus16")
                stack.enter_context(patch.object(photons, "_interpolate", variant))
            # Collect work on the first warm-up. Timed default trials call
            # production directly and must reproduce the same digest.
            if observe:
                coarse = _observe_rows(lines._coarse, self.calls["coarse"])
                tree = _observe_rows(dense.dense_rows, self.calls["dense"])
                thin = _observe_photons(photons.try_spectrum, self.calls["continuum"])
                stack.enter_context(patch.object(lines, "_coarse", coarse))
                stack.enter_context(patch.object(dense, "dense_rows", tree))
                stack.enter_context(patch.object(photons, "try_spectrum", thin))
            yield
