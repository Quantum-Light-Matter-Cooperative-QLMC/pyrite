"""Scope experimental arithmetic to the final, opt-in CPU scores in one benchmark."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from pyrite._math_mode import active_math_mode
from pyrite.montecarlo.runner import absorption_pruning as ap
from pyrite.montecarlo.spectrum.cxr import _batched as batched
from pyrite.montecarlo.spectrum.cxr import _node_window as nw
from pyrite.montecarlo.spectrum.cxr import _per_hkl_reduce as per

from . import dense
from .coarse import Guarded, Packed
from .continuum import REFINE, Thin


class FastMath:
    def __init__(
        self, *, coarse="guarded", order="medium_poly", continuum="focus8", parallel=False
    ):
        if coarse == "guarded":
            self.coarse = Guarded(outer=True)
        else:
            cutoff = {"direct": -1.0, "short": 25.0, "plain": 100.0}[coarse]
            self.coarse = Packed(cutoff, True)
        self.parallel = dense.Parallel() if parallel else None
        self.tree = dense.FastTree(
            dense.MODES[order], self.parallel.fill if parallel else dense.fill
        )
        self.continuum = Thin(*REFINE[continuum]) if continuum else None

    def work(self):
        direct = self.coarse.direct.calls if isinstance(self.coarse, Guarded) else []
        # The complete index vectors are unnecessary for timing comparisons.
        photons = (
            [
                {k: d[k] for k in ("rows", "n", "used", "base_cells", "trial_cells", "repair")}
                for d in self.continuum.calls
            ]
            if self.continuum
            else []
        )
        return {
            "dense": self.tree.calls,
            "coarse": self.coarse.calls + direct,
            "continuum": photons,
            "workers": self.parallel.workers if self.parallel else [],
        }

    def rows(self, c, a, weights, g, targets, tail, target_ids):
        method = self.tree if len(g) >= 4096 else self.coarse
        return method.accumulate(c, a, weights, g, targets, tail, target_ids)

    @contextmanager
    def active(self):
        # The production scopes exclude the pilot, adaptive decisions and
        # single-pass selectors that already own the final result.
        lines = ap.final_lines
        photons = ap.final_continuum_pruning

        @contextmanager
        def score_lines():
            with lines(), ExitStack() as stack:
                if active_math_mode() == "fast" and ap._LINE_SESSION.get() is None:
                    for mod in (nw, per, batched):
                        stack.enter_context(
                            patch.object(mod, "accumulate_sincsq_windowed", self.rows)
                        )
                yield

        @contextmanager
        def score_continuum(case, sink):
            with photons(case, sink):
                if (
                    self.continuum
                    and active_math_mode() == "fast"
                    and case.get(ap.RECORD_KEY) is None
                ):
                    with self.continuum.context():
                        yield
                else:
                    yield

        with (
            patch.object(ap, "final_lines", score_lines),
            patch.object(ap, "final_continuum_pruning", score_continuum),
        ):
            yield
