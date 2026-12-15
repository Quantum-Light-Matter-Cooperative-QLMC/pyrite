"""Independent brem-prefix stopping on the shared electron transport (#366)."""

from dataclasses import replace

from ..._precision import sampling_model
from ..._util.env import env_value
from .adaptive import StoppingMonitor, case_measure
from .adaptive_report import monitor_work_attribution


class IndependentStoppingMonitor:
    """Apply the scalar rule separately, freezing only the brem prefix.

    CXR moments continue while brem is unfinished: its population must contain
    the entire brem prefix. At a CXR maximum the transport stops regardless.
    Each scalar uses the Chan/RSE estimators and guards of StoppingMonitor on
    its own decision points; the two grids are visited in electron order.
    Electrons past a brem freeze run to the line cutoff, so a freeze at
    ``d`` inside a chunk sets ``cut_at = d``: the driver keeps ``[0, d)`` and
    transports the rest again. Equal fixed bounds recover the joint rule;
    equal targets alone need not. Brem never enters the CXR stopping test (#1398); as a prefix it only
    delays the CXR stop to the first passing decision point at or after ``Ne_brem``.

    Validation: adaptive-sample-size-stopping
    """

    def __init__(
        self,
        settings,
        cxr_measure,
        brem_measure=None,
        clock=None,
        *,
        roulette_policy=None,
        diagnostics=(),
    ):
        self.settings = settings
        cxr = replace(
            settings,
            observables=("cxr",),
            brem_target_rse=None,
            brem_min_histories=None,
            brem_max_histories=None,
        )
        self.cxr = StoppingMonitor(cxr, cxr_measure, clock, roulette_policy=roulette_policy)
        self.brem = StoppingMonitor(
            settings.brem_policy(), brem_measure or cxr_measure, clock, diagnostics=diagnostics
        )
        self.replayed_transport = False
        self.realized = None
        self.stop_reason = None
        self.cut_at = None

    @property
    def brem_count(self):
        return self.brem.realized

    @property
    def measured(self):
        return self.cxr.measured

    def brem_chunk_limit(self, start: int, limit: int) -> int:
        """Cap speculative transport while the independent brem population is live."""
        # Each new pass resets the monitor when its first block arrives.
        cap = self.brem.settings.max_histories
        if (start == 0 or self.brem_count is None) and start < cap:
            return min(limit, cap)
        return limit

    def on_block(self, start, stop, block):
        if start == 0:
            self.brem._reset()
            self.realized = self.stop_reason = self.cut_at = None
        self.cxr.on_block(start, stop, block)
        if self.brem_count is None:
            self.brem.on_block(start, stop, block)

    def truncate(self, n):
        self.cxr.truncate(n)
        self.cut_at = None

    def next_point(self):
        points = [self.cxr.next_point()]
        if self.brem_count is None:
            points.append(self.brem.next_point())
        points = [point for point in points if point is not None]
        return min(points) if points else None

    def checkpoint_state(self):
        """Both stopping populations, including an already frozen brem prefix."""
        return dict(
            cxr=self.cxr.checkpoint_state(),
            brem=self.brem.checkpoint_state(),
            realized=self.realized,
            stop_reason=self.stop_reason,
            cut_at=self.cut_at,
            replayed_transport=self.replayed_transport,
        )

    def restore_checkpoint(self, state):
        self.cxr.restore_checkpoint(state["cxr"])
        self.brem.restore_checkpoint(state["brem"])
        for key in ("realized", "stop_reason", "cut_at", "replayed_transport"):
            setattr(self, key, state[key])

    @staticmethod
    def _visit(monitor, point, recheck_at=None):
        if monitor.next_point() != point:
            return False
        return monitor.should_stop(point, recheck_at)

    def should_stop(self, n, recheck_at=None):
        """Visit both grids in electron order up to ``n``; ``True`` on the shared stop.

        With ``recheck_at`` (realized-range replay) brem still decides at each
        of its points, since its freeze sets later cutoffs, while CXR folds and
        decides only at ``recheck_at``.
        """
        self.cut_at = None
        limit = min(n, self.measured)
        while (point := self.next_point()) is not None and point <= limit:
            froze = self.brem_count is None and self._visit(self.brem, point)
            cxr_done = self._visit(self.cxr, point, recheck_at)
            if cxr_done and self.brem_count is not None:
                self.realized = point
                self.stop_reason = (
                    "converged"
                    if self.cxr.stop_reason == self.brem.stop_reason == "converged"
                    else "max_electrons"
                )
                return True
            if froze and point < n:
                self.cut_at = point
                return False
        return False

    def record(self):
        record = self.cxr.record()
        record.update(
            precision=self.settings.to_dict(),
            observables=list(self.settings.observables),
            sampling_model=sampling_model(self.settings),
            realized_electrons=self.realized,
            realized_electrons_brem=self.brem_count,
            stop_reason=self.stop_reason,
            statistics_limited=self.stop_reason != "converged",
            replayed_transport=self.replayed_transport,
        )
        record["statistics"].update(
            (name, self.brem.reported_observable(name)) for name in self.brem.moments
        )
        populations = (("cxr", self.cxr), *((name, self.brem) for name in self.brem.moments))
        for name, monitor in populations:
            record["statistics"][name].update(
                target_rse=monitor.settings.target_rse,
                min_electrons=monitor.settings.min_histories,
                max_electrons=monitor.settings.max_histories,
                stop_reason=monitor.stop_reason,
                checks=monitor.checks,
                pilot=monitor.pilot,
                stopping_population="cxr" if monitor is self.cxr else "brem",
            )
        record["work_attribution"] = monitor_work_attribution(record)
        return record


def experimental_brem_prefix_cap(case) -> bool:
    """Admit the private scheduling experiment for ordinary primary histories."""
    return (
        env_value("PYRITE_EXPERIMENT_BREM_PREFIX_CAP") == "1"
        and case.get("secondary_threshold_eV") is None
        and case.get("cone_split") is None
    )


def case_stopping_monitor(case, settings, clock=None):
    """Build only the active population's emission monitor for each block.

    ``clock`` times the reported figure of merit (:class:`StoppingMonitor`).

    Validation: adaptive-sample-size-stopping
    """
    from ..._line_roulette import adaptive_roulette_policy

    policy = adaptive_roulette_policy(case, settings)
    if settings.brem_target_rse is None:
        return StoppingMonitor(
            settings,
            case_measure(case, settings, characteristic=True),
            clock,
            roulette_policy=policy,
            diagnostics=("characteristic",),
        )
    cxr = replace(
        settings,
        observables=("cxr",),
        brem_target_rse=None,
        brem_min_histories=None,
        brem_max_histories=None,
    )
    return IndependentStoppingMonitor(
        settings,
        case_measure(case, cxr),
        case_measure(case, settings.brem_policy(), characteristic=True),
        diagnostics=("characteristic",),
        clock=clock,
        roulette_policy=policy,
    )
