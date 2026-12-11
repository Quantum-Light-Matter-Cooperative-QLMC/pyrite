"""Progress events of in-process simulation phases (#776, #1955).

Defined below the Monte Carlo runner, which emits them, and re-exported by
:mod:`pyrite.phases`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: Nominal share of a whole run spent in transport, for :attr:`run_fraction`.
TRANSPORT_SHARE = 0.1
#: Nominal shares of the spectrum phase, in run order, for :attr:`run_fraction`.
SPECTRUM_SHARES = (
    ("grid preparation", 0.15),
    ("trajectory checkpoint", 0.0),
    ("setup", 0.0),
    ("lines", 0.6),
    ("characteristic", 0.05),
    ("brem", 0.15),
    ("diffracted brem", 0.025),
    ("reduction", 0.025),
)


def _spectrum_bounds() -> dict[str, tuple[float, float]]:
    bounds, start = {}, 0.0
    for stage, share in SPECTRUM_SHARES:
        bounds[stage] = (start, start + share)
        start += share
    return bounds


_SPECTRUM_BOUNDS = _spectrum_bounds()
_SPECTRUM_ORDER = {stage: i for i, (stage, _) in enumerate(SPECTRUM_SHARES)}


def stages_completed_before(stage: str, counted: tuple[str, ...]) -> int:
    """How many ``counted`` stages run before ``stage``; 0 for an unknown stage."""
    position = _SPECTRUM_ORDER.get(stage)
    if position is None:
        return 0
    return sum(_SPECTRUM_ORDER[name] < position for name in counted)


@dataclass(frozen=True)
class SimulationProgress:
    """One progress update of a running simulation.

    ``phase="transport"`` reports electrons finished (``stage="electrons"``)
    after each transport batch. ``phase="spectrum"`` events come in two kinds:

    - a stage completion (``stage_fraction is None``) reports the completed
      spectrum stage (``"lines"``, ``"characteristic"``, ``"brem"``) as
      ``done`` of ``total`` such stages;
    - an in-stage update (``stage_fraction`` set) names the running stage,
      which may also be a preparation or reduction stage such as
      ``"grid preparation"``, with ``done`` stages completed so far. Its
      ``stage_fraction`` is monotone within the stage but not time-linear:
      nested loops (fiber passes, electron blocks, reflection rows, bin
      reductions) split their share equally among items. ``detail`` gives the
      loop positions, e.g. ``"history pass 2/2 · reflection rows 120/234"``.

    Updates arrive on the calling thread at most every 0.1 s between host
    work items; a single long kernel produces none while it runs.
    """

    phase: Literal["transport", "spectrum"]
    stage: str
    done: int
    total: int
    stage_fraction: float | None = None
    detail: str | None = None

    @property
    def fraction(self) -> float:
        """``done / total`` of this phase, in ``[0, 1]``."""
        return self.done / self.total if self.total else 1.0

    @property
    def run_fraction(self) -> float | None:
        """Nominal whole-run completion in ``[0, 1]``, for one progress bar.

        Transport fills the first 10 %; spectrum stages fill the rest at fixed
        nominal shares (lines 60 %, brem 15 %, grid preparation 15 %, ...).
        These are typical proportions of a crystalline run, not a time
        estimate. ``None`` for a stage without a nominal share.
        """
        if self.phase == "transport":
            return TRANSPORT_SHARE * self.fraction
        bounds = _SPECTRUM_BOUNDS.get(self.stage)
        if bounds is None:
            return None
        start, stop = bounds
        within = (
            stop if self.stage_fraction is None else start + (stop - start) * self.stage_fraction
        )
        return TRANSPORT_SHARE + (1.0 - TRANSPORT_SHARE) * within
