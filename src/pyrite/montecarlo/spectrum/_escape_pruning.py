"""Opt-in absorption pruning for positive, additive radiation estimators.

For an affine escape piece, tau(E,s) is affine in s. Its minimum is at an
endpoint. For a photon block use each layer's minimum attenuation coefficient
across the block: min(tau_start, tau_end) >= sum(path * min_mu). This remains
valid at absorption edges and for multilayer paths. A discarded piece thus
has transmission <= threshold at EVERY scored photon node in that block.
This bounds error relative to the *unattenuated* omitted source, not relative
to the escaping spectrum. No threshold is enabled by default.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from inspect import signature
from math import isfinite, log

import numpy as np

from ..._backend import REAL, xp


@dataclass(slots=True)
class EscapePruning:
    threshold: float
    photon_block: int | None
    characteristic_group: int | None
    route: str | None = None
    admission: bool = False
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    bypasses: dict[str, int] = field(default_factory=dict)
    admissions: dict[str, dict[str, int]] = field(default_factory=dict)
    dielectric_brem_calls: int = 0

    def bypass(self, reason: str) -> None:
        self.bypasses[reason] = self.bypasses.get(reason, 0) + 1

    def record_admission(self, family: str, admitted: bool) -> None:
        row = self.admissions.setdefault(family, {"admitted": 0, "refused": 0})
        row["admitted" if admitted else "refused"] += 1

    def record(self, family: str, before: int, after: int, energies: int = 1) -> None:
        row = self.counts.setdefault(
            family, {"calls": 0, "items": 0, "kept": 0, "pairs": 0, "kept_pairs": 0}
        )
        row["calls"] += 1
        row["items"] += before
        row["kept"] += after
        row["pairs"] += before * energies
        row["kept_pairs"] += after * energies


#: Matches the fused FP64 reducer's production cell floor (``_brem_fp64_fused``).
BREM_ADMISSION_MIN_CELLS = 1_000_000

_ACTIVE: ContextVar[EscapePruning | None] = ContextVar("escape_pruning", default=None)
_ADMITTED: ContextVar[bool] = ContextVar("escape_pruning_admitted", default=False)


@contextmanager
def suspend_escape_pruning():
    """Force analog scoring in a nested selection, certification or reference scope."""
    token = _ACTIVE.set(None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


@contextmanager
def escape_pruning_override(
    threshold: float,
    *,
    photon_block: int | None = None,
    characteristic_group: int | None = None,
    route: str | None = None,
    admission: bool = False,
):
    """Enable an experimental transmission cutoff for final incoherent scoring.

    Do not wrap transport, grid construction, reflection selection, exact-mass
    roulette pilots or adaptive monitors. Counts describe scoring work, not
    distinct histories; repeated photon blocks/copy strata count separately.
    """
    threshold = float(threshold)
    if not isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("escape threshold must be in (0, 1)")
    for size in (photon_block, characteristic_group):
        if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 1):
            raise ValueError("escape block sizes must be positive integers")
    policy = EscapePruning(threshold, photon_block, characteristic_group, route, admission)
    token = _ACTIVE.set(policy)
    admitted = _ADMITTED.set(False)  # a new policy decides its own admission
    try:
        yield policy
    finally:
        _ADMITTED.reset(admitted)
        _ACTIVE.reset(token)


def _piece_depth_lower(start, end, minimum, xp):
    """Avoid launching two matrix-vector operations for a single absorber."""
    if minimum.size == 1:
        return xp.minimum(start[:, 0], end[:, 0]) * minimum[0]
    return xp.minimum(start @ minimum, end @ minimum)


def piece_keep(path_start, path_end, mu, threshold, *, xp=np):
    """Keep rows that might transmit any photon in a supplied block.

    Unknown/nonphysical inputs are retained. Use FP64 and a small optical
    depth margin to avoid pruning at a floating-point threshold boundary.
    Geometry has already been split at every escape-face/layer switch.

    Validation: absorption-pruning-escape-bound
    """
    return _piece_screen(path_start, path_end, mu, threshold, xp=xp)[0]


def _piece_screen(path_start, path_end, mu, threshold, *, xp):
    """The existing decision plus its shared depth for an optional certificate."""
    mu = xp.asarray(mu, dtype=xp.float64)
    start = xp.asarray(path_start, dtype=xp.float64)
    end = xp.asarray(path_end, dtype=xp.float64)
    if mu.ndim != 2 or mu.shape[1] == 0 or not bool(xp.all(xp.isfinite(mu) & (mu >= 0))):
        return xp.ones(start.shape[0], dtype=bool), xp.zeros(start.shape[0], dtype=xp.float64)
    minimum = xp.min(mu, axis=1)
    valid = xp.all(xp.isfinite(start) & xp.isfinite(end) & (start >= 0) & (end >= 0), axis=1)
    lower = _piece_depth_lower(start, end, minimum, xp)
    limit = -log(threshold)
    return ~valid | ~xp.isfinite(lower) | (lower <= limit * 1.00001 + 1e-8), lower


def _policy_for(route: str) -> EscapePruning | None:
    policy = _ACTIVE.get()
    if policy is not None and policy.route not in (None, route):
        policy.bypass(f"{route}:outside_policy_route")
        return None
    return policy


def pruning_bremslib() -> bool:
    """Is this final spectrum eligible for experimental BremsLib blocking?"""
    policy = _ACTIVE.get()
    return (
        policy is not None
        and policy.route in (None, "bremslib")
        and (not policy.admission or _ADMITTED.get())
    )


@contextmanager
def _admitted_call():
    token = _ADMITTED.set(True)
    try:
        yield
    finally:
        _ADMITTED.reset(token)


def brem_admission_scope(grid, electron_band_weights, *, model, segments):
    """Decide admission once per top-level continuum call, or return None.

    The returned scope covers that call and its photon blocks: analog scoring
    on refusal, or one admitted decision that blocks do not re-evaluate
    against their narrower grids. The row count is the call's segment count,
    known before escape splitting; the fused dispatch re-judges real pieces.

    Validation: absorption-pruning-escape-bound
    """
    policy = _ACTIVE.get()  # route mismatches are recorded by the scorer itself
    if policy is None or policy.route not in (None, model):
        return None
    if not policy.admission or _ADMITTED.get():
        return None
    if electron_band_weights is not None:
        return None  # pruning already bypasses per-primary band scoring
    nodes = int(grid.size) if hasattr(grid, "size") else len(grid)
    reason = brem_admission_refusal(len(segments["L_ang"]), nodes, xp=xp, real=REAL, model=model)
    if reason is None:
        policy.record_admission("brem", True)
        return _admitted_call()
    policy.bypass(reason)
    policy.record_admission("brem", False)
    return suspend_escape_pruning()


def brem_call_plan(grid, photon_block, electron_band_weights, *, model, segments):
    """Return how to rescore one continuum call, or None to score it directly.

    ``model`` must be resolved (not ``"auto"``) so the policy route matches.
    Admission is decided first, then the existing photon blocking runs inside
    that decision.
    """
    scope = brem_admission_scope(grid, electron_band_weights, model=model, segments=segments)
    if scope is not None:
        return partial(_rescore_in_scope, scope)
    block = brem_block_size(grid, photon_block, electron_band_weights, model=model)
    return None if block is None else partial(_rescore_in_blocks, block)


def _call_arguments(score, arguments):
    return {name: arguments[name] for name in signature(score).parameters}


def _rescore_in_scope(scope, score, arguments):
    with scope:
        return score(**_call_arguments(score, arguments))


def _rescore_in_blocks(block, score, arguments):
    from .brem_blocks import blocked_brem_spectrum

    return blocked_brem_spectrum(
        score, {**_call_arguments(score, arguments), "photon_block": block}
    )


def brem_admission_refusal(rows, nodes, *, xp, real, model="bremslib"):
    """Workload admission (#1568), independent of the transmission threshold.

    Blocking and pruning are applied only where retained qualification
    measured a benefit: FP64 CuPy BremsLib with at least the fused reducer's
    cell floor. Thin, CPU and FP32 calls run the analog scorer. A refusal
    changes execution and omits the approximation; it never prunes more.

    Validation: absorption-pruning-escape-bound
    """
    if xp.__name__ != "cupy":
        return "brem:unadmitted_backend"
    if np.dtype(real) != np.dtype(np.float64):
        return "brem:unadmitted_precision"
    if model != "bremslib":  # only the fused BremsLib reducer was measured
        return "brem:unadmitted_model"
    if rows * nodes < BREM_ADMISSION_MIN_CELLS:
        return "brem:below_admission_cells"
    return None


def brem_block_size(grid, existing, electron_band_weights, *, model="bremslib"):
    policy = _policy_for(model)
    if policy is None or policy.photon_block is None or electron_band_weights is not None:
        return existing
    size = int(grid.size) if hasattr(grid, "size") else len(grid)
    if size <= policy.photon_block:
        return existing
    return policy.photon_block if existing is None else min(existing, policy.photon_block)


def stage_brem_before_pruning(stage, model, comp, tables, energy, owner, plasma_eV):
    """Validate and stage BremsLib against all original emitting pieces.

    Pruning must not hide missing tables or incident energies outside the
    strict dielectric transport coverage, even if every piece is opaque.
    """
    if model != "bremslib":
        return {}, {}
    return stage(comp, tables, energy[owner], strict=bool(plasma_eV))


def prune_brem_pieces(
    owner,
    fraction,
    start,
    end,
    mu,
    layer_mu,
    electron_band_weights,
    *,
    xp,
    plasma_eV=0.0,
    model="bremslib",
    certificate=None,
):
    """Drop continuum escape pieces opaque at every node of this call's grid.

    ``mu``/``layer_mu`` are the attenuation the scorer applies at the same
    nodes, so a dropped piece transmits at most the threshold everywhere.

    Validation: absorption-pruning-escape-bound
    """
    policy = _policy_for(model)
    if policy is None:
        return owner, fraction, start, end
    if electron_band_weights is not None:
        policy.bypass("brem:electron_band_weights")
        return owner, fraction, start, end
    # Dielectric suppression multiplies the nonnegative source by a factor
    # in [0, 1]; the escape bound is unchanged. Coverage was checked first.
    policy.dielectric_brem_calls += int(bool(plasma_eV))
    coeff = xp.stack(layer_mu, axis=0) if layer_mu else mu[None, :]
    mask, depth = _piece_screen(start, end, coeff, policy.threshold, xp=xp)
    if certificate is not None:
        certificate(owner, fraction, mask, depth, int(coeff.shape[0]))
    keep = xp.flatnonzero(mask)
    policy.record("brem", int(owner.size), int(keep.size), int(mu.size))
    if keep.size == owner.size:
        return owner, fraction, start, end
    return owner[keep], fraction[keep], start[keep], end[keep]


def score_characteristic_groups(score, table, response, mu, seg_e, seg_l, start, end, **kwargs):
    """Prune per elemental line group, preserving line order and normalization."""
    policy = _policy_for("characteristic")
    if policy is not None and kwargs.get("assembly_transmission") is not None:
        policy.bypass("characteristic:assembly")
        policy = None
    if policy is None:
        return score(table, response, mu, seg_e, seg_l, start, end, **kwargs)
    n = int(response.shape[1])
    group = policy.characteristic_group or max(1, n)
    out = xp.zeros(n, dtype=xp.float64)
    for first in range(0, n, group):
        sl = slice(first, min(first + group, n))
        coeff = mu[:, sl]
        keep = xp.flatnonzero(piece_keep(start, end, coeff, policy.threshold, xp=xp))
        policy.record("characteristic", int(seg_e.size), int(keep.size), int(coeff.shape[1]))
        if keep.size:
            options = dict(kwargs)
            if options.get("shell_weight") is not None:
                options["shell_weight"] = options["shell_weight"][keep]
            history_band = options.get("history_band")
            if history_band is not None:
                ids, mass, totals = history_band
                options["history_band"] = (ids[keep], mass[sl], totals)
            out[sl] = score(
                table,
                response[:, sl],
                coeff,
                seg_e[keep],
                seg_l[keep],
                start[keep],
                end[keep],
                **options,
            )
    return out


def _cxr_policy(st, *, count_bypass: bool = True) -> EscapePruning | None:
    policy = _policy_for("cxr-incoherent")
    if policy is None:
        return None
    req = st.request
    audit = req.truncation_audit or {}
    if (
        req.coherent
        or req.temporal is not None
        or req.components
        or any(key in audit for key in ("collect", "mass_only", "attribute"))
    ):
        if count_bypass:
            policy.bypass("cxr:coherent_temporal_components_or_audit")
        return None
    return policy


def _line_keep(transmission, fraction, threshold, xp):
    """Keep lines whose escape transmission may reach ``threshold`` (#1600).

    A line weight is linear in its piece-mean transmission, so a dropped line
    loses less than ``threshold`` times its unattenuated weight.

    Validation: absorption-pruning-escape-bound
    """
    # CXR multiplies transmission by a geometry-piece fraction. Do not mistake
    # small fractions for strong attenuation. Leave uncertain rows untouched.
    t = transmission.astype(xp.float64)
    f = fraction.astype(xp.float64)
    valid = xp.isfinite(t) & xp.isfinite(f) & (t >= 0) & (f > 0)
    return ~valid | (t >= threshold * f * (1.0 - 1e-5))


def cxr_batched_keep(st, blk, transmission, indices, n_g, *, xp):
    """Keep mask over a fused batched block's flat (piece, line) ``indices``.

    Validation: absorption-pruning-escape-bound
    """
    policy = _cxr_policy(st)
    if policy is None:
        return slice(None)
    t = transmission.reshape(-1)[indices]
    f = st.piece_fraction[blk.sb][indices // n_g]
    keep = _line_keep(t, f, policy.threshold, xp)
    policy.record("cxr", int(indices.size), int(xp.count_nonzero(keep)))
    return keep


def cxr_per_hkl_keep(st, transmission, fraction, good, *, xp, record=True):
    """Keep mask over one reflection's rows on the per-hkl route, within ``good``.

    Validation: absorption-pruning-escape-bound
    """
    policy = _cxr_policy(st)
    if policy is None:
        return good
    keep = good & _line_keep(transmission, fraction, policy.threshold, xp)
    if record:
        policy.record("cxr", int(xp.count_nonzero(good)), int(xp.count_nonzero(keep)))
    return keep


def queue_kept_lines(batch, lines, keep, unit):
    """Append only retained lines; edge auditing precedes this call."""
    if isinstance(keep, slice):
        batch.append(*lines)
        return
    chosen = keep[unit]
    e, a, w = (col[chosen] for col in lines)
    if e.size:
        batch.append(e, a, w)
