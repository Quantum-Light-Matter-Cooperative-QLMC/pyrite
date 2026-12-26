"""Experimental per-primary fiber roll on the existing per-hkl line route.

One supplied offset per incident primary, inherited by its cone-split
copies. No random state is consumed here. Coupling tables are independent
of roll; only the reciprocal vector and polarization pair vary by history.
The campaign scorer also uses this route for automatic grid and mass audits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from numbers import Integral

import numpy as np
from numba import njit, prange

from ...._backend import REAL, xp

SECTOR_RAD = math.pi / 3.0
# A dedicated SeedSequence spawn path, outside the small integer children used
# by transport, beam and mosaic. Versioned by fiber.FIBER_HISTORY_RNG.
FIBER_ROLL_STREAM = (0xF1527,)


@dataclass(frozen=True)
class HistoryRollSeed:
    """Transient seed for a sparse, global-primary-addressed sector roll."""

    seed: int

    def __post_init__(self):
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("history fiber roll seed must be a nonnegative integer")

    def for_ids(self, ids):
        """Counter 0 of each global primary; allocate only represented IDs."""
        from ...transport.kinematics import (
            _SM64_GOLDEN,
            _SM64_ONE,
            _SM64_S12,
            _U52_SCALE,
            _splitmix64_array,
        )

        ids = np.asarray(ids)
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0):
            raise ValueError("history fiber rolls require nonnegative integer global IDs")
        root = np.random.SeedSequence(int(self.seed), spawn_key=FIBER_ROLL_STREAM)
        key = root.generate_state(1, dtype=np.uint64)[0]
        # Same two unsigned hashes and open-interval 52-bit uniform as
        # counter_uniforms(root, ..., 1); sparse rather than a dense ID range.
        keys = _splitmix64_array(key + _SM64_GOLDEN * (ids.astype(np.uint64) + _SM64_ONE))
        draws = _splitmix64_array(keys + _SM64_GOLDEN)
        u = ((draws >> _SM64_S12).astype(np.float64) + 0.5) * _U52_SCALE
        return SECTOR_RAD * u


def validate_history_roll_request(request):
    """Fail closed outside the incoherent HOPG history-roll envelope."""
    rolls = request._fiber_history_rolls
    if rolls is None:
        return
    if (
        request.crystal != "hopg"
        or request.coherent
        or request.line_quadrature != "bin-mean"
        or request.temporal is not None
        or request.coefficient_capture is not None
        or request.layers is not None
        or request.groove is not None
        or request.sinc_cutoff is not None
        or request.mosaic_sampling not in ("quadrature", "history")
        or request.phase_retention is not None
    ):
        raise ValueError("history fiber rolls require incoherent bin-mean HOPG scoring")
    _validate_history_mosaic(request, rolls)
    if request.recip_miscut_rad is not None and request.recip_miscut_rad[0] != 0:
        raise ValueError("history fiber rolls do not yet support reciprocal miscut")
    for axis in (request.beam_uvw, request.surface_hkl):
        if axis is not None and (tuple(axis[:2]) != (0, 0) or axis[2] <= 0):
            raise ValueError("history fiber rolls require the positive c axis along sample +z")
    if any(tuple(hkl[:2]) == (0, 0) for hkl in request.hkl_list):
        raise ValueError("score basal reflections separately from history fiber rolls")
    if request.segments.get("cone_split") is not None:
        raise ValueError("history fiber rolls do not support detector cone splitting")
    _validate_primary_rolls(request, rolls)


def _validate_history_mosaic(request, rolls):
    """Require a common primary seed and valid sampled mosaic width."""
    if request.mosaic_sampling == "history" and (
        not isinstance(rolls, HistoryRollSeed)
        or request.mosaic_seed != rolls.seed
        or not request.mosaic_fwhm_rad
        or not math.isfinite(request.mosaic_fwhm_rad)
        or request.mosaic_fwhm_rad <= 0
    ):
        raise ValueError(
            "history fiber rolls with sampled mosaic require a common case seed and positive FWHM"
        )


def _validate_primary_rolls(request, rolls):
    """Validate global primary identity or an explicit sector-roll array."""
    if isinstance(rolls, HistoryRollSeed):
        # The two columns must agree within each population. Copy strata
        # carry the global primary lookup separately from their tally IDs.
        ids = xp.asarray(request.segments["elec_id"])
        root_ids = request.segments.get("electron_id")
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or bool(xp.any(ids < 0)):
            raise ValueError("history fiber rolls require global integer primary IDs")
        if root_ids is not None and not bool(xp.array_equal(ids, xp.asarray(root_ids))):
            raise ValueError("history fiber rolls require matching global primary ID columns")
        return
    angles = np.asarray(rolls, dtype=np.float64)
    ne = int(
        request.electron_limit if request.electron_limit is not None else request.segments["Ne"]
    )
    if (
        ne < 1
        or angles.shape != (ne,)
        or not np.isfinite(angles).all()
        or np.any((angles < 0.0) | (angles >= SECTOR_RAD))
    ):
        raise ValueError("expected one finite sector roll in [0, pi/3) per incident primary")


def primary_roll_rows(ids, rolls, *, xp):
    """Unique represented primary angles and inverse row map, on the backend.

    All escape pieces/substeps of a primary retrieve the same angle. IDs need
    not be contiguous or sorted. Missing primaries retain their denominator
    through the ordinary spectrum normalization.
    """
    ids = xp.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("history fiber rolls require integer primary IDs")
    if isinstance(rolls, HistoryRollSeed):
        if ids.size and bool(xp.any(ids < 0)):
            raise ValueError("history fiber rolls require nonnegative global primary IDs")
        unique, inverse = xp.unique(ids, return_inverse=True)
        host_ids = unique if xp is np else xp.asnumpy(unique)
        return xp.asarray(rolls.for_ids(host_ids)), inverse.reshape(-1)
    if ids.size and bool(xp.any((ids < 0) | (ids >= len(rolls)))):
        raise ValueError("history fiber rolls require global retained primary IDs")
    unique, inverse = xp.unique(ids, return_inverse=True)
    return xp.asarray(rolls, dtype=np.float64)[unique], inverse.reshape(-1)


def roll_vectors(g, cos_phi, sin_phi, *, xp, mosaic=None):
    """Rotate a sample-frame reciprocal vector about +z, then mosaic tilt.

    The order is R_m @ R_z(phi) @ g, exactly the scalar orientation route.
    Float64 orientation arithmetic precedes conversion to the line REAL dtype.
    """
    g = xp.asarray(g, dtype=np.float64)
    out = xp.stack(
        (
            cos_phi * g[0] - sin_phi * g[1],
            sin_phi * g[0] + cos_phi * g[1],
            xp.broadcast_to(g[2], cos_phi.shape),
        ),
        axis=1,
    )
    if mosaic is not None:
        out = out @ xp.asarray(mosaic, dtype=np.float64).T
    return out


#: Host rows from which :func:`polarization_rows` takes one parallel Numba
#: pass instead of about twenty NumPy row passes (#1978).
_HOST_POLARIZATION_MIN_ROWS = 4096


def polarization_rows(n_hat, g_rows, *, xp):
    """Row version of the scalar sigma/pi basis, on CPU or GPU."""
    n = xp.asarray(n_hat, dtype=np.float64)
    fallback = xp.cross(n, xp.asarray([0.0, 1.0, 0.0]))
    # The scalar fallback uses y. If n itself is y, use x instead to avoid
    # a zero polarization basis in that exceptional geometry.
    fallback = xp.where(
        xp.linalg.norm(fallback) < 1e-12, xp.cross(n, xp.asarray([1.0, 0.0, 0.0])), fallback
    )
    if xp is np and g_rows.ndim == 2 and g_rows.shape[0] >= _HOST_POLARIZATION_MIN_ROWS:
        g = np.ascontiguousarray(g_rows, dtype=np.float64)
        es, ep = np.empty_like(g), np.empty_like(g)
        _host_polarization_rows(n, fallback, g, es, ep)
        return es, ep
    normal = xp.cross(n, g_rows)
    length = xp.linalg.norm(normal, axis=1)
    normal = xp.where((length < 1e-12)[:, None], fallback, normal)
    es = normal / xp.linalg.norm(normal, axis=1)[:, None]
    ep = xp.cross(es, n)
    return es, ep / xp.linalg.norm(ep, axis=1)[:, None]


@njit(cache=True, inline="always")
def _cross3(a0, a1, a2, b0, b1, b2):  # pragma: no cover - numba
    # numpy.cross's operation order: a1 b2 - a2 b1, a2 b0 - a0 b2, a0 b1 - a1 b0.
    return a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0


@njit(cache=True, inline="always")
def _norm3(v0, v1, v2):  # pragma: no cover - numba
    # numpy.linalg.norm(axis=1) on three columns: sqrt((v0² + v1²) + v2²).
    return np.sqrt(v0 * v0 + v1 * v1 + v2 * v2)


@njit(cache=True, parallel=True, fastmath=False)
def _host_polarization_rows(n, fallback, g, es, ep):  # pragma: no cover - numba
    """:func:`polarization_rows` per row, in its NumPy operation order (bit-identical)."""
    n0, n1, n2 = n[0], n[1], n[2]
    for i in prange(g.shape[0]):
        v0, v1, v2 = _cross3(n0, n1, n2, g[i, 0], g[i, 1], g[i, 2])
        if _norm3(v0, v1, v2) < 1e-12:
            v0, v1, v2 = fallback[0], fallback[1], fallback[2]
        length = _norm3(v0, v1, v2)
        s0, s1, s2 = v0 / length, v1 / length, v2 / length
        es[i, 0], es[i, 1], es[i, 2] = s0, s1, s2
        p0, p1, p2 = _cross3(s0, s1, s2, n0, n1, n2)
        length = _norm3(p0, p1, p2)
        ep[i, 0], ep[i, 1], ep[i, 2] = p0 / length, p1 / length, p2 / length


def history_coupling_tables(st, build):
    """Reuse only orientation-independent coupling rows across scoring blocks.

    Unlike the batched geometry cache, the key is based on the content of
    the actual tabulation mesh, not the identity of the requested output
    axis. Never cache per-primary orientations or any scored contribution.
    The runner supplies its existing bounded, OOM-evictable fiber cache.
    """
    from hashlib import sha256

    req = st.request
    args = (req.crystal, req.hkl_list, st.E_tab, req.B_ang2, req.use_henke)
    cache = req._table_cache
    if cache is None:
        return build(*args)
    hkls = tuple(tuple(int(x) for x in hkl) for hkl in req.hkl_list)
    # emission_coupling_tables evaluates the thermal callable on -hkl.
    b = req.B_ang2
    thermal = (
        tuple(float(b(tuple(-x for x in hkl))) for hkl in hkls)
        if callable(b)
        else None
        if b is None
        else float(b)
    )
    mesh = np.ascontiguousarray(st.E_tab, dtype=np.float64)
    device = None if xp is np else int(xp.cuda.Device().id)
    key = (
        "fiber-history-couplings-v1",
        xp.__name__,
        device,
        np.dtype(REAL).str,
        req.crystal,
        hkls,
        thermal,
        bool(req.use_henke),
        mesh.shape,
        sha256(mesh.tobytes()).digest(),
    )
    tables = cache.get(key)
    if tables is None:
        tables = build(*args)
        cache[key] = tables
    return tables


def tilt_terms(tilts, *, xp):
    """One draw's Rodrigues coefficients, shared by all reflections on device."""
    dx, dy = xp.asarray(tilts, dtype=np.float64).T
    angle = xp.hypot(dx, dy)
    small = angle < 1e-15
    safe = xp.where(small, 1.0, angle)
    return (
        xp.where(small, 0.0, dx / safe),
        xp.where(small, 0.0, dy / safe),
        xp.sin(angle),
        1.0 - xp.cos(angle),
    )


def apply_history_tilt(g_rows, terms, *, xp):
    """Row-wise R_m(dx,dy) @ g, after roll; no dense rotation matrices."""
    kx, ky, sin_a, one_minus_cos = terms
    gx, gy, gz = g_rows.T
    kg = xp.stack((ky * gz, -kx * gz, -ky * gx + kx * gy), axis=1)
    kkg = xp.stack((ky * kg[:, 2], -kx * kg[:, 2], -ky * kg[:, 0] + kx * kg[:, 1]), axis=1)
    return g_rows + sin_a[:, None] * kg + one_minus_cos[:, None] * kkg


def _history_geometry(g, c, s, n_hat, *, xp, fused, mosaic=None, terms=None):
    if fused:
        from ._history_geometry_gpu import fused_history_geometry

        return fused_history_geometry(g, c, s, n_hat, mosaic=mosaic, terms=terms)
    gh = roll_vectors(g, c, s, xp=xp, mosaic=mosaic)
    if terms is not None:
        gh = apply_history_tilt(gh, terms, xp=xp)
    return gh, *polarization_rows(n_hat, gh, xp=xp)


def _history_orientation_rows(st, c, s, *, xp):
    """Yield reflection index, invariant g², oriented-row builder and weight.

    The builder is a no-argument callable, so the rows can be oriented on
    the thread that consumes them (#1970).
    """
    from ....materials.crystal import reciprocal_g_vector
    from ._history_geometry_gpu import history_stage_route

    fused = history_stage_route().startswith("cuda-fused-")
    # Upload the detector direction once, not once per reflection.
    n_hat = xp.asarray(st.n_hat, dtype=np.float64) if fused else st.n_hat

    reflections = []
    for hkl in st.request.hkl_list:
        g, _ = reciprocal_g_vector(hkl, st.info["lattice"])
        if st.R_orient is not None:
            g = st.R_orient @ g
        reflections.append((g, float(g @ g)))
    sampled = st.mosaic_sampled
    if sampled is not None:
        # Both sampled_mosaic and primary_roll_rows use the sorted unique
        # IDs of the SAME clipped/expanded segment rows. Their history axes
        # therefore agree, including for missing or step-major primaries.
        # Tilt draws are shared with the basal scorer through its existing
        # mosaic stream; the independent fiber roll stream is unchanged.
        if sampled.tilts.shape[0] != c.size:
            raise RuntimeError("sampled mosaic and fiber history populations disagree")
        for draw in range(sampled.draws):
            terms = tilt_terms(sampled.tilts[:, draw, :], xp=xp)
            for i, (g, g2) in enumerate(reflections):
                geometry = partial(
                    _history_geometry, g, c, s, n_hat, xp=xp, fused=fused, terms=terms
                )
                yield i, g2, geometry, 1.0 / sampled.draws
        return
    orientations = ((None, 1.0),) if st.mosaic_quad is None else st.mosaic_quad
    orientations = tuple(
        (None if m is None else xp.asarray(m, dtype=np.float64), w) for m, w in orientations
    )
    # Keep the existing deterministic accumulation order unchanged.
    for i, (g, g2) in enumerate(reflections):
        for mosaic, weight in orientations:
            geometry = partial(_history_geometry, g, c, s, n_hat, xp=xp, fused=fused, mosaic=mosaic)
            yield i, g2, geometry, weight


def _prepared_history_rows(st, route):
    """Share one sector roll per global primary across screening and scoring.

    For sampled rolls the seed and parent ID fix a uniform angle in
    [0, pi/3) radians. Only the orientation follows the parent. Copy IDs
    still index mass bins. Without splitting each primary is its own parent.
    See the fixed-count derivation in line-scoring-roulette.md.

    Validation: line-scoring-roulette
    """
    from ._history_population import memo_population
    from ._mosaic_sampled import orientation_primary_ids

    rolls = st.request._fiber_history_rolls
    sampled = st.mosaic_sampled
    parents = st.request.segments.get("_mosaic_copy_parents")
    if (
        (parents is not None or route in ("cuda-fused-reuse-v1", "cuda-fused-batch-v1"))
        and isinstance(rolls, HistoryRollSeed)
        and sampled is not None
        and sampled.primary_ids is not None
    ):
        # mosaic_orientations already resolved the parent or adaptive offset.
        # Its sorted unique IDs and inverse map address exactly these rows.
        ids = sampled.primary_ids
        angles = memo_population(
            "roll", ids, (rolls.seed,), lambda: rolls.for_ids(ids), bytes_per_id=8
        )
        return xp.asarray(angles), xp.asarray(sampled.row_history).reshape(-1)
    # Keep copy IDs for mass bins. Only the roll draw follows the global
    # parent, including after a row subset or a nonzero block start (#1535).
    ids = (
        orientation_primary_ids(st.seg_elec_id, st.request.truncation_audit)
        if parents is None
        else xp.asarray(parents)[st.seg_elec_id]
    )
    return primary_roll_rows(ids, rolls, xp=xp)


@njit(cache=True, inline="always")
def _history_dot(a, b):  # pragma: no cover - numba
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True, parallel=True, fastmath=False)
def _host_history_gather(g, es, ep, rows, n_hat):  # pragma: no cover - numba
    """Gather FP64 geometry and contract in the elementwise NumPy order."""
    n = rows.size
    G = np.empty((n, 3), dtype=np.float64)
    ES = np.empty_like(G)
    EP = np.empty_like(G)
    ndg = np.empty(n, dtype=np.float64)
    ges = np.empty_like(ndg)
    gep = np.empty_like(ndg)
    for i in prange(n):
        j = rows[i]
        for k in range(3):
            G[i, k], ES[i, k], EP[i, k] = g[j, k], es[j, k], ep[j, k]
        ndg[i] = _history_dot(G[i], n_hat)
        ges[i] = _history_dot(G[i], ES[i])
        gep[i] = _history_dot(G[i], EP[i])
    return G, ES, EP, ndg, ges, gep


def accumulate_history_rolls(st, tables, accumulate_reflection, mu_tables, parts=None):
    """One coupling row per reflection, one roll per represented primary.

    Mosaic tilts are either deterministic quadrature or K counter-addressed
    draws of the existing sampled-mosaic route. No history x reflection x
    energy tensor is materialized. Each draw retains weight 1/K.

    ``parts`` is an optional ``(lines, commit)`` split of
    ``accumulate_reflection`` whose ``lines`` reads ``st`` only. With it and
    more than one :func:`history_row_workers`, rows are oriented and their
    lines built on a bounded thread pool, then committed in the sequential
    row order, so the commits and their sums are bitwise unchanged (#1970).
    """
    from ._history_geometry_gpu import history_stage_route

    route = history_stage_route()
    rolls, rows = _prepared_history_rows(st, route)
    if not rows.size:
        return
    c, s = xp.cos(rolls), xp.sin(rolls)
    if route == "cuda-fused-batch-v1":
        from ._history_batch import accumulate_history_batched, can_batch_history

        if can_batch_history(st):
            accumulate_history_batched(st, tables, c, s, rows, mu_tables)
            return
    gather = route in ("cuda-fused-gather-v1", "cuda-fused-reuse-v1", "cuda-fused-batch-v1")
    items = _history_orientation_rows(st, c, s, xp=xp)
    workers = history_row_workers() if parts is not None and xp is np else 1
    if parts is None or workers == 1:
        for item in items:
            accumulate_reflection(*_reflection_args(st, tables, mu_tables, rows, gather, item))
        return
    lines, commit = parts

    def build(item):
        return lines(*_reflection_args(st, tables, mu_tables, rows, gather, item))

    _ordered_map(build, items, lambda built: commit(st, built), workers)


#: Most threads building history rows concurrently (#1970); 1 keeps rows on
#: the scorer's thread. Off by default: on Queen (16 CPUs, tutorial 01) four
#: workers ran 2.5 s slower than the background flush alone and added ~0.4 GB,
#: as they compete with the flush's Numba team; locally they helped.
HISTORY_ROW_WORKERS = 1


def history_row_workers() -> int:
    """Row-building threads: half the Numba team, which a flush shares, within the cap.

    Numba's team size already reflects ``HostResources(threads=...)``. One
    thread unless Numba's threading layer accepts concurrent launches.
    """
    import numba

    from ..._host_limits import thread_limit
    from ._bin_queue import concurrent_numba_launches

    if not concurrent_numba_launches():
        return 1
    return thread_limit(min(HISTORY_ROW_WORKERS, max(1, numba.get_num_threads() // 2)))


def _ordered_map(build, items, commit, workers):
    """``commit(build(item))`` for each item in order, building up to ``workers`` ahead."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pyrite-rows") as pool:
        pending = deque()
        try:
            for item in items:
                pending.append(pool.submit(build, item))
                if len(pending) > workers:
                    commit(pending.popleft().result())
            while pending:
                commit(pending.popleft().result())
        finally:
            for future in pending:
                future.cancel()


def _reflection_args(st, tables, mu_tables, rows, gather, item):
    """Orient one ``(reflection, roll)`` item on the represented rows: reflection arguments."""
    from ._history_geometry_gpu import fused_history_gather
    from ._kernels import _matvec3, _rowdot3

    i, g2, geometry, weight = item
    geometry = geometry()
    if gather:
        G, ES, EP, ndg, ges, gep = fused_history_gather(geometry, rows, st.n_hat_d)
    elif xp is np and rows.size >= 16_384:
        G, ES, EP, ndg, ges, gep = _host_history_gather(*geometry, rows, st.n_hat_d)
    else:
        G, ES, EP = (a.astype(REAL, copy=False)[rows] for a in geometry)
        ndg, ges, gep = _matvec3(G, st.n_hat_d), _rowdot3(G, ES), _rowdot3(G, EP)
    chi_re, chi_im, u_re, u_im = tables
    return (
        st,
        G,
        ES,
        EP,
        REAL(g2),
        ndg,
        ges,
        gep,
        chi_re[i],
        chi_im[i],
        u_re[i],
        u_im[i],
        weight,
        mu_tables,
    )
