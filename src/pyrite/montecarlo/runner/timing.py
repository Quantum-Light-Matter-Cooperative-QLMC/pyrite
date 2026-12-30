"""Driver-side phase timing for ``PYRITE_MC_TIMING`` profiling.

The accumulator lives only in the driver process; per-case transport and
spectrum deltas ride back on the result dicts and are stripped here.
"""

import sys
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum, auto
from time import perf_counter

import numpy as np

from ..transport.continuation import pop_continuation_stats
from .chunking import _RESOURCE_POLICY, SMALL_POOL_CASES
from .recovery import RECOVERY_KEYS
from .shard_scoring import SHARD_SCORING_KEY


def _zero_time():
    return 0.0


def phase_clock(enabled):
    """Choose the clock once for a series of optional host timings."""
    return perf_counter if enabled else _zero_time


def allocator_pool_metrics(backend):
    """Private allocator-pool metrics that a timed GPU case rides back on."""
    stats = backend.allocator_stats()
    return {
        "_allocator_used_mib": stats["used_mib"],
        "_allocator_reserved_mib": stats["reserved_mib"],
        "_allocator_peak_mib": stats["peak_mib"],
        # Additive legacy aliases keep cxr.performance.v1 readers valid.
        "_cupy_pool_used_mib": stats["used_mib"],
        "_cupy_pool_reserved_mib": stats["reserved_mib"],
        "_cupy_pool_peak_mib": stats["peak_mib"],
        "_backend": backend.name,
        "_backend_vendor": backend.vendor,
        "_backend_device": backend.device.name,
    }


class _TimingMode(Enum):
    SUMMARY = auto()


_SUMMARY_TIMING = ContextVar("pyrite_summary_timing", default=False)


@contextmanager
def summary_timing(enabled):
    token = _SUMMARY_TIMING.set(enabled)
    try:
        yield
    finally:
        _SUMMARY_TIMING.reset(token)


class _TimingAgg:
    """Main-process accumulator for PYRITE_MC_TIMING phase profiling.

    Lives only in the driver process (never pickled). Per-case transport and
    spectrum deltas ride back on the phase dicts (workers -> main for transport);
    the GPU-idle wait is measured directly in run_cases' pipeline loop. ``collect``
    both records and strips the private keys so stored results stay clean.
    """

    def __init__(self):
        self.transport: list[float] = []  # worker compute time for _transport_case
        self.spectrum: list[float] = []  # _spectrum_case body (GPU work in main proc)
        self.wait: list[float] = []  # driver blocked on the transport future (GPU idle)
        self.transport_total = 0.0
        self.spectrum_total = 0.0
        self.wait_total = 0.0

    def collect(self, out, *, wait_seconds=None):
        """Strip private metrics, accumulate them, and return one profile update."""
        histories = out.pop("_transport_histories", None)
        setup = out.pop("_t_spectrum_setup", None)
        reduction = out.pop("_t_reduction", None)
        t = out.pop("_t_transport", None)
        if t is not None:
            self.transport.append(t)
            self.transport_total += t
        s = out.pop("_t_spectrum", None)
        if s is not None:
            self.spectrum.append(s)
            self.spectrum_total += s
        if wait_seconds is not None:
            self.wait.append(wait_seconds)
            self.wait_total += wait_seconds
        retries = out.pop("_gpu_oom_retries", 0)
        chunk_metrics = {
            key[1:]: out.pop(key)
            for key in (
                *RECOVERY_KEYS,
                "_line_gpu_oom_retries",
                "_brem_gpu_oom_retries",
                "_generic_gpu_oom_retries",
                "_attempted_spec_chunk",
                "_effective_spec_chunk",
                "_attempted_brem_chunk",
                "_effective_brem_chunk",
                "_attempted_characteristic_chunk",
                "_effective_characteristic_chunk",
                "_learned_spec_chunk",
                "_line_axis_nodes",
                "_brem_axis_nodes",
                "_segments",
                "_line_tab_points",
                "_line_table_mib",
                "_host_rss_mib",
                "_host_rss_peak_mib",
            )
            if key in out
        }
        pool = {
            key[1:]: out.pop(key)
            for key in (
                "_cupy_pool_used_mib",
                "_cupy_pool_reserved_mib",
                "_cupy_pool_peak_mib",
                "_allocator_used_mib",
                "_allocator_reserved_mib",
                "_allocator_peak_mib",
                "_backend",
                "_backend_vendor",
                "_backend_device",
            )
            if key in out
        }
        fallback_reason = out.pop("_backend_fallback_reason", None)
        streamed = out.pop("_t_streamed", None)
        grid_pass = out.get("_streamed_line_grid_pass") or (
            out.get(SHARD_SCORING_KEY, {}).get("grid_pass") or {}
        )
        spill_bytes = grid_pass.get("spill_peak_bytes")
        # Continuation quantum/lanes of the passes since the last case (#1396);
        # a GPU run transports in this process, one case at a time.
        chunk_metrics.update(pop_continuation_stats())
        return {
            "timed_case_count": max(len(self.transport), len(self.spectrum)),
            "transport_seconds": t,
            "transport_histories": histories,
            "spectrum_setup_seconds": setup,
            "reduction_seconds": reduction,
            "spectrum_seconds": s,
            "driver_wait_seconds": wait_seconds,
            "transport_case_count": len(self.transport),
            "spectrum_case_count": len(self.spectrum),
            "transport_seconds_total": self.transport_total,
            "spectrum_seconds_total": self.spectrum_total,
            **({"driver_wait_seconds_total": self.wait_total} if self.wait else {}),
            "gpu_oom_retry_count": retries + chunk_metrics.get("transport_gpu_oom_retries", 0),
            **({"backend_fallback_reason": fallback_reason} if fallback_reason is not None else {}),
            **(
                {"spectrum_segment_rows": out["n_segments"]}
                if s is not None and "n_segments" in out
                else {}
            ),
            **(
                {"streamed_seconds": streamed, "streamed_segment_rows": out.get("n_segments")}
                if streamed is not None
                else {}
            ),
            **({"grid_spill_peak_bytes": spill_bytes} if spill_bytes else {}),
            **chunk_metrics,
            **pool,
        }

    def report(self, mode, nw):
        """Print the phase split, GPU-idle fraction, and pipeline verdict to stderr."""
        _report_timing(self, mode, nw)


def _fmt_ms(xs):
    """(mean, median, n) formatted in ms, or '(none)' for an empty series."""
    a = np.asarray(xs, dtype=float)
    if a.size == 0:
        return "        (none)        "
    return f"mean {a.mean() * 1e3:8.2f} ms  median {np.median(a) * 1e3:8.2f} ms  (n={a.size})"


def _report_timing(agg, mode, nw):
    tr = np.asarray(agg.transport, dtype=float)
    sp = np.asarray(agg.spectrum, dtype=float)
    wt = np.asarray(agg.wait, dtype=float)
    lines = [
        "",
        f"[pyrite-timing] mode={mode}  cases={max(tr.size, sp.size)}  workers={nw}",
        f"  transport (worker compute) : {_fmt_ms(tr)}",
        f"  spectrum  (GPU/main proc)  : {_fmt_ms(sp)}",
    ]
    if wt.size:
        lines.append(f"  driver wait on transport   : {_fmt_ms(wt)}")
        # GPU-idle fraction: of the driver's serial timeline (spectrum work +
        # blocking on the transport future), the share spent waiting. This is the
        # Gate-0 decision metric -- transport hidden behind spectrum => low.
        denom = wt.sum() + sp.sum()
        idle = wt.sum() / denom if denom else float("nan")
        # Warmup (pool fill + first-touch CUDA alloc/JIT) inflates the first ~nw
        # waits; report steady state too for the real production picture.
        drop = min(nw, max(0, wt.size - 1))
        wt_ss, sp_ss = wt[drop:], sp[drop:]
        denom_ss = wt_ss.sum() + sp_ss.sum()
        idle_ss = wt_ss.sum() / denom_ss if denom_ss else float("nan")
        lines.append(
            f"  GPU-idle fraction          : {idle:6.1%}  (all cases)"
            f"   |   {idle_ss:6.1%}  (steady state, first {drop} dropped)"
        )
        if sp.size and tr.size:
            feed = np.median(tr) / nw  # per-case transport throughput of the pool
            bound = "SPECTRUM-bound" if np.median(sp) > feed else "TRANSPORT-bound"
            lines.append(
                f"  pipeline balance           : {bound}  "
                f"(median spectrum {np.median(sp) * 1e3:.1f} ms vs "
                f"transport/nw {feed * 1e3:.1f} ms)"
            )
        # Gate-0 verdict per docs/repo-design/compute/compute-performance-optimization.md.
        ref_idle = idle_ss if np.isfinite(idle_ss) else idle
        if ref_idle < 0.20:
            verdict = (
                "Branch A (accelerate the spectrum phase) is the production path; "
                "transport speedups (Branch B) are capped near the idle fraction."
            )
        elif ref_idle >= 0.25:
            verdict = (
                "transport pool cannot feed the card -- Branch B (faster transport) "
                "helps production too; do it alongside Branch A."
            )
        else:
            verdict = "20-25% idle: borderline -- Branch A first, re-measure before Branch B."
        lines.append(f"  Gate-0 verdict             : {verdict}")
    else:
        lines.append("  (CPU-only mode: no GPU phase. Split sizes the Branch B / mode-2 payoff.)")
    if _RESOURCE_POLICY.gpu and _RESOURCE_POLICY.pool_peak_bytes:
        cadence = (
            f"every {_RESOURCE_POLICY.free_every} cases"
            if _RESOURCE_POLICY.free_every > 1
            else "per case"
        )
        if _RESOURCE_POLICY.reuse_pool_bytes:
            limit = _RESOURCE_POLICY.reuse_pool_bytes / (1 << 20)
            cadence += f", up to {SMALL_POOL_CASES} at or below {limit:g} MiB with headroom"
        wm = (
            f", watermark {_RESOURCE_POLICY.free_watermark_mb} MB"
            if _RESOURCE_POLICY.free_watermark_mb > 0
            else ""
        )
        lines.append(
            f"  CuPy pool peak (reserved)  : {_RESOURCE_POLICY.pool_peak_bytes / (1 << 20):8.1f} MB"
            f"   (free {cadence}{wm})"  # A2 operational watermark: must stay bounded
        )
    lines.append("")
    print("\n".join(lines), file=sys.stderr, flush=True)
