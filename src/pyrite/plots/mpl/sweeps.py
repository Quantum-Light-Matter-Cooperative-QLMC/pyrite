"""sweeps

Sweep/metric figures: heatmaps, facets, metric-vs, scan overview.
"""

from itertools import product

import matplotlib.pyplot as plt
import numpy as np

from ...results import records_for_cases
from .._common import _metrics_map
from .._frames import (
    _AXIS_SPECS,
    _EXTRA_QUANTITIES,  # noqa: F401  -- re-exported via plots.__init__ (frozen export set)
    _FLUX_GATED,  # noqa: F401  -- re-exported via plots.__init__ (frozen export set)
    _HEATMAP_QUANTITIES,
    _METRIC_LABELS,
    _axis_disp,
    _axis_label,
    _effective_x,
    _ndistinct,
    _resolve_quantity,
    _value_label,
    heatmap_frame,
    metric_vs_frame,
    pick_hue,
    scan_mode,
)
from .._style import (
    COLORS,
    energy_color,
)


def _cell_edges(disp_vals):
    """Cell EDGES for pcolormesh from sorted display values: midpoints between
    neighbours (extrapolated at the ends), so NON-uniform axes (a handful of
    thicknesses or energies) get correct boundaries -- not just linspace tilts."""
    v = np.asarray(sorted(disp_vals), dtype=float)
    if v.size == 1:
        d = abs(v[0]) * 0.1 or 0.5
        return np.array([v[0] - d, v[0] + d])
    mids = 0.5 * (v[:-1] + v[1:])
    return np.concatenate([[v[0] - (mids[0] - v[0])], mids, [v[-1] + (v[-1] - mids[-1])]])


def _value_heatmap(recs, x, y, panel, value, value_label, cmap, auto_cxr, title):
    """Single-figure heatmap (or line plot, if ``auto_cxr`` and an axis is
    thin) of ``value(record)``, max-reduced per cell -- the ``value=`` mode of
    :func:`plot_heatmaps`, factored out so it doesn't clutter the
    quantities/cxr_metrics path above."""
    label = value_label or "value"
    if auto_cxr:
        nx = len({r["case"][x] for r in recs})
        ny = len({r["case"][y] for r in recs})
        if nx < 2 or ny < 2:
            cxr_x, thin = (x, y) if nx >= ny else (y, x)
            n_panel = len({r["case"][panel] for r in recs})
            hue = panel if n_panel > 1 else thin
            print(
                f"plot_heatmaps: axis {thin!r} has <2 values -> line plot "
                f"(value vs {cxr_x!r}, one line per {hue!r})."
            )
            hue_vals = sorted({r["case"][hue] for r in recs})
            div_x = _AXIS_SPECS.get(cxr_x, (None, 1.0))[1]
            fig, ax = plt.subplots(figsize=(8, 5))
            for j, hv in enumerate(hue_vals):
                hr = [r for r in recs if r["case"][hue] == hv]
                xs = sorted({r["case"][cxr_x] for r in hr})
                ys = [max(value(r) for r in hr if r["case"][cxr_x] == xv) for xv in xs]
                col = energy_color(hv, hue_vals) if hue == "E0_keV" else COLORS[j % len(COLORS)]
                ax.plot(
                    [v / div_x for v in xs],
                    ys,
                    "o-",
                    color=col,
                    lw=1.8,
                    label=_value_label(hue, hv),
                )
            ax.set_xlabel(_axis_label(cxr_x))
            ax.set_ylabel(label)
            ax.set_title(title or f"{label} (best per point)", fontsize=12)
            ax.grid(alpha=0.3)
            ax.legend(title=_AXIS_SPECS.get(hue, (hue,))[0], fontsize=9)
            fig.tight_layout()
            return [fig]

    panel_vals = sorted({r["case"][panel] for r in recs})
    panels = []
    for pv in panel_vals:
        er = [r for r in recs if r["case"][panel] == pv]
        xs = sorted({r["case"][x] for r in er})
        ys = sorted({r["case"][y] for r in er})
        xi = {v: i for i, v in enumerate(xs)}
        yi = {v: j for j, v in enumerate(ys)}
        best = {}  # (xv, yv) -> max value
        for r in er:
            ck = (r["case"][x], r["case"][y])
            v = value(r)
            if ck not in best or v > best[ck]:
                best[ck] = v
        Z = np.full((len(ys), len(xs)), np.nan)
        for (xv, yv), v in best.items():
            Z[yi[yv], xi[xv]] = v
        panels.append((pv, Z, _cell_edges(_axis_disp(x, xs)), _cell_edges(_axis_disp(y, ys))))
    finite = [Z[np.isfinite(Z)] for _, Z, _, _ in panels]
    finite = np.concatenate(finite) if any(a.size for a in finite) else np.array([0.0, 1.0])
    vmin, vmax = float(finite.min()), float(finite.max())
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(min(3.6 * len(panels) + 1.2, 12.0), 4.2),
        squeeze=False,
        constrained_layout=True,
    )
    im = None
    for ax, (pv, Z, xe, ye) in zip(axes.ravel(), panels, strict=False):
        im = ax.pcolormesh(xe, ye, Z, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f"{_AXIS_SPECS.get(panel, (panel,))[0]} = {_value_label(panel, pv)}")
        ax.set_xlabel(_axis_label(x))
        ax.set_ylabel(_axis_label(y))
    assert im is not None
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85)
    fig.suptitle(title or f"{label}    (best per cell)", fontsize=13)
    return [fig]


def plot_heatmaps(
    results,
    settings,
    cases=None,
    quantities=None,
    x="tilt_azim_deg",
    y="tilt_deg",
    panel="E0_keV",
    select="quality_line",
    rel_prominence=0.03,
    cxr_metric="sharpness",
    min_flux_frac=0.02,
    min_cxr_quality=0.2,
    *,
    value=None,
    value_label=None,
    value_cmap="viridis",
    auto_cxr=False,
    title=None,
    metrics=None,
):
    """Parametric heatmaps over ANY two swept parameters ``x`` x ``y``, one panel
    per value of ``panel``, one figure per quantity.

    For two axes that may or may not both sweep, prefer :func:`plot_scan`, which
    auto-picks this heatmap or a line plot from how many values each axis has;
    this function always draws the map (unless ``auto_cxr`` is set with
    ``value``, see below).

    ``x`` / ``y`` / ``panel`` are case-dict keys -- any of "tilt_deg",
    "tilt_azim_deg", "E0_keV", "thickness_ang", "B_ang2", ... The defaults
    reproduce the original map (azimuth x polar tilt, one panel per beam energy).
    Other critical scans are now one call::

        plot_heatmaps(res, s, x="thickness_ang", y="E0_keV", panel="tilt_deg")
        plot_heatmaps(res, s, x="tilt_deg", y="E0_keV", panel="tilt_azim_deg")

    When the sweep varies dimensions OTHER than x/y/panel, several records land in
    one cell; ``select`` (a results.selection_score mode, default
    "quality_line" = integrated line flux x line quality) picks the BEST record and the cell
    shows ITS metric -- i.e. "the best achievable here". For the default axes each
    cell is a single case, so the reduction is a no-op (matches the old maps).

    Default quantities (see results.cxr_metrics): the integrated coherent flux
    of ALL lines, the integrated flux under the single dominant
    line, that line's energy and FWHM, its share of the total flux, a
    line-definition quality map, and the total integrated flux. Maps that need NO
    peak (coherent_flux, total_flux) and the quality map are valid everywhere;
    the spacing-dependent sampled ``peak_flux`` remains available by explicit
    request. Dominant-line maps are gated by BOTH ``min_flux_frac`` (cell
    coherent flux below this fraction of the panel max -> no emission) AND
    ``min_cxr_quality`` (cxr_quality below this [0,1] -> no well-defined line:
    a broad ramp or a cluster of comparable peaks). Set either to 0 to disable.

    Pass ``cases`` (the current sweep from build_cases) to restrict to THIS
    sweep's configs -- otherwise a checkpoint accumulating several sweeps yields a
    sparse UNION of grids. Returns the list of figs.

    ``metrics`` is a precomputed ``_common._metrics_map`` for this sweep's
    records (computed once here when omitted and shared across every quantity's
    figure); :func:`plot_scan` passes its own map through.

    ``value`` bypasses ``quantities``/cxr_metrics/``select`` entirely: pass a
    ``callable(record) -> float`` and each cell shows the MAX of ``value`` over
    its records (there is no separate quality score -- the record achieving that
    max IS the "best" one). Produces exactly one figure, labelled
    ``value_label`` (colorbar/axis) on ``value_cmap``, with ``title`` as the
    suptitle (a generic default if omitted). With ``auto_cxr=True`` a
    single-valued x or y axis renders a line plot (value vs the varying axis,
    one line per the other) instead of a degenerate 1-wide/1-tall heatmap --
    for consumers of ``value`` (e.g. plot_eaglexo_charge_map) that don't go
    through plot_scan's own heatmap-vs-lines choice.
    """
    recs = records_for_cases(results, cases)
    if not recs:
        print("no results yet")
        return []
    if value is not None:
        return _value_heatmap(recs, x, y, panel, value, value_label, value_cmap, auto_cxr, title)

    quantities = quantities or _HEATMAP_QUANTITIES
    panel_vals = sorted({r["case"][panel] for r in recs})
    if metrics is None:  # one shared map across every quantity's figure
        metrics = _metrics_map(recs, settings, rel_prominence, cxr_metric)

    figs = []
    for key, label, cmap in quantities:
        df = heatmap_frame(
            results,
            settings,
            quantity=key,
            x=x,
            y=y,
            panel=panel,
            select=select,
            cases=cases,
            rel_prominence=rel_prominence,
            cxr_metric=cxr_metric,
            min_flux_frac=min_flux_frac,
            min_cxr_quality=min_cxr_quality,
            metrics=metrics,
        )
        panels = []  # (panel_value, Z, x_edges, y_edges)
        for pv in panel_vals:
            pv_label = _value_label(panel, pv)
            er = [r for r in recs if r["case"][panel] == pv]
            xs_disp = sorted(set(_axis_disp(x, [r["case"][x] for r in er])))
            ys_disp = sorted(set(_axis_disp(y, [r["case"][y] for r in er])))
            xi = {v: i for i, v in enumerate(xs_disp)}
            yi = {v: j for j, v in enumerate(ys_disp)}
            Z = np.full((len(ys_disp), len(xs_disp)), np.nan)
            sub = df[df["panel"] == pv_label]
            for _, row in sub.iterrows():
                Z[yi[row["y"]], xi[row["x"]]] = row["value"]  # type: ignore[reportArgumentType]
            panels.append((pv, Z, _cell_edges(xs_disp), _cell_edges(ys_disp)))
        finite = [Z[np.isfinite(Z)] for _, Z, _, _ in panels]
        finite = np.concatenate(finite) if any(a.size for a in finite) else np.array([0.0, 1.0])
        vmin, vmax = float(finite.min()), float(finite.max())

        fig, axes = plt.subplots(
            1,
            len(panels),
            figsize=(min(3.6 * len(panels) + 1.2, 12.0), 4.2),
            squeeze=False,
            constrained_layout=True,
        )
        im = None
        for ax, (pv, Z, xe, ye) in zip(axes.ravel(), panels, strict=False):
            im = ax.pcolormesh(xe, ye, Z, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{_AXIS_SPECS.get(panel, (panel,))[0]} = {_value_label(panel, pv)}")
            ax.set_xlabel(_axis_label(x))
            ax.set_ylabel(_axis_label(y))
        assert im is not None
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85)  # one shared scale
        fig.suptitle(f"{label}    (best per cell: {select})", fontsize=13)
        figs.append(fig)
    return figs


def _plot_facet_lines(ax, frame, x, y, hue, reduce):
    """Reduce unplotted dimensions separately for each line in a cell."""
    hue_groups = frame.groupby(hue) if hue is not None else [(None, frame)]  # type: ignore[reportAttributeAccessIssue]
    for value, group in hue_groups:
        points = group.groupby(x)[y].agg(reduce).reset_index().sort_values(x)  # type: ignore[reportAttributeAccessIssue]
        if hue is None:
            label = None
        else:
            display = format(value, "g") if _isnum(value) else str(value)
            label = f"{hue}={display}"
        ax.plot(points[x], points[y], marker="o", ms=3, lw=1.2, label=label)


def _facet_values(df, row, col, max_facets):
    """Choose sorted facet coordinates, preserving the row-only truncation policy."""
    row_vals = sorted(df[row].dropna().unique()) if row else [None]
    col_vals = sorted(df[col].dropna().unique()) if col else [None]
    if len(row_vals) * len(col_vals) > max_facets:
        print(
            f"facet_metric: {len(row_vals)}x{len(col_vals)} facets exceeds "
            f"max_facets={max_facets}; truncating (raise max_facets to see all)."
        )
        row_vals = row_vals[: max(1, max_facets // len(col_vals))]
    return row_vals, col_vals


def _draw_facet(ax, df, facets, x, y, hue, reduce, scales):
    """Filter one panel, draw its reduced lines, and apply its local styling."""
    sub = df
    for key, value in facets:
        sub = sub[sub[key] == value]
    _plot_facet_lines(ax, sub, x, y, hue, reduce)
    ax.set(**scales)
    ax.grid(alpha=0.3)
    if facets:
        ax.set_title(" | ".join(f"{key}={value}" for key, value in facets), fontsize=9)


def facet_metric(
    results,
    settings,
    *,
    x="thickness_ang",
    y="peak_spectral_flux_density",
    row=None,
    col=None,
    hue="E0_keV",
    reduce="max",
    logx=False,
    logy=False,
    sharey=True,
    rel_prominence=0.03,
    cxr_metric="sharpness",
    max_facets=36,
):
    """Small-multiples ("facet grid") view of a many-knob sweep (TODO P3 #9): a
    grid of subplots faceted by the ``row`` and ``col`` knobs, each plotting ``y``
    vs ``x`` with one line per ``hue`` value.

    Unlike :func:`plot_metric_vs` (which reduces every OTHER swept dimension to its
    best geometry), this EXPOSES the chosen knobs as the grid/line axes -- the
    first-class way to eyeball several simultaneously-swept knobs at once::

        facet_metric(res, s, x="thickness_ang", y="line_flux",
                     row="crystal", col="tilt_deg", hue="E0_keV", logx=True)

    ``x``/``y``/``hue`` and the facet knobs are any column of
    :func:`results.results_dataframe` (every case knob + the line metrics). Any
    remaining knobs are reduced per (facet, x, hue) cell by ``reduce``
    (``"max"|"min"|"mean"|"median"``). Returns the Figure (None if empty)."""
    from ...results import results_dataframe

    df = results_dataframe(results, settings, rel_prominence=rel_prominence, metric=cxr_metric)
    if df.empty:
        print("no results yet")
        return None
    for col_name in (x, y, hue, row, col):
        if col_name is not None and col_name not in df.columns:
            print(f"facet_metric: {col_name!r} is not a column; have {sorted(df.columns)}")
            return None

    row_vals, col_vals = _facet_values(df, row, col, max_facets)

    nrow, ncol = len(row_vals), len(col_vals)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(4.5 * ncol, 3.2 * nrow), squeeze=False, sharex=True, sharey=sharey
    )
    scales = {
        axis: "log" for axis, logarithmic in (("xscale", logx), ("yscale", logy)) if logarithmic
    }
    for (i, rv), (j, cv) in product(enumerate(row_vals), enumerate(col_vals)):
        ax = axes[i][j]
        facets = [(key, value) for key, value in ((row, rv), (col, cv)) if key is not None]
        _draw_facet(ax, df, facets, x, y, hue, reduce, scales)
        if i == nrow - 1:
            ax.set_xlabel(x)
        if j == 0:
            ax.set_ylabel(y)
    if hue is not None:
        axes[0][0].legend(fontsize=8, title=hue)
    fig.tight_layout()
    return fig


def _isnum(v):
    """True for things f'{v:g}' accepts (numbers, not strings/None)."""
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def plot_metric_vs(
    results,
    settings,
    x="thickness_ang",
    metric="line_flux",
    hue="E0_keV",
    select="quality_line",
    cases=None,
    rel_prominence=0.03,
    cxr_metric="sharpness",
    logx=False,
    logy=False,
    metrics=None,
):
    """1-D parameter scan: ``metric`` vs the swept parameter ``x``, one line per
    ``hue`` value, reducing every OTHER swept dimension to its best geometry
    (results.selection_score ``select``). The line-plot companion to the
    heatmaps -- e.g. line flux vs thickness, or coherent flux vs beam energy::

        plot_metric_vs(res, s, x="thickness_ang", metric="line_flux", logx=True)
        plot_metric_vs(res, s, x="E0_keV", metric="coherent_flux", hue="tilt_deg")

    ``metric`` is any cxr_metrics key. Generalizes plot_peak_vs_tilt
    The spacing-dependent sampled ``peak_flux`` metric remains available by
    explicit request. ``metrics`` is a
    precomputed ``_common._metrics_map`` (computed in the frame builder when
    omitted); :func:`plot_scan` passes one shared map across its quantities."""
    recs = records_for_cases(results, cases)
    if not recs:
        print("no results yet")
        return None

    # Guard a single-valued x: with only one x value every hue collapses to a
    # vertical stack of points at that x (the "line_flux draws as stacked points"
    # bug -- e.g. x="E0_keV" on a single-energy sweep). Substitute a parameter
    # that actually sweeps so the curve is meaningful, rather than silently
    # connecting points that share an x.
    eff_x = _effective_x(recs, x, hue)
    if eff_x != x:
        print(
            f"plot_metric_vs: x={x!r} has <2 swept values -> using x={eff_x!r} "
            f"instead (it actually sweeps)."
        )
    elif _ndistinct(recs, x) < 2:
        print(
            f"plot_metric_vs: x={x!r} has <2 swept values and nothing else "
            f"sweeps -> single point(s)."
        )

    df = metric_vs_frame(
        results,
        settings,
        x=x,
        metric=metric,
        hue=hue,
        select=select,
        cases=cases,
        rel_prominence=rel_prominence,
        cxr_metric=cxr_metric,
        metrics=metrics,
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    hue_vals = sorted({r["case"][hue] for r in recs})
    for j, (hv, hl) in enumerate(
        zip(hue_vals, [_value_label(hue, hv) for hv in hue_vals], strict=True)
    ):
        sub = df[df["hue"] == hl].sort_values("x")  # type: ignore[reportCallIssue]
        col = energy_color(hv, hue_vals) if hue == "E0_keV" else COLORS[j % len(COLORS)]
        ax.plot(sub["x"], sub["metric"], "o-", color=col, lw=1.8, label=hl)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(_axis_label(eff_x))
    ax.set_ylabel(_METRIC_LABELS.get(metric, metric))
    ax.set_title(
        f"{_METRIC_LABELS.get(metric, metric)} vs {_axis_label(eff_x)}  (best per point: {select})",
        fontsize=11,
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend(title=_AXIS_SPECS.get(hue, (hue,))[0], fontsize=9)
    fig.tight_layout()
    return fig


def plot_scan(
    results,
    settings,
    *,
    x="tilt_azim_deg",
    y="tilt_deg",
    panel="E0_keV",
    hue=None,
    quantities=None,
    heatmap_min=4,
    select="quality_line",
    cases=None,
    rel_prominence=0.03,
    cxr_metric="sharpness",
    min_flux_frac=0.02,
    min_cxr_quality=0.2,
    logx=False,
    logy=False,
    force=None,
):
    """ONE parametric-scan entry point that auto-picks a HEATMAP or a LINE plot
    from how many values each axis actually sweeps -- the merge of
    :func:`plot_heatmaps` (2-D maps) and :func:`plot_metric_vs` (1-D line scans),
    so you call this and don't have to choose:

      * BOTH ``x`` and ``y`` sweep >= ``heatmap_min`` values  -> heatmap, one
        panel per ``panel`` value (delegates to plot_heatmaps).
      * otherwise (an axis is fixed, or has only a few values) -> line plot: the
        DENSER axis goes on x, the sparser one becomes the line hue -- so a
        thin-azimuth or few-tilt sweep is a handful of clean lines, not a heatmap
        of horizontal bands (delegates to plot_metric_vs, one call per quantity).

    Either way you get ONE FIGURE PER QUANTITY (same list-of-figs contract as
    plot_heatmaps). ``quantities`` is a list of cxr_metrics keys (strings) and/or
    ``(key, label, cmap)`` triples; default is the full heatmap set.

    Knobs: ``heatmap_min`` is the per-axis value count below which a heatmap row/
    column is too coarse to be worth it and lines win (so 2-3 tilts -> lines,
    a full grid -> map). ``force`` overrides the choice ("heatmap" | "lines").
    ``hue`` overrides the line-mode grouping (e.g. ``hue="E0_keV"`` for one line
    per beam energy). All other args match plot_heatmaps / plot_metric_vs. Returns
    the list of figures (empty if there are no results)."""
    recs = records_for_cases(results, cases)
    if not recs:
        print("no results yet")
        return []

    # accept bare metric keys as well as (key, label, cmap) triples
    quantities = quantities or _HEATMAP_QUANTITIES
    quantities = [_resolve_quantity(q) for q in quantities]

    mode = scan_mode(recs, x, y, heatmap_min, force)
    # one metrics map shared across every quantity's figure (quantity-independent)
    metrics = _metrics_map(recs, settings, rel_prominence, cxr_metric)

    if mode == "heatmap":
        print(f"plot_scan: heatmap mode ({x} x {y}, panel per {panel})")
        return plot_heatmaps(
            results,
            settings,
            cases=cases,
            quantities=quantities,
            x=x,
            y=y,
            panel=panel,
            select=select,
            rel_prominence=rel_prominence,
            cxr_metric=cxr_metric,
            min_flux_frac=min_flux_frac,
            min_cxr_quality=min_cxr_quality,
            metrics=metrics,
        )

    # line mode: denser axis -> x, sparser -> hue (unless hue is given)
    cxr_x, hue = pick_hue(recs, x, y, panel, hue)
    print(f"plot_scan: line mode ({cxr_x} on x, one line per {hue})")
    return [
        plot_metric_vs(
            results,
            settings,
            x=cxr_x,
            metric=key,
            hue=hue,
            select=select,
            cases=cases,
            rel_prominence=rel_prominence,
            cxr_metric=cxr_metric,
            logx=logx,
            logy=logy,
            metrics=metrics,
        )
        for key, _, _ in quantities
    ]
