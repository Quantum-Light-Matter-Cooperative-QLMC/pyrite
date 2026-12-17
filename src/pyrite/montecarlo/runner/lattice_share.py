"""Emission-side BremsLib tables with the lattice-coherent CBS share removed (#1250).

A crystalline layer's CXR route scores the CBS lines of its reflections; the
amorphous BremsLib continuum already holds their orientation-averaged
Debye--Waller share. Each crystalline layer therefore radiates its continuum
from tables whose DDCS has that share subtracted for exactly the reflections
the line route scores (:mod:`pyrite.montecarlo.spectrum.brem_lattice_share`).

Only emission changes. Transport keeps the full tables: the electron does lose
that energy, to the CBS lines instead of the continuum. Corrected tables keep
their parent's key and digest, which name the BremsLib source the coupled
partition check compares; the correction has its own identity marker and
per-case record.

Isotropic (EEDL / Bethe--Heitler) continua have no emission angle to correct
per node; their ``d sigma/dk`` loses the theta-integrated share of the same
scored reflections instead (#1261).

Not corrected (recorded as such): layers without scored reflections, cases
with a channeling zone (their zone rows are not the Born line sum the share
describes), elements without a BremsLib table in a BremsLib run (their
isotropic EEDL fallback; warned), and incident energies outside the kernel's
range.

Validation: brem-lattice-coherent-fraction
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..transport._photon_geometry import layer_composition

#: Private case key: ``False`` scores the uncorrected (double-counting)
#: continuum, for validation harnesses that compare the two.
LATTICE_SHARE_CASE_KEY = "_brem_lattice_share"

#: Private case key set by the case driver after a measured reflection
#: selection: ``{layer: (cutoff_invang, reflections)}`` of each selected radiator (``layer``
#: ``None`` for a single-crystal case). It lives only on the emission batch's
#: case copy, never on a stored or hashed case.
SCORED_CUTOFFS_CASE_KEY = "_scored_reflection_cutoffs"
_SCORED_HKLS_CASE_KEY = "_scored_reflection_hkls"


def lines_off(case: Mapping[str, Any]) -> bool:
    """Whether ``case`` scores no CXR lines (``cxr_source="none"``, #1327).

    Nothing then scores the lattice-coherent share, so the continuum is the
    standard full BremsLib one: the correction is switched off, not skipped
    for want of reflections.
    """
    return case.get("cxr_source") == "none"


class LatticeShareUncorrectedWarning(UserWarning):
    """A crystalline continuum still carries the lattice share its CBS lines score."""


_KERNEL = None
_CACHE: dict[tuple, tuple[Any, Any]] = {}
_CACHE_LIMIT = 64


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        from ...datasets import require_verified
        from ..spectrum.brem_lattice_share import LatticeShareKernel

        _KERNEL = LatticeShareKernel.load(require_verified("brem-lattice-share"))
    return _KERNEL


def _radiator(case: Mapping[str, Any], layer: int | None):
    if case.get("layer_radiators") is None:
        return case if case.get("crystal") else None
    radiators = case["layer_radiators"]
    if layer is None:
        # A one-layer stack is scored as a single view (layer ``None``).
        return radiators[0] if len(radiators) == 1 else None
    return radiators[layer]


def scored_reflections(case: Mapping[str, Any], layer: int | None) -> list:
    """Reflections the line route scores for ``layer`` (``None``: single-crystal case).

    Validation: brem-lattice-coherent-fraction
    """
    radiator = _radiator(case, layer)
    if radiator is None:
        return []
    if case.get("cxr_fiber") is not None:  # the full-fiber domain (#1483)
        from .fiber_emission import fiber_domain

        return list(fiber_domain(case).hkls)
    cutoffs = case.get(SCORED_CUTOFFS_CASE_KEY)
    if cutoffs is None:
        # Without a selection record the line route scores ``hkl_list``: the
        # build-time families of an automatic selection on routes that never
        # run the selector (directional; streamed before #1281).
        return list(radiator.get("hkl_list") or [])
    if layer not in cutoffs and len(cutoffs) == 1:
        layer = next(iter(cutoffs))  # one-layer stack scored as a single view
    cutoff, expected = cutoffs[layer]
    retained = case.get(_SCORED_HKLS_CASE_KEY, {}).get(layer)
    if retained is not None and len(retained) == int(expected):
        return list(retained)

    from .reflection_cutoff import iter_reflection_shells

    selection = case["reflection_selection"]
    hkls = [
        hkl
        for _, members in iter_reflection_shells(
            radiator["crystal"],
            float(radiator["B_ang2"]),
            float(cutoff),
            float(selection["shell_width_invang"]),
        )
        for hkl in members
    ]
    if len(hkls) != int(expected):
        raise RuntimeError(
            f"layer {layer}: rebuilt {len(hkls)} reflections below {cutoff} 1/A, but the "
            f"selection scored {expected}; the lattice share would not match the lines"
        )
    return hkls


def continuum_case(
    case: Mapping[str, Any],
    reflection_selection: Mapping | None,
    *,
    pruned_case: Mapping[str, Any] | None = None,
):
    """Use the recorded cutoffs and any equivalent ordered reflections from selection."""
    if reflection_selection is None:
        return case
    cutoffs = {
        r["layer"]: (r["cutoff_invang"], r["reflections"])
        for r in reflection_selection["radiators"]
    }
    out = {**case, SCORED_CUTOFFS_CASE_KEY: cutoffs}
    if pruned_case is not None:
        out[_SCORED_HKLS_CASE_KEY] = _retained_reflections(pruned_case, cutoffs)
    return out


def _retained_reflections(pruned_case, cutoffs):
    from .reflection_cutoff import _REFLECTION_FLOOR_CAP_INVANG, _SHELL_EDGE_RTOL, F0_RANGE_INVANG

    selection = pruned_case["reflection_selection"]
    cap = float(selection["g_max_invang"])
    width = float(selection["shell_width_invang"])
    # Both iterations must use the same family inclusion floor and shell edges.
    # Narrower shells can snap to the final cutoff from an earlier edge.
    if not 0.0 < cap <= F0_RANGE_INVANG or width <= _SHELL_EDGE_RTOL * cap:
        return {}
    floor_cap = min(cap, _REFLECTION_FLOOR_CAP_INVANG)
    return {
        layer: tuple(tuple(hkl) for hkl in radiator["hkl_list"])
        for layer, (cutoff, _) in cutoffs.items()
        if floor_cap <= float(cutoff) <= cap
        and (radiator := _radiator(pruned_case, layer)) is not None
    }


def selected_case(case: Mapping[str, Any], reflection_selection: Mapping | None):
    """``case`` scoring exactly the selected reflections, in lines and continuum.

    Re-evaluations after a measured selection (adaptive batch means) must
    score the set the production spectra scored, not the build-time families.
    """
    out = dict(continuum_case(case, reflection_selection))
    if reflection_selection is None:
        return out
    if case.get("layer_radiators") is None:
        out["hkl_list"] = scored_reflections(out, None)
        return out
    layers = [
        None if radiator is None else dict(radiator, hkl_list=scored_reflections(out, layer))
        for layer, radiator in enumerate(case["layer_radiators"])
    ]
    out["layer_radiators"] = layers
    out["hkl_list"] = next(r for r in layers if r is not None)["hkl_list"]
    return out


def _uncorrected_reason(case: Mapping[str, Any], layer: int | None) -> str | None:
    """:func:`skip_reason` before the scored set is known (a selection in progress)."""
    if case.get(LATTICE_SHARE_CASE_KEY, True) is False:
        return "disabled"
    if lines_off(case):
        return "lines off (cxr_source='none')"
    if case.get("channeling") not in (None, "off"):
        return "channeling zone"
    if _radiator(case, layer) is None:
        return "amorphous layer"
    return None


def skip_reason(case: Mapping[str, Any], layer: int | None) -> str | None:
    """Why ``layer``'s continuum stays uncorrected, or ``None`` when it is corrected."""
    reason, _ = _correction_reflections(case, layer)
    return reason


def _correction_reflections(case: Mapping[str, Any], layer: int | None) -> tuple[str | None, list]:
    """Resolve the scored set once for both correction admission and table preparation."""
    reason = _uncorrected_reason(case, layer)
    if reason is not None:
        return reason, []
    hkls = scored_reflections(case, layer)
    return (None if hkls else "no scored reflections"), hkls


def lattice_share_applies(case: Mapping[str, Any]) -> bool:
    """Whether any of ``case``'s layers radiates a corrected continuum.

    Decided from the case alone (no kernel load), for identity markers: a
    crystalline radiator that scores reflections or selects them, with either
    continuum (BremsLib tables, or the isotropic EEDL route since #1261).

    Validation: brem-lattice-coherent-fraction
    """
    if case.get(LATTICE_SHARE_CASE_KEY, True) is False or lines_off(case):
        return False
    if case.get("channeling") not in (None, "off"):
        return False
    layers = [None] if case.get("layer_radiators") is None else range(len(case["layer_radiators"]))
    selecting = case.get("reflection_selection") is not None
    return any(
        (radiator := _radiator(case, layer)) is not None
        and (selecting or bool(radiator.get("hkl_list")))
        for layer in layers
    )


def _warn_untabled(elements) -> None:
    import warnings

    warnings.warn(
        f"the isotropic EEDL fallback of {', '.join(elements)} is not corrected for its "
        "lattice-coherent share, which the CBS lines also score; install their BremsLib "
        "tables or select bremsstrahlung_model='eedl' for the whole run",
        LatticeShareUncorrectedWarning,
        stacklevel=4,
    )


def _line_cutoff_keV(case: Mapping[str, Any]) -> float:
    """Electron energy below which the line route scores no CBS [keV]."""
    return float(case.get("E_cut_lines_keV", 5.0))


def _corrected_tables(radiator, hkls, composition, tables, floor_keV, *, _ferrite=None):
    """``tables`` with the share of ``hkls`` removed, plus the per-element record."""
    from ..spectrum.brem_lattice_share import _lattice_share_tables, reflection_shell_weights

    kernel = _kernel()
    g, weights = reflection_shell_weights(
        radiator["crystal"], hkls, float(radiator["B_ang2"]), composition
    )
    out = dict(tables)
    elements = []
    untabled = [element for element, _ in composition if element not in tables]
    if untabled:
        _warn_untabled(untabled)
    # Elements share each node's kernel interpolation and resonance gathers.
    tabled = [(tables[el], el, n, weights[el]) for el, n in composition if el in tables]
    results = iter(
        _lattice_share_tables(tabled, kernel, g, T_floor_keV=floor_keV, _ferrite=_ferrite)
    )
    for element, _ in composition:
        if element not in tables:
            elements.append(dict(element=element, corrected=False, reason="no BremsLib table"))
            continue
        out[element], info = next(results)  # in composition order, one per entry
        elements.append(
            dict(
                element=element,
                corrected=True,
                removed_fraction=info.removed_fraction,
                clamped_nodes=info.clamped_nodes,
            )
        )
    return out, elements, int(g.size)


def _isotropic_shares(radiator, hkls, composition, floor_keV, *, _ferrite=None):
    """Per element, the theta-integrated share of ``hkls`` for an isotropic continuum."""
    from ..spectrum.brem_lattice_share import IsotropicLatticeShare, reflection_shell_weights

    kernel = _kernel()
    g, weights = reflection_shell_weights(
        radiator["crystal"], hkls, float(radiator["B_ang2"]), composition
    )
    shares = {
        element: IsotropicLatticeShare(kernel, g, weights[element], n, T_floor_keV=floor_keV)
        for element, n in composition
    }
    if _ferrite is not None:
        for share in shares.values():
            share._ferrite = _ferrite
    return shares, int(g.size)


def layer_isotropic_share(case, layer, composition):
    """Theta-integrated shares of ``layer``'s scored reflections, for the EEDL route (#1261).

    Returns ``(shares, record)``: ``shares`` maps each element of
    ``composition`` to its :class:`IsotropicLatticeShare` (``None`` when the
    layer is not corrected), for ``mc_brem_spectrum(isotropic_lattice_share=)``.
    Electrons below ``E_cut_lines_keV`` keep the full continuum.

    Validation: brem-lattice-share-isotropic
    """
    reason, hkls = _correction_reflections(case, layer)
    if reason is None and case.get("cxr_fiber") is not None:
        raise ValueError("full-fiber CXR requires the BremsLib continuum (#1483)")
    if reason is None and composition is None:
        reason = "no composition"  # nothing to score the continuum with
    if reason is not None:
        return None, dict(layer=layer, corrected=False, reason=reason)
    radiator = _radiator(case, layer)
    composition = [(str(el), float(n)) for el, n in composition]
    floor = _line_cutoff_keV(case)
    key = (
        "isotropic",
        radiator["crystal"],
        float(radiator["B_ang2"]),
        tuple(sorted(tuple(int(i) for i in h) for h in hkls)),
        tuple(composition),
        floor,
    )
    cached = _CACHE.get(key)
    if cached is None:
        shares, n_shells = _isotropic_shares(radiator, hkls, composition, floor)
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        cached = _CACHE[key] = (
            shares,
            dict(
                layer=layer,
                corrected=True,
                continuum="isotropic",
                crystal=radiator["crystal"],
                reflections=len(hkls),
                shells=n_shells,
                line_cutoff_keV=floor,
                elements=[dict(element=el, corrected=True) for el, _ in composition],
            ),
        )
    return cached


def layer_emission_tables(case, layer, composition, tables):
    """``tables`` with the lattice-coherent share removed for ``layer``'s radiator.

    Returns ``(tables, record)``; ``record`` lists each element's removed
    fraction and anything left uncorrected. Unchanged tables pass through.
    Electrons below the line cutoff ``E_cut_lines_keV`` keep the full
    continuum: the line route scores no CBS from them.

    Validation: brem-lattice-coherent-fraction
    """
    reason, hkls = _correction_reflections(case, layer)
    if reason is None and case.get("cxr_fiber") is not None:
        from .fiber_emission import fiber_emission_tables

        return fiber_emission_tables(case, layer, composition, tables)
    if reason is not None or tables is None:
        return tables, dict(layer=layer, corrected=False, reason=reason or "no tables")
    radiator = _radiator(case, layer)
    composition = [(str(el), float(n)) for el, n in composition]
    floor = _line_cutoff_keV(case)
    key = (
        radiator["crystal"],
        float(radiator["B_ang2"]),
        tuple(sorted(tuple(int(i) for i in h) for h in hkls)),
        tuple(composition),
        tuple(sorted((el, t.key, t.digest) for el, t in tables.items())),
        floor,
    )
    cached = _CACHE.get(key)
    if cached is None:
        out, elements, shells = _corrected_tables(radiator, hkls, composition, tables, floor)
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        cached = _CACHE[key] = (
            out,
            dict(
                layer=layer,
                corrected=True,
                crystal=radiator["crystal"],
                reflections=len(hkls),
                shells=shells,
                line_cutoff_keV=floor,
                elements=elements,
            ),
        )
    return cached


def share_only_tables(case, layer, composition, tables, hkls):
    """Tables whose DDCS is the lattice share of ``hkls`` alone, for ``layer``'s radiator.

    Each element of ``composition`` with a BremsLib table gets
    ``base - corrected`` (the share :func:`layer_emission_tables` would remove
    for exactly ``hkls``); other entries pass through unchanged. The track-length
    scorer is linear in the table, so scoring these gives the continuum yield
    the correction removes. Returns ``None`` when ``layer`` is not corrected.

    Validation: brem-lattice-coherent-fraction

    Validation: reflection-yield-tolerance-selector
    """
    if (
        tables is None
        or case.get("bremsstrahlung_model") != "bremslib"
        or _uncorrected_reason(case, layer) is not None
        or not hkls
    ):
        return None
    composition = [(str(el), float(n)) for el, n in composition]
    radiator, floor = _radiator(case, layer), _line_cutoff_keV(case)
    # Same identity as ``layer_emission_tables``: tilts of one material and
    # energy reselect the same shells (#1481).
    key = (
        "share-only",
        radiator["crystal"],
        float(radiator["B_ang2"]),
        tuple(sorted(tuple(int(i) for i in h) for h in hkls)),
        tuple(composition),
        tuple(sorted((el, t.key, t.digest) for el, t in tables.items())),
        floor,
    )
    cached = _CACHE.get(key)
    if cached is not None:
        return dict(cached[0])
    corrected, _, _ = _corrected_tables(radiator, hkls, composition, tables, floor)
    out = removed_share_tables(tables, corrected, composition)
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = (out, None)
    return dict(out)


def removed_share_tables(tables, corrected, composition):
    """Tables whose DDCS is ``tables - corrected`` for each tabled ``composition`` element.

    Other entries pass through unchanged. Scoring the result gives the
    continuum yield a correction removed (the scorer is linear in the table).

    Validation: brem-lattice-coherent-fraction
    """
    from dataclasses import replace

    import numpy as np

    out = dict(tables)
    for element, _ in composition:
        if element not in tables:
            continue
        base, corr = tables[element], corrected[element]
        out[element] = replace(
            base,
            scaled_ddcs_mb_sr=np.asarray(base.scaled_ddcs_mb_sr)
            - np.asarray(corr.scaled_ddcs_mb_sr),
            scaled_sdcs_mb=np.asarray(base.scaled_sdcs_mb) - np.asarray(corr.scaled_sdcs_mb),
        )
    return out


#: Log-spaced continuum nodes per decade of the selection band. The continuum
#: and the share are smooth in photon energy apart from absorption-edge steps.
#: Nodes are ~2.4 % apart; an edge step costs a trapezoid error of a few 1e-4
#: of the in-band continuum per edge, far below the selector tolerance.
SELECTION_NODES_PER_DECADE = 96


class SelectionContinuum:
    """In-band continuum and lattice-share yields of each radiator layer (#1250 P5c).

    The reflection selector's net metric needs, for radiator ``layer``, the
    in-band yield of that layer's full BremsLib continuum (:meth:`background`)
    and of the share a shell's reflections remove from it (:meth:`share`). Both
    are scored by the production continuum estimator on the case's own
    continuum electrons and segments, with the same tables (and line-cutoff
    floor) the corrected continuum uses, on log-spaced nodes across
    ``band_eV`` integrated by the trapezoid rule. With ``parts`` (streamed
    selection, #1281), ``segments`` is the scalar header and each yield sums
    over the staged blocks ``parts()`` returns.

    Validation: brem-lattice-coherent-fraction

    Validation: reflection-yield-tolerance-selector
    """

    def __init__(
        self, case, segments, n_hat, abs_layers, band_eV, *, groove=None, Ne=None, parts=None
    ):
        import numpy as np

        from .case_tables import _case_bremslib_tables

        lo, hi = (float(x) for x in band_eV)
        if not 0.0 < lo < hi:
            raise ValueError("selection band must satisfy 0 < start < stop")
        count = max(16, int(np.ceil(SELECTION_NODES_PER_DECADE * np.log10(hi / lo))) + 1)
        self.grid = np.geomspace(lo, hi, count)
        step = np.diff(self.grid)
        self.weights = np.zeros(count)
        self.weights[:-1] += 0.5 * step
        self.weights[1:] += 0.5 * step
        self.case = case
        self._scene = (segments, n_hat, abs_layers, groove, Ne)
        self._parts = parts
        self._tables = _case_bremslib_tables(case)
        self._background: dict = {}
        from ..spectrum._selection_setup_reuse import new_selection_cache

        self._setup_cache = new_selection_cache(
            segments, parts=parts, groove=groove, abs_layers=abs_layers
        )

    def applies(self, layer: int | None) -> bool:
        """Whether ``layer``'s continuum is corrected, so its shells net out a share."""
        return self._tables is not None and _uncorrected_reason(self.case, layer) is None

    def _composition(self, layer):
        segments, _, abs_layers, _, _ = self._scene
        if int(segments.get("n_layers", 1)) == 1:
            return [(str(el), float(n)) for el, n in self.case["composition"]]
        return [(str(el), float(n)) for el, n in layer_composition(abs_layers, layer)]

    def _yield(self, layer, tables, tabled_only):
        from functools import partial

        from ..spectrum._selection_setup_reuse import selection_setup_scope
        from .part_map import map_parts

        segments, n_hat, abs_layers, groove, Ne = self._scene
        # A module-level partial, not a closure over ``self``: on the Dask
        # plan task (#1395) it is shipped once per held shard, and ``self``
        # holds the staged parts, i.e. every held shard's rows.
        score = partial(
            _block_yield,
            self.grid,
            self.weights,
            self.case,
            n_hat,
            abs_layers,
            layer,
            tables,
            tabled_only,
            groove,
            Ne,
        )
        parts = (lambda: [segments]) if self._parts is None else self._parts
        total = 0.0
        # In process, or on the workers holding the parts; summed in part order.
        with selection_setup_scope(self._setup_cache):
            for value in map_parts(parts, score):
                total += value
        return total

    def background(self, layer: int | None) -> float:
        """In-band yield of ``layer``'s uncorrected continuum."""
        from ._selection_profile import selection_call

        if layer not in self._background:
            self._background[layer] = selection_call(
                "continuum_background", self._yield, layer, self._tables, False
            )
        return self._background[layer]

    def _share_tables(self, layer, hkls):
        from ._selection_profile import selection_call

        return selection_call(
            "share_tables",
            share_only_tables,
            self.case,
            layer,
            self._composition(layer),
            self._tables,
            list(hkls),
        )

    def share(self, layer: int | None, hkls: list) -> float:
        """In-band continuum yield the correction removes for ``hkls`` in ``layer``."""
        from ._selection_profile import selection_call

        tables = self._share_tables(layer, hkls)
        if tables is None:
            return 0.0
        return selection_call("share_scoring", self._yield, layer, tables, True)


def _block_yield(
    grid, weights, case, n_hat, abs_layers, layer, tables, tabled_only, groove, Ne, part
):
    """One staged block's in-band continuum yield for :meth:`SelectionContinuum._yield`."""
    import numpy as np

    from ..._backend import _to_cpu
    from ..spectrum._selection_zero_share import selection_share_scope
    from ._selection_profile import selection_call
    from .cone_split_strata import fold_copies
    from .emission import _layer_brem_from_segments

    def density(rows, n):
        return selection_call(
            "share_density" if tabled_only else "background_density",
            _layer_brem_from_segments,
            rows,
            grid,
            case,
            n_hat,
            abs_layers,
            layer=layer,
            tables=tables,
            tabled_only=tabled_only,
            groove=groove,
            Ne=n,
        )

    primaries = {k: v for k, v in part.items() if k != "cone_split"}
    # The coupled expected-value wrapper validates its partition and plasma
    # before delegating to the same track-length scorer.
    with selection_share_scope(
        tabled_only and case.get("radiative_model") in {None, "bremslib-soft-hard"}
    ):
        values = density(primaries, Ne)
        if part.get("cone_split") is not None:
            # The line yields this share nets against fold copies too (#379).
            n_norm = int(part["Ne"] if Ne is None else Ne)
            values = values + fold_copies(part, n_norm, density)
    values = np.asarray(_to_cpu(values), dtype=float)
    if values.ndim == 2:
        # Integrate each column in the same order as the scalar spectrum.
        return np.array([float(column.copy() @ weights) for column in values.T])
    return float(values @ weights)


def lattice_share_record(case: Mapping[str, Any], n_layers: int) -> dict | None:
    """Run provenance of the continuum correction: per layer, corrected or why not.

    ``None`` when no layer could be corrected (amorphous or channeling cases),
    so uncorrected runs gain no key. Each layer entry is
    :func:`layer_emission_tables`'s record (BremsLib: the removed fraction per
    element) or :func:`layer_isotropic_share`'s (EEDL), cached so nothing is
    rebuilt, or the skip reason.

    Validation: brem-lattice-coherent-fraction
    """
    from ..spectrum.brem_lattice_share import lattice_share_model
    from .case_tables import _case_bremslib_tables

    if not lattice_share_applies(case):
        return None
    tables = _case_bremslib_tables(case)
    if int(n_layers) == 1:
        views = [(None, case["composition"])]
    else:
        views = [
            (layer, layer_composition(case["abs_layers"], layer)) for layer in range(int(n_layers))
        ]

    def record(layer, composition):
        if tables is None:
            return layer_isotropic_share(case, layer, composition)[1]
        return layer_emission_tables(case, layer, composition, tables)[1]

    return dict(
        model=lattice_share_model(case.get("bremsstrahlung_model")),
        layers=[record(layer, composition) for layer, composition in views],
    )


def lattice_share_outputs(case: Mapping[str, Any], n_layers: int) -> dict:
    """``{"brem_lattice_share": record}`` for a spectrum output, or ``{}``."""
    record = lattice_share_record(case, n_layers)
    return {} if record is None else {"brem_lattice_share": record}


def selection_continuum(case: Mapping[str, Any], batch, Ne_brem, parts=None):
    """Factory ``band_eV -> SelectionContinuum`` on an emission batch's segments."""
    return lambda band: SelectionContinuum(
        case,
        batch.segments,
        batch.n_hat,
        batch.abs_layers,
        band,
        groove=batch.groove,
        Ne=Ne_brem,
        parts=parts,
    )
