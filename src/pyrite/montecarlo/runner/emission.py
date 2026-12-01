"""Layer-resolved background emission and checkpoint bremsstrahlung repair.

Resolve runner dependencies at call time to preserve the facade test seams.
"""

from dataclasses import replace
from typing import Any

import numpy as np

from ..._math_mode import with_case_math_mode
from ..realization import with_realization
from .electron_blocks import score_in_electron_blocks


def _brem_wide_from_segments(
    segs_b,
    E_brem,
    case,
    n_hat,
    abs_layers,
    groove=None,
    Ne=None,
    electron_band_weights=None,
):
    """Bremsstrahlung background on ``E_brem`` from already-transported brem
    segments ``segs_b``. EVERY layer radiates with its OWN composition (each
    Z^2 cross section) and self-absorbs through the WHOLE stack
    (``layers=abs_layers``); the per-layer contributions are summed. A single
    layer (``n_layers == 1``) is exactly the old single-material brem. Honors
    ``brem_chunk`` (segments per GPU matmul). Pure move of _spectrum_case's brem
    block; shared with :func:`_brem_for_case` so a brem-only repair regenerates
    the SAME multilayer background as a live sweep.

    A coupled radiative case (``radiative_model``) scores its coupled tracks
    with the BremsLib expected-value estimator; see
    :func:`_coupled_brem_from_segments`.

    ``electron_band_weights`` (internal, #361) returns each brem electron's
    in-band integral instead, summed over layers; see ``mc_brem_spectrum``.

    Detector-cone copies (#379) fold here once, per weight stratum, outside
    the electron blocks: every block scores primaries only."""
    from .. import runner

    if electron_band_weights is None and segs_b.get("cone_split") is not None:
        from .cone_split_strata import fold_copies

        def brem(segments, n):
            return _brem_wide_from_segments(segments, E_brem, case, n_hat, abs_layers, groove, n)

        primaries = {k: v for k, v in segs_b.items() if k != "cone_split"}
        n_norm = int(segs_b["Ne"] if Ne is None else Ne)
        return brem(primaries, Ne) + fold_copies(segs_b, n_norm, brem)

    brem_chunk = runner._admit_chunk(
        case.get("brem_chunk")
        or runner._RESOURCE_POLICY.brem_chunk
        or runner._adaptive_chunk(E_brem.size, intermediates=runner._EEDL_BREM_DENSE_INTERMEDIATES),
        E_brem.size,
        intermediates=runner._EEDL_BREM_DENSE_INTERMEDIATES,
    )
    from .emission_adapters import EmissionBatch, select_continuum

    batch = EmissionBatch(
        segs_b,
        E_brem,
        case,
        n_hat,
        abs_layers,
        groove,
        electron_limit=Ne,
        chunk=brem_chunk,
        electron_band_weights=electron_band_weights,
    )
    continuum = select_continuum(case)

    def score(segments):
        block = replace(batch, segments=segments)
        return continuum.evaluate(block, "brem_wide", native=True).values

    # Per-electron band weights are ``(Ne,)`` bincounts over global electron
    # ids; electron-aligned blocks are disjoint, so their vectors add exactly
    # and bound the per-segment escape/staging state like the spectrum (#1320).
    return score_in_electron_blocks(score, segs_b)


def _uncoupled_brem_from_segments(
    segs_b,
    E_brem,
    case,
    n_hat,
    abs_layers,
    *,
    groove,
    Ne,
    brem_chunk,
    model_kwargs,
    electron_band_weights=None,
):
    """Existing per-layer reduction with one selected/prepared continuum model.

    Validation: brem-lattice-coherent-fraction

    Validation: brem-lattice-share-isotropic
    """
    from .. import runner

    n_lay = int(segs_b.get("n_layers", 1))
    if electron_band_weights is not None:
        model_kwargs["electron_band_weights"] = electron_band_weights

    model = model_kwargs["cross_section_model"]

    def photon_block(composition):
        return runner._brem_photon_block(E_brem.size, composition, model, n_layers=n_lay)

    from .lattice_share import layer_emission_tables, layer_isotropic_share

    def layer_kwargs(layer, composition):
        if "bremslib_tables" not in model_kwargs:
            # Isotropic EEDL route: subtract the theta-integrated share (#1261).
            shares, _ = layer_isotropic_share(case, layer, composition)
            if shares is None:
                return model_kwargs
            return {**model_kwargs, "isotropic_lattice_share": shares}

        tables, _ = layer_emission_tables(case, layer, composition, model_kwargs["bremslib_tables"])
        return {**model_kwargs, "bremslib_tables": tables}

    if n_lay == 1:
        return runner.mc_brem_spectrum(
            segs_b,
            E_brem,
            composition=case["composition"],
            n_hat=n_hat,
            chunk=brem_chunk,
            photon_block=photon_block(case["composition"]),
            layers=abs_layers,
            groove=groove,
            electron_limit=Ne,
            E_cut_keV=case.get("E_cut_brem_keV", 1.0),
            **layer_kwargs(None, case["composition"]),
        )
    shape = (
        E_brem.shape if electron_band_weights is None else int(segs_b["Ne"] if Ne is None else Ne)
    )
    brem_wide = np.zeros(shape, dtype=float)
    for L in range(n_lay):
        sL = runner._segments_in_layer(segs_b, L)
        if sL["L_ang"].size == 0:
            continue
        brem_wide = brem_wide + runner.mc_brem_spectrum(
            sL,
            E_brem,
            composition=abs_layers[L][2],
            n_hat=n_hat,
            chunk=brem_chunk,
            photon_block=photon_block(abs_layers[L][2]),
            layers=abs_layers,
            groove=groove,
            electron_limit=Ne,
            E_cut_keV=case.get("E_cut_brem_keV", 1.0),
            **layer_kwargs(L, abs_layers[L][2]),
        )
    return brem_wide


def _coupled_brem_from_segments(
    segs_b, E_brem, case, n_hat, abs_layers, *, Ne, brem_chunk, electron_band_weights=None
):
    """Coupled-mode continuum: BremsLib track length on the coupled tracks.

    Each layer radiates with its own composition, like the uncoupled
    estimator, over soft and hard photon energies alike. The sampled hard
    photons shaped the tracks but are not histogrammed: at production electron
    counts they leave the continuum above the cutoff almost empty. Transport
    stopped every continuum electron at ``E_cut_brem_keV`` (the case requires
    it not to exceed the line cutoff), so no reclipping is requested.

    Validation: bremslib-coupled-expected-spectrum

    Validation: brem-lattice-coherent-fraction
    """
    from .. import runner
    from ..spectrum.brem_events import mc_coupled_brem_spectrum

    if case.get("E_cut_brem_keV", 1.0) > case.get("E_cut_lines_keV", 5.0):
        raise ValueError("coupled radiative scoring requires E_cut_brem_keV <= E_cut_lines_keV")
    tables = runner._case_bremslib_tables(case)
    if tables is None:
        raise ValueError("coupled radiative scoring requires bremsstrahlung_model='bremslib'")
    cutoff_eV = float(case["radiative_cutoff_eV"])
    n_lay = int(segs_b.get("n_layers", 1))
    layer_views = (
        [(None, segs_b, case["composition"])]
        if n_lay == 1
        else [
            (index, runner._segments_in_layer(segs_b, index), abs_layers[index][2])
            for index in range(n_lay)
        ]
    )
    from .lattice_share import layer_emission_tables

    per_electron = (
        {} if electron_band_weights is None else {"electron_band_weights": electron_band_weights}
    )
    brem_wide = np.zeros(E_brem.shape if electron_band_weights is None else int(Ne), dtype=float)
    for layer, segments, composition in layer_views:
        if segments["L_ang"].size == 0:
            continue
        # Emission only: transport radiated from the full tables.
        layer_tables, _ = layer_emission_tables(case, layer, composition, tables)
        # A layer view can omit scalar transport metadata; restore the
        # original coupled partition record for its scorer consistency check.
        if "radiative" not in segments and "radiative" in segs_b:
            segments = {**segments, "radiative": segs_b["radiative"]}
        brem_wide = brem_wide + mc_coupled_brem_spectrum(
            segments,
            E_brem,
            composition=composition,
            n_hat=n_hat,
            chunk=brem_chunk,
            photon_block=runner._brem_photon_block(
                E_brem.size, composition, "bremslib", n_layers=n_lay
            ),
            layers=abs_layers,
            electron_limit=Ne,
            cutoff_eV=cutoff_eV,
            bremslib_tables=layer_tables,
            **per_electron,
        )
    return brem_wide


def _layer_brem_from_segments(
    segs_b,
    E_brem,
    case,
    n_hat,
    abs_layers,
    *,
    layer,
    tables,
    tabled_only=False,
    groove=None,
    Ne=None,
):
    """One radiator layer's BremsLib continuum on ``E_brem`` with explicit ``tables``.

    ``layer`` follows the reflection selection's radiator index (``None``: a
    single slab). The layer view, chunking, electron blocks and coupled or
    uncoupled estimator are those of :func:`_brem_wide_from_segments`; only
    the tables differ. ``tabled_only`` drops elements without a table instead
    of letting them fall back to EEDL (a share-only table set has no EEDL
    counterpart). Used by the reflection selector's net-yield metric (#1250).

    Validation: brem-lattice-coherent-fraction

    Validation: reflection-yield-tolerance-selector
    """
    from .. import runner
    from ..spectrum.brem_events import mc_coupled_brem_spectrum

    n_lay = int(segs_b.get("n_layers", 1))
    if n_lay == 1:
        view, composition = segs_b, case["composition"]
    else:
        view, composition = runner._segments_in_layer(segs_b, layer), abs_layers[layer][2]
        if "radiative" not in view and "radiative" in segs_b:
            view = {**view, "radiative": segs_b["radiative"]}
    if tabled_only:
        composition = [(el, n) for el, n in composition if el in tables]
    if view["L_ang"].size == 0 or not composition:
        return np.zeros(np.shape(E_brem), dtype=float)
    chunk = runner._admit_chunk(
        case.get("brem_chunk")
        or runner._RESOURCE_POLICY.brem_chunk
        or runner._adaptive_chunk(E_brem.size, intermediates=runner._EEDL_BREM_DENSE_INTERMEDIATES),
        E_brem.size,
        intermediates=runner._EEDL_BREM_DENSE_INTERMEDIATES,
    )
    block = runner._brem_photon_block(E_brem.size, composition, "bremslib", n_layers=n_lay)
    if case.get("radiative_model") is not None:

        def score(segments):
            return mc_coupled_brem_spectrum(
                segments,
                E_brem,
                cutoff_eV=float(case["radiative_cutoff_eV"]),
                composition=composition,
                n_hat=n_hat,
                chunk=chunk,
                photon_block=block,
                layers=abs_layers,
                electron_limit=Ne,
                bremslib_tables=tables,
            )

    else:

        def score(segments):
            return runner.mc_brem_spectrum(
                segments,
                E_brem,
                composition=composition,
                n_hat=n_hat,
                chunk=chunk,
                photon_block=block,
                layers=abs_layers,
                groove=groove,
                electron_limit=Ne,
                E_cut_keV=case.get("E_cut_brem_keV", 1.0),
                cross_section_model="bremslib",
                bremslib_tables=tables,
            )

    return score_in_electron_blocks(score, view)


# History-band scoring reads only the fluorescence and cutoff geometry columns.
# Omitting other segment columns also skips timestamp and event reconstruction.
_CHARACTERISTIC_HISTORY_ROWS = frozenset(
    {
        "r_mid",
        "v_hat",
        "L_ang",
        "E_keV",
        "E_end_keV",
        "E_repr_keV",
        "elec_id",
        "layer",
        "channeling_flux",
    }
)


def _characteristic_from_segments(
    segs,
    E_grid,
    case,
    n_hat,
    abs_layers,
    groove=None,
    Ne=None,
    table_cache=None,
    electron_band_eV=None,
):
    """Characteristic lines on the requested fine line-energy grid.

    Every material layer emits from its own EEDL subshell cross sections (or
    the case's opt-in Bote--Salvat K/L/M model, #92) and its relaxation data; photons self-absorb through the complete stack.
    The estimator uses the bremsstrahlung electron population because those
    tracks continue to the lower, background cutoff and therefore retain the
    low-energy ionization path that a line-only 5 keV cutoff would discard.
    Characteristic scoring itself enforces its documented 1 keV transport-
    validity floor even if a case requests a lower background cutoff.
    ``table_cache`` is the caller's case-local preparation cache, reused
    across streamed blocks, layers and directions (#1005).

    Validation: characteristic-radiation

    Validation: bote-salvat-ionization-backend
    """
    from .. import runner

    characteristic_chunk = runner._characteristic_chunk(case, E_grid.size)
    ionization_model = case.get("shell_ionization_model", "eedl")
    n_lay = int(segs.get("n_layers", 1))
    audit = {} if electron_band_eV is None else {"_electron_band_eV": electron_band_eV}
    if electron_band_eV is not None:
        from ..spectrum.cxr import _SEG_ARRAYS

        unused_rows = set(_SEG_ARRAYS) - _CHARACTERISTIC_HISTORY_ROWS
        segs = {key: value for key, value in segs.items() if key not in unused_rows}

    def score(segments):
        if n_lay == 1:
            return runner.mc_characteristic_spectrum(
                segments,
                E_grid,
                composition=case["composition"],
                n_hat=n_hat,
                chunk=characteristic_chunk,
                layers=abs_layers,
                groove=groove,
                electron_limit=Ne,
                E_cut_keV=case.get("E_cut_brem_keV", 1.0),
                ionization_model=ionization_model,
                _table_cache=table_cache,
                **audit,
            )
        shape = (
            E_grid.shape if electron_band_eV is None else int(segments["Ne"] if Ne is None else Ne)
        )
        characteristic = np.zeros(shape, dtype=float)
        for layer_index in range(n_lay):
            layer_segments = runner._segments_in_layer(segments, layer_index)
            if layer_segments["L_ang"].size == 0:
                continue
            characteristic = characteristic + runner.mc_characteristic_spectrum(
                layer_segments,
                E_grid,
                composition=abs_layers[layer_index][2],
                n_hat=n_hat,
                chunk=characteristic_chunk,
                layers=abs_layers,
                groove=groove,
                electron_limit=Ne,
                E_cut_keV=case.get("E_cut_brem_keV", 1.0),
                ionization_model=ionization_model,
                _table_cache=table_cache,
                **audit,
            )
        return characteristic

    return score_in_electron_blocks(score, segs)


@with_case_math_mode
@with_realization
def _brem_for_case(case, E_brem):
    """Regenerate a case's bremsstrahlung background on ``E_brem`` from scratch:
    build the tilted geometry, transport ``Ne_brem`` electrons through the stack
    (``layers=abs_layers``, with the same seed as the shared live transport),
    and sum brem
    per layer via :func:`_brem_wide_from_segments`. Returns ``brem_wide``.

    This is the brem half of run_case's transport + spectrum phases factored out
    so :func:`pyrite.runs.run.repair_brem_wide` reuses the EXACT live-sweep path.
    Previously the repair rebuilt single-slab brem by hand -- ``layers=`` omitted,
    no per-layer sum, ``brem_chunk`` ignored -- silently dropping substrate
    backscatter/brem and cross-stack absorption on stacked/multilayer records.

    A channeling case replays the live zone transport (zone rows plus native
    continuation, #1148); an amorphous re-transport would drop the zone.
    An opted-in case prunes the replayed continuum as the live one does (#1568);
    channeling cases refuse pruning at case validation.

    Validation: grazing-beam-projection
    """
    from .. import runner
    from .absorption_pruning import final_continuum_pruning

    if case.get("channeling") is not None:
        segs, _E, n_hat, abs_layers, groove = runner._transport_cxr_for_case(case, E_brem)
        return runner._brem_wide_from_segments(
            segs, E_brem, case, n_hat, abs_layers, groove=groove, Ne=case["Ne_brem"]
        )
    abs_layers = case.get("abs_layers")
    tilt_polar_rad = np.deg2rad(case.get("tilt_deg", 0.0))
    tilt_azim_rad = np.deg2rad(case.get("tilt_azim_deg", 0.0))
    beam, n_hat = runner.tilted_geometry(case["theta_obs_rad"], tilt_polar_rad, tilt_azim_rad)
    # Build once, then forward the identical groove through electron entry and
    # bremsstrahlung photon escape, matching the live-sweep path.
    groove = None
    if case.get("groove_spacing_ang") is not None:
        groove = runner.blazed_groove_spec(
            case["groove_spacing_ang"], case["theta_obs_rad"], tilt_polar_rad, tilt_azim_rad
        )

    from .transport_options import split_transport_kwargs

    # A split case replays its copies on the only core with a split port (#379).
    split_kw = split_transport_kwargs(case)
    if split_kw:
        split_kw["transport_core"] = "per-electron"
    Ne_brem = case["Ne_brem"]
    E_cut_brem = case.get("E_cut_brem_keV", 1.0)
    E_cut_by_electrons = np.full(Ne_brem, E_cut_brem, dtype=np.float64)

    segs_b = runner.simulate_trajectories(
        case["E0_keV"],
        case["Ne_brem"],
        case["thickness_ang"],
        E_cut_by_electrons=E_cut_by_electrons,
        composition=case["composition"],
        seed=case["seed"],
        beam_dir=beam,
        layers=abs_layers,
        **runner._beam_kwargs(case),
        crystal_width_mm=case.get("crystal_width_mm"),
        crystal_height_mm=case.get("crystal_height_mm"),
        tilt_polar_rad=tilt_polar_rad,
        tilt_azim_rad=tilt_azim_rad,
        groove=groove,
        stopping_tables=runner._case_stopping_tables(case),
        # The elastic model is transport physics: a repair replays it.
        **runner._case_elastic_kwargs(case),
        # The shell soft/hard and coupled radiative modes change the transport
        # physics, so a repair of such a case must replay them; other cases
        # are unchanged.
        **(
            dict(
                energy_model=case.get("energy_model", "frozen"),
                max_dE_frac=case.get("max_dE_frac", 0.0),
                straggling=bool(case.get("straggling", False)),
                **runner._case_inelastic_kwargs(case),
                **runner._case_radiative_kwargs(case),
            )
            if case.get("inelastic_model") is not None or case.get("radiative_model") is not None
            else {"radiative_model": "uncoupled"}
        ),
        **split_kw,
    )
    with final_continuum_pruning(case, None):  # transport above stays unscoped
        return runner._brem_wide_from_segments(
            segs_b,
            E_brem,
            case,
            n_hat,
            abs_layers,
            groove=groove,
        )


def optional_line_components(case, tp) -> dict[str, Any]:
    """Opt-in line-grid components scored from the same transport, by key."""
    out = {}
    if case.get("channeling") is not None:
        if case["channeling"].get("model") == "axial":
            from .axial import case_axial_diagnostics
            from .axial import case_axial_spectrum as case_channeling_spectrum

            out["channeling_diagnostics"] = case_axial_diagnostics(case, tp)
        else:
            from .channeling_emission import case_channeling_spectrum

        out["spec_channeling"] = case_channeling_spectrum(case, tp)
    if case.get("transition_radiation") is not None:
        from .transition_emission import case_transition_spectrum

        out["spec_transition"] = case_transition_spectrum(case, tp)
    if case.get("cone_split") is not None:  # #379 provenance of the copies scored
        from .cone_split_strata import split_outputs

        out.update(split_outputs(case, tp["segs"]))
    return out
