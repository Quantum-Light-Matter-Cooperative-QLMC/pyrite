"""Native diffracted bremsstrahlung (DBR) and Kossel lines of a case (#1166, #1176).

Every perfect single-slab crystal case adds DBR to its incoherent and coherent
line spectra (``spec``/``spec_coherent``), channeling on or off. Cases outside
the claim -- layer stacks, mosaic crystals, grooved faces, non-crystalline
targets -- add nothing. The same cases add the signed Kossel term (#1176) to
``spec_characteristic``.

Validation: diffracted-bremsstrahlung, diffracted-characteristic-radiation
"""

from __future__ import annotations

import numpy as np


def _in_claim(case, segments) -> bool:
    """Perfect single-slab crystal with reflections and segment directions."""
    return not (
        case.get("cxr_source") == "none"
        or not case.get("hkl_list")
        or case.get("abs_layers") is not None
        or case.get("layer_radiators") is not None
        or case.get("groove_spacing_ang") is not None
        or case.get("mosaic_fwhm_rad")
        or case.get("mosaic_mc_fwhm_rad")
        or segments.get("v_hat") is None
    )


def bragg_support_windows_eV(case, n_hats, start_eV, ceiling_eV) -> list[tuple[float, float]]:
    """``[(lo, hi), ...]`` DBR/Kossel deposition span of every reflection [eV].

    The reflections are those :func:`bragg_reflections` admits on the
    ``[start_eV, ceiling_eV]`` reference axis toward any of ``n_hats``. Each
    span runs from its :func:`bragg_window` start to its
    :func:`bragg_window_upper_eV`; both corrections deposit only inside it.
    Empty outside the DBR claim. Segment directions are assumed present. A
    graded node-local backbone leaves these spans ungraded (#1271).

    Validation: line-grid-resonance-bandwidth
    Validation: line-grid-node-local-refinement
    """
    from ..spectrum.diffracted_brem import (
        _bragg_energy,
        _bragg_window_parts,
        bragg_reflections,
        bragg_window_upper_eV,
    )

    if not _in_claim(case, {"v_hat": True}):
        return []
    thickness = float(case["thickness_ang"])
    s_hat = np.array([0.0, 0.0, 1.0])
    reference = np.array([float(start_eV), float(ceiling_eV)])
    windows = []
    for n_hat in n_hats:
        n = np.asarray(n_hat, dtype=float)
        n = n / np.linalg.norm(n)
        for g, chi_g_abs, chi_0 in bragg_reflections(case, n, reference):
            E_B = _bragg_energy(g, n)
            parts = (thickness, n, g, s_hat, E_B, chi_g_abs, chi_0)
            centre, span, _step = _bragg_window_parts(*parts)
            windows.append((centre - span, bragg_window_upper_eV(*parts)))
    return windows


def bragg_support_stop_eV(case, n_hats, start_eV, ceiling_eV) -> float | None:
    """Highest DBR/Kossel deposition node a ceiling-wide axis could see [eV].

    The top of :func:`bragg_support_windows_eV`: a line axis whose stop reaches
    this value loses none of either correction (#1243). ``None`` outside the
    DBR claim or when no reflection qualifies.

    Validation: line-grid-resonance-bandwidth
    """
    windows = bragg_support_windows_eV(case, n_hats, start_eV, ceiling_eV)
    return max(hi for _lo, hi in windows) if windows else None


def _dbr_options(case) -> dict:
    """The case's continuum model, tables and brem cutoff for DBR sources."""
    from .. import runner

    return dict(
        model=case.get("bremsstrahlung_model", "eedl"),
        tables=runner._case_bremslib_tables(case),
        E_cut_keV=case.get("E_cut_brem_keV", 1.0),
    )


def _kossel_reflections(case, n_hat, grid) -> list:
    """``(g, |chi_g|, chi_0, {element: phi_Z})`` of each Laue reflection near ``grid``."""
    from ..spectrum.diffracted_brem import bragg_reflections
    from ..spectrum.diffracted_characteristic import emitter_phases

    return [
        (g, chi, chi_0, emitter_phases(case["crystal"], hkl, chi_mode, case.get("B_ang2", 0.0)))
        for g, chi, chi_0, (hkl, chi_mode) in bragg_reflections(case, n_hat, grid, detail=True)
    ]


def _yield_options(case) -> dict:
    return dict(
        E_cut_keV=case.get("E_cut_brem_keV", 1.0),
        ionization_model=case.get("shell_ionization_model") or "eedl",
    )


def case_diffracted_brem(case, segments, E_grid, n_hat, Ne) -> np.ndarray:
    """DBR density of ``case`` on the line grid toward ``n_hat`` [photons/eV/sr/electron].

    Uses the case's continuum model (``bremsstrahlung_model``, its BremsLib
    tables) and ``E_cut_brem_keV`` on the brem electron population, and the
    case's ``line_quadrature``.

    Validation: diffracted-bremsstrahlung
    """
    from ..spectrum.diffracted_brem import (
        bragg_reflections,
        dbr_depth_weights,
        dbr_from_depth_weights,
        diffracted_brem_spectrum,
    )

    grid = np.asarray(E_grid, dtype=float)
    out = np.zeros(grid.size)
    if not _in_claim(case, segments):
        return out
    reflections = bragg_reflections(case, n_hat, grid)
    if not reflections:
        return out
    composition, thickness = case["composition"], float(case["thickness_ang"])
    quadrature, options = case.get("line_quadrature", "node"), _dbr_options(case)
    blocked = _DeviceBlocks(
        whole=lambda rows, n: diffracted_brem_spectrum(
            rows, grid, reflections, n_hat, composition, thickness,
            Ne=n, quadrature=quadrature, **options,
        ),
        part=lambda rows, n: dbr_depth_weights(
            rows, reflections, n_hat, composition, thickness, Ne=n, **options
        ),
        merge=lambda a, b: [x + y for x, y in zip(a, b, strict=True)],
        finish=lambda weights: dbr_from_depth_weights(
            weights, grid, reflections, n_hat, thickness, quadrature=quadrature
        ),
    )  # fmt: skip
    return _with_copies(segments, Ne, blocked)


def case_diffracted_characteristic(case, segments, E_grid, n_hat, Ne) -> np.ndarray:
    """Kossel term of ``case``'s characteristic spectrum toward ``n_hat`` (#1176).

    Signed correction to ``spec_characteristic`` [photons/eV/sr/electron]: the
    two-beam diffracted gain, direct-beam depletion and standing-wave term of
    each line near a Laue Bragg energy, with each element's emitter phase on
    the crystal basis. Uses the case's ``shell_ionization_model``,
    ``E_cut_brem_keV`` and ``line_quadrature``; zero outside the claim.

    Validation: diffracted-characteristic-radiation
    """
    from ..spectrum.diffracted_characteristic import (
        diffracted_characteristic_spectrum,
        kossel_from_yields,
        line_depth_yields,
    )

    grid = np.asarray(E_grid, dtype=float)
    if not _in_claim(case, segments):
        return np.zeros(grid.size)
    reflections = _kossel_reflections(case, n_hat, grid)
    if not reflections:
        return np.zeros(grid.size)
    composition, thickness = case["composition"], float(case["thickness_ang"])
    quadrature, options = case.get("line_quadrature", "node"), _yield_options(case)

    def finish(state):
        edges, lines = state
        lines = [tuple(line) for line in lines.values()]
        return kossel_from_yields(edges, lines, grid, reflections, n_hat, quadrature=quadrature)

    blocked = _DeviceBlocks(
        whole=lambda rows, n: diffracted_characteristic_spectrum(
            rows, grid, reflections, n_hat, composition, thickness,
            Ne=n, quadrature=quadrature, **options,
        ),
        part=lambda rows, n: _keyed_yields(
            line_depth_yields(rows, composition, thickness, Ne=n, **options)
        ),
        merge=_merge_yields,
        finish=finish,
    )  # fmt: skip
    return _with_copies(segments, Ne, blocked)


def _keyed_yields(yields):
    """``(edges, {(element, E_line): [E_line, fwhm, weight, element]})`` of one block."""
    edges, lines = yields
    return edges, {(line[3], line[0]): list(line) for line in lines}


def _merge_yields(total, block):
    """Add one block's keyed line depth yields into ``total``."""
    lines = total[1]
    for key, (energy, fwhm, weight, element) in block[1].items():
        if key in lines:
            lines[key][2] = lines[key][2] + weight
        else:
            lines[key] = [energy, fwhm, weight, element]
    return block[0], lines


#: Peak device bytes per segment row of one DBR or Kossel depth-weight pass
#: (#1711): row-length float64 temporaries -- the Kossel shell cross sections
#: and per-shell weights (one column per shell), BremsLib angular gathers and
#: the four-part depth scatter. W 1 MeV, 2048 histories (31 M rows) peaked at
#: ~530 B/row above the staged rows (ROCm job 17731).
DIFFRACTED_DEVICE_BYTES_PER_ROW = 768


class _DeviceBlocks:
    """``score(rows, n)`` of a depth-weighted term in electron blocks that fit the device.

    DBR and Kossel lines are linear in their 64-bin depth weights (as in
    :class:`DiffractedDepthAccumulator`), so whole-electron blocks add their
    weights (``part``, ``merge``) and the two-beam mode is solved once
    (``finish``). A population that fits runs as one unchanged ``whole`` call;
    blocked results differ only in summation order. A block OOM releases the
    pool and doubles the block count up to ``MAX_ELECTRON_BLOCKS`` (#1711).

    Validation: diffracted-bremsstrahlung, diffracted-characteristic-radiation
    """

    def __init__(self, *, whole, part, merge, finish):
        self.whole, self.part, self.merge, self.finish = whole, part, merge, finish

    def __call__(self, segments, Ne):
        from ..._backend import BACKEND
        from .electron_blocks import (
            MAX_ELECTRON_BLOCKS,
            device_headroom_bytes,
            electron_block_count,
        )

        n_rows = int(segments["L_ang"].shape[0])
        n_blocks = electron_block_count(
            n_rows, device_headroom_bytes(), DIFFRACTED_DEVICE_BYTES_PER_ROW
        )
        while True:
            try:
                return self._score(segments, Ne, n_blocks)
            except Exception as error:
                from .. import runner

                if not runner._is_gpu_oom(error) or n_blocks >= MAX_ELECTRON_BLOCKS:
                    raise
            # Outside the handler, so the failed block's frames are released.
            BACKEND.release_memory()
            n_blocks = min(MAX_ELECTRON_BLOCKS, 2 * n_blocks)

    def _score(self, segments, Ne, n_blocks):
        from .electron_blocks import iter_electron_blocks

        if n_blocks == 1:
            return self.whole(segments, Ne)
        total = None
        for block in iter_electron_blocks(segments, n_blocks):
            part = self.part(block, Ne)
            total = part if total is None else self.merge(total, part)
        return self.finish(total)


def _with_copies(segments, Ne, spectrum):
    """``spectrum(segments, N)`` plus detector-cone copies' weight strata (#379).

    Validation: detector-cone-variance-reduction
    """
    from .cone_split_strata import fold_copies

    n = int(segments["Ne"] if Ne is None else Ne)
    return spectrum(segments, n) + fold_copies(segments, n, spectrum)


class DiffractedDepthAccumulator:
    """DBR and Kossel source depth weights summed over whole-electron blocks.

    Both terms are linear in their 64-bin depth weights, so blocks add the
    weights (:meth:`add`) and the two-beam mode is solved once
    (:meth:`spectra`) rather than per block. Equals the joined
    :func:`case_diffracted_brem` / :func:`case_diffracted_characteristic`
    up to summation order.

    Validation: diffracted-bremsstrahlung, diffracted-characteristic-radiation
    """

    def __init__(self, case, E_grid, n_hat):
        self.case, self.n_hat = case, n_hat
        self.grid = np.asarray(E_grid, dtype=float)
        in_claim = _in_claim(case, {"v_hat": True})  # segment directions checked per block
        self.reflections = _kossel_reflections(case, n_hat, self.grid) if in_claim else []
        self.dbr: list | None = None
        self.lines: dict = {}
        self.edges = None

    def add(self, segments, Ne) -> None:
        """Add one block's depth weights (``Ne`` electrons normalize every block).

        Detector-cone copies add per weight stratum, scaled (#379).
        """
        from .cone_split_strata import copy_strata

        self._add(segments, Ne, 1.0)
        for scale, rows, n_copies in copy_strata(segments, int(Ne)):
            self._add(rows, n_copies, scale)

    def _add(self, segments, Ne, scale) -> None:
        from ..spectrum.diffracted_brem import dbr_depth_weights
        from ..spectrum.diffracted_characteristic import line_depth_yields

        case = self.case
        if not self.reflections or not _in_claim(case, segments):
            return
        composition, thickness = case["composition"], float(case["thickness_ang"])
        dbr = dbr_depth_weights(
            segments,
            [r[:3] for r in self.reflections],
            self.n_hat,
            composition,
            thickness,
            Ne=int(Ne),
            **_dbr_options(case),
        )
        if scale != 1.0:
            dbr = [part * scale for part in dbr]
        self.dbr = dbr if self.dbr is None else [a + b for a, b in zip(self.dbr, dbr, strict=True)]
        self.edges, lines = line_depth_yields(
            segments, composition, thickness, Ne=int(Ne), **_yield_options(case)
        )
        for energy, fwhm, weight, element in lines:
            weight = weight * scale if scale != 1.0 else weight
            key = (element, energy)
            if key in self.lines:
                self.lines[key][2] = self.lines[key][2] + weight
            else:
                self.lines[key] = [energy, fwhm, weight, element]

    def absorb(self, dbr, lines, edges) -> None:
        """Add another accumulator's ``(dbr, lines, edges)`` state, as :meth:`add` adds a block."""
        if dbr is None:
            return
        self.dbr = dbr if self.dbr is None else [a + b for a, b in zip(self.dbr, dbr, strict=True)]
        self.edges = edges
        for key, (energy, fwhm, weight, element) in lines.items():
            if key in self.lines:
                self.lines[key][2] = self.lines[key][2] + weight
            else:
                self.lines[key] = [energy, fwhm, weight, element]

    def spectra(self) -> tuple[np.ndarray, np.ndarray]:
        """``(DBR, Kossel)`` on the line grid from the summed depth weights."""
        from ..spectrum.diffracted_brem import dbr_from_depth_weights
        from ..spectrum.diffracted_characteristic import kossel_from_yields

        zero = np.zeros(self.grid.size)
        if self.dbr is None:
            return zero, zero.copy()
        case = self.case
        quadrature = case.get("line_quadrature", "node")
        dbr = dbr_from_depth_weights(
            self.dbr,
            self.grid,
            [r[:3] for r in self.reflections],
            self.n_hat,
            float(case["thickness_ang"]),
            quadrature=quadrature,
        )
        lines = [tuple(line) for line in self.lines.values()]
        kossel = kossel_from_yields(
            self.edges, lines, self.grid, self.reflections, self.n_hat, quadrature=quadrature
        )
        return dbr, kossel
