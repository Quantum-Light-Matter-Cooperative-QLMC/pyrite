"""Remote CPU comparison of propagating and Maxwell flux through a rectangle.

Use the silica response, band and downstream windows of job 25622 with
one prescribed, straight 230 keV electron crossing at constant speed.
The rim is circular. The extended-film control includes evanescent waves.
The Maxwell comparison covers one crossing. Synthetic calibration only.
Use --refine remotely for the 65-energy study at 128 and 160 cells/µm.
Use --compare LOG locally with the complete pinned run from 1402f1adee38.
Add --refinement LOG for the matching study from f82ee5bea401.
Use --wide-passage TASK remotely for 175 and 230 keV deflection controls (0–27).
Replay job 25672 with --wide-logs slurm-25672_*.out in any order.
Run --production-passage TASK remotely for single-electron ELSEPA cases.
Tasks 0–3 and 4–7 use seeds 11–14 at 175 and 230 keV respectively.
Use --bent PRIMARY remotely for disk spectra (1–6) and the axial control (0).
Use --constant-disk PRIMARY (1–6) for a matched n=1.46 feedback control.
Replay these six logs in primary order with --constant-logs LOG1 ... LOG6.
Add --endpoint 1.45 or 1.47 to either command for six seed-29 paths at
each index limit of the feedback screen.
Use --sommerfeld remotely to match the six transported paths by direct quadrature.
Add --native LOG for transported-path sensitivity from fad8670afa44.
With --native add --direct LOG for the Sommerfeld study from 50efc10ee95a.

Add --disks LOG0 ... LOG6 to the direct replay for job 25644.

Validation: cherenkov-bent-disk, cherenkov-film-feedback, cherenkov-disk-feedback
Validation: cherenkov-sommerfeld-plane, cherenkov-joint-face-energy, cherenkov-guided-spectrum
Validation: cherenkov-disk-rectangle, cherenkov-finite-disk
Validation: cherenkov-joint-slab-field, optical-instrument-observable
"""

import argparse
import json
from pathlib import Path

import numpy as np

from checks.cherenkov_readout_692 import _PLANE_SHA, _readout, _records, plane_report
from pyrite._util.hashing import canonical_json_digest
from pyrite.materials.crystal import M_E_EV
from pyrite.materials.optical_media import fused_silica_cherenkov_medium
from pyrite.montecarlo.spectrum._cherenkov_accounting import (
    _joint_face_spectrum,
    _lossless_film_bound_eV,
)
from pyrite.montecarlo.spectrum._cherenkov_disk_feedback import (
    _lossless_disk_bound_eV,
    _screened_disk_passages,
)
from pyrite.montecarlo.spectrum._cherenkov_field import _crossing, _joint_slab_field
from pyrite.montecarlo.spectrum._cherenkov_guided import _guided_spectrum
from tests.montecarlo.spectrum.test_cherenkov_accounting import _lossless_silica
from tests.montecarlo.spectrum.test_cherenkov_bent_disk import _bent_disk
from tests.montecarlo.spectrum.test_cherenkov_disk import _normal_passage
from tests.montecarlo.spectrum.test_cherenkov_disk_feedback import _constant_disk
from tests.montecarlo.spectrum.test_cherenkov_disk_rectangle import (
    _BOUNDS_UM,
    _DISTANCES_UM,
    _disk_rectangle,
)
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import (
    _history_legs,
    _rectangle_photons,
    _silica_pass,
    _slab_histories,
)
from tests.montecarlo.spectrum.test_cherenkov_sommerfeld import _axial, _plane_spectrum

_FINE_GRID = np.linspace(1.5, 3.0, 65)
_GRID = _FINE_GRID[::2]
_FFT = ((128, 2), (128, 4), (256, 4))
_MESHES = ((64, 1, 2), (64, 2, 2), (96, 1, 2), (128, 1, 1))
_RADII = (None, 2, 4)
_KINETIC_EV = 230_000
_BETA = float(np.sqrt(1 - (1 + _KINETIC_EV / M_E_EV) ** -2))


def _propagating(medium, energy, nodes, padding, *, batch=None):
    depth_mm = 0.001
    passage = _normal_passage(depth_mm, _BETA) if batch is None else batch

    def field(nx, ny):
        return _joint_slab_field(
            passage,
            medium,
            nx,
            ny,
            energy_eV=energy,
            thickness_mm=depth_mm,
            subdivisions=1 if batch is None else 2,
        )

    return [
        _rectangle_photons(
            field, energy, distance * 1e-3, nodes, np.array(_BOUNDS_UM) * 1e-3, padding=padding
        )
        for distance in _DISTANCES_UM
    ]


def _record(grid, values, **settings):
    spectrum = np.asarray(values)
    if spectrum.shape != (len(grid), 2) or not np.isfinite(spectrum).all():
        raise ValueError("expected a finite spectrum for each of two planes")
    # Keep the signed Maxwell values. Negative flux cannot be fed to
    # an energy-integrating detector or silently clipped to zero.
    bands = {}
    for count in (9, 17, 33, 65):
        if count > len(grid):
            continue
        step = (len(grid) - 1) // (count - 1)
        energy, samples = grid[::step], spectrum[::step]
        bands[count] = dict(
            photons=np.trapezoid(samples, energy, axis=0).tolist(),
            detector=_readout(energy, samples, native=True) if np.all(samples >= 0) else None,
        )
    return dict(**settings, energy_eV=grid.tolist(), photons_per_eV=spectrum.tolist(), bands=bands)


def _header(medium, energy, index):
    return dict(
        kinetic_eV=_KINETIC_EV,
        beta=_BETA,
        medium_digest=medium.digest,
        depth_um=1,
        bounds_um=_BOUNDS_UM,
        distances_um=_DISTANCES_UM,
        energy_eV=energy.tolist(),
        n=index.real.tolist(),
        kappa=index.imag.tolist(),
    )


def _controls(refine):
    if refine:
        return _FINE_GRID, ((256, 4),), ((128, 1, 1), (160, 1, 1))
    return _GRID, _FFT, _MESHES


def _direct_controls(primary):
    yield "propagating", dict(propagating=True)
    yield "outgoing", {}
    if primary == 4:
        # Vary one control at a time for the path most sensitive to scattering.
        yield "axial", dict(order=54)
        yield "azimuth", dict(azimuths=160)
        yield "aperture", dict(window=36)
        yield "contour", dict(shift=0.15)
        yield "tail", dict(cutoff=4.0)
        yield "propagating_fine", dict(propagating=True, order=54, azimuths=160, window=36)


def _passage_rows(segments, selection):
    """Select a single primary from the row arrays of the seed-11 transport."""
    shape = segments["electron_id"].shape
    return {
        key: value[selection]
        for key, value in segments.items()
        if getattr(value, "shape", ())[:1] == shape
    }


def _sommerfeld():
    """Recompute the joint FFT and direct references on each identical path."""
    medium, segments = _silica_pass(0.001, 6, seed=11)
    rows, histories = _slab_histories(segments, 6, 0.001)
    index = np.sqrt(medium.response.epsilon(_GRID))
    yield dict(_header(medium, _GRID, index), seed=11, rows=[len(h[0]) for h in histories])
    for primary in (4, 1, 2, 3, 5, 6, 0):
        if primary == 0:
            legs, betas = _axial()
        else:
            order, betas, upstream = histories[primary - 1]
            if upstream:
                raise ValueError("expected a forward crossing")
            legs = _history_legs(rows, order, 2)
            batch = _passage_rows(segments, order)
            fft = [_propagating(medium, e, 128, 4, batch=batch) for e in _GRID]
            yield _record(_GRID, fft, primary=primary, method="joint", nodes=128, fft_padding=4)
        for name, settings in _direct_controls(primary):
            values = [
                _plane_spectrum(index=n, energy_eV=e, legs=legs, vacuum_betas=betas, **settings)
                for e, n in zip(_GRID, index, strict=True)
            ]
            yield _record(_GRID, values, primary=primary, method=name, settings=settings)


def _disk_controls(primary):
    base = dict(radius=2, order=40, cut=4, mmax=4 if primary else 0, window=24, track_order=20)
    yield "disk", _GRID, base
    yield (
        "refined",
        _GRID[::2],
        dict(base, order=48, cut=5, mmax=6 if primary else 0, window=32, track_order=28),
    )
    if primary == 4:
        for key, value in (
            ("order", 48),
            ("cut", 5),
            ("mmax", 6),
            ("window", 32),
            ("track_order", 28),
        ):
            yield key, _GRID[::4], base | {key: value}


def _constant_inputs(endpoint):
    if endpoint is None:
        return 11, _constant_disk()
    if endpoint not in (1.45, 1.47):
        raise ValueError("expected a feedback index endpoint")
    return 29, _constant_disk(endpoint)


def _bent_study(primary, *, constant=False, endpoint=None):
    """Study one complete history or the axial control (zero) per array task."""
    if constant:
        if not primary:
            raise ValueError("disk feedback requires a transported passage")
        seed, medium = _constant_inputs(endpoint)
        _, segments = _silica_pass(0.001, 6, seed=seed)
    else:
        if endpoint is not None:
            raise ValueError("endpoint requires a constant disk")
        seed = 11
        medium, segments = _silica_pass(0.001, 6, seed=seed)
    rows, histories = _slab_histories(segments, 6, 0.001)
    index = np.sqrt(medium.response.epsilon(_GRID))
    header = _header(medium, _GRID, index)
    if primary:
        order, betas, upstream = histories[primary - 1]
        if upstream:
            raise ValueError("expected a forward crossing")
        legs = _history_legs(rows, order, 2)
        loss = float(np.sum(rows.kinetic_start_keV[order] - rows.kinetic_end_keV[order]) * 1000)
        minimum = float(np.min(rows.kinetic_end_keV[order]) * 1000)
        if constant:
            batch = _passage_rows(segments, order)
            if endpoint is not None:
                # Equal losses and row counts need not imply equal deflections.
                header["track"] = {
                    key: batch[key].tolist()
                    for key in ("r_mid", "v_hat", "L_ang", "E_start_keV", "E_end_keV")
                }
            header["disk_bound_eV"] = _lossless_disk_bound_eV(
                batch, medium, thickness_mm=0.001, radius_mm=0.002
            )
    else:
        legs, betas = _axial()
        loss, minimum = 0.0, _KINETIC_EV
    yield dict(
        header,
        seed=seed,
        primary=primary,
        cells=len(legs),
        soft_loss_eV=loss,
        min_kinetic_eV=minimum,
    )
    if constant:
        fft = [_propagating(medium, e, 128, 4, batch=batch) for e in _GRID]
        yield _record(_GRID, fft, method="joint", nodes=128, fft_padding=4)
    for name, grid, settings in _disk_controls(primary):
        # Explicitly drop tabulated extinction in this lossless comparison.
        spectra = [
            _bent_disk(e, n.real, legs, betas, **settings)
            for e, n in zip(grid, np.sqrt(medium.response.epsilon(grid)), strict=True)
        ]
        windows, hemispheres = np.asarray(spectra).transpose(1, 0, 2)
        yield _record(
            grid,
            windows,
            method=name,
            settings=settings,
            hemispheres_eV_per_eV=hemispheres.tolist(),
            radiated_eV=np.trapezoid(hemispheres, grid, axis=0).tolist(),
        )


# The first six IDs are a prespecified contiguous sample. The remaining
# eight per energy stress transverse direction and displacement separately.
# Never combine those extremes with the sample to estimate a population mean.
_WIDE_PATHS = [
    (energy, primary)
    for energy, extremes in (
        (175, (156, 200, 184, 87, 194, 98, 100, 158)),
        (230, (114, 105, 36, 16, 108, 76, 51, 79)),
    )
    for primary in (*range(6), *extremes)
]
_PRODUCTION_PATHS = [(e, seed) for e in (175, 230) for seed in range(11, 15)]


def _wide_inputs(task, *, segments=None):
    energy, primary = _WIDE_PATHS[task]
    medium = _constant_disk()
    if segments is None:
        _, segments = _silica_pass(0.001, 256, seed=29, energy_keV=energy)
    batch = _passage_rows(segments, segments["electron_id"] == primary)
    return _disk_inputs(batch, medium, energy, primary=primary, seed=29, population=256)


def _disk_inputs(batch, medium, energy, *, primary, seed, population):
    """Build Maxwell inputs and a traceable header from the same transport rows."""
    rows, order, upstream = _crossing(batch, 0.001)
    if upstream:
        raise ValueError("expected a forward crossing")
    legs = _history_legs(rows, order, 2)
    endpoints = [rows.kinetic_start_keV[order[0]], rows.kinetic_end_keV[order[-1]]]
    betas = np.sqrt(1 - (1 + np.asarray(endpoints) * 1e3 / M_E_EV) ** -2)
    header = _header(medium, _GRID, np.sqrt(medium.response.epsilon(_GRID)))
    header.update(
        kinetic_eV=1000 * energy,
        beta=betas[0],
        electron_id=primary,
        seed=seed,
        population=population,
        transverse=float(np.linalg.norm(rows.direction[:, :2], axis=1).max()),
        radius_um=float(max(np.linalg.norm(x[:2]) for _, x, *_ in legs) * 1000),
        track={
            k: batch[k].tolist() for k in ("r_mid", "v_hat", "L_ang", "E_start_keV", "E_end_keV")
        },
    )
    return header, batch, legs, betas, medium


def _wide_controls():
    yield "disk", _GRID, dict(order=40, cut=4, mmax=8, window=24, track_order=20, azimuths=64)
    yield (
        "refined",
        _GRID[::2],
        dict(order=48, cut=5, mmax=10, window=32, track_order=28, azimuths=96),
    )


def _wide_passage(task):
    """Match one transported path to the finite disk without assuming a feedback bound."""
    header, batch, legs, betas, medium = _wide_inputs(task)
    yield header
    fft = [_propagating(medium, e, 128, 4, batch=batch) for e in _GRID]
    film = _joint_face_spectrum(
        batch, medium, _GRID, thickness_mm=0.001, subdivisions=2, n_cos=64, n_phi=24
    )
    yield _record(
        _GRID, fft, method="joint", hemispheres_eV_per_eV=(film * _GRID[:, None]).tolist()
    )
    for name, grid, settings, windows, faces in _disk_solves(legs, betas):
        yield _record(
            grid, windows, method=name, settings=settings, hemispheres_eV_per_eV=faces.tolist()
        )


def _disk_solves(legs, betas):
    for name, grid, settings in _wide_controls():
        spectra = [_bent_disk(e, 1.46, legs, betas, **settings) for e in grid]
        windows, faces = np.asarray(spectra).transpose(1, 0, 2)
        yield name, grid, settings, windows, faces


def _production_capture(energy, seed, distance):
    """Use the public campaign example, keeping the production transport for Maxwell."""
    import pyrite as pr
    from pyrite.transport import simulate_trajectories
    from tests.campaign.test_cherenkov_production import _configuration, _scene

    scene = _scene(energy, count=1, seed=seed, config=_configuration(distance))
    capture = simulate_trajectories(
        scene.beam,
        scene.target,
        physics=scene.physics,
        numerics=scene.numerics,
        detector=scene.detector,
    )
    result = pr.score_spectra(capture)
    live = pr.simulate(scene)
    if (
        capture.case["elastic_model"] != "elsepa"
        or capture.case["seed"] != seed
        or capture.case["cherenkov"]["distance_um"] != distance
        or result.provenance.identity_digest != live.provenance.identity_digest
        or result.optical["content_sha256"] != live.optical["content_sha256"]
        or not np.array_equal(result.optical["energy_eV"], _GRID)
        or result.optical["n_incident"] != 1
    ):
        raise ValueError("expected identical live and replayed single-electron ELSEPA scores")
    return capture, result


def _production_integrals(grid, windows):
    """Independent one-pC pulse check for a single incident primary.

    The bunch population Q/e cancels e joules per eV. Integrate E times
    photon density with the example's linear 25–75% absorption, then
    apply 1e8 V/J once. A dark window yields zero for each observable.

    Validation: optical-instrument-observable
    """
    energy = grid[:, None]
    flux = 1e-12 * energy * windows
    absorbed = np.trapezoid(flux * (0.25 + (energy - 1.5) / 3), grid, axis=0)
    photons = np.trapezoid(windows, grid, axis=0)
    return dict(
        photons=photons.tolist(),
        incident_photons_per_pulse=(photons * (1e-12 / 1.602176634e-19)).tolist(),
        incident_joule_per_pulse=np.trapezoid(flux, grid, axis=0).tolist(),
        absorbed_joule_per_pulse=absorbed.tolist(),
        expected_voltage_v=(1e8 * absorbed).tolist(),
    )


def _production_comparison(scores, disk, refined, faces):
    """Keep the downstream film estimate outside the accepted-photon gate."""
    collected = np.column_stack([s["collected"] for s in scores])
    production = _production_integrals(_GRID, collected)
    for key in production.keys() - {"photons"}:
        actual = [s["optical_detected"][key] for s in scores]
        if not _same_pair(actual, production[key]):
            raise ValueError(f"production pulse mismatch for {key}")
    if not np.all(np.isfinite(collected) & (collected > 0)):
        raise ValueError("unresolved production window")
    reference = _production_integrals(_GRID, disk)
    if not np.allclose(production["photons"], reference["photons"], rtol=0.05, atol=0):
        raise ValueError(
            f"accepted photon error exceeds 5%: {_percent(production['photons'], reference['photons'])}"
        )
    coarse = _production_integrals(_GRID[::2], disk[::2])
    fine = _production_integrals(_GRID[::2], refined)
    joint = np.trapezoid(scores[0]["optical_joint"], _GRID)
    downstream = np.trapezoid(faces[:, 0] / _GRID, _GRID)

    def compare(first, second):
        return {key: _percent(first[key], second[key]).tolist() for key in first}

    return dict(
        production=production,
        disk=reference,
        **_spectral_peaks(_GRID, collected, disk),
        production_over_disk_percent=compare(production, reference),
        production_17_over_33_percent=compare(
            _production_integrals(_GRID[::2], collected[::2]), production
        ),
        disk_17_over_33_percent=compare(coarse, reference),
        disk_over_refined_percent=compare(coarse, fine),
        joint_downstream_photons=float(joint),
        disk_downstream_photons=float(downstream),
        joint_downstream_over_disk_percent=float(_percent(joint, downstream)),
    )


def _production_passage(task):
    """Pair both production planes with the same one-electron Maxwell solution."""
    from pyrite._cherenkov_config import optical_inputs
    from pyrite.montecarlo.runner.cherenkov_emission import _host_rows
    from tests.montecarlo.spectrum.test_cherenkov_tracks import _quadrature

    energy, seed = _PRODUCTION_PATHS[task]
    captures, results = zip(
        *(_production_capture(energy, seed, d) for d in _DISTANCES_UM), strict=True
    )
    scores = [r.optical for r in results]
    identities = [r.provenance.identity_digest for r in results]
    if (
        captures[0].fingerprint != captures[1].fingerprint
        or identities[0] == identities[1]
        or not np.array_equal(scores[0]["optical_joint"], scores[1]["optical_joint"])
    ):
        raise ValueError("expected distinct observations of the same ELSEPA passage")
    capture = captures[0]
    config = capture.case["cherenkov"]
    medium, _ = optical_inputs(config)
    batch = _host_rows(capture.segments)
    header, _, legs, betas, _ = _disk_inputs(
        batch, medium, energy, primary=0, seed=seed, population=1
    )
    ceiling = _lossless_disk_bound_eV(batch, medium, thickness_mm=0.001, radius_mm=0.002)
    # A constant index gives a flat internal spectrum. Use direct path
    # quadrature as in the threshold regression, including zero below it.
    internal = sum(
        _quadrature(a * 1e3, b * 1e3, length * 1e-10, np.array([1.46]), points=1025)[0]
        for a, b, length in zip(
            batch["E_start_keV"], batch["E_end_keV"], batch["L_ang"], strict=True
        )
    )
    if any(not np.allclose(s["cherenkov_internal"], internal, rtol=1e-8, atol=0) for s in scores):
        raise ValueError("production internal spectrum differs from Frank–Tamm quadrature")
    yield dict(
        header,
        task=task,
        revision=results[0].provenance.git_sha,
        elastic_model=capture.case["elastic_model"],
        fingerprint=capture.fingerprint,
        backend=results[0].provenance.backend,
        source_identity=identities,
        detector=config["detector"],
        model=config["model"],
        disk_radius_um=config["radius_um"],
        internal_reference_per_eV=float(internal),
        scores=[
            {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in s.items()}
            for s in scores
        ],
    )
    solves = {}
    for name, grid, settings, windows, faces in _disk_solves(legs, betas):
        if not all(np.all(np.isfinite(s) & (s > 0)) for s in (windows, faces)):
            raise ValueError("unresolved disk spectra")
        if np.trapezoid(faces.sum(axis=1), grid) > ceiling:
            raise ValueError("disk estimate exceeds the continuum ceiling")
        solves[name] = windows, faces
        yield dict(
            method=name,
            settings=settings,
            energy_eV=grid.tolist(),
            photons_per_eV=windows.tolist(),
            hemispheres_eV_per_eV=faces.tolist(),
        )
    disk, faces = solves["disk"]
    report = _production_comparison(scores, disk, solves["refined"][0], faces)
    yield dict(method="comparison", disk_bound_eV=ceiling, **report)


def study(*, refine=False):
    energies, fft, meshes = _controls(refine)
    medium = fused_silica_cherenkov_medium((_GRID[0], _GRID[-1]))
    index = np.sqrt(medium.response.epsilon(energies))
    yield _header(medium, energies, index)
    for nodes, padding in fft:
        values = [_propagating(medium, e, nodes, padding) for e in energies]
        yield _record(energies, values, nodes=nodes, fft_padding=padding)

    for cells, pad, stride in meshes:
        grid = energies[::stride]
        for radius in _RADII:
            values = [
                _disk_rectangle(
                    energy_eV=e,
                    index=n,
                    beta=_BETA,
                    radius_um=radius,
                    cells_per_um=cells,
                    padding_um=pad,
                )
                for e, n in zip(grid, index[::stride], strict=True)
            ]
            yield _record(grid, values, cells_per_um=cells, padding_um=pad, radius_um=radius)


_REVISION = "1402f1adee38e2b8ac0c696d3107635f7b913a2e"
_SOMMERFELD_REVISION = "50efc10ee95ab29955485f871550eca7edd33af7"
_REFINEMENT_REVISION = "f82ee5bea401634a9103994903b3733beda49d8d"


def _same_pair(logged, expected):
    return np.shape(logged) == (2,) and np.allclose(logged, expected, rtol=1e-12, atol=0)


def _verify_header(header, energy, **extra):
    medium = fused_silica_cherenkov_medium((_GRID[0], _GRID[-1]))
    expected_header = _header(medium, energy, np.sqrt(medium.response.epsilon(energy)))
    expected_header.update(extra)
    header = header.copy()
    # Pin the digest exactly. Allow roundoff in the complex square
    # root of epsilon on different CPUs, without relaxing the grid.
    for key in ("n", "kappa"):
        observed = np.asarray(header.pop(key))
        if observed.shape != energy.shape or not np.allclose(
            observed, expected_header.pop(key), rtol=1e-14, atol=0
        ):
            raise ValueError("inconsistent optical index")
    if header != json.loads(json.dumps(expected_header)):
        raise ValueError("unexpected rectangle geometry, speed or silica response")


def _verified_row(row, grid):
    if row["energy_eV"] != grid.tolist():
        raise ValueError("unexpected energy grid")
    samples = np.asarray(row["photons_per_eV"], dtype=float)
    expected = _record(grid, samples)
    if np.any(samples <= 0):
        raise ValueError("relative study requires positive spectra on both planes")
    if row["bands"].keys() != {str(n) for n in expected["bands"]}:
        raise ValueError("unexpected band grids")
    for n, band in expected["bands"].items():
        logged = row["bands"][str(n)]
        if not _same_pair(logged["photons"], band["photons"]):
            raise ValueError("inconsistent band integral")
        for name, pulse in band["detector"].items():
            actual = logged["detector"][name]
            if actual["response_sha256"] != pulse["response_sha256"] or any(
                not _same_pair(actual[k], pulse[k]) for k in ("absorbed_J", "expected_V")
            ):
                raise ValueError("inconsistent synthetic pulse response")
    return samples


def _verified_spectra(path, *, refine=False):
    """Validate the pinned study before joining predictions and references."""
    rows = _records(path, _REFINEMENT_REVISION if refine else _REVISION)
    energy, fft, meshes = _controls(refine)
    grids = {("fft", nodes, pad): energy for nodes, pad in fft}
    grids.update(
        {
            (radius, cells, pad): energy[::stride]
            for radius in _RADII
            for cells, pad, stride in meshes
        }
    )
    if len(rows) != 1 + len(grids):
        raise ValueError("expected the complete rectangle study")
    _verify_header(rows[0], energy)
    spectra = {}
    for row in rows[1:]:
        if "nodes" in row:
            key = ("fft", row["nodes"], row["fft_padding"])
        else:
            key = (row["radius_um"], row["cells_per_um"], row["padding_um"])
        if key not in grids:
            raise ValueError("unknown or duplicate control")
        grid = grids.pop(key)
        spectra[key] = _verified_row(row, grid)
    return spectra


def _percent(first, second):
    return 100 * (np.asarray(first) / np.asarray(second) - 1)


def _spectral_peaks(grid, first, second):
    error = _percent(first, second)
    peak = np.argmax(np.abs(error), axis=0)
    return dict(peak_percent=error[peak, np.arange(2)].tolist(), peak_eV=grid[peak].tolist())


def _compare(grid, first, second):
    """Signed percentages at both distances, always relative to the second spectrum."""
    a, b = (_readout(grid, s, native=True) for s in (first, second))
    return dict(
        energies=len(grid),
        band_percent=_percent(
            np.trapezoid(first, grid, axis=0), np.trapezoid(second, grid, axis=0)
        ).tolist(),
        **_spectral_peaks(grid, first, second),
        absorbed_percent={
            name: _percent(a[name]["absorbed_J"], b[name]["absorbed_J"]).tolist() for name in a
        },
    )


def _paired_rim(samples, radius, *, refine=False):
    """Difference of disk/film percentages, varying just one resolution at a time."""
    energy, _, meshes = _controls(refine)
    # Match the mesh comparison at 17 energies in the original run,
    # 65 in the refinement. Vary quadrature at fixed mesh separately.
    common = max(step for _, _, step in meshes)
    levels = {}
    changes = {}
    previous = None
    for cells, pad, step in meshes:
        if pad != 1:
            continue
        disk = samples[radius, cells, pad]
        film = samples[None, cells, pad]
        bands = {}
        for stride in (2, 1) if step == 1 else (2,):
            grid = energy[::stride]
            skip = stride // step
            pair = _compare(grid, disk[::skip], film[::skip])
            levels[f"{cells}cells_{len(grid)}energies"] = pair
            bands[stride] = np.asarray(pair["band_percent"])
        if step == 1:
            changes[f"quadrature_{cells}cells"] = dict(band_pp=(bands[1] - bands[2]).tolist())
        ratio = (disk / film)[:: common // step]
        if previous is not None:
            last, old_band, old_ratio = previous
            changes[f"mesh_{last}_to_{cells}"] = dict(
                band_pp=(bands[common] - old_band).tolist(),
                max_abs_spectral_pp=(100 * np.max(np.abs(ratio - old_ratio), axis=0)).tolist(),
            )
        previous = cells, bands[common], ratio
    return dict(disk_over_film=levels, changes=changes)


def _refinement(samples, refined):
    for key in samples.keys() & refined.keys():
        if not np.allclose(refined[key][::2], samples[key], rtol=1e-12, atol=0):
            raise ValueError(f"shared spectrum changed for {key}")
    result = {}
    for radius in _RADII:
        fine = refined[radius, 160, 1]
        name = "film" if radius is None else f"disk_{radius}um"
        result[name] = dict(
            prediction_over_reference=[
                _compare(_FINE_GRID[::step], refined["fft", 256, 4][::step], fine[::step])
                for step in (2, 1)
            ],
            mesh_128_over_160=_compare(_FINE_GRID, refined[radius, 128, 1], fine),
        )
        if radius is not None:
            result[name]["paired_rim"] = _paired_rim(refined, radius, refine=True)
    return dict(revision=_REFINEMENT_REVISION, maxwell=result)


def _path_sensitivity(samples, path):
    """Compare two propagating predictions. Only the transported paths are random."""
    native = plane_report(path)
    controls = []
    for row in native["controls"]:
        if (row["method"], row["nodes"], row["cells"], row["energies"]) != ("joint", 128, 2, 33):
            continue
        padding = row["padding"]
        straight = _record(_GRID, samples["fft", 128, padding])["bands"][33]
        # Each primary is a single sample, even though it contributes
        # to both planes and all 33 energies.
        change = _percent(row["band"]["photons"], straight["photons"])
        controls.append(
            dict(
                fft_padding=padding,
                straight_photons=straight["photons"],
                per_primary_percent=change.tolist(),
                mean_percent=change.mean(axis=0).tolist(),
                sem_pp=(change.std(axis=0, ddof=1) / np.sqrt(len(change))).tolist(),
                absorbed_percent={
                    name: _percent(
                        row["detector"][name]["absorbed_J"], pulse["absorbed_J"]
                    ).tolist()
                    for name, pulse in straight["detector"].items()
                },
            )
        )
    return dict(revision=native["revision"], controls=controls)


def _paired_bands(predictions, references, grid=_GRID):
    """Keep each incident primary intact when estimating paired differences."""
    observed, expected = (np.trapezoid(s, grid, axis=1) for s in (predictions, references))
    return _paired_values(observed, expected)


def _paired_values(observed, expected):
    """Compare two arrays of measurements with one row per incident primary."""
    delta = observed - expected
    return dict(
        per_primary_percent=_percent(observed, expected).tolist(),
        mean_percent=_percent(observed.mean(axis=0), expected.mean(axis=0)).tolist(),
        reference_mean=expected.mean(axis=0).tolist(),
        reference_sem=(expected.std(axis=0, ddof=1) / np.sqrt(len(expected))).tolist(),
        difference_mean=delta.mean(axis=0).tolist(),
        difference_sem=(delta.std(axis=0, ddof=1) / np.sqrt(len(delta))).tolist(),
    )


def _axial_mesh(samples, refined, outgoing):
    """Test quadratic mesh convergence against the independent axial film.

    Treat a leading error proportional to pitch squared as a hypothesis.
    Keep only shared energies, with identical absorber and plane geometry.
    The film has a direct reference. The disk extrapolations measure
    sensitivity to the hypothesis and cannot establish an edge bound.
    """
    # Compare all meshes on the same 17 energies first. On the finest
    # pair, repeat on the 33 common energies to isolate band quadrature.
    pairs = [(64, 96, samples, 2), (96, 128, samples, 2)]
    if refined is not None:
        pairs.extend((128, 160, refined, step) for step in (2, 1))
    levels = []
    for coarse, fine, source, step in pairs:
        grid = _GRID[::step]
        fft = samples["fft", 256, 4][::step]

        def shared(spectrum, grid=grid):
            # All source grids are verified nested grids with both endpoints.
            stride = (len(spectrum) - 1) // (len(grid) - 1)
            return spectrum[::stride]

        high = {r: shared(source[r, fine, 1]) for r in _RADII}
        estimate = {}
        for radius, values in high.items():
            low = shared(samples[radius, coarse, 1])
            correction = (values - low) * (coarse**2 / (fine**2 - coarse**2))
            limit = values + correction
            if not np.all(np.isfinite(limit) & (limit > 0)):
                raise ValueError("expected positive finite extrapolated spectra")
            estimate[radius] = limit
        levels.append(
            dict(
                cells_per_um=[coarse, fine],
                film_over_outgoing=_compare(grid, high[None], outgoing[::step]),
                extrapolated_film_over_outgoing=_compare(grid, estimate[None], outgoing[::step]),
                extrapolated_disks={
                    radius: dict(
                        disk_over_film=_compare(grid, estimate[radius], estimate[None]),
                        fft_over_disk=_compare(grid, fft, estimate[radius]),
                    )
                    for radius in (2, 4)
                },
            )
        )
    return levels


_BENT_REVISION = "c7307778b11269ab3b2ec071f099a5196592c7f7"


def _disk_log(path, primary):
    rows = _records(path, _BENT_REVISION)
    spectra = _disk_spectra(rows[1:], primary)
    header = next(_bent_study(primary))
    extra = {
        key: header[key] for key in ("seed", "primary", "cells", "soft_loss_eV", "min_kinetic_eV")
    }
    _verify_header(rows[0], _GRID, **extra)
    return spectra


def _window_and_faces(row, grid):
    window = _verified_row(row, grid)
    faces = np.asarray(row["hemispheres_eV_per_eV"], dtype=float)
    if faces.shape != window.shape or not np.all(np.isfinite(faces) & (faces > 0)):
        raise ValueError("invalid hemisphere spectra")
    return window, faces


def _disk_spectra(rows, primary):
    controls = list(_disk_controls(primary))
    if len(rows) != len(controls):
        raise ValueError("expected complete bent disk controls")
    result = {}
    for row, (name, grid, settings) in zip(rows, controls, strict=True):
        if row["method"] != name or row["settings"] != settings:
            raise ValueError("unexpected bent disk control")
        window, faces = _window_and_faces(row, grid)
        if not _same_pair(row["radiated_eV"], np.trapezoid(faces, grid, axis=0)):
            raise ValueError("inconsistent radiated energy")
        result[name] = window, faces
    return result


def _disk_report(paths, joint, film, samples, refined):
    """Compare identical primary pairs before averaging. Keep energy separate."""
    if len(paths) != 7:
        raise ValueError("expected axial control and six primary logs")
    logs = [_disk_log(path, primary) for primary, path in enumerate(paths)]
    windows = np.stack([log["disk"][0] for log in logs[1:]])
    result = dict(
        revision=_BENT_REVISION,
        joint_over_disk=_paired_bands(joint, windows),
        disk_over_film=_paired_bands(windows, film),
        mean_spectra=[
            _compare(_GRID[::step], joint.mean(axis=0)[::step], windows.mean(axis=0)[::step])
            for step in (4, 2, 1)
        ],
    )
    if refined is not None:
        high = refined[2, 160, 1][::2]
        limit = high + (high - samples[2, 128, 1]) * 128**2 / (160**2 - 128**2)
        result["axial_over_extrapolated"] = _compare(_GRID, logs[0]["disk"][0], limit)

    medium = _lossless_silica()
    _, segments = _silica_pass(0.001, 6, seed=11)
    reports = []
    for primary, log in enumerate(logs[1:]):
        mask = segments["electron_id"] == primary
        path = _passage_rows(segments, mask)
        loss = float(np.sum(path["E_start_keV"] - path["E_end_keV"]) * 1000)
        ceiling = _lossless_film_bound_eV(path, medium, thickness_mm=0.001)
        reports.append(
            dict(
                **_passage_report(primary + 1, loss, joint[primary], log),
                film_bound_eV=ceiling,
                disk_over_film=_compare(_GRID, log["disk"][0], film[primary]),
            )
        )
    return dict(result, passages=reports)


def _passage_report(primary, loss, joint, log):
    window, faces = log["disk"]
    total = faces.sum(axis=1)
    energy = float(np.trapezoid(total, _GRID))
    controls = {}
    for name, (other, other_faces) in log.items():
        if name == "disk":
            continue
        other_total = other_faces.sum(axis=1)
        step = (len(_GRID) - 1) // (len(other) - 1)
        grid = _GRID[::step]
        controls[name] = dict(
            window=_compare(grid, window[::step], other),
            energy_percent=float(
                _percent(np.trapezoid(total[::step], grid), np.trapezoid(other_total, grid))
            ),
            energy_peak_abs_percent=float(np.max(abs(_percent(total[::step], other_total)))),
        )
    return dict(
        primary=primary,
        soft_loss_eV=loss,
        disk_estimate_eV=energy,
        disk_percent_loss=100 * energy / loss,
        energy_17_over_33_percent=float(_percent(np.trapezoid(total[::2], _GRID[::2]), energy)),
        joint_over_disk=_compare(_GRID, joint, window),
        controls=controls,
    )


_ENDPOINT_REVISION = "fdd31c44b844214a3de4cdcaacda29d9bd161772"
_CONSTANT_REVISION = "b13cc0dc7a03a2cc578752cd9b9fae134a9c0d6a"
_WIDE_REVISION = "13c279ea379971f966e0967b28817a3f554e2e61"


def _face_comparison(film, disk, grid):
    """Compare paired photon spectra before acceptance, never detector weighted."""
    if np.any(film <= 0) or np.any(disk <= 0):
        raise ValueError("relative study requires positive hemisphere spectra")
    error = _percent(film, disk)
    peak = np.argmax(abs(error).reshape(-1, 2), axis=0)
    primary, node = np.divmod(peak, len(grid))
    return dict(
        photons=_paired_bands(film, disk, grid),
        energy_eV=_paired_bands(film * grid[:, None], disk * grid[:, None], grid),
        peak_percent=error[primary, node, np.arange(2)].tolist(),
        peak_primary=(primary + 1).tolist(),
        peak_eV=grid[node].tolist(),
    )


def _budget_comparison(grid, film, guided, disk):
    """Compare total energies without assigning film guide power to either face."""
    faces = film.sum(axis=-1) * grid
    reference = disk.sum(axis=-1) * grid
    lateral = guided * grid
    return dict(
        faces_over_disk=_paired_bands(faces, reference, grid),
        faces_and_guided_over_disk=_paired_bands(faces + lateral, reference, grid),
        guided_mean=float(np.trapezoid(lateral, grid, axis=1).mean()),
    )


def _constant_faces(logs, seed, medium):
    """Reconstruct the same six complete crossings as the pinned Maxwell logs."""
    _, segments = _silica_pass(0.001, 6, seed=seed)

    paths = _screened_disk_passages(
        segments, medium, n_incident=6, thickness_mm=0.001, radius_mm=0.002
    )

    def spectrum(path, n_cos, n_phi):
        return _joint_face_spectrum(
            path, medium, _GRID, thickness_mm=0.001, subdivisions=2, n_cos=n_cos, n_phi=n_phi
        )

    # Disk logs carry eV/eV. Convert to photons/eV before band integration.
    disk = np.stack([log["disk"][1] for log in logs]) / _GRID[:, None]
    refined = np.stack([log["refined"][1] for log in logs]) / _GRID[::2, None]
    coarse, fine = (
        np.stack([spectrum(path, *orders) for path in paths]) for orders in ((32, 12), (64, 24))
    )
    # The film can retain energy laterally. The finite disk already
    # includes light scattered from the rim in its two vacuum hemispheres.
    indices = np.sqrt(medium.response.epsilon(_GRID)).real
    guided = np.array(
        [
            [
                _guided_spectrum(
                    path, index=n, energy_eV=e, thickness_mm=0.001, subdivisions=2, n_phi=24
                ).sum()
                for n, e in zip(indices, _GRID, strict=True)
            ]
            for path in paths
        ]
    )
    return dict(
        columns=["downstream", "upstream"],
        budget_eV={
            count: _budget_comparison(
                _GRID[::step], fine[:, ::step], guided[:, ::step], disk[:, ::step]
            )
            for count, step in ((17, 2), (33, 1))
        },
        film_over_disk_33=_face_comparison(fine, disk, _GRID),
        film_over_disk_17=_face_comparison(fine[:, ::2], disk[:, ::2], _GRID[::2]),
        film_32x12_over_64x24=_face_comparison(coarse, fine, _GRID),
        disk_over_refined=_face_comparison(disk[:, ::2], refined, _GRID[::2]),
    )


def constant_disk_report(paths, *, endpoint=None):
    """Compare the screened constant-index passages, independent of silica logs."""
    if len(paths) != 6:
        raise ValueError("expected six constant-index disk logs")
    seed, medium = _constant_inputs(endpoint)
    revision = _CONSTANT_REVISION if endpoint is None else _ENDPOINT_REVISION
    joint, passages, logs = [], [], []
    for primary, path in enumerate(paths, 1):
        rows = _records(path, revision)
        header = next(_bent_study(primary, constant=True, endpoint=endpoint))
        if not rows or rows[0] != json.loads(json.dumps(header)):
            raise ValueError("unexpected constant disk passage, response or bound")
        expected = dict(method="joint", nodes=128, fft_padding=4)
        if len(rows) < 2 or any(rows[1].get(k) != v for k, v in expected.items()):
            raise ValueError("missing matched joint spectrum")
        fft = _verified_row(rows[1], _GRID)
        spectra = _disk_spectra(rows[2:], primary)
        passage = _passage_report(primary, header["soft_loss_eV"], fft, spectra)
        if passage["disk_estimate_eV"] > header["disk_bound_eV"]:
            raise ValueError("disk estimate exceeds the continuum ceiling")
        passages.append(dict(passage, disk_bound_eV=header["disk_bound_eV"]))
        joint.append(fft)
        logs.append(spectra)
    predictions, references = np.stack(joint), np.stack([log["disk"][0] for log in logs])
    return dict(
        revision=revision,
        seed=seed,
        medium_digest=medium.digest,
        hemispheres=_constant_faces(logs, seed, medium),
        passages=passages,
        joint_over_disk=_paired_bands(predictions, references),
        mean_spectra=[
            _compare(
                _GRID[::step], predictions.mean(axis=0)[::step], references.mean(axis=0)[::step]
            )
            for step in (2, 1)
        ],
    )


def _check_wide_header(logged, expected):
    """Keep the trajectory identity exact except for accumulated length roundoff."""
    expected = json.loads(json.dumps(expected))
    # The last leg subtracts accumulated distances from 1 µm. Use a
    # tolerance in units of slab thickness, even for short final legs.
    for section, field, scale in (
        ("track", "r_mid", 1e4),
        ("track", "L_ang", 1e4),
        (None, "radius_um", 1),
        (None, "transverse", 1),
    ):
        source = logged if section is None else logged[section]
        target = expected if section is None else expected[section]
        value = np.asarray(source[field])
        if value.shape != np.shape(target[field]) or not np.allclose(
            value, target[field], rtol=0, atol=64 * np.finfo(float).eps * scale
        ):
            raise ValueError(f"unexpected wide passage {field}")
        target[field] = source[field]
    if logged != expected:
        raise ValueError("unexpected wide passage, geometry or response")


def _wide_quadrature(row):
    """Check sensitivity of each verified integral before taking joint/disk ratios."""
    coarse, fine = (row["bands"][n] for n in ("17", "33"))
    return dict(
        photons_33=fine["photons"],
        photons_17_over_33_percent=_percent(coarse["photons"], fine["photons"]).tolist(),
        absorbed_17_over_33_percent={
            name: _percent(
                coarse["detector"][name]["absorbed_J"], fine["detector"][name]["absorbed_J"]
            ).tolist()
            for name in ("ramp", "triangle")
        },
    )


def _wide_pair(task, records, segments):
    """Check one pinned path and separate window photon and hemisphere energy spectra."""
    expected, batch, _, _, medium = _wide_inputs(task, segments=segments)
    header, *rows = records
    _check_wide_header(header, expected)
    ceiling = _lossless_disk_bound_eV(batch, medium, thickness_mm=0.001, radius_mm=0.002)
    spectra = {}
    controls = [("joint", _GRID, None), *_wide_controls()]
    for row, (method, grid, settings) in zip(rows, controls, strict=True):
        if row["method"] != method or row.get("settings") != settings:
            raise ValueError("unexpected wide study control")
        window, faces = _window_and_faces(row, grid)
        if method != "joint" and np.trapezoid(faces.sum(axis=1), grid) > ceiling:
            raise ValueError("disk estimate exceeds the continuum ceiling")
        spectra[method] = window, faces
    joint, film = spectra.pop("joint")
    disk, faces = spectra["disk"]
    loss = float(np.sum(batch["E_start_keV"] - batch["E_end_keV"]) * 1000)
    report = _passage_report(header["electron_id"], loss, joint, spectra)
    # The older six-path reports numbered primaries from one. Here the
    # native electron_id identifies a path within a 256-primary transport.
    report["electron_id"] = report.pop("primary")
    film, faces = film / _GRID[:, None], faces / _GRID[:, None]
    report.update(
        transverse=header["transverse"],
        radius_um=header["radius_um"],
        within_window_limits=header["transverse"] <= 0.30 and header["radius_um"] <= 0.20,
        disk_bound_eV=ceiling,
        quadrature={row["method"]: _wide_quadrature(row) for row in rows[:2]},
        joint_over_disk_17=_compare(_GRID[::2], joint[::2], disk[::2]),
        hemisphere_photons_percent=_percent(
            np.trapezoid(film, _GRID, axis=0), np.trapezoid(faces, _GRID, axis=0)
        ).tolist(),
    )
    return report, (joint, disk, film, faces)


def _wide_sample(pairs):
    """Estimate sampling uncertainty on just the six prespecified incident IDs."""
    joint, disk, film, faces = np.stack(pairs, axis=1)
    prediction, reference = (_readout(_GRID, s, native=True) for s in (joint, disk))
    return dict(
        photons=_paired_bands(joint, disk),
        hemisphere_photons=_paired_bands(film, faces),
        absorbed_J={
            name: _paired_values(
                np.asarray(prediction[name]["absorbed_J"]),
                np.asarray(reference[name]["absorbed_J"]),
            )
            for name in reference
        },
    )


def wide_disk_report(paths):
    """Replay job 25672 in task order, independently of shell glob ordering."""
    logs = {}
    for path in paths:
        records = _records(path, _WIDE_REVISION)
        if len(records) != 4:
            raise ValueError("expected a complete wide passage log")
        header = records[0]
        key = header["kinetic_eV"] / 1000, header["electron_id"]
        if key in logs or key not in _WIDE_PATHS:
            raise ValueError(f"unexpected or duplicate wide passage {key}")
        logs[key] = records
    if logs.keys() != set(_WIDE_PATHS):
        raise ValueError("expected the complete set of wide passage logs")

    by_keV = {}
    for energy in sorted({e for e, _ in _WIDE_PATHS}):
        _, segments = _silica_pass(0.001, 256, seed=29, energy_keV=energy)
        sample, stress, pairs = [], [], []
        for task, (kinetic, primary) in enumerate(_WIDE_PATHS):
            if kinetic != energy:
                continue
            report, spectra = _wide_pair(task, logs[energy, primary], segments)
            if primary < 6:
                sample.append(report)
                pairs.append(spectra)
            else:
                stress.append(report)
        by_keV[energy] = dict(sample=dict(passages=sample, **_wide_sample(pairs)), stress=stress)
    return dict(
        revision=_WIDE_REVISION,
        records_sha256=canonical_json_digest([logs[key] for key in _WIDE_PATHS]),
        seed=29,
        population=256,
        medium_digest=_constant_disk().digest,
        bounds_um=_BOUNDS_UM,
        distances_um=_DISTANCES_UM,
        hemisphere_columns=["downstream", "upstream"],
        by_keV=by_keV,
    )


def _direct_report(path, native, samples, refined, disks=None):
    rows = _records(path, _SOMMERFELD_REVISION)
    controls = {
        (p, name): dict(settings=settings)
        for p in range(7)
        for name, settings in _direct_controls(p)
    }
    controls.update({(p, "joint"): dict(nodes=128, fft_padding=4) for p in range(1, 7)})
    if len(rows) != 1 + len(controls):
        raise ValueError("expected complete Sommerfeld study")
    _verify_header(rows[0], _GRID, seed=11, rows=[3, 5, 3, 8, 3, 5])
    spectra = {}
    for row in rows[1:]:
        key = row["primary"], row["method"]
        if key not in controls or any(row.get(k) != v for k, v in controls.pop(key).items()):
            raise ValueError("unexpected or duplicate Sommerfeld control")
        spectra[key] = _verified_row(row, _GRID)

    def stack(method):
        return np.stack([spectra[p, method] for p in range(1, 7)])

    joint, prop, full = map(stack, ("joint", "propagating", "outgoing"))
    # The native replay has already validated the original controls and grid.
    original = next(
        row
        for row in _records(native, _PLANE_SHA)[1:]
        if (row["method"], row["nodes"], row["cells"], row["padding"]) == ("joint", 128, 2, 4)
    )
    if not np.allclose(joint, original["photons_per_eV"], rtol=1e-10, atol=0):
        raise ValueError("transported FFT changed since the native run")
    report = dict(
        revision=_SOMMERFELD_REVISION,
        fft_over_propagating=_paired_bands(joint, prop),
        propagating_over_outgoing=_paired_bands(prop, full),
        fft_over_outgoing=_paired_bands(joint, full),
        per_primary=[_compare(_GRID, j, f) for j, f in zip(joint, full, strict=True)],
        mean_spectra=[
            _compare(_GRID[::step], joint.mean(axis=0)[::step], full.mean(axis=0)[::step])
            for step in (4, 2, 1)
        ],
        straight_maxwell_over_outgoing=_compare(
            _GRID, samples[None, 128, 1], spectra[0, "outgoing"]
        ),
        straight_fft_over_outgoing=_compare(_GRID, samples["fft", 256, 4], spectra[0, "outgoing"]),
        straight_mesh=_axial_mesh(samples, refined, spectra[0, "outgoing"]),
        primary_4_refinement={
            name: _compare(
                _GRID,
                spectra[4, "propagating" if settings.get("propagating") else "outgoing"],
                spectra[4, name],
            )
            for name, settings in _direct_controls(4)
            if name not in ("propagating", "outgoing")
        },
    )

    if disks is not None:
        report["bent"] = _disk_report(disks, joint, full, samples, refined)
    return report


def compare(path, *, refinement=None, native=None, direct=None, disks=None):
    """Keep rim, mode truncation and numerical sensitivities separate."""
    if disks is not None and direct is None:
        raise ValueError("bent disk replay requires the direct comparison")
    samples = _verified_spectra(path)
    p = samples["fft", 256, 4]
    film = samples[None, 128, 1]
    result = {
        "revision": _REVISION,
        "distances_um": _DISTANCES_UM,
        "fft_padding_2_over_4": _compare(_GRID, samples["fft", 128, 2], samples["fft", 128, 4]),
        "fft_nodes_128_over_256": _compare(_GRID, samples["fft", 128, 4], p),
        "maxwell": {},
    }
    for radius in _RADII:
        fine = samples[radius, 128, 1]
        name = "film" if radius is None else f"disk_{radius}um"
        result["maxwell"][name] = dict(
            prediction_over_reference=[
                _compare(_GRID[::step], p[::step], fine[::step]) for step in (4, 2, 1)
            ],
            reference_over_film=_compare(_GRID, fine, film) if radius is not None else None,
            mesh_64_over_96=_compare(_GRID[::2], samples[radius, 64, 1], samples[radius, 96, 1]),
            mesh_96_over_128=_compare(_GRID[::2], samples[radius, 96, 1], fine[::2]),
            absorber_1_over_2=_compare(_GRID[::2], samples[radius, 64, 1], samples[radius, 64, 2]),
        )
        if radius is not None:
            result["maxwell"][name]["paired_rim"] = _paired_rim(samples, radius)
    refined = None
    if refinement is not None:
        refined = _verified_spectra(refinement, refine=True)
        result["refinement"] = _refinement(samples, refined)
    if native is not None:
        result["transported_over_straight"] = _path_sensitivity(samples, native)
    if direct is not None:
        if native is None:
            raise ValueError("direct comparison requires the native run")
        result["sommerfeld"] = _direct_report(direct, native, samples, refined, disks)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sommerfeld", action="store_true")
    mode.add_argument("--wide-passage", type=int, choices=range(len(_WIDE_PATHS)))
    mode.add_argument("--production-passage", type=int, choices=range(len(_PRODUCTION_PATHS)))
    mode.add_argument("--wide-logs", type=Path, nargs=len(_WIDE_PATHS), metavar="LOG")
    mode.add_argument("--bent", type=int, choices=range(7))
    mode.add_argument("--constant-disk", type=int, choices=range(1, 7))
    mode.add_argument("--constant-logs", type=Path, nargs=6, metavar="LOG")
    parser.add_argument("--endpoint", type=float, choices=(1.45, 1.47))
    mode.add_argument("--refine", action="store_true")
    mode.add_argument("--compare", type=Path, metavar="LOG")
    parser.add_argument("--refinement", type=Path, metavar="LOG")
    parser.add_argument("--native", type=Path, metavar="LOG")
    parser.add_argument("--direct", type=Path, metavar="LOG")
    parser.add_argument("--disks", type=Path, nargs=7, metavar="LOG")
    args = parser.parse_args()
    if args.endpoint and not (args.constant_disk or args.constant_logs):
        parser.error("--endpoint requires --constant-disk or --constant-logs")
    if args.disks and not args.direct:
        parser.error("--disks requires --direct")
    if args.direct and not args.native:
        parser.error("--direct requires --native")
    if args.native and not args.compare:
        parser.error("--native requires --compare")
    if args.refinement and not args.compare:
        parser.error("--refinement requires --compare")
    if args.production_passage is not None:
        for record in _production_passage(args.production_passage):
            print(json.dumps(record, allow_nan=False), flush=True)
    elif args.wide_passage is not None:
        for record in _wide_passage(args.wide_passage):
            print(json.dumps(record, allow_nan=False), flush=True)
    elif args.wide_logs:
        print(json.dumps(wide_disk_report(args.wide_logs), indent=2, allow_nan=False))
    elif args.bent is not None or args.constant_disk is not None:
        for record in _bent_study(
            args.constant_disk or args.bent,
            constant=bool(args.constant_disk),
            endpoint=args.endpoint,
        ):
            print(json.dumps(record, allow_nan=False), flush=True)
    elif args.constant_logs:
        print(
            json.dumps(
                constant_disk_report(args.constant_logs, endpoint=args.endpoint),
                indent=2,
                allow_nan=False,
            )
        )
    elif args.compare:
        print(
            json.dumps(
                compare(
                    args.compare,
                    refinement=args.refinement,
                    native=args.native,
                    direct=args.direct,
                    disks=args.disks,
                ),
                indent=2,
                allow_nan=False,
            )
        )
    else:
        for record in _sommerfeld() if args.sommerfeld else study(refine=args.refine):
            print(json.dumps(record, allow_nan=False), flush=True)
