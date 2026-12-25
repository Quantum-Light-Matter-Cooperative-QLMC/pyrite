"""Warm CPU replay benchmark. Run with pixi run --locked python -m checks.cherenkov_joint_692.

Use --plane remotely for paired broadband finite-plane yields on native histories.
Use --band on a remote CPU for the four-history paired reference study.
Use --faces remotely for propagating energy on the same histories.
Use --guided remotely for the lossless guided-mode comparison.
Use --disk remotely for the separate centered finite-cylinder comparison.
Use --disk-band remotely for the same physical geometry over 1.5–2.5 eV.
Use --disk-threshold remotely to bracket the bulk threshold at fixed geometry.
Use --disk-radius-band remotely for three radii and 33 energies near threshold.
Use --disk-radius-fine N_BETA remotely for radius 3 and 65 energies at one speed.
Use --offset-disk remotely for a displaced normal crossing at 2 eV.
Use --disk-energy remotely for lossless closed-surface energy over 1.5–2.5 eV.
Use --paired-disk remotely for displaced aperture and energy on one mesh.
Use --half-offset-disk remotely for a half-wavelength displacement.
Use --offset-threshold N_BETA remotely for a displaced radius-3L threshold crossing.
Use --wide-offset-disk remotely to repeat the half-offset study at radius 3L.
Validation: cherenkov-disk-energy
Validation: cherenkov-offset-disk
Validation: cherenkov-finite-disk
Validation: cherenkov-guided-spectrum
Validation: cherenkov-joint-face-energy
Validation: cherenkov-joint-slab-field (infinite film only).
"""

import argparse
import cProfile
import json
import platform
import resource
import time
import tracemalloc

import numpy as np

from pyrite.montecarlo.spectrum._cherenkov_accounting import _joint_face_energy
from pyrite.montecarlo.spectrum._cherenkov_field import _joint_slab_field
from pyrite.montecarlo.spectrum._cherenkov_guided import _guided_spectrum
from tests.montecarlo.spectrum.test_cherenkov_slab_reciprocity import _reciprocal_current_overlap
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import (
    _aperture_fields,
    _history_legs,
    _rectangle_photons,
    _silica_pass,
    _slab_histories,
)

_DEPTH = 0.025
_PLANE_CONTROLS = (
    ("joint", 64, 2, 2),
    ("joint", 96, 2, 2),
    ("joint", 128, 2, 2),
    ("joint", 128, 4, 2),
    ("joint", 128, 2, 4),
    ("reciprocal", 128, 2, 2),
)


def _score(batch, medium, nodes, cells, energies):
    axis = np.linspace(-2, 2, nodes)
    radius = np.sqrt(1 + axis[:, None] ** 2 + axis**2)
    nx, ny = axis[:, None] / radius, axis / radius
    values = []
    for energy in energies:
        field = _joint_slab_field(
            batch, medium, nx, ny, energy_eV=energy, thickness_mm=_DEPTH, subdivisions=cells
        )
        density = np.sum(np.abs(field) ** 2, axis=-1) / radius**3
        values.append(np.trapezoid(np.trapezoid(density, axis), axis))
    return np.array(values)


def _benchmark(batch, medium):
    for nodes, cells, count in ((33, 2, 1), (65, 2, 1), (65, 4, 1), (65, 2, 3)):
        energies = np.array([2.0]) if count == 1 else np.linspace(1.5, 3, count)
        args = batch, medium, nodes, cells, energies
        expected = _score(*args)
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            actual = _score(*args)
            samples.append(time.perf_counter() - start)
            np.testing.assert_array_equal(expected, actual)
        tracemalloc.start()
        _score(*args)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(
            json.dumps(
                dict(
                    nodes=nodes,
                    cells_per_row=cells,
                    energies_eV=energies.tolist(),
                    photons_per_eV=expected.tolist(),
                    seconds=samples,
                    peak_traced_bytes=peak,
                    process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            ),
            flush=True,
        )
    profile = cProfile.Profile()
    profile.runcall(_score, batch, medium, 65, 2, [2.0])
    profile.print_stats("tottime")


def _band(batches, medium, rows, histories):
    for count, nodes, cells in ((17, 49, 1), (33, 73, 2), (65, 97, 4)):
        energies = np.linspace(*medium.band_eV, count)
        joint = np.array(
            [np.trapezoid(_score(b, medium, nodes, cells, energies), energies) for b in batches]
        )
        reference = _aperture_fields(
            rows,
            histories,
            medium,
            _DEPTH,
            (-2, 2, -2, 2),
            energies,
            nodes=nodes,
            subdivisions=cells,
        )
        complete = np.trapezoid(reference[:, :, 1], energies, axis=0)
        print(
            json.dumps(
                dict(
                    nodes=nodes,
                    energies=count,
                    cells_per_row=cells,
                    joint=joint.tolist(),
                    reference=complete.tolist(),
                    mean=joint.mean(),
                    sem=joint.std(ddof=1) / np.sqrt(len(joint)),
                    relative_bias=joint.sum() / complete.sum() - 1,
                )
            ),
            flush=True,
        )
        np.testing.assert_allclose(joint, complete, rtol=1e-8, atol=0)


def _plane_summary(spectra, grid):
    """Integrate each primary separately before estimating the mean and its error."""
    photons = np.trapezoid(spectra, grid, axis=1)
    if not np.isfinite(photons).all() or len(photons) < 2 or np.any(photons.mean(axis=0) <= 0):
        raise ValueError("expected multiple histories with resolved plane means")
    return dict(
        photons=photons.tolist(),
        mean=photons.mean(axis=0).tolist(),
        sem=(photons.std(axis=0, ddof=1) / np.sqrt(len(photons))).tolist(),
    )


def _plane():
    """Vary one discretization at a time on the same six primary passages.

    Both amplitude implementations use the same propagating FFT. Compare
    intensities across independent histories, never across the two planes.
    Validation: cherenkov-joint-slab-field
    """
    depth, count, seed = 0.001, 6, 11
    distances = (0.001, 0.002)
    bounds = (0.00025, 0.00225, -0.002, 0.002)
    medium, segments = _silica_pass(depth, count, seed=seed)
    rows, histories = _slab_histories(segments, count, depth)
    grid = np.linspace(*medium.band_eV, 33)
    print(
        json.dumps(
            dict(
                seed=seed,
                thickness_mm=depth,
                distances_mm=distances,
                bounds_mm=bounds,
                energy_eV=grid.tolist(),
                rows=[len(order) for order, _, _ in histories],
                exit_upstream=[bool(upstream) for _, _, upstream in histories],
            )
        ),
        flush=True,
    )

    def passage(history, method, nodes, cells, padding):
        order, betas, upstream = history
        batch = {
            key: value[order]
            for key, value in segments.items()
            if getattr(value, "shape", ())[:1] == rows.electron_id.shape
        }
        legs = _history_legs(rows, order, cells)

        def observe(energy):
            def field(nx, ny):
                if method == "joint":
                    return _joint_slab_field(
                        batch,
                        medium,
                        nx,
                        ny,
                        energy_eV=energy,
                        thickness_mm=depth,
                        subdivisions=cells,
                    )
                return _reciprocal_current_overlap(
                    nx,
                    ny,
                    index=complex(np.sqrt(medium.response.epsilon(energy))),
                    energy_eV=energy,
                    thickness=depth,
                    legs=legs,
                    vacuum_betas=betas,
                    exit_upstream=upstream,
                )[1]

            return [
                _rectangle_photons(field, energy, distance, nodes, bounds, padding=padding)
                for distance in distances
            ]

        return [observe(energy) for energy in grid]

    for method, nodes, cells, padding in _PLANE_CONTROLS:
        spectra = np.array([passage(h, method, nodes, cells, padding) for h in histories])
        print(
            json.dumps(
                dict(
                    method=method,
                    nodes=nodes,
                    cells=cells,
                    padding=padding,
                    photons_per_eV=spectra.tolist(),
                    bands={
                        len(grid[::step]): _plane_summary(spectra[:, ::step], grid[::step])
                        for step in (4, 2, 1)
                    },
                )
            ),
            flush=True,
        )


def _faces(batches, medium):
    loss = np.array([1e3 * np.sum(batch["E_start_keV"] - batch["E_end_keV"]) for batch in batches])
    if not np.all(np.isfinite(loss) & (loss > 0)):
        raise ValueError("expected positive continuous losses for the silica benchmark")
    # Vary angles first, then energies at fixed clock resolution.
    for count, n_cos, n_phi in ((33, 64, 64), (33, 128, 96), (65, 128, 96), (65, 192, 128)):
        grid = np.linspace(*medium.band_eV, count)
        faces = np.array(
            [
                _joint_face_energy(
                    batch,
                    medium,
                    grid,
                    thickness_mm=_DEPTH,
                    subdivisions=2,
                    n_cos=n_cos,
                    n_phi=n_phi,
                )
                for batch in batches
            ]
        )
        print(
            json.dumps(
                dict(
                    energies=count,
                    n_cos=n_cos,
                    n_phi=n_phi,
                    cells_per_row=2,
                    downstream_eV=faces[:, 0].tolist(),
                    upstream_eV=faces[:, 1].tolist(),
                    soft_loss_eV=loss.tolist(),
                    propagating_fraction_of_loss=(faces.sum(axis=1) / loss).tolist(),
                ),
                allow_nan=False,
            ),
            flush=True,
        )


def _guided(batches, medium):
    """Hold clock resolution fixed as in --faces. No absorption estimate."""
    print(
        json.dumps(dict(approximation="Re(n) only", max_loss_tangent=medium.loss_tangent_max)),
        flush=True,
    )
    for count, n_phi in ((33, 64), (33, 128), (65, 128)):
        grid = np.linspace(*medium.band_eV, count)
        indices = np.sqrt(medium.response.epsilon(grid)).real
        for history, batch in enumerate(batches):
            density = np.array(
                [
                    _guided_spectrum(
                        batch,
                        index=n,
                        energy_eV=energy,
                        thickness_mm=_DEPTH,
                        subdivisions=2,
                        n_phi=n_phi,
                    )
                    for energy, n in zip(grid, indices, strict=True)
                ]
            )
            te, tm = np.trapezoid(grid[:, None] * density, grid, axis=0)
            print(
                json.dumps(
                    dict(
                        history=history,
                        energies=count,
                        n_phi=n_phi,
                        cells_per_row=2,
                        guided_te_eV=te,
                        guided_tm_eV=tm,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


def _disk():
    """Vary mesh, edge clearance and absorber width at fixed physical aperture."""
    from tests.montecarlo.spectrum.test_cherenkov_disk import _propagating_reference, _study_flux

    print(
        json.dumps(
            dict(
                energy_eV=2,
                beta=0.8,
                index=1.46,
                depth_wavelengths=1,
                annulus_wavelengths=[0.5, 2],
                distances_wavelengths=[1, 2],
                propagating_photons_per_eV=_propagating_reference(2048).tolist(),
            )
        ),
        flush=True,
    )
    for resolution, padding in ((32, 1), (48, 1), (64, 1), (64, 2), (96, 1), (128, 1)):
        for radius in (None, 1, 2, 4, 8):
            flux = _study_flux(radius, resolution, padding)
            print(
                json.dumps(
                    dict(
                        cells_per_wavelength=resolution,
                        padding_wavelengths=padding,
                        radius_wavelengths=radius,
                        scattered_photons_per_eV=flux.tolist(),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


def _disk_band(
    *, beta=0.8, radii=(None, 1, 2, 4), energy_count=17, meshes=((64, 1), (64, 2), (128, 1))
):
    """Compare signed photon yields on nested energy grids at fixed dimensions."""
    from pyrite.materials.crystal import HC_EV_ANG
    from tests.montecarlo.spectrum.test_cherenkov_disk import _propagating_reference, _study_flux

    # Every half reference wavelength spans an integer number of cells
    # at every energy on the selected meshes. Only the vacuum buffers scale with lambda.
    energies = np.linspace(1.5, 2.5, energy_count)
    unit_mm = HC_EV_ANG * 1e-7 / 2
    print(
        json.dumps(
            dict(
                energy_eV=energies.tolist(),
                beta=beta,
                index=1.46,
                depth_mm=unit_mm,
                annulus_mm=[unit_mm / 2, 2 * unit_mm],
                distances_mm=[unit_mm, 2 * unit_mm],
            )
        ),
        flush=True,
    )

    def report(spectrum, **settings):
        print(
            json.dumps(
                dict(
                    **settings,
                    photons_per_eV=spectrum.tolist(),
                    integrated_photons={
                        str(len(energies[::stride])): np.trapezoid(
                            spectrum[::stride], energies[::stride], axis=0
                        ).tolist()
                        for stride in (4, 2, 1)
                    },
                ),
                allow_nan=False,
            ),
            flush=True,
        )

    for nodes in (1024, 2048):
        report(
            np.array([_propagating_reference(nodes, energy_eV=e, beta=beta) for e in energies]),
            propagating_nodes=nodes,
        )
    for resolution, padding in meshes:
        for radius in radii:
            report(
                np.array(
                    [
                        _study_flux(radius, resolution, padding, energy_eV=e, beta=beta)
                        for e in energies
                    ]
                ),
                cells_per_wavelength=resolution,
                padding_wavelengths=padding,
                radius_mm=None if radius is None else radius * unit_mm,
            )


_THRESHOLD_RATIOS = (0.98, 1.0, 1.02)


def _disk_threshold(*, radius_band=False):
    """Bracket the bulk threshold at fixed physical dimensions."""
    for threshold_ratio in _THRESHOLD_RATIOS:
        beta = threshold_ratio / 1.46
        if radius_band:
            # The aperture starts on a half-cell for odd energy indices at 64.
            _disk_band(beta=beta, radii=(2.5, 3, 4), energy_count=33, meshes=((128, 1),))
        else:
            _disk_band(beta=beta, radii=(None, 2))


def _offset_disk():
    """Displaced normal passage with fixed concentric collection at 2 eV."""
    from tests.montecarlo.spectrum.test_cherenkov_offset_disk import (
        _offset_modes,
        _translated_film,
        _translated_joint,
    )

    def report(**record):
        print(json.dumps(record, allow_nan=False), flush=True)

    offset = 0.25
    report(
        energy_eV=2,
        beta=0.8,
        index=1.46,
        depth_wavelengths=1,
        offset_wavelengths=offset,
        annulus_wavelengths=[0.5, 2],
        distances_wavelengths=[1, 2],
    )
    for nodes in (512, 1024):
        report(propagating_nodes=nodes, photons_per_eV=_translated_joint(offset, nodes).tolist())
    for cells, padding in ((16, 1), (24, 1), (32, 1), (32, 2), (48, 1), (64, 1)):
        if padding == 1:
            report(
                cells_per_wavelength=cells,
                translated_film_photons_per_eV=_translated_film(offset, cells).tolist(),
            )
        for radius in (None, 1, 2):
            modes = _offset_modes(radius, offset, cells, 8, padding=padding)
            report(
                cells_per_wavelength=cells,
                padding_wavelengths=padding,
                radius_wavelengths=radius,
                by_abs_m_photons_per_eV=modes.tolist(),
                photons_per_eV=modes.sum(axis=0).tolist(),
            )


def _film_energy(grid, n_cos, *, beta=0.8):
    """Infinite lossless film reference, independent of transverse offset.

    Compare both propagating hemispheres and all guided branches before
    acceptance. At normal incidence TE vanishes by symmetry.

    Validation: cherenkov-joint-face-energy, cherenkov-guided-spectrum
    """
    from dataclasses import replace

    from pyrite.materials.crystal import HC_EV_ANG
    from tests.montecarlo.spectrum.test_cherenkov_disk import _normal_passage
    from tests.montecarlo.spectrum.test_cherenkov_slab import _medium

    depth = HC_EV_ANG * 1e-7 / 2
    segments = _normal_passage(depth, beta)
    medium = replace(_medium(1.46), band_eV=(1.5, 2.5), absorption_basis="assumed-lossless")
    faces = _joint_face_energy(
        segments, medium, grid, thickness_mm=depth, subdivisions=1, n_cos=n_cos, n_phi=1
    )
    density = np.array(
        [
            e
            * _guided_spectrum(
                segments, index=1.46, energy_eV=e, thickness_mm=depth, subdivisions=1, n_phi=1
            )
            for e in grid
        ]
    )
    te, tm = np.trapezoid(density, grid, axis=0)
    return dict(**faces._asdict(), guided_te_eV=te, guided_tm_eV=tm)


def _disk_energy():
    """Compare finite-disk radiation with the infinite film before acceptance."""
    from tests.montecarlo.spectrum.test_cherenkov_disk_energy import _disk_energy_modes

    def report(**record):
        print(json.dumps(record, allow_nan=False), flush=True)

    report(
        reference_energy_eV=2,
        beta=0.8,
        index=1.46,
        depth_L=1,
        radius_L=2,
        clearance_L=0.5,
        padding_wavelengths=1,
        columns=["upstream", "downstream", "side", "work"],
    )
    for count, order in ((5, 128), (9, 128), (17, 128), (65, 128), (65, 256)):
        grid = np.linspace(1.5, 2.5, count)
        report(energy_eV=grid.tolist(), n_cos=order, **_film_energy(grid, order))

    # Keep all physical lengths on mesh boundaries at every energy.
    for cells, offset, count in ((32, 0, 9), (32, 0.25, 5), (64, 0, 17), (64, 0.25, 9)):
        grid = np.linspace(1.5, 2.5, count)
        spectrum = []
        for energy in grid:
            modes = _disk_energy_modes(2, offset, cells, 6 if offset else 0, energy_eV=energy)
            report(
                cells_per_wavelength=cells,
                offset_L=offset,
                energy_eV=energy,
                by_abs_m_eV_per_eV=modes.tolist(),
            )
            spectrum.append(modes.sum(axis=0))
        values = np.trapezoid(spectrum, grid, axis=0)
        report(
            cells_per_wavelength=cells,
            offset_L=offset,
            energies=count,
            integrated_eV=values.tolist(),
            radiated_eV=values[:3].sum(),
        )


def _paired_disk(offset=0.25, *, radius=2, beta=0.8):
    """Resolve energy and spatial changes separately on one physical disk."""
    from tests.montecarlo.spectrum.test_cherenkov_disk_energy import _paired_disk_modes
    from tests.montecarlo.spectrum.test_cherenkov_offset_disk import _translated_joint

    def report(**record):
        print(json.dumps(record, allow_nan=False), flush=True)

    report(
        reference_energy_eV=2,
        beta=beta,
        index=1.46,
        depth_L=1,
        radius_L=radius,
        offset_L=offset,
        annulus_L=[0.5, 2],
        distances_L=[1, 2],
        clearance_L=0.5,
        energy_columns=["upstream", "downstream", "side", "work"],
    )
    grid = np.linspace(1.5, 2.5, 17)
    for nodes in (1024, 2048):
        spectrum = [_translated_joint(offset, nodes, energy_eV=e, beta=beta) for e in grid]
        report(
            propagating_nodes=nodes,
            energy_eV=grid.tolist(),
            photons_per_eV=np.asarray(spectrum).tolist(),
            photons=np.trapezoid(spectrum, grid, axis=0).tolist(),
        )

    # The aperture and the closed surface sample the same scattered fields.
    # Work checks the surface sum. Neither it nor the aperture adds energy.
    if offset == 0.5:
        # Larger displacements excite higher orders. Use both fine meshes
        # on all 17 nodes and compare absorber widths on the coarse mesh.
        max_mode = 10
        meshes = ((32, 1, 2), (32, 2, 2), (64, 1, 1), (96, 1, 1))
    else:
        max_mode = 6
        meshes = ((32, 1, 1), (32, 2, 2), (64, 1, 1), (96, 1, 2))
    for cells, padding, stride in meshes:
        settings = dict(cells_per_L=cells, padding_L=padding)
        energies = grid[::stride]
        spectra = []
        for photon in energies:
            flux, energy = _paired_disk_modes(
                cells,
                max_mode,
                energy_eV=photon,
                offset=offset,
                padding=padding,
                radius=radius,
                beta=beta,
            )
            report(
                **settings,
                energy_eV=photon,
                by_abs_m_photons_per_eV=flux.tolist(),
                by_abs_m_eV_per_eV=energy.tolist(),
            )
            spectra.append([*flux.sum(axis=0), *energy.sum(axis=0)])
        values = np.trapezoid(spectra, energies, axis=0)
        report(
            **settings,
            energies=len(energies),
            photons=values[:2].tolist(),
            integrated_eV=values[2:].tolist(),
            radiated_eV=values[2:5].sum(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--plane", action="store_true")
    study.add_argument("--band", action="store_true")
    study.add_argument("--faces", action="store_true")
    study.add_argument("--guided", action="store_true")
    study.add_argument("--disk", action="store_true")
    study.add_argument("--disk-band", action="store_true")
    study.add_argument("--disk-threshold", action="store_true")
    study.add_argument("--disk-radius-band", action="store_true")
    study.add_argument("--disk-radius-fine", type=float, choices=_THRESHOLD_RATIOS)
    study.add_argument("--offset-disk", action="store_true")
    study.add_argument("--disk-energy", action="store_true")
    study.add_argument("--paired-disk", action="store_true")
    study.add_argument("--half-offset-disk", action="store_true")
    study.add_argument("--wide-offset-disk", action="store_true")
    study.add_argument("--offset-threshold", type=float, choices=_THRESHOLD_RATIOS)
    args = parser.parse_args()
    if args.plane:
        _plane()
        return
    if args.offset_threshold is not None:
        _paired_disk(0.5, radius=3, beta=args.offset_threshold / 1.46)
        return
    if args.wide_offset_disk:
        _paired_disk(0.5, radius=3)
        return
    if args.paired_disk or args.half_offset_disk:
        _paired_disk(0.5 if args.half_offset_disk else 0.25)
        return
    if args.disk_energy:
        _disk_energy()
        return
    if args.offset_disk:
        _offset_disk()
        return
    if args.disk_radius_fine is not None:
        _disk_band(
            beta=args.disk_radius_fine / 1.46, radii=(3,), energy_count=65, meshes=((256, 1),)
        )
        return
    if args.disk_threshold or args.disk_radius_band:
        _disk_threshold(radius_band=args.disk_radius_band)
        return
    if args.disk_band:
        _disk_band()
        return
    if args.disk:
        _disk()
        return
    medium, segments = _silica_pass(_DEPTH, 4, seed=29)
    rows, histories = _slab_histories(segments, 4, _DEPTH)
    batches = [
        {
            key: value[order]
            for key, value in segments.items()
            if getattr(value, "shape", ())[:1] == rows.electron_id.shape
        }
        for order, _, _ in histories
    ]
    print(
        platform.platform(),
        platform.python_version(),
        np.__version__,
        [len(order) for order, _, _ in histories],
        flush=True,
    )
    if args.faces:
        _faces(batches, medium)
    elif args.guided:
        _guided(batches, medium)
    elif args.band:
        _band(batches, medium, rows, histories)
    else:
        _benchmark(batches[0], medium)


if __name__ == "__main__":
    main()
