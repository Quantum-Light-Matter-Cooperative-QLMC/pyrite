"""Warm CPU replay benchmark. Run with pixi run --locked python -m checks.cherenkov_joint_692.

Use --band on a remote CPU for the four-history paired reference study.
Use --faces remotely for propagating energy on the same histories.
Use --guided remotely for the lossless guided-mode comparison.
Use --disk remotely for the separate centered finite-cylinder comparison.
Use --disk-band remotely for the same physical geometry over 1.5–2.5 eV.
Use --offset-disk remotely for a displaced normal crossing at 2 eV.
Use --disk-energy remotely for lossless closed-surface energy over 1.5–2.5 eV.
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
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import (
    _aperture_fields,
    _silica_pass,
    _slab_histories,
)

_DEPTH = 0.025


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


def _disk_band():
    """Compare signed photon yields on nested energy grids at fixed dimensions."""
    from pyrite.materials.crystal import HC_EV_ANG
    from tests.montecarlo.spectrum.test_cherenkov_disk import _propagating_reference, _study_flux

    # Every half reference wavelength spans an integer number of cells
    # at every energy on both meshes. Only the vacuum buffers scale with lambda.
    energies = np.linspace(1.5, 2.5, 17)
    unit_mm = HC_EV_ANG * 1e-7 / 2
    print(
        json.dumps(
            dict(
                energy_eV=energies.tolist(),
                beta=0.8,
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
            np.array([_propagating_reference(nodes, energy_eV=e) for e in energies]),
            propagating_nodes=nodes,
        )
    for resolution, padding in ((64, 1), (64, 2), (128, 1)):
        for radius in (None, 1, 2, 4):
            report(
                np.array([_study_flux(radius, resolution, padding, energy_eV=e) for e in energies]),
                cells_per_wavelength=resolution,
                padding_wavelengths=padding,
                radius_mm=None if radius is None else radius * unit_mm,
            )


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


def _film_energy(grid, n_cos):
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
    segments = _normal_passage(depth, 0.8)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--band", action="store_true")
    study.add_argument("--faces", action="store_true")
    study.add_argument("--guided", action="store_true")
    study.add_argument("--disk", action="store_true")
    study.add_argument("--disk-band", action="store_true")
    study.add_argument("--offset-disk", action="store_true")
    study.add_argument("--disk-energy", action="store_true")
    args = parser.parse_args()
    if args.disk_energy:
        _disk_energy()
        return
    if args.offset_disk:
        _offset_disk()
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
