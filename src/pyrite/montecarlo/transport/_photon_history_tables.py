"""Pack CPU photon-history inputs for a single native queue call."""

from collections.abc import Callable

import numpy as np

from ...materials import photon_cross_sections as cross_sections
from . import photoelectric, photon_scattering


class _Tables:
    """Shared float buffer with per-element ranges and deferred loader errors."""

    def __init__(self) -> None:
        self.columns = []
        self.size = 0
        self.errors: list[Exception] = []

    def column(self, values):
        values = np.asarray(values, dtype=np.float64).ravel()
        start = self.size
        self.size += values.size
        self.columns.append(values)
        return start, self.size

    def knots(self, table):
        x, y = table
        return self.column(x), self.column(y)

    def stage(self, load: Callable):
        try:
            return load(), None
        except Exception as error:
            index = len(self.errors)
            self.errors.append(error.with_traceback(None))
            return None, index

    def photoelectric(self, element):
        return [
            (s.designator, s.binding_energy_eV, self.knots((s.energy_eV, s.cross_section_ang2)))
            for s in photoelectric.photoionization_subshells(element)
        ]

    def compton(self, element):
        shells = photon_scattering.compton_shells(element)
        return (
            shells.designators.tolist(),
            self.column(shells.electrons),
            self.column(shells.binding_energy_eV),
            self.column(shells.profile_j0_au),
        )

    def relaxation(self, relaxation):
        return relaxation.atomic_number, [
            (
                shell.shell_designator,
                shell.binding_energy_eV,
                shell.radiative_final.tolist(),
                self.column(shell.radiative_energy_eV),
                self.column(shell.radiative_probability),
                shell.auger_first.tolist(),
                shell.auger_second.tolist(),
                self.column(shell.auger_energy_eV),
                self.column(shell.auger_probability),
            )
            for shell in relaxation.subshells
        ]

    def element(self, element, relaxation):
        def rates():
            tables = cross_sections._table()
            z = cross_sections._atomic_number(element)
            return z, [self.knots(tables[z][mt]) for mt in cross_sections.PHOTON_CHANNELS.values()]

        attenuation = self.stage(rates)
        if attenuation[0] is None:
            # The first flight raises this error before any final-state lookup.
            return (attenuation, *((None, attenuation[1]),) * 5)
        return (
            attenuation,
            self.stage(lambda: self.knots(photon_scattering.coherent_form_factor_table(element))),
            self.stage(
                lambda: self.knots(photon_scattering.incoherent_scattering_function_table(element))
            ),
            self.stage(lambda: self.compton(element)),
            self.stage(lambda: self.photoelectric(element)),
            self.stage(lambda: self.relaxation(relaxation(element))),
        )


def _material_bundle(compositions, relaxation):
    indices = {}
    materials = _Tables()
    elements = []
    regions = []
    for composition in compositions:
        region = []
        for element, density in composition:
            if element not in indices:
                indices[element] = len(elements)
                elements.append(materials.element(element, relaxation))
            region.append((indices[element], float(density)))
        regions.append(region)
    data = np.concatenate(materials.columns) if materials.columns else np.empty(0)
    return data, elements, materials.errors, regions


def track_native(batch, keys, kinds, seed, layers, boxes, footprint, aperture, relaxation, limits):
    """Pack validated source/scene fields and call the Rust CPU queue."""
    from pyrite import _native

    position, direction, energy, weight, history, event = batch
    packed_source = (
        position,
        direction,
        energy,
        weight,
        history,
        event,
        kinds.astype(np.uint64),
        np.issubdtype(kinds.dtype, np.unsignedinteger),
        keys,
    )
    seed = int(np.uint64(seed)) if keys is None else 0
    photon_cutoff, electron_cutoff, generations = limits
    options = (
        seed,
        float(photon_cutoff),
        float(electron_cutoff),
        min(generations, np.iinfo(np.intp).max),
    )
    compositions = [layer[2] for layer in layers] + [box.composition for box in boxes]
    data, elements, errors, regions = _material_bundle(
        compositions if energy.size else (), relaxation
    )
    if not energy.size:
        regions = [[] for _ in compositions]
    layer_faces = [(float(layer[0]), float(layer[1])) for layer in layers]
    box_geometry = [(box.center_ang, box.axes, box.half_extent_ang) for box in boxes]
    aperture_geometry = None
    if aperture is not None:
        center, axes, half = aperture.region()
        aperture_geometry = (center.tolist(), axes.tolist(), half[:2].tolist())
    scene = (
        layer_faces,
        box_geometry,
        regions,
        tuple(None if size is None else float(size) for size in footprint.values()),
        aperture_geometry,
    )
    return _native.photon_track_histories(packed_source, scene, (data, elements, errors), options)
