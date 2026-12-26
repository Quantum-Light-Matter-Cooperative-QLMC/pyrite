"""Ordered profile field vocabulary without numerical model construction."""

from ._math_mode import EXECUTION_KEYS

SAMPLING_KEYS = ("n_electrons", "n_electrons_brem")

CONVERGENCE_KEYS = (
    "n_families",
    "max_reflections",
    "mosaic_nodes",
    "mosaic_route",
    "line_yield_tolerance",
    "cxr_fiber",
)
CHANNELING_KEYS = (
    "channeling_model",
    "channeling_plane",
    "channeling_axial",
    "channeling_admission",
    "channeling_basis_size",
    "channeling_bloch_cells",
    "channeling_dz_ang",
    "channeling_zone_max_ang",
)
TRANSPORT_KEYS = (
    *CHANNELING_KEYS,
    "straggling",
    "energy_model",
    "max_dE_frac",
    "inelastic_model",
    "inelastic_cutoff_eV",
    "secondary_threshold_eV",
    "elastic_model",
    "transport_mode",
    "mixed_c1",
    "mixed_c2",
    "mixed_max_step_um",
    "bremsstrahlung_model",
    "radiative_model",
    "radiative_cutoff_eV",
    "pair_production_model",
    "positron_transport",
    "atomic_electron_deflection",
    "transition_radiation",
    "transition_lattice_origin_ang",
    "shell_ionization_model",
    "cxr_source",
)
PROFILE_NUMERICS_KEYS = (*SAMPLING_KEYS, *CONVERGENCE_KEYS, *TRANSPORT_KEYS, *EXECUTION_KEYS)

# The schema contract test keeps this in dataclass field order.
PHYSICS_FIELDS = (
    "emission",
    "brem_source",
    "straggling",
    "inelastic_model",
    "inelastic_cutoff_eV",
    "secondary_threshold_eV",
    "elastic_model",
    "bremsstrahlung_model",
    "radiative_model",
    "radiative_cutoff_eV",
    "pair_production_model",
    "positron_transport",
    "atomic_electron_deflection",
    "transition_radiation",
    "transition_lattice_origin_ang",
    "shell_ionization_model",
    "photon_transport",
    "transport_mode",
    "mixed_c1",
    "mixed_c2",
    "mixed_max_step_um",
    "cxr_source",
    "cherenkov",
)
#: Channeling selectors shown and edited with the physics controls; the
#: remaining channeling fields are zone numerics. Both live in the profile's
#: ``[channeling]`` table and lower to :class:`pyrite.quantum.Channeling`.
CHANNELING_PHYSICS_KEYS = (
    "channeling_model",
    "channeling_plane",
    "channeling_axial",
    "channeling_admission",
)
#: Profile/CLI ownership partition: physics-owned profile keys.
PHYSICS_KEYS = (*PHYSICS_FIELDS, *CHANNELING_PHYSICS_KEYS)
