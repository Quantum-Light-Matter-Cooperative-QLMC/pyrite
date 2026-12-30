"""Field-ownership inventory for the existing Physics and Numerics schemas.

Channeling settings belong to :class:`pyrite.quantum.Channeling` (#1017), not
to either schema.

Descriptive metadata only, not a second validator, resolver, or serialization.
"""

from types import MappingProxyType

PHYSICAL_MODEL = "physical-model"
NUMERICAL_APPROXIMATION = "numerical-approximation"
SAMPLING_CONVERGENCE = "sampling-convergence"
KERNEL_TUNING = "kernel-tuning"
SCHEDULER_RESOURCE = "scheduler-resource"

PHYSICS_FIELD_OWNERS = MappingProxyType(
    {
        "emission": PHYSICAL_MODEL,
        "brem_source": PHYSICAL_MODEL,
        "cxr_source": PHYSICAL_MODEL,
        "straggling": PHYSICAL_MODEL,
        "inelastic_model": PHYSICAL_MODEL,
        "inelastic_cutoff_eV": PHYSICAL_MODEL,
        "secondary_threshold_eV": PHYSICAL_MODEL,
        "elastic_model": PHYSICAL_MODEL,
        "transport_mode": PHYSICAL_MODEL,
        "mixed_c1": PHYSICAL_MODEL,
        "mixed_c2": PHYSICAL_MODEL,
        "mixed_max_step_um": PHYSICAL_MODEL,
        "bremsstrahlung_model": PHYSICAL_MODEL,
        "radiative_model": PHYSICAL_MODEL,
        "radiative_cutoff_eV": PHYSICAL_MODEL,
        "pair_production_model": PHYSICAL_MODEL,
        "positron_transport": PHYSICAL_MODEL,
        "atomic_electron_deflection": PHYSICAL_MODEL,
        "transition_radiation": PHYSICAL_MODEL,
        "transition_lattice_origin_ang": PHYSICAL_MODEL,
        "shell_ionization_model": PHYSICAL_MODEL,
        "photon_transport": PHYSICAL_MODEL,
        "cherenkov": PHYSICAL_MODEL,
    }
)

#: Every ``Numerics`` field and every section setting (#1947), by owner.
NUMERICS_FIELD_OWNERS = MappingProxyType(
    {
        "cxr_chunk": KERNEL_TUNING,
        "brem_chunk": KERNEL_TUNING,
        "math": KERNEL_TUNING,
        "transport_core": KERNEL_TUNING,
        "energy_model": NUMERICAL_APPROXIMATION,
        "max_dE_frac": NUMERICAL_APPROXIMATION,
        "cxr_reflections": SAMPLING_CONVERGENCE,
        "sampling": SAMPLING_CONVERGENCE,
        "seed": SAMPLING_CONVERGENCE,
        "energy_bins": NUMERICAL_APPROXIMATION,
        "temporal_profile": NUMERICAL_APPROXIMATION,
        "line_roulette": SAMPLING_CONVERGENCE,
        "cone_split": SAMPLING_CONVERGENCE,
        "absorption_pruning": NUMERICAL_APPROXIMATION,
        "line_resolution": NUMERICAL_APPROXIMATION,
        "transport": NUMERICAL_APPROXIMATION,
        "radiation": NUMERICAL_APPROXIMATION,
        "execution": KERNEL_TUNING,
        "variance_reduction": SAMPLING_CONVERGENCE,
    }
)
# Scheduler/resource settings are owned by pyrite.execution, not these fields.
