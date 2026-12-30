"""Resolved profile numerics and their stable CLI/JSON presentation."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from .._math_mode import resolve_math_mode
from .._numerics import CHANNELING_KEYS

NUMERICS_GROUPS = (
    (
        "sampling",
        (
            ("n_electrons", "cxr histories"),
            ("n_electrons_brem", "brem histories"),
        ),
    ),
    (
        "convergence",
        (
            ("n_families", "reflection families"),
            ("max_reflections", "maximum reflections"),
            ("mosaic_nodes", "mosaic nodes"),
            ("mosaic_route", "mosaic route"),
            ("line_yield_tolerance", "line-yield tolerance"),
            ("cxr_fiber", "full-fiber domain"),
        ),
    ),
    (
        "transport",
        (
            ("energy_model", "energy model"),
            ("max_dE_frac", "maximum fractional energy loss"),
            ("straggling", "straggling"),
            ("inelastic_model", "inelastic model"),
            ("inelastic_cutoff_eV", "inelastic cutoff (eV)"),
            ("secondary_threshold_eV", "secondary threshold (eV)"),
            ("elastic_model", "elastic model"),
            ("transport_mode", "transport mode"),
            ("mixed_c1", "mixed C1"),
            ("mixed_c2", "mixed C2"),
            ("mixed_max_step_um", "mixed maximum step (um)"),
            ("bremsstrahlung_model", "bremsstrahlung model"),
            ("radiative_model", "radiative model"),
            ("radiative_cutoff_eV", "radiative cutoff (eV)"),
            ("pair_production_model", "pair production model"),
            ("positron_transport", "positron transport"),
            ("atomic_electron_deflection", "atomic-electron deflection"),
            ("transition_radiation", "transition radiation"),
            ("shell_ionization_model", "shell-ionization model"),
            ("cxr_source", "characteristic-line source"),
        ),
    ),
    ("execution", (("math", "math mode"),)),
    (
        "channeling",
        tuple((key, key.replace("_", " ")) for key in CHANNELING_KEYS),
    ),
)


@dataclass(frozen=True)
class NumericsResolution:
    """Explicit and effective result-affecting numerics with provenance."""

    explicit: Mapping[str, object]
    effective: Mapping[str, object]
    sources: Mapping[str, str]

    def with_local_math(self) -> "NumericsResolution":
        """Preview the local fallback for display without pinning it on a run."""
        if self.effective["math"] is not None:
            return self
        local = resolve_math_mode()
        return replace(
            self,
            effective={**self.effective, "math": local.mode},
            sources={**self.sources, "math": local.source},
        )

    def field(self, key: str) -> dict[str, object]:
        """Return the value and source shared by summary and detailed views."""
        return {
            "explicit": self.explicit.get(key),
            "effective": self.effective[key],
            "source": self.sources[key],
        }

    def groups(self) -> list[dict[str, object]]:
        """Return stable, user-facing groups for CLI and JSON output."""
        return [
            {
                "name": group,
                "fields": [
                    {"key": key, "label": label, **self.field(key)} for key, label in fields
                ],
            }
            for group, fields in NUMERICS_GROUPS
        ]
