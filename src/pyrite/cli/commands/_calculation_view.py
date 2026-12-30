"""Grouped SETTING / VALUE / SOURCE views of Numerics and Physics fields.

``pyrite profile numerics show`` and ``pyrite profile physics show`` are
disjoint: Numerics owns sampling, reflections/mosaic, integration, math and the
channeling grid; Physics owns emission, models, cutoffs and the channeling
model (the API partition ``pyrite._numerics.PHYSICS_KEYS``). Named presets
render through the same groups.
"""

from collections.abc import Iterable, Mapping
from typing import Any

from pyrite._numerics import (
    CHANNELING_KEYS,
    CONVERGENCE_KEYS,
    EXECUTION_KEYS,
    PHYSICS_KEYS,
    SAMPLING_KEYS,
)
from pyrite._precision import Precision
from pyrite.campaign.profile_precision import policy_view
from pyrite.console.tables import emit_settings, value_source

Row = Mapping[str, Any]

_NUMERICS_GROUPS = (
    ("Sampling", (*SAMPLING_KEYS, "precision")),
    ("Reflections and mosaic", CONVERGENCE_KEYS),
    ("CXR grid", ("cxr_grid_policy",)),
    ("Execution", EXECUTION_KEYS),
    ("Channeling grid", tuple(key for key in CHANNELING_KEYS if key not in PHYSICS_KEYS)),
)
_PHYSICS_GROUPS = (
    ("Emission", ("emission",)),
    ("Channeling", tuple(key for key in CHANNELING_KEYS if key in PHYSICS_KEYS)),
)
_POLICY_LABELS = (
    ("target_rse", "target rse"),
    ("min_histories", "min histories"),
    ("max_histories", "max histories"),
    ("brem_target_rse", "brem target rse"),
    ("observables", "observables"),
)


def _grouped(rows: Iterable[Row], groups, rest: str) -> list[tuple[str, list[Row]]]:
    rows = list(rows)
    owner = {key: title for title, keys in groups for key in keys}
    titles = [title for title, _keys in groups]
    # The residual group sits just before the channeling group.
    titles.insert(len(titles) - 1, rest)
    return [
        (title, selected)
        for title in titles
        if (selected := [row for row in rows if owner.get(row["key"], rest) == title])
    ]


def _plain(rows: Iterable[Row]) -> list[tuple[str, object, object]]:
    return [(row["label"], row["effective"], row["source"]) for row in rows]


#: Displayed default mosaic draws/nodes per resolved route (#1207).
_MOSAIC_NODES_DISPLAY = {
    "auto": "automatic (256 draws when sampled)",
    "analytic": "unused (analytic)",
    "mc": 5,
    "mc-sampled": 256,
}


def reflection_rows(rows: list[Row]) -> list[tuple[str, object, object]]:
    """Describe omitted reflection controls as their requested automatic policy."""
    values = {row["key"]: row["effective"] for row in rows}
    display: dict[str, object] = {}
    if "mosaic_nodes" in values and values["mosaic_nodes"] is None:
        route = values.get("mosaic_route", "auto")
        display["mosaic_nodes"] = _MOSAIC_NODES_DISPLAY.get(str(route), "automatic")
    if values.get("cxr_fiber") is not None:  # the fiber domain owns the reflections
        owned = ("n_families", "max_reflections", "line_yield_tolerance")
        display |= dict.fromkeys(owned, "unused (full-fiber)")
    elif values.get("n_families") is not None:
        pass
    else:
        automatic = values.get("max_reflections") is None
        display["n_families"] = (
            "automatic" if automatic or values.get("line_yield_tolerance") else 4
        )
        if automatic and values.get("line_yield_tolerance") is None:
            display["line_yield_tolerance"] = "automatic (0.001)"
    return [
        (row["label"], display.get(row["key"], row["effective"]), row["source"]) for row in rows
    ]


def sampling_rows(rows: list[Row], adaptive: Mapping[str, Any] | None):
    """Sampling rows led by the history-count mode; fixed counts unused when adaptive."""
    if adaptive is None:
        policy = next((row for row in rows if row["key"] == "precision"), None)
        if policy is None:
            source = next(
                (row["source"] for row in rows if row["explicit"] is not None), "built-in"
            )
            return [("mode", "fixed", source), *_plain(rows)]
        source = policy["source"]
        effective = policy_view(Precision.from_dict(policy["effective"]).to_dict())
        return [
            ("mode", "adaptive", source),
            *((key, value, source) for key, value in effective.items() if value is not None),
        ]
    effective, source = adaptive["effective"], adaptive["source"]
    if effective is None:
        # Fixed mode follows from the profile's own settings (counts, emission, ...).
        origin = next(
            (row["source"] for row in rows if value_source(row["source"]) != "default"), "profile"
        )
        return [("mode", f"fixed ({adaptive['fixed_reason']})", origin), *_plain(rows)]
    return [
        ("mode", f"adaptive ({value_source(source)} policy)", source),
        *(
            (label, effective[key], source)
            for key, label in _POLICY_LABELS
            if effective.get(key) is not None
        ),
        *((row["label"], "unused (adaptive)", row["source"]) for row in rows),
    ]


def emit_numerics(rows: Iterable[Row], *, adaptive: Mapping[str, Any] | None = None) -> None:
    """Render Numerics-owned rows in groups; physics rows are ignored."""
    selected = [row for row in rows if row["key"] not in PHYSICS_KEYS]
    for title, group in _grouped(selected, _NUMERICS_GROUPS, "Integration"):
        if title == "Sampling":
            values = sampling_rows(group, adaptive)
        elif title == "Reflections and mosaic":
            values = reflection_rows(group)
        else:
            values = _plain(group)
        emit_settings(title, values)


def emit_physics(rows: Iterable[Row]) -> None:
    """Render Physics-owned rows (plus emission) in groups."""
    selected = [row for row in rows if row["key"] in PHYSICS_KEYS or row["key"] == "emission"]
    for title, group in _grouped(selected, _PHYSICS_GROUPS, "Models and cutoffs"):
        emit_settings(title, _plain(group))
