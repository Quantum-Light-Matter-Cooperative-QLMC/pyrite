"""Immutable, eagerly selected BeamPhysics particle data for local transport."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from hashlib import sha256
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.constants import c, electron_mass, elementary_charge

from ._particle_beam import ParticleBeam


def source_scalar(value: object, field: str) -> float:
    """Own a single finite numeric value after any public unit conversion."""
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or a.ndim:
        raise TypeError(f"openPMD {field} must be a real scalar")
    result = float(a)
    if not np.isfinite(result):
        raise ValueError(f"openPMD requires a finite {field}")
    return result


class OpenPMDSource(Mapping[str, Any]):
    """Map only provenance into identities and artifacts, never particle arrays.

    Immutable bytes also survive pickle and deepcopy. Rebuild cheap read-only
    NumPy views at use, with no reference to a mutable ParticleGroup or file.
    """

    __slots__ = ("_buffers", "_metadata")

    _buffers: tuple[bytes, ...]
    _metadata: Mapping[str, Any]

    def __init__(self, metadata: dict[str, Any], buffers: tuple[bytes, ...]):
        digest = sha256()
        for buffer in buffers:
            digest.update(buffer)
        frozen = MappingProxyType({**metadata, "sha256": digest.hexdigest()})
        object.__setattr__(self, "_metadata", frozen)
        object.__setattr__(self, "_buffers", buffers)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("openPMD snapshots are immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("openPMD snapshots are immutable")

    def __reduce__(self):
        return type(self), (dict(self), self._buffers)

    def __deepcopy__(self, memo):
        return self

    def __hash__(self) -> int:
        return hash(frozenset(self.items()))

    def __getitem__(self, key: str) -> Any:
        return self._metadata[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._metadata)

    def __len__(self) -> int:
        return len(self._metadata)

    def __repr__(self) -> str:
        return f"OpenPMDSource({self._metadata!r})"

    def records(self) -> ParticleBeam:
        """Build the same entrance records used by native GDF input."""
        position, beta, energy, probabilities, times = (
            np.frombuffer(buffer, dtype="<f8") for buffer in self._buffers
        )
        screen = self["coordinates"] == "screen"
        charge = self["charge_c"]
        return ParticleBeam(
            time_s=None if screen else float(times[0]),
            position_m=position.reshape(-1, 3),
            beta=beta.reshape(-1, 3),
            energy_keV=energy,
            probabilities=probabilities,
            signed_charge_c=-charge,
            absolute_charge_c=charge,
            sha256=self["sha256"],
            screen_position_m=float(position[2]) if screen else None,
            arrival_time_s=times if screen else None,
        )

    def validated_scalars(
        self, energy_keV: object, rep_rate_hz: object, bunch_charge_pc: object
    ) -> tuple[float, float, float]:
        """Keep derived scalar controls consistent on replacement and lowering."""
        energy_keV = source_scalar(energy_keV, "energy_keV")
        rep_rate_hz = source_scalar(rep_rate_hz, "rep_rate_hz")
        bunch_charge_pc = source_scalar(bunch_charge_pc, "bunch_charge_pc")
        if energy_keV != self["max_energy_keV"]:
            raise ValueError("openPMD fixes energy_keV to the maximum live kinetic energy")
        if rep_rate_hz < 0:
            raise ValueError("openPMD requires finite nonnegative rep_rate_hz")
        if bunch_charge_pc < 0:
            raise ValueError("openPMD requires finite nonnegative bunch_charge_pc")
        if self["normalization"] == "source_charge":
            if rep_rate_hz == 0:
                raise ValueError("source_charge requires positive rep_rate_hz")
            if bunch_charge_pc != self["charge_c"] * 1e12:
                raise ValueError("source_charge fixes bunch_charge_pc to the live charge")
        return energy_keV, rep_rate_hz, bunch_charge_pc


def _live_columns(data: Mapping[str, Any]) -> dict[str, np.ndarray]:
    missing = {"species", "status", "x", "y", "z", "px", "py", "pz", "t", "weight"} - data.keys()
    if missing:
        raise ValueError(f"missing openPMD fields: {sorted(missing)}")
    if not isinstance(data["species"], str) or data["species"] != "electron":
        raise ValueError("openPMD requires electron species")
    status = np.asarray(data["status"])
    if (
        status.ndim != 1
        or status.dtype.kind not in "fiu"
        or not np.all(np.isfinite(status))
        or not np.all(status == np.trunc(status))
    ):
        raise ValueError("expected one-dimensional integer particle status")
    live = status == 1
    if not np.any(live):
        raise ValueError("openPMD requires live electrons (status == 1)")
    columns = {}
    for name in ("x", "y", "z", "px", "py", "pz", "t", "weight"):
        a = np.asarray(data[name])
        if a.shape != live.shape or a.dtype.kind not in "fiu":
            raise ValueError(f"openPMD {name} must be a numeric vector matching status")
        columns[name] = a[live].astype(float, copy=False)
        if not np.all(np.isfinite(columns[name])):
            raise ValueError(f"openPMD {name} must be finite on live records")
    return columns


def openpmd_source(
    data: Mapping[str, Any],
    *,
    z_origin_m: float,
    normalization: str,
    group: str | None,
) -> OpenPMDSource:
    """Convert ParticleGroup units to joint incident-electron records.

    Source: beamphysics 0.18 ParticleGroup (m, eV/c, s, C) and
    E²=(pc)²+(mc²)². With momentum numerically in eV/c, beta=p/E,
    K=p²/(E+mc²) in eV tends to p²/(2m) at low speed. Assume one
    lab snapshot or a common-z screen. Positive live macrocharges w
    yield probabilities w/sum(w), uniform for equal charges, and a
    source current magnitude sum(w)*rep_rate_hz when selected.
    ParticleBeam.sample applies the signed field-free projection once.
    Validation: openpmd-beam-injection
    """
    if not isinstance(normalization, str) or normalization not in (
        "source_charge",
        "pyrite_current",
    ):
        raise ValueError("normalization must be 'source_charge' or 'pyrite_current'")
    z_origin_m = source_scalar(z_origin_m, "z_origin_m")
    a = _live_columns(data)
    times = a["t"]
    snapshot = np.all(times == times[0])
    if not snapshot and not np.all(a["z"] == a["z"][0]):
        raise ValueError("openPMD requires common time (snapshot) or common z (screen)")
    position = np.column_stack((a["x"], a["y"], a["z"]))
    momentum = np.column_stack((a["px"], a["py"], a["pz"]))
    rest = electron_mass * c**2 / elementary_charge
    with np.errstate(over="ignore", invalid="ignore"):
        p2 = np.sum(momentum**2, axis=1)
        total = np.sqrt(p2 + rest**2)
        kinetic = p2 / (total + rest) / 1000
        charge = float(a["weight"].sum())
    if not np.all(np.isfinite(kinetic) & (kinetic > 0)):
        raise ValueError("openPMD requires finite positive kinetic energy on live records")
    if np.any(a["weight"] <= 0) or not np.isfinite(charge):
        raise ValueError("openPMD requires positive live weights and finite total charge")
    beta = momentum / total[:, None]
    probabilities = a["weight"] / charge
    return OpenPMDSource(
        {
            "format": "openpmd-beamphysics",
            "group": group,
            "coordinates": "snapshot" if snapshot else "screen",
            "normalization": normalization,
            "z_origin_m": float(z_origin_m),
            "charge_c": charge,
            "max_energy_keV": float(kinetic.max()),
            "live_count": len(times),
            "excluded_count": len(data["status"]) - len(times),
        },
        tuple(
            a.astype("<f8", copy=False).tobytes()
            for a in (position, beta, kinetic, probabilities, times)
        ),
    )
