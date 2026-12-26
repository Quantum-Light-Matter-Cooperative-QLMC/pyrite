"""Portable selection of a finite, single-passage optical measurement."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any

import numpy as np

from ._physics_contract import CHERENKOV_MODEL, CHERENKOV_TRACK_MODEL

if TYPE_CHECKING:
    from ._optical_energy import CalibratedPulseEnergyDetector
    from .materials.optical_media import CherenkovMedium

OPTICAL_GRID_EV = np.linspace(1.5, 3.0, 33)
OPTICAL_GRID_EV.setflags(write=False)


def _canonical(data: Mapping[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, init=False)
class Cherenkov:
    """Select the experimental coherent optical signal of a lossless silica disk.

    Supply a :class:`~pyrite.materials.optical_media.CherenkovMedium` for
    constant n=1.46 at 1.5–3 eV and a calibrated isolated-pulse energy detector.
    The disk is 1 µm thick with a 2 µm radius. The rectangular aperture spans
    x=0.25–2.25 µm and y=±2 µm at ``distance_um`` (1 or 2) beyond the exit.
    Use the matching 4 µm square transport envelope. Every passage must remain
    inside the disk. See the radiation physics guide for the validity limits.

    The immutable JSON snapshot travels with each resolved case. Calibration,
    material response, geometry, grids and model all affect its digest.
    """

    _json: str

    def __init__(
        self,
        medium: CherenkovMedium,
        detector: CalibratedPulseEnergyDetector,
        *,
        distance_um: float,
    ) -> None:
        from ._optical_energy import CalibratedPulseEnergyDetector
        from .materials.optical_media import CherenkovMedium

        if not isinstance(medium, CherenkovMedium):
            raise TypeError("cherenkov requires an explicit optical CherenkovMedium")
        if not isinstance(detector, CalibratedPulseEnergyDetector):
            raise TypeError("cherenkov requires a calibrated pulse energy detector")
        if isinstance(distance_um, bool) or distance_um not in (1, 2):
            raise ValueError("cherenkov distance_um must be 1 or 2 beyond the exit face")
        if (
            medium.transport_medium != "sio2"
            or medium.band_eV != (1.5, 3.0)
            or medium.absorption_basis != "assumed-lossless"
            or not np.all(medium._band_epsilon() == 1.46**2)
        ):
            raise ValueError("optical_joint requires constant lossless sio2 n=1.46 over 1.5–3 eV")
        medium.require_detector_support(detector)
        knots = detector.energy_eV
        if not np.isin(knots[(knots > 1.5) & (knots < 3)], OPTICAL_GRID_EV).all():
            raise ValueError("in-band calibration breakpoints must lie on the 33 optical nodes")
        data = dict(
            model=CHERENKOV_MODEL,
            track_model=CHERENKOV_TRACK_MODEL,
            medium=medium.to_record(),
            energy_eV=OPTICAL_GRID_EV.tolist(),
            thickness_um=1.0,
            radius_um=2.0,
            bounds_um=[0.25, 2.25, -2.0, 2.0],
            distance_um=float(distance_um),
            detector=dict(
                calibration_id=detector.calibration_id,
                energy_eV=knots.tolist(),
                efficiency=detector.efficiency.tolist(),
                pulse_gain_v_per_j=float(detector.pulse_gain_v_per_j),
                noise_rms_v=float(detector.noise_rms_v),
                saturation_v=None
                if detector.saturation_v is None
                else float(detector.saturation_v),
                response_sha256=detector.response_sha256,
            ),
        )
        object.__setattr__(self, "_json", _canonical(data))

    @classmethod
    def silica(cls, *, detector: CalibratedPulseEnergyDetector, distance_um: float) -> Cherenkov:
        """Use idealized lossless silica at n=1.46 and 2.20 g/cm³ over 1.5–3 eV.

        This explicit nondispersive model does not use or approximate a fitted
        extinction spectrum. The detector calibration remains a required input.
        """
        from .materials.optical import OpticalResponse
        from .materials.optical_media import CherenkovMedium

        source = "Synthetic constant n=1.46, kappa=0"
        response = OpticalResponse(
            medium="sio2",
            segments=((np.array([1.5, 3.0]), np.full(2, 1.46**2, dtype=complex)),),
            source=source,
            source_sha256=sha256(source.encode()).hexdigest(),
            license="synthetic",
            sample_state="idealized homogeneous silica disk",
            dataset_id="constant-disk-control",
            reference="cherenkov-disk-feedback",
            source_units="eV, dimensionless index",
            uncertainty="exact model input",
        )
        medium = CherenkovMedium(
            response,
            "sio2",
            2.20,
            "nominal amorphous silica density",
            (1.5, 3.0),
            "assumed-lossless",
        )
        return cls(medium, detector, distance_um=distance_um)

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical measurement inputs."""
        return sha256(self._json.encode()).hexdigest()

    def to_record(self) -> dict[str, Any]:
        """Return an independent JSON-compatible copy with its digest."""
        return {**json.loads(self._json), "digest": self.digest}

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> Cherenkov:
        """Validate all inputs and reject changed or unknown model records."""
        medium, detector = optical_inputs(record)
        selection = cls(medium, detector, distance_um=record.get("distance_um", 0))
        if _canonical(record) != _canonical(selection.to_record()):
            raise ValueError("cherenkov model, geometry, response or digest mismatch")
        return selection


def optical_inputs(record):
    """Restore physical inputs independently of paths on the submitter."""
    from ._optical_energy import CalibratedPulseEnergyDetector
    from .materials.optical_media import CherenkovMedium

    if not isinstance(record, Mapping):
        raise ValueError("cherenkov requires a portable optical record")
    try:
        medium = CherenkovMedium.from_record(record["medium"])
        params = dict(record["detector"])
        params.pop("response_sha256")
        return medium, CalibratedPulseEnergyDetector(**params)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("invalid cherenkov medium or detector calibration record") from exc
