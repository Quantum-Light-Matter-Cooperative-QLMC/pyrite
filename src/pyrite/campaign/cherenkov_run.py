"""Resolve a portable optical disk request through the public scene and sweep."""

import math

from .._cherenkov_config import Cherenkov
from .._numerics import Numerics, Physics
from .._sampling import FixedSampling
from .._util.hashing import canonical_json_digest
from ..detectors import Detector
from ..results.store import DEFAULT_REP_RATE_HZ
from .beam import Beam, PointBunch, PointSpot
from .geometry import Footprint, Slab
from .lowering import build_sweep_cases
from .model import Scene, Sweep

_REQUIRED = {"beam_energy_keV", "histories", "seed", "bunch_charge_pc", "cherenkov"}


def _validate_request(request):
    if not isinstance(request, dict):
        raise ValueError("expected a JSON object with " + ", ".join(sorted(_REQUIRED)))
    if missing := _REQUIRED - request.keys():
        raise ValueError("missing required optical fields: " + ", ".join(sorted(missing)))
    if extra := request.keys() - _REQUIRED - {"parameter_sha256", "rep_rate_hz"}:
        raise ValueError("unknown optical fields: " + ", ".join(sorted(extra)))
    energies = request["beam_energy_keV"]
    if (
        not isinstance(energies, list)
        or not 1 <= len(energies) <= 2
        or any(value not in (175, 230) for value in energies)
        or len(set(energies)) != len(energies)
    ):
        raise ValueError("beam_energy_keV must be an array of 175 or 230 keV, or both once each")
    if type(request["histories"]) is not int or request["histories"] < 1:
        raise ValueError("histories must be a positive integer per energy")
    if type(request["seed"]) is not int or not 0 <= request["seed"] <= 2**64 - len(energies):
        raise ValueError(
            "seed plus each zero-based energy index must fit an unsigned 64-bit integer"
        )
    for key, unit in (("bunch_charge_pc", "pC"), ("rep_rate_hz", "Hz")):
        if key in request:
            value = request[key]
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative number in {unit}")


def cherenkov_cases(request):
    """Build one centered, fixed-count passage ensemble per requested beam energy."""
    _validate_request(request)
    energies = tuple(int(value) for value in request["beam_energy_keV"])
    count = request["histories"]
    selection = Cherenkov.from_record(request["cherenkov"])
    scene = Scene(
        beam=Beam(
            energy_keV=energies[0],
            bunch_charge_pc=request["bunch_charge_pc"],
            rep_rate_hz=request.get("rep_rate_hz", DEFAULT_REP_RATE_HZ),
            transverse=PointSpot(),
            longitudinal=PointBunch(),
        ),
        target=Slab(
            "sio2", 10000, 0, allow_normal_incidence=True, footprint=Footprint(0.004, 0.004)
        ),
        detector=Detector(),
        physics=Physics(
            cxr_source="none",
            radiative_model="uncoupled",
            bremsstrahlung_model="eedl",
            inelastic_model="continuous",
            straggling=False,
            atomic_electron_deflection="none",
            cherenkov=selection,
        ),
        numerics=Numerics(sampling=FixedSampling(count, count), seed=request["seed"]),
    )
    return build_sweep_cases(Sweep(scene, {"beam.energy_keV": energies}))


def cherenkov_identity(request, cases, content_key):
    """Pin the ordered, table-aware source keys before reservation or resume."""
    resolved = {"source_content_keys": [content_key(case) for case in cases]}
    digest = canonical_json_digest(resolved)
    if request.get("parameter_sha256", digest) != digest:
        raise ValueError(
            "cherenkov parameter_sha256 mismatch. Check beam, optical inputs, code and tables."
        )
    return dict(
        material="sio2", variant="cherenkov", parameter_sha256=digest, resolved_parameters=resolved
    )
