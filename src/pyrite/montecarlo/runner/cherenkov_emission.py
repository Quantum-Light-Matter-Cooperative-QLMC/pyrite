"""One coherent optical measurement per complete transport, on an independent grid.

Validation: cherenkov-tr-component-accounting
"""

from dataclasses import asdict

import numpy as np

from ..._cherenkov_config import OPTICAL_GRID_EV, Cherenkov, optical_inputs
from ..._optical_payload import JOINT_DOMAIN, OPTICAL_UNITS, optical_content_sha256
from ..spectrum._cherenkov_accounting import require_optical_ownership
from ..spectrum._cherenkov_disk_feedback import _screened_disk_passages
from ..spectrum._cherenkov_field import _crossing
from ..spectrum._cherenkov_plane import _joint_downstream_spectrum, _joint_window_spectrum
from ..spectrum.cherenkov import gated_refractive_index
from ..spectrum.cherenkov_tracks import row_cherenkov_yield
from ..spectrum.coherent_population import physical_bunch_electrons


def validate_optical_case(case):
    """Reject unsupported configurations before transport and at replay.

    Chi et al. Eq. (2) already contains both interfaces even below
    threshold. Keep ordinary X-ray production on disjoint grids.
    Validation: cherenkov-tr-component-accounting
    """
    record = case["cherenkov"]
    Cherenkov.from_record(record)
    medium, _ = optical_inputs(record)
    require_optical_ownership(case, require_grids=True)
    if (
        case["crystal"] != medium.transport_medium
        or tuple(map(tuple, case["composition"])) != medium.transport_composition
        or case["thickness_ang"] != 10000
        or case["crystal_width_mm"] != 0.004
        or case["crystal_height_mm"] != 0.004
        or case["tilt_deg"] != 0
        or case["tilt_azim_deg"] != 0
    ):
        raise ValueError("expected a normal 1 µm sio2 slab with 4 × 4 µm transport envelope")
    if (
        case["E0_keV"] not in (175, 230)
        or case["Ne"] != case["Ne_brem"]
        or case.get("energy_model") != "midpoint"
        or case.get("cxr_source") != "none"
    ):
        raise ValueError(
            "cherenkov requires 175 or 230 keV, equal fixed counts, midpoint and CXR off"
        )
    for key in (
        "beam_fwhm_mm",
        "beam_fwhm_y_mm",
        "transverse_distribution",
        "gdf_source",
        "energy_spread_frac",
        "abs_layers",
        "layer_radiators",
        "groove_spacing_ang",
        "channeling",
        "photon_transport",
        "brem_file",
        "secondary_threshold_eV",
        "adaptive_precision",
        "entry_sampling",
        "cone_split",
        "transport_mode",
        "straggling",
        "inelastic_model",
        "line_grid_policy",
        "_diagnostic_line_grid",
        "coherent_emission",
        "temporal_profile",
    ):
        if case.get(key) is not None:
            raise ValueError(
                f"unsupported cherenkov setting {key}, use a centered continuous-loss primary"
            )
    physical_bunch_electrons(case)


def validate_optical_execution(case):
    """Check the active executor for live or stored rows, independent of lowering."""
    from ..._backend import BACKEND
    from ..._physics_contract import BUILTIN_DESCRIPTORS, CHERENKOV_MODEL

    validate_optical_case(case)
    model = BUILTIN_DESCRIPTORS.get("emission.optical", CHERENKOV_MODEL)
    if BACKEND.name not in model.implementations:
        raise ValueError(f"cherenkov requires a CPU or CUDA backend, got {BACKEND.name}")


def _require_window_path(path, energy_keV):
    """Keep every passage within the matched, finite-disk aperture study.

    See cherenkov-bent-disk for the stress paths beyond both empirical
    cuts. The wider analytic energy screen alone cannot qualify a window.
    The norm on a straight transport row is maximal at an endpoint.

    Validation: cherenkov-bent-disk
    """
    rows, order, _ = _crossing(path, 0.001)
    first = order[0]
    if (
        np.linalg.norm(rows.start_ang[first]) > 1e-8
        or np.linalg.norm(rows.direction[first, :2]) > 1e-12
        or rows.kinetic_start_keV[first] != energy_keV
        or not np.allclose(
            rows.kinetic_start_keV[order[1:]], rows.kinetic_end_keV[order[:-1]], rtol=0, atol=1e-10
        )
    ):
        raise ValueError(
            "optical window requires centered, normal entry and continuous loss at the declared energy"
        )
    direction = rows.direction[:, :2]
    start = rows.start_ang[:, :2]
    end = start + rows.length_ang[:, None] * direction
    if np.any(np.linalg.norm(direction, axis=1) > 0.30) or np.any(
        np.linalg.norm(np.vstack((start, end)), axis=1) > 2000
    ):
        raise ValueError(
            "optical window requires transverse direction cosine ≤0.30 and radius ≤0.20 µm"
        )


def _host_rows(segments):
    from ..._backend import BACKEND

    keys = (
        "electron_id",
        "layer",
        "event_kind",
        "t_start_ang",
        "r_mid",
        "v_hat",
        "L_ang",
        "E_start_keV",
        "E_end_keV",
        "track_id",
        "generation",
        "channeling_zone",
        "vacuum_elec_id",
    )
    rows = {key: BACKEND.to_cpu(segments[key]) for key in keys if segments.get(key) is not None}
    for key in ("Ne", "secondary_tracks"):
        if key in segments:
            rows[key] = segments[key]
    return rows


def cached_optical(case, transport):
    """Score once for all scalar and directional views of this transport."""
    if case.get("cherenkov") is None:
        return None
    validate_optical_execution(case)
    # Directional copies may change the X-ray grid, never the beam, sample
    # or optical measurement. Power in particular depends on the pulse rate.
    key = (
        case["cherenkov"]["digest"],
        case["E0_keV"],
        case["seed"],
        case["Ne"],
        physical_bunch_electrons(case),
        case.get("rep_rate_hz"),
    )
    if "_optical" not in transport:
        scorer = OpticalScorer(case)
        scorer.add(transport["segs"])
        transport["_optical"] = (key, scorer.result())
    cached_key, score = transport["_optical"]
    if cached_key != key:
        raise ValueError("optical transport cached for different inputs")
    return score


class OpticalScorer:
    """Accumulate complete passages, never splitting a coherent current.

    Chi et al. Eq. (2) intensities add over independent primaries. Keep
    the same history order for a live capture or any block size on disk.
    Pending contributions stay private until every primary passes the
    feedback and window checks. No detector response is applied per block.

    Validation: cherenkov-tr-component-accounting
    """

    def __init__(self, case):
        from ..._backend import xp

        validate_optical_execution(case)
        self.case = case
        self.medium, self.detector = optical_inputs(case["cherenkov"])
        self.count = 0
        self.refractive_index = xp.asarray(
            gated_refractive_index(
                OPTICAL_GRID_EV, self.medium.response, max_loss_tangent=self.medium.max_loss_tangent
            )
        )
        self.joint = xp.zeros(OPTICAL_GRID_EV.size, dtype=xp.float64)
        self.internal = xp.zeros_like(self.joint)
        self.collected = xp.zeros_like(self.joint)

    def add(self, segments):
        """Score complete, consecutive electron IDs, squaring each passage once.

        Validation: cherenkov-tr-component-accounting
        """
        from ..._backend import xp

        rows = _host_rows(segments)
        ids = np.asarray(rows.get("electron_id"))
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or ids.min() != self.count
            or ids.max() >= self.case["Ne"]
            or rows.get("Ne", self.case["Ne"]) != self.case["Ne"]
        ):
            raise ValueError("optical scoring requires every incident electron exactly once")
        n = int(ids.max()) + 1 - self.count
        rows.update(electron_id=ids - self.count, Ne=n)
        passages = _screened_disk_passages(
            rows, self.medium, n_incident=n, thickness_mm=0.001, radius_mm=0.002
        )
        for primary, path in enumerate(passages, self.count):
            try:
                _require_window_path(path, self.case["E0_keV"])
            except ValueError as exc:
                raise ValueError(f"electron_id={primary}: {exc}") from exc
        grid = OPTICAL_GRID_EV
        for path in passages:
            self.internal += self._internal(path)
            self.joint += _joint_downstream_spectrum(path, self.medium, grid, xp=xp)
            self.collected += _joint_window_spectrum(
                path, self.medium, grid, distance_um=self.case["cherenkov"]["distance_um"], xp=xp
            )
        self.count += n

    def _internal(self, path):
        """One screened electron. Frank–Tamm on each linear-energy segment.

        The per-passage disk screen already requires ≥460 eV soft loss.
        Even taking the angular factor as one and the maximum qualified
        path length (1 µm / sqrt(1−0.30²)), the 1.5–3 eV internal energy
        is below 0.14 eV. This diagnostic never adds to the escaped budget.

        Validation: cherenkov-track-integration
        Validation: cherenkov-tr-component-accounting
        """
        from ..._backend import xp

        length = xp.asarray(path["L_ang"], dtype=xp.float64)
        return row_cherenkov_yield(
            xp.asarray(path["E_start_keV"], dtype=xp.float64) * 1e3,
            xp.asarray(path["E_end_keV"], dtype=xp.float64) * 1e3,
            length * 1e-10,
            -xp.ones_like(length),
            self.refractive_index,
        ).sum(axis=0)

    def result(self):
        """Normalize once, then apply the isolated pulse calibration once.

        Subthreshold internal yield is zero even when the finite slab
        radiates. Neither projection adds energy to the joint field.
        Validation: cherenkov-tr-component-accounting
        """
        from ..._backend import BACKEND, xp

        if self.count != self.case["Ne"]:
            raise ValueError("incomplete optical incident population")
        count = self.count
        grid = OPTICAL_GRID_EV
        collected = self.collected / count
        escaped = BACKEND.to_cpu(self.joint / count)
        population = physical_bunch_electrons(self.case)
        reading = self.detector.predict(
            xp.asarray(grid), collected * population, repetition_hz=self.case.get("rep_rate_hz")
        )
        score = dict(
            digest=self.case["cherenkov"]["digest"],
            energy_eV=grid.copy(),
            n_incident=count,
            units=OPTICAL_UNITS,
            cherenkov_internal=BACKEND.to_cpu(self.internal / count),
            optical_joint=escaped,
            optical_joint_domain=JOINT_DOMAIN,
            downstream_eV_per_primary=float(np.trapezoid(escaped * grid, grid)),
            electrons_per_pulse=population,
            collected=BACKEND.to_cpu(collected),
            optical_detected=asdict(reading),
        )
        score["content_sha256"] = optical_content_sha256(score)
        return score
