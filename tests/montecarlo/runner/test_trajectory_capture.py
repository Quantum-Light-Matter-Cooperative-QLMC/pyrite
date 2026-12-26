"""Opt-in transport-trajectory artifacts: schema, run capture, and VTK export.

Capture must be a read-only side channel: the HDF5 artifact reproduces the
exact ``simulate_trajectories`` mapping a case transported, and a captured run's
spectra are bit-for-bit those of the same seeded run without capture.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pyrite.campaign.geometry import Footprint
from pyrite.materials import CATALOG
from pyrite.montecarlo import runner
from pyrite.montecarlo import trajectories as traj
from pyrite.montecarlo.geometry import tilted_geometry
from pyrite.montecarlo.groove import GrooveSpec
from pyrite.montecarlo.trajectories import (
    TrajectoryArtifactError,
    TrajectoryArtifactExistsError,
    TrajectoryCapture,
    preflight_capture,
    read_trajectory_artifact,
    write_trajectory_artifact,
)
from pyrite.montecarlo.trajectory_export import export_segments_vtp
from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
from tests.helpers.trajectory_schema import SCHEMA2_FIXTURE, downgrade

_SI = dict(element="Si", n_atoms_per_ang3=0.05)


def _case(name="hopg 0.1um tilt 0/az 0", E0_keV=30.0, seed=42):
    E_grid = (100.0, 200.0, 10.0)
    return dict(
        name=name,
        crystal="hopg",
        composition=CATALOG.crystal("hopg").composition,
        hkl_list=[(0, 0, 2)],
        B_ang2=0.8,
        E0_keV=float(E0_keV),
        thickness_ang=1e4,
        E_grid=E_grid,
        E_grid_line=E_grid,
        E_grid_brem=(0.0, 500.0, 50.0),
        theta_obs_rad=np.deg2rad(90.0),
        dtheta_obs_rad=np.deg2rad(2.0),
        tilt_deg=0.0,
        tilt_azim_deg=0.0,
        domega_sr=1e-4,
        beam_uvw=(0, 0, 1),
        mosaic_fwhm_rad=None,
        mosaic_mc_fwhm_rad=None,
        mosaic_mc_nodes=1,
        abs_layers=None,
        layer_radiators=None,
        brem_file=None,
        Ne=10,
        Ne_brem=5,
        seed=seed,
        spec_chunk=None,
        brem_chunk=None,
    )


def _assert_same_tree(actual, expected, path="transport"):
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray), path
        assert actual.dtype == expected.dtype, path
        assert actual.shape == expected.shape, path
        np.testing.assert_array_equal(actual, expected, err_msg=path)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert list(actual) == list(expected), path
        for key in expected:
            _assert_same_tree(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected), path
        assert len(actual) == len(expected), path
        for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _assert_same_tree(a, e, f"{path}/{index}")
    else:
        assert type(actual) is type(expected), path
        assert actual == expected, path


def _grooved_transport():
    tilt = np.deg2rad(60.0)
    beam, _ = tilted_geometry(np.deg2rad(40.0), tilt, 0.0)
    return simulate_trajectories(
        10.0,
        50,
        5000.0,
        seed=1,
        beam_dir=beam,
        groove=GrooveSpec(spacing_ang=500.0, depth_ang=400.0, tilt_polar_rad=tilt),
        tilt_polar_rad=tilt,
        **_SI,
    )


# ---- schema round trip ------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"energy_model": "midpoint", "max_dE_frac": 0.05},
        {"energy_model": "midpoint", "straggling": True},
        {"beam_fwhm_mm": 1e-4, "bunch_length_fs": 10.0, "collect_diagnostics": True},
    ],
    ids=["frozen", "midpoint-substeps", "straggling", "beam-diagnostics"],
)
def test_artifact_round_trips_the_complete_transport_result(tmp_path, kwargs):
    segs = simulate_trajectories(
        20.0, 20, 2000.0, seed=3, transport_core="lockstep", **_SI, **kwargs
    )
    case = _case()

    path = write_trajectory_artifact(
        tmp_path / "a.h5", segs, case=case, provenance={"stem": "hopg", "parameter_sha256": "p"}
    )
    artifact = read_trajectory_artifact(path)

    _assert_same_tree(artifact.transport, segs)
    assert artifact.case["name"] == case["name"]
    assert artifact.provenance == {"stem": "hopg", "parameter_sha256": "p"}
    assert artifact.attrs["parameter_sha256"] == "p"
    assert artifact.attrs["case_sha256"] == traj.case_digest(case)
    assert artifact.attrs["segment_count"] == segs["L_ang"].size
    assert artifact.attrs["fields"] == list(segs)
    assert artifact.units["r_mid"] == "angstrom"
    assert artifact.units["E_start_keV"] == "keV"
    assert artifact.units["electron_id"] == "1"
    assert artifact.units["n_backscattered"] == "1"


def test_grooved_vacuum_legs_round_trip(tmp_path):
    segs = _grooved_transport()
    assert segs["vacuum_start_ang"].shape[0] > 0

    artifact = read_trajectory_artifact(
        write_trajectory_artifact(tmp_path / "g.h5", segs, case=_case())
    )

    _assert_same_tree(artifact.transport, segs)


def test_shell_secondary_result_round_trips(tmp_path):
    from pyrite.materials import CATALOG
    from pyrite.montecarlo import shell_configuration
    from pyrite.xsgen.sbethe.catalog import resolve_catalog_table

    if not shell_configuration._default_path().is_file():
        pytest.skip("pinned SBETHE reference data have not been fetched")
    segs = simulate_trajectories(
        20.0,
        20,
        2.0e4,
        composition=CATALOG.crystal("silicon").composition,
        E_cut_keV=2.0,
        seed=11,
        energy_model="midpoint",
        stopping_tables=[resolve_catalog_table("silicon").arrays()],
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=50.0,
        inelastic_materials=["silicon"],
        secondary_threshold_eV=1000.0,
        transport_core="per-electron",
    )
    assert {"track_id", "secondary_tracks", "secondaries", "inelastic"} <= set(segs)

    artifact = read_trajectory_artifact(
        write_trajectory_artifact(tmp_path / "s.h5", segs, case=_case())
    )

    _assert_same_tree(artifact.transport, segs)


def test_coupled_radiative_result_round_trips(tmp_path):
    from dataclasses import replace

    from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
    from tests.helpers.bremslib import synthetic_bremslib_arrays

    table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=6)
    table = replace(
        table,
        scaled_sdcs_mb=table.scaled_sdcs_mb * 1e5,
        scaled_ddcs_mb_sr=table.scaled_ddcs_mb_sr * 1e5,
    )
    segs = simulate_trajectories(
        E0_keV=60.0,
        Ne=20,
        thickness_ang=4_000.0,
        composition=[("C", 0.1)],
        E_cut_keV=10.0,
        seed=42,
        energy_model="midpoint",
        transport_core="lockstep",
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=1_000.0,
        bremslib_tables={"C": table},
    )
    assert "hard_radiative_direction" in segs

    artifact = read_trajectory_artifact(
        write_trajectory_artifact(tmp_path / "r.h5", segs, case=_case())
    )

    _assert_same_tree(artifact.transport, segs)


def test_aliases_are_hard_links_not_copies(tmp_path):
    segs = simulate_trajectories(20.0, 5, 2000.0, seed=0, **_SI)
    path = write_trajectory_artifact(tmp_path / "a.h5", segs, case=_case())

    with h5py.File(path) as handle:
        transport = handle["transport"]
        assert transport["E_keV"] == transport["E_start_keV"]
        assert transport["t_ang"] == transport["t_start_ang"]
        assert transport["elec_id"] == transport["electron_id"]


def test_nested_optional_fields_and_empty_arrays_round_trip(tmp_path):
    # Shape of the shell/secondary/radiative metadata without their tables.
    transport = {
        "electron_id": np.empty(0, dtype=np.int64),
        "L_ang": np.empty(0),
        "flags": np.array([True, False]),
        "inelastic": {"model": "shell-soft-hard", "cutoff_eV": 50.0, "materials": ["si"]},
        "radiative": {"bremslib_tables": (("Si", 14, "k", "d"),)},
        "secondaries": {"counts_per_generation": [{"n": 3}], "threshold_eV": 1e3},
        "secondary_tracks": {"parent_id": np.array([-1, 0], dtype=np.int64)},
        "stopping_tables": ((np.arange(3.0), np.arange(3.0) ** 2),),
        "transport_diagnostics": {"p50": None, "p90": np.float32(0.5)},
        "n_layers": 1,
        "Ne": np.int64(4),
    }

    artifact = read_trajectory_artifact(
        write_trajectory_artifact(tmp_path / "n.h5", transport, case=_case())
    )

    _assert_same_tree(artifact.transport, transport)


@pytest.mark.parametrize("seed", [0, 2**63 - 1, 2**63, 2**64 - 1])
def test_unsigned_seed_preserves_case_and_python_type(tmp_path, seed):
    case = _case(seed=seed)
    path = write_trajectory_artifact(tmp_path / "seed.h5", {}, case=case)
    stored = read_trajectory_artifact(path, load_transport=False).case
    assert type(stored["seed"]) is int
    assert stored["seed"] == seed
    assert traj.case_digest(stored) == traj.case_digest(case)
    with h5py.File(path) as handle:
        assert handle["case/payload/seed"].dtype == (np.int64 if seed < 2**63 else np.uint64)


@pytest.mark.parametrize("value", [-(2**63) - 1, 2**64])
def test_unrepresentable_integer_leaves_no_partial_artifact(tmp_path, value):
    with pytest.raises(OverflowError, match="64-bit"):
        write_trajectory_artifact(tmp_path / "seed.h5", {"n_layers": value}, case=_case())
    assert not list(tmp_path.iterdir())


def test_unsupported_values_fail_before_publishing(tmp_path):
    with pytest.raises(TypeError, match="unsupported type"):
        write_trajectory_artifact(tmp_path / "x.h5", {"bad": object()}, case=_case())
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("storage_policy", ["compact", "throughput"])
def test_device_arrays_download_in_bounded_blocks(tmp_path, monkeypatch, storage_policy):
    class FakeDevice:
        """Minimal device-array stand-in: slicing stays on device."""

        def __init__(self, host):
            self.host = host
            self.shape, self.dtype, self.size = host.shape, host.dtype, host.size

        def __getitem__(self, index):
            return FakeDevice(self.host[index])

    def _download(value):
        downloads.append(value.host.shape[0])
        return value.host.copy()

    downloads = []
    monkeypatch.setattr(traj, "is_device_array", lambda value: isinstance(value, FakeDevice))
    monkeypatch.setattr(traj, "_to_cpu", _download)
    monkeypatch.setattr(traj, "_DEVICE_BLOCK_BYTES", 10 * 3 * 8)
    host = np.arange(95 * 3, dtype=np.float64).reshape(95, 3)

    path = write_trajectory_artifact(
        tmp_path / "d.h5", {"r_mid": FakeDevice(host)}, case=_case(), storage_policy=storage_policy
    )

    assert max(downloads) == 10 and sum(downloads) == 95
    np.testing.assert_array_equal(read_trajectory_artifact(path).transport["r_mid"], host)


def test_cuda_resident_run_captures_device_segments(tmp_path):
    """GPU-path check: resident CUDA segments are captured without a host copy."""
    from pyrite import _backend

    if _backend.BACKEND.name not in _backend.CUPY_BACKENDS:
        pytest.skip("selected backend is not a CuPy device")
    pytest.importorskip("cupy")
    case = _case()
    capture = TrajectoryCapture(root=str(tmp_path))

    transport = runner._transport_case(
        case, transport_core="cuda", keep_segments_on_device=True, trajectory_capture=capture
    )

    artifact = read_trajectory_artifact(capture.path_for(case))
    assert artifact.settings["segments_on_device"] is True
    np.testing.assert_array_equal(
        artifact.transport["r_mid"], _backend._to_cpu(transport["segs"]["r_mid"])
    )


# ---- completion and overwrite ---------------------------------------------


@pytest.mark.parametrize("storage_policy", ["compact", "throughput"])
def test_interrupted_write_leaves_nothing_readable(tmp_path, monkeypatch, storage_policy):
    real = traj._write_node
    calls = []

    def _fail_late(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(traj, "_write_node", _fail_late)
    segs = simulate_trajectories(20.0, 5, 2000.0, seed=0, **_SI)

    with pytest.raises(KeyboardInterrupt):
        write_trajectory_artifact(
            tmp_path / "a.h5", segs, case=_case(), storage_policy=storage_policy
        )

    assert list(tmp_path.iterdir()) == []


def test_incomplete_or_foreign_files_are_rejected(tmp_path):
    incomplete = tmp_path / "i.h5"
    with h5py.File(incomplete, "w") as handle:
        handle.attrs["format"] = traj.FORMAT
        handle.attrs["schema_version"] = traj.SCHEMA_VERSION
        handle.attrs["complete"] = False
    foreign = tmp_path / "f.h5"
    with h5py.File(foreign, "w"):
        pass
    future = tmp_path / "v.h5"
    with h5py.File(future, "w") as handle:
        handle.attrs["format"] = traj.FORMAT
        handle.attrs["schema_version"] = traj.SCHEMA_VERSION + 1
        handle.attrs["complete"] = True

    with pytest.raises(TrajectoryArtifactError, match="incomplete"):
        read_trajectory_artifact(incomplete)
    with pytest.raises(TrajectoryArtifactError, match="not a PyRITE"):
        read_trajectory_artifact(foreign)
    with pytest.raises(TrajectoryArtifactError, match="schema_version"):
        read_trajectory_artifact(future)


def test_existing_artifact_requires_explicit_overwrite(tmp_path):
    first = simulate_trajectories(20.0, 5, 2000.0, seed=0, **_SI)
    second = simulate_trajectories(20.0, 5, 2000.0, seed=1, **_SI)
    path = write_trajectory_artifact(tmp_path / "a.h5", first, case=_case())

    with pytest.raises(TrajectoryArtifactExistsError):
        write_trajectory_artifact(path, second, case=_case())
    write_trajectory_artifact(path, second, case=_case(), overwrite=True)

    _assert_same_tree(read_trajectory_artifact(path).transport, second)


@pytest.mark.parametrize("storage_policy", ["compact", "throughput"])
def test_failed_overwrite_preserves_complete_artifact(tmp_path, monkeypatch, storage_policy):
    original = _bunched_interleaved_transport()
    path = write_trajectory_artifact(tmp_path / "saved.h5", original, case=_case())
    before = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("writer failed")

    monkeypatch.setattr(traj, "_write_node", fail)
    with pytest.raises(OSError, match="writer failed"):
        write_trajectory_artifact(
            path, original, case=_case(), overwrite=True, storage_policy=storage_policy
        )

    assert path.read_bytes() == before
    assert not path.with_suffix(".h5.partial").exists()
    _assert_same_tree(read_trajectory_artifact(path).transport, original)


def test_artifact_paths_are_deterministic_and_collision_free():
    a = traj.artifact_relpath({"name": "hopg ne=10/5", "E0_keV": 30.0})
    b = traj.artifact_relpath({"name": "hopg ne=10_5", "E0_keV": 30.0})

    assert a == traj.artifact_relpath({"name": "hopg ne=10/5", "E0_keV": 30})
    assert a.parent != b.parent
    assert a.name == "E0_30keV.h5"
    assert "/" not in a.parent.name


# ---- preflight -------------------------------------------------------------


def _seed(capture, case, provenance=None):
    segs = simulate_trajectories(20.0, 2, 2000.0, seed=0, **_SI)
    return write_trajectory_artifact(
        capture.path_for(case), segs, case=case, provenance=provenance or capture.provenance
    )


def test_preflight_refuses_to_replace_without_overwrite(tmp_path):
    case = _case()
    capture = TrajectoryCapture(root=str(tmp_path))
    _seed(capture, case)

    with pytest.raises(TrajectoryArtifactExistsError, match="--overwrite-trajectories"):
        preflight_capture(capture, [case], [case])

    plan = preflight_capture(TrajectoryCapture(root=str(tmp_path), overwrite=True), [case], [case])
    assert (plan.to_write, plan.replaced) == (1, 1)


def test_preflight_counts_cached_cases_and_removes_stale_partials(tmp_path):
    kept, missing, todo = _case("a"), _case("b"), _case("c")
    capture = TrajectoryCapture(root=str(tmp_path), provenance={"parameter_sha256": "p"})
    _seed(capture, kept)
    partial = capture.path_for(todo)
    partial = partial.with_name(partial.name + traj.PARTIAL_SUFFIX)
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"torn")

    plan = preflight_capture(capture, [kept, missing, todo], [todo])

    assert (plan.to_write, plan.kept, plan.missing_cached, plan.replaced) == (1, 1, 1, 0)
    assert not partial.exists()


@pytest.mark.parametrize("stale", ["case", "parameters"])
def test_preflight_rejects_a_cached_artifact_of_different_physics(tmp_path, stale):
    case = _case()
    capture = TrajectoryCapture(root=str(tmp_path), provenance={"parameter_sha256": "new"})
    if stale == "case":
        _seed(capture, {**case, "seed": case["seed"] + 1} | {"name": case["name"]})
    else:
        _seed(capture, case, provenance={"parameter_sha256": "old"})

    with pytest.raises(TrajectoryArtifactError, match="different physics"):
        preflight_capture(capture, [case], [])


@pytest.mark.parametrize("requested", ["mott", "elsepa", None])
def test_preflight_matches_a_legacy_artifact_only_as_mott(tmp_path, requested):
    legacy = _case()
    legacy.pop("elastic_model", None)
    capture = TrajectoryCapture(root=str(tmp_path))
    with h5py.File(_seed(capture, legacy), "r+") as handle:
        del handle["case"].attrs["elastic_default"]
    case = legacy if requested is None else {**legacy, "elastic_model": requested}

    if requested == "mott":
        assert preflight_capture(capture, [case], []).kept == 1
    else:
        with pytest.raises(TrajectoryArtifactError, match="different physics"):
            preflight_capture(capture, [case], [])


# ---- run pipeline ----------------------------------------------------------


@pytest.mark.parametrize("storage_policy", ["compact", "throughput"])
def test_run_case_capture_matches_transport_and_leaves_spectra_unchanged(tmp_path, storage_policy):
    case = _case()
    capture = TrajectoryCapture(root=str(tmp_path), storage_policy=storage_policy)

    plain = runner.run_case(case)
    captured = runner.run_case(case, trajectory_capture=capture)

    for key in ("spec", "spec_characteristic", "brem", "brem_wide"):
        np.testing.assert_array_equal(captured[key], plain[key])
    artifact = read_trajectory_artifact(capture.path_for(case))
    transport = runner._transport_case(case)["segs"]
    _assert_same_tree(artifact.transport, transport)
    assert artifact.settings["Ne_transport"] == max(case["Ne"], case["Ne_brem"])
    assert artifact.settings["E_cut_by_electrons"].shape == (artifact.settings["Ne_transport"],)
    assert artifact.attrs["seed"] == case["seed"]


def test_run_without_capture_never_passes_the_option(monkeypatch):
    seen = []
    monkeypatch.setattr(runner, "_transport_case", lambda *a, **kw: seen.append(kw) or {})
    monkeypatch.setattr(runner, "_spectrum_case", lambda *a, **kw: {})

    runner.run_case(_case())

    assert seen == [
        {"transport_core": "auto", "keep_segments_on_device": False, "trajectory_capture": None}
    ]


@pytest.mark.slow
def test_cpu_worker_pool_writes_one_artifact_per_case(tmp_path):
    cases = [_case("a"), _case("b", E0_keV=20.0)]
    capture = TrajectoryCapture(root=str(tmp_path))

    runner.run_cases(cases, max_workers=2, progress=False, engine="cpu", trajectory_capture=capture)

    for case in cases:
        artifact = read_trajectory_artifact(capture.path_for(case))
        assert artifact.case["name"] == case["name"]
        assert artifact.attrs["E0_keV"] == case["E0_keV"]


def test_run_sweep_captures_new_cases_only_and_keeps_checkpoints_identical(tmp_path, capsys):
    from pyrite.runs.run import run_sweep

    cases = [_case("a"), _case("b")]
    plain_results, captured_results = {}, {}
    run_sweep(
        cases,
        plain_results,
        checkpoint_path=str(tmp_path / "plain" / "hopg"),
        progress=False,
        max_workers=0,
    )
    capture = TrajectoryCapture(root=str(tmp_path / "traj"))
    run_sweep(
        cases[:1],
        captured_results,
        checkpoint_path=str(tmp_path / "cap" / "hopg"),
        progress=False,
        max_workers=0,
        trajectory_capture=capture,
    )
    # Resume: case "a" is cached and must not be re-transported or re-captured.
    run_sweep(
        cases,
        captured_results,
        checkpoint_path=str(tmp_path / "cap" / "hopg"),
        progress=False,
        max_workers=0,
        trajectory_capture=capture,
    )

    out = capsys.readouterr().out
    assert "1 already captured" in out
    for name in ("a", "b"):
        assert capture.path_for(_case(name)).is_file()
        for key in ("spec", "brem"):
            np.testing.assert_array_equal(
                captured_results[name][30.0][key], plain_results[name][30.0][key]
            )
    assert not any(path.name.startswith("E0_") for path in tmp_path.joinpath("plain").rglob("*"))


# ---- export ----------------------------------------------------------------


def _read_vtp(path):
    """Minimal appended-raw VTK PolyData reader (UInt64 headers, little endian)."""
    data = Path(path).read_bytes()
    head, _, tail = data.partition(b'<AppendedData encoding="raw">')
    raw = tail[tail.index(b"_") + 1 :]
    root = ET.fromstring(head + b"</VTKFile>")
    types = {
        "Float64": "<f8",
        "Float32": "<f4",
        "Int64": "<i8",
        "Int32": "<i4",
        "Int16": "<i2",
        "Int8": "i1",
        "UInt8": "u1",
    }
    arrays = {}
    for node in root.iter("DataArray"):
        offset = int(node.get("offset"))
        size = int(np.frombuffer(raw[offset : offset + 8], "<u8")[0])
        values = np.frombuffer(raw[offset + 8 : offset + 8 + size], types[node.get("type")])
        comps = int(node.get("NumberOfComponents", "1"))
        arrays[node.get("Name")] = values.reshape(-1, comps) if comps > 1 else values
    piece = root.find(".//Piece")
    return piece, arrays


def test_vtp_export_keeps_geometry_and_electron_association(tmp_path, monkeypatch):
    import pyrite.montecarlo.trajectory_export as export

    monkeypatch.setattr(export, "_BLOCK_ROWS", 7)  # force blocks straddling the vacuum rows
    transported = _grooved_transport()
    path = write_trajectory_artifact(tmp_path / "g.h5", transported, case=_case())
    # Export follows the stored electron-major row order.
    stored = np.argsort(transported["electron_id"], kind="stable")
    segs = {
        key: value[stored] if key in traj.row_fields() else value
        for key, value in transported.items()
    }
    n_seg, n_vac = segs["L_ang"].size, segs["vacuum_start_ang"].shape[0]

    summary = export_segments_vtp(path, tmp_path / "g.vtp")
    piece, arrays = _read_vtp(tmp_path / "g.vtp")

    assert summary["cells"] == int(piece.get("NumberOfLines")) == n_seg + n_vac
    points = arrays["Points"]
    starts, ends = points[0::2], points[1::2]
    np.testing.assert_allclose(0.5 * (starts + ends)[:n_seg], segs["r_mid"])
    np.testing.assert_allclose(np.linalg.norm(ends - starts, axis=1)[:n_seg], segs["L_ang"])
    np.testing.assert_array_equal(starts[n_seg:], segs["vacuum_start_ang"])
    np.testing.assert_array_equal(ends[n_seg:], segs["vacuum_end_ang"])
    np.testing.assert_array_equal(
        arrays["electron_id"], np.concatenate([segs["electron_id"], segs["vacuum_elec_id"]])
    )
    np.testing.assert_array_equal(arrays["is_vacuum"], np.repeat([0, 1], [n_seg, n_vac]))
    np.testing.assert_array_equal(arrays["connectivity"], np.arange(2 * (n_seg + n_vac)))
    np.testing.assert_array_equal(arrays["offsets"], np.arange(2, 2 * (n_seg + n_vac) + 1, 2))
    assert "E_keV" not in arrays and "initial_r_ang" not in arrays


def test_vtp_export_fills_row_only_fields_on_vacuum_legs(tmp_path):
    segs = _grooved_transport()
    n_seg = segs["L_ang"].size
    path = write_trajectory_artifact(tmp_path / "g.h5", segs, case=_case())

    export_segments_vtp(path, tmp_path / "g.vtp")
    _, arrays = _read_vtp(tmp_path / "g.vtp")
    no_vacuum = export_segments_vtp(path, tmp_path / "n.vtp", include_vacuum=False)

    assert (arrays["layer"][n_seg:] == -1).all()
    assert no_vacuum["cells"] == n_seg and "is_vacuum" not in no_vacuum["fields"]


def test_vtp_opens_in_vtk(tmp_path):
    pyvista = pytest.importorskip("pyvista")
    segs = simulate_trajectories(20.0, 20, 2000.0, seed=3, energy_model="midpoint", **_SI)
    path = write_trajectory_artifact(tmp_path / "m.h5", segs, case=_case())
    export_segments_vtp(path, tmp_path / "m.vtp")

    mesh = pyvista.read(tmp_path / "m.vtp")

    assert mesh.n_cells == segs["L_ang"].size
    # Schema 2 stores whole histories contiguously; VTP preserves that storage
    # order (subset exports add segment_id, the transported row index).
    order = np.argsort(segs["electron_id"], kind="stable")
    np.testing.assert_array_equal(mesh.cell_data["electron_id"], segs["electron_id"][order])
    np.testing.assert_array_equal(mesh.cell_data["event_kind"], segs["event_kind"][order])


def test_export_cli_writes_beside_artifacts_and_refuses_to_clobber(tmp_path):
    from pyrite.cli.commands.trajectories import export_command as command

    segs = simulate_trajectories(20.0, 5, 2000.0, seed=0, **_SI)
    write_trajectory_artifact(tmp_path / "run" / "a" / "E0_20keV.h5", segs, case=_case())
    cli = CliRunner()

    first = cli.invoke(command, [str(tmp_path / "run")])
    again = cli.invoke(command, [str(tmp_path / "run")])
    forced = cli.invoke(command, [str(tmp_path / "run"), "--overwrite"])

    assert first.exit_code == 0, first.output
    assert (tmp_path / "run" / "a" / "E0_20keV.vtp").is_file()
    assert again.exit_code == 1 and "--overwrite" in again.output
    assert forced.exit_code == 0


def test_export_cli_out_dir_mirrors_a_run_directory(tmp_path):
    from pyrite.cli.commands.trajectories import export_command as command

    segs = simulate_trajectories(20.0, 5, 2000.0, seed=0, **_SI)
    run = tmp_path / "run"
    for name in ("a", "b"):  # every case has the same E0 file name
        write_trajectory_artifact(run / name / "E0_20keV.h5", segs, case=_case(name))

    result = CliRunner().invoke(command, [str(run), "--out-dir", str(tmp_path / "vtp")])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "vtp" / "a" / "E0_20keV.vtp").is_file()
    assert (tmp_path / "vtp" / "b" / "E0_20keV.vtp").is_file()


def test_run_reports_artifact_conflicts_without_a_traceback(monkeypatch):
    from pyrite.cli.commands import scan as scan_cli
    from pyrite.runs import scan
    from tests.helpers.cli import invoke

    def _refuse(*_args, **_kwargs):
        raise TrajectoryArtifactExistsError("1 trajectory artifact(s) already exist")

    monkeypatch.setattr(scan, "_run_material", _refuse)
    result = invoke(scan_cli.command, ["standard", "-m", "hopg", "--trajectories", "traj"])

    assert result.exit_code == 1
    assert "already exist" in result.stderr
    assert "Traceback" not in result.stderr


# ---- schema 2: typed case and spectrum-phase replay (#186) ------------------


def _production_case(kind, tmp_path, monkeypatch):
    """Small production-built typed case of one spectrum-input family."""
    from dataclasses import replace

    from pyrite import _cxr_grid_policy
    from pyrite.campaign.config import material_sweep
    from pyrite.campaign.geometry import Stack
    from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
    from pyrite.detectors import EnergyBins

    bins = EnergyBins(cxr=np.arange(100.0, 3500.0, 20.0), brem=np.arange(100.0, 30000.0, 500.0))
    if kind == "flat":
        sweep = Sweep(
            material="hopg", thickness_ang=1e4, beam=BeamSpec(energy_keV=30.0), tilt_deg=30.0
        )
        sweep = replace(sweep, energy_bins=bins)
    elif kind == "grooved":
        sweep = Sweep(
            material="hopg",
            tilt_deg=45.0,
            tilt_azim_deg=180.0,
            groove_spacing_ang=2.0e4,
            thickness_ang=2.0e4,
            beam=BeamSpec(energy_keV=30.0),
            crystal_width_mm=None,
            crystal_height_mm=None,
            energy_bins=bins,
        )
    elif kind == "multilayer":
        sweep = Sweep(
            material="mose2",
            n_families=4,
            beam=BeamSpec(energy_keV=30.0),
            target=Stack.on_substrate(
                "mose2", 300.0, "silicon", 3000.0, tilt_deg=-30.0, footprint=Footprint(5.0, 5.0)
            ),
            energy_bins=bins,
        )
    elif kind == "secondaries":
        sweep = Sweep(
            material="silicon",
            n_families=4,
            thickness_ang=2e4,
            beam=BeamSpec(energy_keV=30.0),
            tilt_deg=30.0,
            energy_bins=bins,
        )
        build = dict(
            inelastic_model="shell-soft-hard",
            inelastic_cutoff_eV=50.0,
            secondary_threshold_eV=1000.0,
            radiative_model="uncoupled",
        )
        case = build_cases(sweep, n_electrons=24, n_electrons_brem=12, **build)[0]
        assert "secondary_threshold_eV" in case
        return case
    else:  # an uncovered energy resolves its line grid from the trajectories
        monkeypatch.setattr(_cxr_grid_policy, "cache_dir", lambda: tmp_path / "grid-cache")
        # Fixed families: grid resolution, not selection, is under test (#1301).
        sweep = replace(material_sweep("hopg"), n_families=2)
        sweep = replace(sweep, beam=replace(sweep.beam, energy_keV=77.0))
    options = (
        {"inelastic_model": "continuous", "straggling": False, "radiative_model": "uncoupled"}
        if kind == "grooved"
        else {}
    )
    case = build_cases(sweep, n_electrons=24, n_electrons_brem=12, **options)[0]
    assert (kind == "auto-line-grid") == ("line_grid_policy" in case)
    return case


def _assert_same_output(actual, expected):
    # Replay skips live transport and its private scheduling/recovery telemetry.
    assert {k for k in actual if not k.startswith("_")} == {
        k for k in expected if not k.startswith("_")
    }
    for key, value in expected.items():
        if key.startswith("_"):
            continue
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(actual[key], value, err_msg=key)
            assert actual[key].dtype == value.dtype, key
        else:
            assert actual[key] == value, key


def test_typed_case_round_trips_exactly(tmp_path, monkeypatch):
    from pyrite.montecarlo.case import Case

    case = _production_case("multilayer", tmp_path, monkeypatch)
    segs = simulate_trajectories(20.0, 2, 2000.0, seed=0, **_SI)

    artifact = read_trajectory_artifact(
        write_trajectory_artifact(tmp_path / "c.h5", segs, case=case)
    )

    assert type(artifact.case) is Case
    assert artifact.case == case
    _assert_same_tree(artifact.case.to_dict(), case.to_dict(), "case")
    assert artifact.attrs["case_sha256"] == traj.case_digest(artifact.case)


def test_mapping_case_keeps_tuples_numpy_scalars_and_paths(tmp_path):
    case = {**_case(), "theta_obs_rad": np.float64(1.5), "brem_file": Path("b.npz")}
    segs = simulate_trajectories(20.0, 2, 2000.0, seed=0, **_SI)

    artifact = read_trajectory_artifact(
        write_trajectory_artifact(tmp_path / "m.h5", segs, case=case)
    )

    _assert_same_tree(artifact.case, case, "case")


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["flat", "grooved", "multilayer", "secondaries", "auto-line-grid"])
def test_spectrum_from_artifact_is_the_live_spectrum(tmp_path, monkeypatch, kind):
    case = _production_case(kind, tmp_path, monkeypatch)
    capture = TrajectoryCapture(root=str(tmp_path / "traj"))

    live = runner.run_case(case, transport_core="lockstep", trajectory_capture=capture)
    artifact = read_trajectory_artifact(capture.path_for(case))
    replayed = runner.spectrum_from_artifact(artifact)

    _assert_same_output(replayed, live)
    if kind == "auto-line-grid":
        assert "line_grid_resolved" in replayed


def _captured(tmp_path):
    case = _case()
    capture = TrajectoryCapture(root=str(tmp_path))
    runner.run_case(case, trajectory_capture=capture)
    return case, capture.path_for(case)


@pytest.mark.parametrize("change", ["table", "model"])
def test_replay_refuses_changed_physics_before_scoring(tmp_path, monkeypatch, change):
    from dataclasses import replace

    from pyrite.campaign.physics_view import resolved_physics_view
    from pyrite.montecarlo.runner import case_tables

    legacy = read_trajectory_artifact(SCHEMA2_FIXTURE)
    markers = {"consumed-table": "a" * 64}
    view = resolved_physics_view(legacy.case, table_markers=markers)
    if change == "model":
        view = replace(view, model_markers=((*view.model_markers, ("future_model", "v2"))))
    path = tmp_path / "with-physics.h5"
    write_trajectory_artifact(
        path,
        legacy.transport,
        case=legacy.case,
        settings={"resolved_physics": view.to_json()},
        spectrum_inputs=legacy.spectrum_inputs,
    )
    current_markers = {"consumed-table": "b" * 64} if change == "table" else markers
    monkeypatch.setattr(case_tables, "case_table_markers", lambda case: current_markers)
    monkeypatch.setattr(
        runner, "_spectrum_case", lambda *a: pytest.fail("must refuse before scoring")
    )
    with pytest.raises(TrajectoryArtifactError, match="physics model or table identity changed"):
        runner.spectrum_from_artifact(read_trajectory_artifact(path))
    with pytest.raises(TrajectoryArtifactError, match="physics model or table identity changed"):
        runner.stream_spectrum_from_artifact(path)


def test_legacy_capture_without_physics_snapshot_does_not_resolve_current_tables(monkeypatch):
    from pyrite.montecarlo.runner import artifacts, case_tables

    legacy = read_trajectory_artifact(SCHEMA2_FIXTURE)
    assert "resolved_physics" not in legacy.settings
    monkeypatch.setattr(
        case_tables,
        "case_table_markers",
        lambda case: pytest.fail("legacy replay must retain its historical contract"),
    )
    case, _ = artifacts._checked_case_and_inputs(legacy, None)
    assert case == legacy.case


def test_schema_1_artifacts_stay_readable_but_cannot_feed_spectra(tmp_path):
    case, path = _captured(tmp_path)
    downgrade(path, 1)

    artifact = read_trajectory_artifact(path)

    assert artifact.schema_version == 1 and artifact.spectrum_inputs is None
    assert artifact.case["E_grid"] == list(case["E_grid"])  # JSON: tuples became lists
    with pytest.raises(TrajectoryArtifactError, match="predates spectrum-phase inputs"):
        runner.spectrum_from_artifact(artifact)


def test_artifact_without_spectrum_inputs_is_refused(tmp_path):
    segs = simulate_trajectories(20.0, 2, 2000.0, seed=0, **_SI)
    artifact = read_trajectory_artifact(
        write_trajectory_artifact(tmp_path / "a.h5", segs, case=_case())
    )

    with pytest.raises(TrajectoryArtifactError, match="no spectrum-phase inputs"):
        runner.spectrum_from_artifact(artifact)


def test_mismatched_case_is_refused(tmp_path):
    case, path = _captured(tmp_path)
    artifact = read_trajectory_artifact(path)

    with pytest.raises(TrajectoryArtifactError, match="different case"):
        runner.spectrum_from_artifact(artifact, {**case, "seed": case["seed"] + 1})


@pytest.mark.parametrize(
    "node", ["spectrum_inputs/n_hat", "spectrum_inputs/E_grid", "spectrum_inputs/Ne_brem"]
)
def test_inputs_that_disagree_with_their_case_are_refused(tmp_path, node):
    _case, path = _captured(tmp_path)
    with h5py.File(path, "r+") as handle:
        dataset = handle[node]
        dataset[...] = dataset[()] + 1

    with pytest.raises(TrajectoryArtifactError, match="disagrees with its case"):
        runner.spectrum_from_artifact(read_trajectory_artifact(path))


# ---- electron-major storage and streamed spectra (#186) ---------------------


def _interleaved_transport():
    segs = simulate_trajectories(
        20.0, 30, 2000.0, seed=5, transport_core="lockstep", energy_model="midpoint", **_SI
    )
    ids = segs["electron_id"]
    assert not np.all(ids[1:] >= ids[:-1])  # lockstep interleaves electrons
    return segs


def test_rows_are_stored_electron_major_and_read_back_in_transport_order(tmp_path):
    segs = _interleaved_transport()
    path = write_trajectory_artifact(tmp_path / "o.h5", segs, case=_case())

    with h5py.File(path) as handle:
        stored = handle["transport/electron_id"][()]
        order = handle["transport_order"][()]
        assert handle.attrs["row_order"] == "electron"
        assert not handle["transport/initial_E_keV"].attrs.get("pyrite_row", False)
    np.testing.assert_array_equal(stored, segs["electron_id"][order])
    assert np.all(stored[1:] >= stored[:-1])
    _assert_same_tree(read_trajectory_artifact(path).transport, segs)


@pytest.mark.parametrize("max_rows", [1, 7, 40, 10**9])
def test_streamed_blocks_partition_rows_into_whole_electrons(tmp_path, max_rows):
    segs = _interleaved_transport()
    path = write_trajectory_artifact(tmp_path / "b.h5", segs, case=_case())
    order = np.argsort(segs["electron_id"], kind="stable")

    blocks = list(traj.iter_electron_row_blocks(path, max_rows))

    seen = set()
    for block in blocks:
        ids = block["electron_id"]
        assert ids.size <= max_rows or np.unique(ids).size == 1
        assert seen.isdisjoint(np.unique(ids))
        seen.update(np.unique(ids).tolist())
        assert block["Ne"] == segs["Ne"]
        np.testing.assert_array_equal(block["initial_E_keV"], segs["initial_E_keV"])
    for key in ("L_ang", "r_mid", "E_end_keV", "event_kind"):
        np.testing.assert_array_equal(
            np.concatenate([block[key] for block in blocks]), segs[key][order]
        )


def _same_record(got, ref):
    """Recursive equality with floats compared to rel 1e-12 (summation order)."""
    if isinstance(ref, dict):
        return set(got) == set(ref) and all(_same_record(got[k], ref[k]) for k in ref)
    if isinstance(ref, (list, tuple)):
        return len(got) == len(ref) and all(map(_same_record, got, ref))
    if isinstance(ref, float) and not isinstance(ref, bool):
        return got == pytest.approx(ref, rel=1e-12)
    return got == ref


@pytest.mark.parametrize("kind", ["flat", "grooved", "multilayer", "secondaries", "auto-line-grid"])
def test_streamed_spectrum_matches_the_live_spectrum(tmp_path, monkeypatch, kind):
    case = _production_case(kind, tmp_path, monkeypatch)
    capture = TrajectoryCapture(root=str(tmp_path / "traj"))
    live = runner.run_case(case, transport_core="lockstep", trajectory_capture=capture)
    path = capture.path_for(case)
    block = max(1, traj.read_trajectory_header(path)["segment_count"] // 5)
    assert len(list(traj.iter_electron_row_blocks(path, block))) > 2

    streamed = runner.stream_spectrum_from_artifact(path, max_segments=block)

    assert set(streamed) == {key for key in live if not key.startswith("_")}
    for key, value in live.items():
        if isinstance(value, np.ndarray):
            # Only the summation order across blocks differs from the live run.
            np.testing.assert_allclose(streamed[key], value, rtol=1e-12, atol=0, err_msg=key)
        elif key == "line_data_coverage":
            # Replay records one audit per electron block; totals match the live population.
            from collections import Counter

            def counts(records):
                total = Counter()
                for record in records:
                    total.update(record["counts"])
                return total

            assert counts(streamed[key]) == counts(value)
            assert {r["schema"] for r in streamed[key]} == {r["schema"] for r in value}
        elif key == "reflection_selection" and value is not None:
            # Same selected set; measured shell yields differ only by block
            # summation order (fiber HOPG selects automatically since #1301).
            assert _same_record(streamed[key], value), key
        elif not key.startswith("_"):
            assert streamed[key] == value, key


def test_stream_refuses_cases_that_need_every_segment(tmp_path):
    case = {**_case(), "coherent_emission": True}
    capture = TrajectoryCapture(root=str(tmp_path))
    runner.run_case(case, trajectory_capture=capture)

    with pytest.raises(TrajectoryArtifactError, match="coherent_emission needs every segment"):
        runner.stream_spectrum_from_artifact(capture.path_for(case))


def test_stream_refuses_schema_1(tmp_path):
    _case, path = _captured(tmp_path)
    downgrade(path, 1)

    with pytest.raises(TrajectoryArtifactError, match="predates spectrum-phase inputs"):
        runner.stream_spectrum_from_artifact(path)


# ---- schema 3: compact rows and per-electron index (#398) -------------------


def _bunched_interleaved_transport():
    segs = simulate_trajectories(
        20.0,
        30,
        2000.0,
        seed=5,
        transport_core="lockstep",
        energy_model="midpoint",
        max_dE_frac=0.05,
        beam_fwhm_mm=1e-4,
        bunch_length_fs=10.0,
        **_SI,
    )
    assert np.unique(segs["t0_ang"]).size > 1  # a real bunch: t0 differs by history
    return segs


def test_schema_3_stores_compact_rows_and_reads_them_back_exactly(tmp_path):
    segs = _bunched_interleaved_transport()
    path = write_trajectory_artifact(tmp_path / "c.h5", segs, case=_case())
    order = np.argsort(segs["electron_id"], kind="stable")
    stored_ids = segs["electron_id"][order]
    starts = np.flatnonzero(np.r_[True, np.diff(stored_ids) != 0])

    with h5py.File(path) as handle:
        transport = handle["transport"]
        ids = transport["electron_id"]
        assert ids.dtype == np.int32 and ids.attrs["pyrite_dtype"] == segs["electron_id"].dtype.str
        assert transport["substep_id"].dtype == np.int16
        assert transport["flight_id"].dtype == np.int32
        assert transport["elec_id"] == ids  # the alias links to the compact dataset
        r_mid = transport["r_mid"]
        assert r_mid.chunks == (min(traj._ROW_CHUNK, r_mid.shape[0]), 3)
        assert r_mid.compression == traj._ROW_FILTERS["compression"] and r_mid.shuffle
        assert "pyrite_dtype" not in r_mid.attrs  # floats keep their dtype
        t0 = transport["t0_ang"]
        assert t0.attrs["pyrite_kind"] == "electron_rows" and t0.attrs["rows"] == len(
            segs["t0_ang"]
        )
        np.testing.assert_array_equal(t0[()], segs["t0_ang"][order][starts])
        index = handle["electron_index"]
        np.testing.assert_array_equal(index["electron_id"][()], stored_ids[starts])
        np.testing.assert_array_equal(index["row_start"][()], starts)
        np.testing.assert_array_equal(index["row_stop"][()], np.r_[starts[1:], stored_ids.size])
        assert handle["transport_order"].dtype == np.int32
    artifact = read_trajectory_artifact(path)
    assert artifact.schema_version == 3
    _assert_same_tree(artifact.transport, segs)


@pytest.mark.parametrize(
    ("storage_policy", "compression"), [("compact", "lzf"), ("throughput", None)]
)
def test_capture_storage_policy_round_trip(tmp_path, storage_policy, compression):
    segs = _bunched_interleaved_transport()
    capture = TrajectoryCapture(root=str(tmp_path), storage_policy=storage_policy)
    path = capture.write(_case(), segs)

    with h5py.File(path) as handle:
        assert handle.attrs["schema_version"] == traj.SCHEMA_VERSION
        assert handle.attrs["storage_policy"] == storage_policy
        assert handle.attrs["complete"]
        row = handle["transport/r_mid"]
        assert row.compression == compression
        assert bool(row.shuffle) == (compression is not None)
        assert row.chunks == (min(traj._ROW_CHUNK, len(segs["r_mid"])), 3)
        assert handle["transport/electron_id"].dtype == np.dtype("int32")
        assert handle["transport/t0_ang"].attrs["pyrite_kind"] == "electron_rows"
        assert handle["transport/elec_id"].id == handle["transport/electron_id"].id
        assert handle["electron_index/electron_id"].compression == compression
        assert handle["transport_order"].compression == compression

    _assert_same_tree(read_trajectory_artifact(path).transport, segs)


@pytest.mark.parametrize("invalid", ["fast", "", "Compact"])
def test_invalid_capture_storage_policy_is_rejected_before_io(tmp_path, invalid):
    with pytest.raises(ValueError, match="storage_policy"):
        TrajectoryCapture(root=str(tmp_path), storage_policy=invalid)
    with pytest.raises(ValueError, match="storage_policy"):
        write_trajectory_artifact(
            tmp_path / "bad.h5",
            {"r_mid": np.zeros((3, 3))},
            case=_case(),
            storage_policy=invalid,
        )
    assert not list(tmp_path.iterdir())


def test_per_history_field_that_varies_stays_per_row(tmp_path):
    segs = simulate_trajectories(20.0, 5, 2000.0, seed=0, **_SI)
    segs["t0_ang"] = np.arange(segs["L_ang"].size, dtype=float)

    path = write_trajectory_artifact(tmp_path / "v.h5", segs, case=_case())

    with h5py.File(path) as handle:
        assert handle["transport/t0_ang"].attrs["pyrite_kind"] == "array"
    _assert_same_tree(read_trajectory_artifact(path).transport, segs)


def test_ids_outside_the_compact_range_keep_their_dtype(tmp_path):
    segs = simulate_trajectories(20.0, 5, 2000.0, seed=0, **_SI)
    segs["electron_id"] = segs["electron_id"] + 2**40
    segs["elec_id"] = segs["electron_id"]

    path = write_trajectory_artifact(tmp_path / "w.h5", segs, case=_case())

    with h5py.File(path) as handle:
        assert handle["transport/electron_id"].dtype == np.int64
        assert "pyrite_dtype" not in handle["transport/electron_id"].attrs
        assert handle["electron_index/electron_id"].dtype == np.int64
    _assert_same_tree(read_trajectory_artifact(path).transport, segs)


@pytest.mark.parametrize("storage_policy", ["compact", "throughput"])
def test_device_row_fields_compact_in_bounded_blocks(tmp_path, monkeypatch, storage_policy):
    class FakeDevice:
        """Device-array stand-in: slicing and reductions stay on device."""

        def __init__(self, host):
            self.host = host
            self.shape, self.dtype, self.size = host.shape, host.dtype, host.size

        def __getitem__(self, index):
            # Under the CUDA backend the writer indexes with device arrays.
            return FakeDevice(self.host[index.get() if hasattr(index, "get") else index])

        def min(self):
            return self.host.min()

        def max(self):
            return self.host.max()

    def _download(value):
        downloads.append(value.host.shape[0])
        return value.host.copy()

    downloads = []
    monkeypatch.setattr(traj, "is_device_array", lambda value: isinstance(value, FakeDevice))
    monkeypatch.setattr(traj, "_to_cpu", _download)
    monkeypatch.setattr(traj, "_DEVICE_BLOCK_BYTES", 10 * 3 * 8)
    host = _bunched_interleaved_transport()
    rows = ("r_mid", "electron_id", "t0_ang", "L_ang")
    device = {key: FakeDevice(host[key]) for key in rows}

    path = write_trajectory_artifact(
        tmp_path / "d.h5", device, case=_case(), storage_policy=storage_policy
    )

    # Only the ID column the row order and index derive from comes down whole.
    n_rows = host["L_ang"].size
    assert downloads.count(n_rows) == 1 and max(d for d in downloads if d != n_rows) <= 30
    with h5py.File(path) as handle:
        assert handle["transport/t0_ang"].attrs["pyrite_kind"] == "electron_rows"
        assert handle["transport/electron_id"].dtype == np.int32
    _assert_same_tree(read_trajectory_artifact(path).transport, {key: host[key] for key in rows})


def test_row_view_slices_like_the_transported_arrays(tmp_path):
    segs = _bunched_interleaved_transport()
    path = write_trajectory_artifact(tmp_path / "s.h5", segs, case=_case())
    order = np.argsort(segs["electron_id"], kind="stable")

    with h5py.File(path) as handle:
        view = traj.transport_view(handle)
        n = len(segs["L_ang"])
        for key in ("electron_id", "t0_ang", "substep_id", "r_mid"):
            stored = segs[key][order]
            node = view[key]
            assert node.dtype == stored.dtype and node.shape == stored.shape, key
            for a, b in ((0, n), (3, 17), (n - 5, n), (7, 7)):
                np.testing.assert_array_equal(node[a:b], stored[a:b], err_msg=key)
            assert node[-1] == stored[-1] if stored.ndim == 1 else True
            np.testing.assert_array_equal(node[()], stored)
        np.testing.assert_array_equal(view["r_mid"][2:9, :2], segs["r_mid"][order][2:9, :2])


@pytest.mark.parametrize("max_rows", [1, 7, 40, 10**9])
def test_indexed_and_legacy_streams_yield_identical_blocks(tmp_path, max_rows):
    segs = _bunched_interleaved_transport()
    current = write_trajectory_artifact(tmp_path / "3.h5", segs, case=_case())
    legacy = downgrade(write_trajectory_artifact(tmp_path / "2.h5", segs, case=_case()), 2)
    with h5py.File(legacy) as handle:
        assert "electron_index" not in handle and handle["transport/electron_id"].dtype == np.int64

    indexed = list(traj.iter_electron_row_blocks(current, max_rows))
    scanned = list(traj.iter_electron_row_blocks(legacy, max_rows))

    assert len(indexed) == len(scanned)
    for a, b in zip(indexed, scanned, strict=True):
        _assert_same_tree(a, b, "block")


def test_genuine_schema_2_capture_reads_and_replays_as_schema_3(tmp_path):
    legacy = read_trajectory_artifact(SCHEMA2_FIXTURE)
    assert legacy.schema_version == 2
    rewritten = read_trajectory_artifact(
        write_trajectory_artifact(
            tmp_path / "r.h5",
            legacy.transport,
            case=legacy.case,
            settings=legacy.settings,
            provenance=legacy.provenance,
            spectrum_inputs=legacy.spectrum_inputs,
        )
    )

    assert rewritten.schema_version == 3
    _assert_same_tree(rewritten.transport, legacy.transport)
    _assert_same_output(
        runner.spectrum_from_artifact(rewritten), runner.spectrum_from_artifact(legacy)
    )
    block = max(1, legacy.attrs["segment_count"] // 5)
    _assert_same_output(
        runner.stream_spectrum_from_artifact(rewritten.path, max_segments=block),
        runner.stream_spectrum_from_artifact(SCHEMA2_FIXTURE, max_segments=block),
    )


@pytest.mark.parametrize("kind", ["legacy", "eedl-fallback", "multilayer", "coherent"])
def test_pre_adapter_seeded_scoring_baseline(kind, monkeypatch):
    """Pin transport and existing output slots before adapter extraction (#485)."""
    from pyrite.montecarlo import Case
    from tests.helpers.photon_mode_off import assert_photon_mode_off_bitwise
    from tests.helpers.physics_baseline import (
        assert_output_baseline,
        resolved_baseline,
        transport_signature,
    )

    # The resolved fallback is the same EEDL case; resolution itself is tested
    # in test_case with an absent-table stub.
    case = Case(**resolved_baseline("legacy" if kind == "eedl-fallback" else kind)["case"])
    tp, output = assert_photon_mode_off_bitwise(case, monkeypatch)
    actual = {"transport": transport_signature(tp["segs"])}
    actual["spectra"] = {
        name: output[name].tolist() for name in ("spec", "spec_characteristic", "brem_wide", "brem")
    }
    if kind == "coherent":
        actual["spectra"]["spec_coherent"] = output["spec_coherent"].tolist()
    assert_output_baseline(kind, actual)


@pytest.mark.parametrize("legacy", [False, True])
def test_artifact_omitted_elastic_model_obeys_recorded_default(tmp_path, legacy):
    _, path = _captured(tmp_path)
    if legacy:
        with h5py.File(path, "r+") as handle:
            del handle["case"].attrs["elastic_default"]
    artifact = read_trajectory_artifact(path, load_transport=False)
    assert artifact.case.get("elastic_model", "elsepa") == ("mott" if legacy else "elsepa")


def test_legacy_mott_snapshot_replays_after_explicit_decoding(tmp_path, monkeypatch):
    import json
    import shutil
    from dataclasses import replace

    from pyrite.campaign.physics_view import resolved_physics_view
    from pyrite.montecarlo.runner import artifacts, case_tables

    path = tmp_path / "legacy-snapshot.h5"
    shutil.copyfile(SCHEMA2_FIXTURE, path)
    legacy = read_trajectory_artifact(path, load_transport=False)
    view = resolved_physics_view(legacy.case, table_markers={})
    parameters = view.parameters
    parameters.pop("elastic_model")
    view = replace(view, parameters_json=json.dumps(parameters))
    with h5py.File(path, "r+") as handle:
        settings = json.loads(handle["settings"].attrs["json"])
        settings["resolved_physics"] = view.to_json()
        handle["settings"].attrs["json"] = json.dumps(settings)
    monkeypatch.setattr(case_tables, "case_table_markers", lambda case: {})
    decoded = read_trajectory_artifact(path, load_transport=False)
    case, _ = artifacts._checked_case_and_inputs(decoded, None)
    assert case["elastic_model"] == "mott"


@pytest.mark.slow
def test_periodic_coherent_replay_preserves_complete_histories(tmp_path, monkeypatch):
    grid = (700.0, 1500.0, 5.0)
    case = dict(
        _case(),
        coherent_emission=True,
        E_grid=grid,
        E_grid_line=grid,
        groove_spacing_ang=2000.0,
        tilt_deg=45.0,
        tilt_azim_deg=180.0,
        straggling=False,
    )
    capture = TrajectoryCapture(root=str(tmp_path))
    live = runner.run_case(case, transport_core="lockstep", trajectory_capture=capture)
    assert np.max(live["spec_coherent"]) > 0

    def forbidden(*args, **kwargs):
        pytest.fail("replay reran transport")

    monkeypatch.setattr(runner, "_transport_case", forbidden)
    path = capture.path_for(case)
    replay = runner.spectrum_from_artifact(read_trajectory_artifact(path))
    _assert_same_output(replay, live)
    with pytest.raises(TrajectoryArtifactError, match="coherent_emission needs every segment"):
        runner.stream_spectrum_from_artifact(path, max_segments=1)
