"""Replay retention/identity contracts, with no transport or expensive scoring."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._util.hashing import canonical_json_digest, file_sha256
from pyrite.perf._track_capture import TrackCapture, load_index, read_shard, source_fingerprint

HERE = Path(__file__).resolve().parents[2] / "checks/geant4_performance"
REPLAY = runpy.run_path(str(HERE / "replay_cone.py"))


def test_replay_reports_roundoff_and_support_changes_without_accepting_either(tmp_path):
    path = tmp_path / "scores.npz"
    scores = np.array([[1.0, 0.0]])
    np.savez(path, escape_photons=scores, escape_energy_eV=scores)
    with pytest.raises(ValueError, match="archived spectral scores differ") as exc:
        REPLAY["_check_reference_scores"](
            path,
            dict(
                escape_photons=np.array([[np.nextafter(1.0, 2.0), 0.0]]),
                escape_energy_eV=np.array([[1.0, 0.5]]),
            ),
        )
    assert "escape_photons: changed=1, support_changes=0" in str(exc.value)
    assert "escape_energy_eV: changed=1, support_changes=1, max_abs=0.5" in str(exc.value)


def tracks(n=3, ids=(0, 2)):
    rows = len(ids)
    return dict(
        Ne=n,
        elec_id=np.array(ids, dtype=np.int64),
        L_ang=np.ones(rows),
        E_keV=np.full(rows, 100.0),
        E_repr_keV=np.full(rows, 99.0),
        r_mid=np.zeros((rows, 3)),
        v_hat=np.tile([0.0, 0.0, 1.0], (rows, 1)),
        thickness_ang=100.0,
        crystal_width_ang=1000.0,
        crystal_height_ang=1000.0,
        radiative=dict(
            model="bremslib-soft-hard",
            cutoff_eV=1000.0,
            bremslib_tables=(("Si", 14, "key", "digest"),),
        ),
    )


def capture(tmp_path):
    root = tmp_path / "tracks"
    writer = TrackCapture(root, 5, dict(seed=301, cone={}, context={}), 1_000_000)
    writer.append(tracks(), 0, 3)
    writer.append(tracks(2, ()), 3, 2)
    writer.finish()
    return root


def resign(root, record):
    record.pop("manifest_sha256", None)
    record["manifest_sha256"] = canonical_json_digest(record)
    (root / "capture.json").write_text(json.dumps(record))


def test_capture_preserves_dtypes_rows_and_all_zero_score_primaries(tmp_path):
    root = capture(tmp_path)
    index = load_index(root, 1_000_000)
    assert index["histories"] == 5 and not index["timing_comparison_eligible"]
    segments, ids = read_shard(root, index["shards"][0])
    np.testing.assert_array_equal(ids, [0, 1, 2])
    original = tracks()
    for key in ("elec_id", "L_ang", "E_repr_keV", "r_mid", "v_hat"):
        np.testing.assert_array_equal(segments[key], original[key])
        assert segments[key].dtype == original[key].dtype
    assert segments["radiative"] == original["radiative"]
    empty, ids = read_shard(root, index["shards"][1])
    assert empty["Ne"] == 2 and empty["elec_id"].size == 0
    np.testing.assert_array_equal(ids, [3, 4])


@pytest.mark.parametrize(
    "extra",
    [
        dict(n_layers=2),
        dict(secondary_tracks={}),
        dict(generation=[0, 1]),
        dict(cone_split={}),
        dict(_cone_split_copy=True),
    ],
)
def test_capture_refuses_rows_whose_markers_a_shard_would_drop(tmp_path, extra):
    writer = TrackCapture(tmp_path / "tracks", 3, {}, 1_000_000)
    with pytest.raises(ValueError, match="single-layer, primary-only"):
        writer.append(tracks() | extra, 0, 3)
    assert writer.offset == 0 and not list(writer.root.iterdir())


def test_partial_and_over_budget_captures_never_publish_completion(tmp_path):
    root = tmp_path / "partial"
    writer = TrackCapture(root, 5, {}, 1_000_000)
    writer.append(tracks(), 0, 3)
    with pytest.raises(ValueError, match="partial"):
        writer.finish()
    assert not (root / "capture.json").exists()
    with pytest.raises(FileNotFoundError):
        load_index(root, 1_000_000)
    small = TrackCapture(tmp_path / "small", 3, {}, 100)
    with pytest.raises(ValueError, match="ceiling"):
        small.append(tracks(), 0, 3)
    assert not (small.root / "capture.json").exists()
    assert not list(small.root.glob("*.npz"))


def test_no_repeated_shards_or_overwrite(tmp_path):
    writer = TrackCapture(tmp_path / "tracks", 3, {}, 1_000_000)
    with pytest.raises(ValueError, match="contiguous"):
        writer.append(tracks(), 1, 3)
    writer.append(tracks(), 0, 3)
    with pytest.raises(ValueError, match="contiguous"):
        writer.append(tracks(), 0, 3)
    writer.finish()
    with pytest.raises(ValueError, match="completed"):
        writer.finish()
    with pytest.raises(FileExistsError):
        TrackCapture(writer.root, 3, {}, 1_000_000)


@pytest.mark.parametrize(
    "damage", ["bytes", "missing", "offset", "extra", "manifest", "population"]
)
def test_capture_preflight_rejects_incomplete_or_corrupt_inputs(tmp_path, damage):
    root = capture(tmp_path)
    record = json.loads((root / "capture.json").read_text())
    path = root / record["shards"][0]["file"]
    if damage == "bytes":
        path.write_bytes(b"damaged")
    elif damage == "missing":
        path.unlink()
    elif damage == "extra":
        (root / "tracks-123456.npz").write_bytes(b"extra")
    elif damage == "manifest":
        record["histories"] += 1
        (root / "capture.json").write_text(json.dumps(record))
    else:
        if damage == "offset":
            record["shards"][1]["offset"] = 2
        else:
            record["histories"] = 6
        resign(root, record)
    with pytest.raises((ValueError, FileNotFoundError)):
        load_index(root, 1_000_000)


@pytest.mark.parametrize("damage", ["id", "nan", "geometry", "flux", "radiative"])
def test_unserializable_or_unaccounted_physics_is_rejected(tmp_path, damage):
    row = tracks()
    if damage == "id":
        row["elec_id"][0] = 3
    elif damage == "nan":
        row["E_keV"][0] = np.nan
    elif damage == "geometry":
        row["thickness_ang"] = -1
    elif damage == "flux":
        row["channeling_flux"] = np.ones((2, 1))
    else:
        row.pop("radiative")
    writer = TrackCapture(tmp_path / "tracks", 3, {}, 1_000_000)
    with pytest.raises(
        ValueError,
        match=(
            r"invalid local primary IDs|invalid replay field|finite positive slab dimensions"
            r"|exact unweighted incident population|coupled BremsLib transport identity"
        ),
    ):
        writer.append(row, 0, 3)
    assert not (writer.root / "capture.json").exists()


def test_replay_pairs_exact_primaries_and_keeps_misses(tmp_path):
    root = capture(tmp_path)
    index = load_index(root, 1_000_000)
    seen = []

    def scorer(segments, n, _cone, ctx):
        seen.append((n, segments["elec_id"].copy()))
        return dict(
            cone_source_photons_ge10kev=np.bincount(
                segments["elec_id"], weights=segments["L_ang"], minlength=n
            )
            * ctx["energy_order"]
        )

    arrays = REPLAY["replay"](root, index, {}, scorer, 100, 1_000_000)
    np.testing.assert_array_equal(arrays["primary_ids"], np.arange(5))
    np.testing.assert_array_equal(arrays["point-e8"], [8, 0, 8, 0, 0])
    np.testing.assert_array_equal(
        arrays["difference-point-e8-minus-integrated-L3"], [-24, 0, -24, 0, 0]
    )
    assert len(seen) == 2 * len(REPLAY["rules"]())
    with pytest.raises(ValueError, match="ceiling"):
        REPLAY["replay"](root, index, {}, scorer, 100, 1)


def test_spectral_replay_command_preserves_paired_bins_and_legacy_capture(
    tmp_path, monkeypatch, capsys
):
    from pyrite.perf import detector_scoring
    from pyrite.xsgen.bremslib import tables as bremslib

    root = tmp_path / "tracks"
    metadata = dict(
        cone={"center_deg": 90},
        context=dict(composition=[["Si", 1.0]], energy_keV=100.0),
        transport_arguments={"beam_dir": [0.0, 0.0, 1.0]},
        pyrite_python_source_sha256=source_fingerprint(),
        harness_sha256=file_sha256(HERE / "pyrite_bench.py"),
    )
    writer = TrackCapture(root, 5, metadata, 1_000_000)
    writer.append(tracks(), 0, 3)
    writer.append(tracks(2, (1,)), 3, 2)
    writer.finish()
    table = SimpleNamespace(atomic_number=14, key="key", digest="digest")
    monkeypatch.setattr(bremslib, "load_bremsstrahlung_tables", lambda _: {"Si": table})

    def scorer(rows, **settings):
        assert settings["center_deg"] == 0
        assert settings["half_angle_deg"] == 30
        assert settings["angular_order"] == 4 and settings["energy_order"] == 2
        assert settings["source_angular_frame"] == "electron-relative"
        assert settings["escape_angle_tile"] == 3
        assert settings["bin_edges_eV"] == [1000, 10000, 100000]
        photons = np.outer(np.bincount(rows["elec_id"], minlength=rows["Ne"]), [1.0, 2.0])
        scores = dict(
            source_photons=photons,
            escape_photons=photons * 0.5,
            source_energy_eV=photons * [2000, 20000],
            escape_energy_eV=photons * [1000, 10000],
        )
        if settings.get("workload") == "D":
            return {name: array for name, array in scores.items() if name.startswith("escape_")}
        return scores

    monkeypatch.setattr(detector_scoring, "replay_cone_spectrum", scorer)
    output = tmp_path / "spectral.json"
    edges = tmp_path / "edges.json"
    edges.write_text("[1000, 10000, 100000]")
    argv = [
        "replay_cone.py",
        str(root),
        "--output",
        str(output),
        "--bin-edges",
        str(edges),
        "--half-angle-deg",
        "30",
        "--angular-order",
        "4",
        "--energy-order",
        "2",
        "--source-angular-frame",
        "electron-relative",
        "--escape-angle-tile",
        "3",
        "--warm-repeats",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", argv + ["--max-score-bytes", "1"])
    with pytest.raises(ValueError, match="score storage exceeds byte ceiling"):
        REPLAY["main"]()
    assert not output.exists()
    assert not output.with_suffix(".npz").exists()
    monkeypatch.setattr(sys, "argv", argv)
    REPLAY["main"]()
    stdout, stderr = capsys.readouterr()
    assert json.loads(stdout)["histories"] == 5
    assert "scoring replay · 0.0s elapsed · 0/5 histories" in stderr
    assert "5/5 histories · complete" in stderr
    assert "writing replay scores" in stderr
    assert "reducing replay scores" in stderr
    quiet = tmp_path / "quiet.json"
    argv[argv.index("--output") + 1] = str(quiet)
    monkeypatch.setattr(sys, "argv", argv + ["--no-progress"])
    REPLAY["main"]()
    assert not capsys.readouterr().err
    assert output.with_suffix(".npz").read_bytes() == quiet.with_suffix(".npz").read_bytes()
    result = json.loads(output.read_text())
    assert result["schema"] == "pyrite.geant4-performance.spectral-replay.v1"
    assert len(result["warm_replays"]) == 2
    for repeat in [result["first_replay"], *result["warm_replays"]]:
        measured = repeat["score_s"] + repeat["shard_read_s"] + repeat["reduction_s"]
        assert repeat["request_s"] >= measured > 0
    assert result["observables"]["source_photons"]["total"]["sum"] == 9
    assert result["observables"]["escape_photons"]["bins"][0]["sum"] == 1.5
    with np.load(output.with_suffix(".npz")) as raw:
        np.testing.assert_array_equal(raw["primary_ids"], np.arange(5))
        np.testing.assert_array_equal(raw["source_photons"][:, 0], [1, 0, 1, 0, 1])
        np.testing.assert_array_equal(raw["escape_energy_eV"] * 2, raw["source_energy_eV"])

    escape = tmp_path / "escape.json"
    argv[3] = str(escape)
    # At this byte ceiling the two D arrays fit, while the paired C/D arrays do not.
    monkeypatch.setattr(sys, "argv", argv + ["--workload", "D", "--max-score-bytes", "300"])
    REPLAY["main"]()
    selected = json.loads(escape.read_text())
    assert selected["spectral_rule"]["workload"] == "D"
    assert set(selected["observables"]) == {"escape_photons", "escape_energy_eV"}
    with np.load(escape.with_suffix(".npz")) as arrays:
        assert set(arrays.files) == {"primary_ids", "escape_photons", "escape_energy_eV"}
        np.testing.assert_array_equal(arrays["escape_photons"][:, 0], [0.5, 0.0, 0.5, 0.0, 0.5])

    new_replay = tmp_path / "new-scorer.json"
    argv[argv.index("--output") + 1] = str(new_replay)
    monkeypatch.setitem(REPLAY["main"].__globals__, "source_fingerprint", lambda: "new-scorer")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="source differs"):
        REPLAY["main"]()
    monkeypatch.setattr(sys, "argv", argv + ["--held-track-reference", str(output)])
    REPLAY["main"]()
    parity = json.loads(new_replay.read_text())["held_track_parity"]
    assert parity["exact"] and parity["scorer_source_sha256"] == "new-scorer"

    failed = tmp_path / "mismatch.json"
    argv[argv.index("--output") + 1] = str(failed)
    monkeypatch.setattr(sys, "argv", argv + ["--held-track-reference", str(output)])

    def changed_scorer(rows, **settings):
        scores = scorer(rows, **settings)
        scores["escape_energy_eV"] = scores["escape_energy_eV"] * 1.01
        return scores

    monkeypatch.setattr(detector_scoring, "replay_cone_spectrum", changed_scorer)
    with pytest.raises(ValueError, match="archived spectral scores differ for escape_energy_eV"):
        REPLAY["main"]()
    assert not failed.exists()


def test_source_4pi_replay_binds_workload_b_and_refuses_cone_options(tmp_path, monkeypatch, capsys):
    from pyrite import _backend
    from pyrite.montecarlo.spectrum._brem_source_4pi import ESTIMATOR
    from pyrite.perf import _source_4pi
    from pyrite.xsgen.bremslib import tables as bremslib

    root = tmp_path / "tracks"
    metadata = dict(
        cone={"center_deg": 90},
        context=dict(composition=[["Si", 1.0]], energy_keV=100.0),
        transport_arguments={"beam_dir": [0.0, 0.0, 1.0]},
        pyrite_python_source_sha256=source_fingerprint(),
        harness_sha256=file_sha256(HERE / "pyrite_bench.py"),
    )
    writer = TrackCapture(root, 5, metadata, 1_000_000)
    writer.append(tracks(), 0, 3)
    writer.append(tracks(2, (1,)), 3, 2)
    writer.finish()
    table = SimpleNamespace(atomic_number=14, key="key", digest="digest")
    monkeypatch.setattr(bremslib, "load_bremsstrahlung_tables", lambda _: {"Si": table})

    def scorer(rows, composition, tables, cutoff, edges, *, order, chunk, score_floor_eV, timing):
        assert composition == [["Si", 1.0]] and tables == {"Si": table} and cutoff == 1000.0
        assert list(edges) == [1000, 10000, 100000] and order == 3 and chunk == 7
        assert score_floor_eV == 500.0
        timing.update(bin_integration_s=2e-8, reduction_s=1e-8)
        photons = np.outer(np.bincount(rows["elec_id"], minlength=rows["Ne"]), [1.0, 2.0])
        return dict(source_photons=photons, source_energy_eV=photons * [2000, 20000])

    monkeypatch.setattr(_source_4pi, "score_source_4pi", scorer)
    ticks = iter((start + tick) * 1e-8 for start in range(0, 24, 6) for tick in (0, 1, 4, 5))
    monkeypatch.setattr(_source_4pi, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    # B is host FP64 even when the process is configured otherwise.
    monkeypatch.setattr(_backend, "BACKEND", SimpleNamespace(name="cuda"))
    monkeypatch.setattr(_backend, "REAL", np.float32)
    output = tmp_path / "source-b.json"
    edges = tmp_path / "edges.json"
    edges.write_text("[1000, 10000, 100000]")
    argv = ["replay_cone.py", str(root), "--output", str(output), "--bin-edges", str(edges)]
    argv += ["--source-4pi", "--energy-order", "3", "--chunk", "7", "--score-floor-ev", "500"]
    for extra in (["--half-angle-deg", "30"], ["--workload", "C"], ["--photon-tile", "4"]):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            REPLAY["main"]()
    assert not output.exists()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", argv + ["--warm-repeats", "1"])
    REPLAY["main"]()
    stdout, stderr = capsys.readouterr()
    assert json.loads(stdout)["histories"] == 5
    assert "0/5 histories" in stderr
    assert "5/5 histories · complete" in stderr
    result = json.loads(output.read_text())
    rule = result["spectral_rule"]
    assert rule["workload"] == "B" and rule["estimator"] == ESTIMATOR
    assert result["backend"] == "cpu" and result["real_dtype"] == "float64"
    for phase in [result["first_replay"], *result["warm_replays"]]:
        # Each shard spends two ticks integrating and one tick on each reduction.
        assert phase["score_s"] == pytest.approx(4e-8, abs=1e-20)
        assert phase["reduction_s"] == pytest.approx(4e-8, abs=1e-20)
        assert phase["bin_integration_s"] == pytest.approx(4e-8, abs=1e-20)
    assert set(result["observables"]) == {"source_photons", "source_energy_eV"}
    assert result["observables"]["source_photons"]["total"]["sum"] == 9
    with np.load(output.with_suffix(".npz")) as arrays:
        assert set(arrays.files) == {"primary_ids", "source_photons", "source_energy_eV"}
        np.testing.assert_array_equal(arrays["source_photons"][:, 0], [1, 0, 1, 0, 1])


def test_audit_only_needs_no_scorer_tables_or_cuda(tmp_path, monkeypatch):
    root = capture(tmp_path)
    output = tmp_path / "audit.json"
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.setattr(
        sys, "argv", ["replay_cone.py", str(root), "--audit-only", "--output", str(output)]
    )
    REPLAY["main"]()
    result = json.loads(output.read_text())
    assert result["audit_only"] and result["numerical_gate"] == "unmeasured"
    assert not output.with_suffix(".npz").exists()


def test_matched_forward_capture_refuses_the_legacy_replay_scoring_rule(tmp_path, monkeypatch):
    root = tmp_path / "tracks"
    writer = TrackCapture(root, 3, {"forward_request": {"workload": "D"}}, 1_000_000)
    writer.append(tracks(), 0, 3)
    writer.finish()
    output = tmp_path / "replay.json"
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.setattr(sys, "argv", ["replay_cone.py", str(root), "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        REPLAY["main"]()
    assert error.value.code == 2
    assert not output.exists()


def test_changed_payload_after_preflight_and_reordered_ids_are_rejected(tmp_path):
    root = capture(tmp_path)
    index = load_index(root, 1_000_000)
    shard = index["shards"][0]
    path = root / shard["file"]
    with np.load(path) as payload:
        arrays = {name: payload[name] for name in payload.files}
    arrays["primary_ids"] = np.array([0, 2, 1])
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="changed"):
        read_shard(root, shard)
    shard["sha256"] = file_sha256(path)
    with pytest.raises(ValueError, match="incident IDs"):
        read_shard(root, shard)


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--capture-only", "--spectrum-step-ev", "25"],
        ["--estimator", "continuous", "--no-audit"],
        ["--estimator", "continuous", "--tables-only"],
        ["--estimator", "continuous", "--capture-max-bytes", "0"],
    ],
)
def test_invalid_capture_requests_fail_before_tables_or_cuda(tmp_path, monkeypatch, extra):
    harness = HERE / "pyrite_bench.py"
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(harness),
            "si-300keV-100um",
            "--histories",
            "5",
            "--seed",
            "301",
            "--output",
            str(tmp_path / "sample.json"),
            "--capture-tracks",
            str(tmp_path / "tracks"),
            *extra,
        ],
    )
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(harness))["main"]()
    assert error.value.code == 2
    assert not (tmp_path / "tracks").exists()


def test_forward_request_admits_declared_geometry_and_rejects_tampering(tmp_path):
    harness = runpy.run_path(str(HERE / "pyrite_bench.py"))
    source = dict(
        id="spectral-v1-tungsten-300kev-tr0.1-0deg",
        material="tungsten",
        thickness_um=8.364023522791898,
        energy_keV=300,
        composition=[dict(element="W", number_density_ang3=0.06309445392134924)],
    )
    request = dict(
        schema="pyrite.forward-spectral.request.v1",
        workload="D",
        scene=source,
        arm="ss",
        elastic=dict(pyrite_model="elsepa"),
        geometry=dict(
            shape="box",
            exterior="vacuum",
            center_xy_mm=[0, 0],
            z_min_mm=0.0,
            z_max_mm=source["thickness_um"] / 1000,
            width_x_mm=40,
            width_y_mm=40,
            beam=dict(
                direction=[0, 0, 1],
                entrance_xy_mm=[0, 0],
                particle="electron",
                energy_keV=300,
                distribution="monoenergetic-pencil",
            ),
        ),
        acceptance=dict(axis=[0, 0, 1], half_angle_deg=15),
        fine_edges_keV=[1.0, 10.0, 300.0],
        score_floor_keV=10,
        physics=dict(
            termination="first slab exit or electron tracking cutoff",
            electron_tracking_cutoff_keV=10,
            coupled_radiative_loss=True,
            collisional_straggling=False,
            charged_secondary_transport=False,
            secondary_emission_scores=False,
            atomic_relaxation=False,
            pxr=False,
            cbs=False,
        ),
        engines=dict(
            pyrite=dict(stopping="SBETHE", radiative="bremslib-soft-hard", fallbacks_allowed=False)
        ),
    )
    path = tmp_path / "request.json"
    digest = canonical_json_digest(request)
    path.write_text(json.dumps(request | {"request_sha256": digest}))
    resolved = harness["load_forward_request"](path, source["id"])
    legacy = json.loads((HERE / "scenes.json").read_text())
    scene, comp = harness["forward_scene_inputs"](resolved, legacy["scenes"])
    assert scene["thickness_um"] == source["thickness_um"]
    assert scene["material"] == "W"
    assert comp == [("W", 0.06309445392134924)]
    request["geometry"]["width_x_mm"] = 10
    path.write_text(json.dumps(request | {"request_sha256": digest}))
    with pytest.raises(ValueError, match="digest"):
        harness["load_forward_request"](path, source["id"])


@pytest.mark.parametrize(
    "mode", ["capture", "capture-only", "clear", "persistent", "population", "profiling", "cpu"]
)
def test_harness_keeps_global_primary_order_across_blocks(tmp_path, monkeypatch, capsys, mode):
    """Fake transport exercises the actual benchmark loop; no GPU or histories run."""
    from pyrite.montecarlo import transport
    from pyrite.perf import _benchmark_tables, detector_scoring
    from pyrite.xsgen.bremslib import tables as bremslib
    from pyrite.xsgen.elsepa import catalog as elsepa
    from pyrite.xsgen.sbethe import catalog as sbethe

    seeds = []
    frozen = mode in ("population", "profiling", "cpu")
    role = "profiling" if mode in ("profiling", "cpu") else "pilot"

    def simulate(**kwargs):
        assert kwargs["transport_core"] == ("per-electron" if mode == "cpu" else "cuda")
        n = kwargs["Ne"]
        seed = kwargs["seed"]
        seeds.append(seed)
        row = tracks(n, tuple(range(n)))
        if frozen:
            row["L_ang"][:] = np.arange(n) + kwargs["_electron_start"]
        else:
            row["L_ang"][:] = seed
        row["thickness_ang"] = kwargs["thickness_ang"]
        row["crystal_width_ang"] = kwargs["crystal_width_mm"] * 1e7
        row["crystal_height_ang"] = kwargs["crystal_height_mm"] * 1e7
        row["event_kind"] = np.zeros(n, dtype=np.int64)
        return row

    def no_op(*a, **kw):
        pass

    pool_clears = []
    pool = SimpleNamespace(set_limit=no_op, free_all_blocks=lambda: pool_clears.append(True))
    cuda = SimpleNamespace(
        Device=lambda: SimpleNamespace(synchronize=no_op),
        runtime=SimpleNamespace(
            getDeviceProperties=lambda _: dict(name=b"fake-test-device"),
            memGetInfo=lambda: (3, 4),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "cupy", SimpleNamespace(cuda=cuda, get_default_memory_pool=lambda: pool)
    )
    monkeypatch.setattr(transport, "_simulate_trajectories", simulate)
    monkeypatch.setattr(
        elsepa, "resolve_layer_tables", lambda _: (SimpleNamespace(arrays={}, tables=[]),)
    )
    monkeypatch.setattr(
        sbethe,
        "resolve_composition_table",
        lambda *_: SimpleNamespace(arrays=lambda: {}, key="stopping", digest="digest"),
    )
    monkeypatch.setattr(
        bremslib, "load_bremsstrahlung_tables", lambda _: {"Si": SimpleNamespace(key="brem")}
    )
    monkeypatch.setattr(_benchmark_tables, "select_elastic_tables", lambda entries, *_: entries)
    monkeypatch.setattr(_benchmark_tables, "select_stopping_table", lambda baseline, *_: baseline)
    monkeypatch.setattr(_benchmark_tables, "benchmark_table_audit", lambda *_: {})
    monkeypatch.setattr(detector_scoring, "absorption_edges_keV", lambda _: [])
    harness = HERE / "pyrite_bench.py"
    main = runpy.run_path(str(harness))["main"]
    monkeypatch.setitem(
        main.__globals__, "block_scores", lambda r, n, e: dict(transmitted=np.ones(n))
    )
    cone_calls = []

    def cone_score(r, n, cone, ctx):
        cone_calls.append(n)
        return dict(cone_source_photons_ge10kev=np.zeros(n))

    monkeypatch.setitem(
        main.__globals__,
        "continuous_cone_scores",
        cone_score,
    )
    monkeypatch.setitem(main.__globals__, "spectrum_grids", lambda *a: {})
    output = tmp_path / "sample.json"
    root = tmp_path / "tracks"
    forward = frozen or mode in ("clear", "persistent")
    population = None
    seed = 301
    if forward:
        path = tmp_path / "rule.json"
        path.write_text(
            json.dumps(
                dict(
                    schema="pyrite.geant4-performance.spectral-replay.v1",
                    spectral_rule=dict(
                        bin_edges_eV=[1000.0, 10_000.0, 300_000.0],
                        source_angular_frame="electron-relative",
                        center_deg=0.0,
                        half_angle_deg=30.0,
                        angular_order=6,
                        energy_order=4,
                        escape_angle_tile=8,
                        photon_tile=16,
                        chunk=100,
                    ),
                )
            )
        )

        def score_forward(rows, **kwargs):
            assert kwargs["escape_angle_tile"] == 8
            return {"source_photons": np.outer(rows["L_ang"], [1.0, 2.0])}

        monkeypatch.setattr(detector_scoring, "replay_cone_spectrum", score_forward)
        monkeypatch.setenv("PYRITE_MC_BACKEND", "cpu" if mode == "cpu" else "cuda")
        monkeypatch.setenv("PYRITE_FP64", "1")
        mode_args = [
            "--forward-rule",
            str(path),
            "--forward-pool",
            "clear" if mode == "cpu" else "persistent" if frozen else mode,
            "--transport-precision",
            "fp64",
        ]
        if mode == "cpu":
            mode_args += ["--transport-core", "per-electron"]
        if frozen:
            from pyrite.perf._spectral_primary import freeze_population, pyrite_seed

            request = dict(
                request_sha256="request",
                scene=dict(id="si-300keV-100um", thickness_um=100, energy_keV=300),
                physics=dict(electron_tracking_cutoff_keV=10),
                engines=dict(
                    pyrite=dict(
                        hard_soft_separator_keV=1,
                        max_fractional_energy_loss_per_step=0.05,
                    )
                ),
                arm="ss",
                geometry=dict(width_x_mm=40),
                acceptance=dict(half_angle_deg=30),
                fine_edges_keV=[1, 10, 300],
                score_floor_keV=1,
                workload="C",
            )
            monkeypatch.setitem(main.__globals__, "load_forward_request", lambda *_: request)
            monkeypatch.setitem(
                main.__globals__,
                "forward_scene_inputs",
                lambda *_: (
                    dict(request["scene"], material="Si", max_steps=400_000),
                    [("Si", 0.05)],
                ),
            )
            population = freeze_population(
                scene="request",
                arm="pyrite",
                role=role,
                namespace=f"test-{role}",
                edges_keV=request["fine_edges_keV"],
                exact=["yield"],
                fine=["source_count"],
                projections={"yield": dict(fine="source_count", bins=[0, 2])},
                shards=[
                    dict(id="a", batch="a", stream="a", start=0, count=2),
                    dict(id="b", batch="b", stream="b", start=2, count=5),
                ],
            )
            population_path = tmp_path / "population.json"
            population_path.write_text(json.dumps(population))
            mode_args += [
                "--forward-request",
                str(tmp_path / "request.json"),
                "--population",
                str(population_path),
                "--population-shard",
                "b",
            ]
            seed = pyrite_seed(population["namespace"], "b")
    else:
        mode_args = ["--capture-tracks", str(root)]
        mode_args += ["--capture-only"] if mode == "capture-only" else ["--estimator", "continuous"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(harness),
            "si-300keV-100um",
            *([] if population else ["--histories", "5", "--seed", "301"]),
            "--block",
            "2",
            "--score-rows",
            "1",
            *mode_args,
            "--output",
            str(output),
        ],
    )
    main()
    assert {seed, seed + 1_000_000, seed + 2_000_000} == set(seeds)
    result = json.loads(output.read_text())
    if population:
        from pyrite.perf._spectral_primary import finish_shard, reduce_block
        from pyrite.perf._spectral_resources import warm_request_boundary

        shard = json.loads(output.with_suffix(".primary.json").read_text())
        direct = reduce_block(
            population, "b", 2, exact={}, fine={"source_count": np.outer(np.arange(5), [1, 2])}
        )
        expected = finish_shard(population, "b", [direct])
        assert shard["start"] == 2
        assert shard["moments"]["n"] == 5
        assert shard["moments"]["zeros"] == [1, 1, 1]
        for key in ("mean", "m2", "m3", "m4", "scatter", "top"):
            np.testing.assert_allclose(shard["moments"][key], expected["moments"][key], atol=1e-12)
        assert result["purpose"] == role
        assert result["engine"] == ("pyrite-cpu" if mode == "cpu" else "pyrite-cuda")
        if role == "profiling":
            assert result["timing_boundary"] == warm_request_boundary("pyrite")
        else:
            assert "timing_boundary" not in result
        assert result["primary_evidence"]["sha256"] == file_sha256(
            output.with_suffix(".primary.json")
        )
        assert not output.with_suffix(".npz").exists()
        argv = sys.argv.copy()
        for option, value, message in (
            ("--seed", str(seed + 1), "--seed differs"),
            ("--histories", "6", "--histories differs"),
            ("--warmup-histories", "6", "exceed the frozen shard"),
            ("--purpose", "confirmation", "purpose differs"),
            ("--population-shard", "missing", "unknown frozen shard"),
        ):
            monkeypatch.setattr(sys, "argv", [*argv, option, value])
            with pytest.raises(SystemExit, match="2"):
                main()
            assert message in capsys.readouterr().err
        return
    if forward:
        assert not root.exists()
        assert not cone_calls
        assert result["schema"] == "pyrite.geant4-performance.forward-sample.v1"
        assert result["forward_pool"] == mode
        assert result["forward_rule_sha256"] == file_sha256(path)
        assert bool(pool_clears) == (mode == "clear")
        assert not result["timing_comparison_eligible"]
        assert result["observables"]["source_photons"]["total"]["sum"] == 4515
        with np.load(output.with_suffix(".npz")) as raw:
            np.testing.assert_array_equal(raw["source_photons"], [[301, 602]] * 5)
        return
    index = load_index(root, 1_000_000)
    assert index["metadata"]["seed"] == 301
    assert index["histories"] == len(index["shards"]) == 5
    assert [s["offset"] for s in index["shards"]] == list(range(5))
    for shard in index["shards"]:
        row, _ = read_shard(root, shard)
        np.testing.assert_array_equal(row["L_ang"], [301])
    assert result["purpose"] == "accuracy-only"
    assert result["track_capture"]["manifest_sha256"] == index["manifest_sha256"]
    if mode == "capture-only":
        assert result["schema"] == "pyrite.geant4-performance.capture-sample.v1"
        assert not result["timing_comparison_eligible"]
        assert result["cone_scoring"] is None
        assert not cone_calls
    else:
        assert len(cone_calls) == 15


@pytest.mark.parametrize("damage", [None, "sources", "tables"])
def test_replay_command_checks_identity_and_retains_raw_differences(tmp_path, monkeypatch, damage):
    from pyrite.xsgen.bremslib import tables as bremslib

    metadata = dict(
        cone={},
        context=dict(composition=[["Si", 1.0]]),
        pyrite_python_source_sha256=source_fingerprint(),
        harness_sha256=file_sha256(HERE / "pyrite_bench.py"),
    )
    if damage == "sources":
        metadata["pyrite_python_source_sha256"] = "0" * 64
    root = tmp_path / "tracks"
    writer = TrackCapture(root, 3, metadata, 1_000_000)
    writer.append(tracks(), 0, 3)
    writer.finish()
    table = SimpleNamespace(
        atomic_number=14, key="key", digest="wrong" if damage == "tables" else "digest"
    )
    monkeypatch.setattr(bremslib, "load_bremsstrahlung_tables", lambda _: {"Si": table})

    def scorer(rows, n, cone, ctx):
        return dict(
            cone_source_photons_ge10kev=np.bincount(rows["elec_id"], minlength=n)
            * ctx["energy_order"]
        )

    monkeypatch.setattr(runpy, "run_path", lambda _: dict(continuous_cone_scores=scorer))
    output = tmp_path / "replay.json"
    monkeypatch.setattr(sys, "argv", ["replay_cone.py", str(root), "--output", str(output)])
    if damage:
        with pytest.raises(ValueError, match=r"source differs|tables differ"):
            REPLAY["main"]()
        assert not output.exists()
        assert not output.with_suffix(".npz").exists()
    else:
        REPLAY["main"]()
        result = json.loads(output.read_text())
        assert result["numerical_gate"] == "unmeasured" and not result["timing_comparison_eligible"]
        assert len(result["rules"]) == 10 and len(result["contrasts"]) == 9
        assert result["raw_scores_sha256"] == file_sha256(output.with_suffix(".npz"))
        zero = result["observables"]["difference-angular-L1-L2"]
        assert zero["precision_status"] == "unresolved"
        with np.load(output.with_suffix(".npz")) as arrays:
            np.testing.assert_array_equal(arrays["primary_ids"], [0, 1, 2])


def test_forward_rule_admits_relative_escape_without_ray_tiles(tmp_path):
    forward_replay_rule = runpy.run_path(str(HERE / "pyrite_bench.py"))["forward_replay_rule"]
    rule = dict(
        bin_edges_eV=[1000.0, 10_000.0],
        source_angular_frame="electron-relative",
        escape_angular_frame="electron-relative",
        center_deg=0.0,
        half_angle_deg=30.0,
        angular_order=4,
        energy_order=4,
        escape_angle_tile=None,
        survival_order=None,
        photon_tile=16,
        chunk=100,
    )
    path = tmp_path / "rule.json"
    schema = "pyrite.geant4-performance.spectral-replay.v1"
    pilot = HERE / "forward-spectral-w300-d-pilot-rule.json"
    request = json.loads((HERE / "forward-spectral-w300-d-ss-2bs.json").read_text())
    settings, _ = forward_replay_rule(pilot, request_sha256=request["request_sha256"])
    assert settings["bin_edges_eV"] == [1000 * edge for edge in request["fine_edges_keV"]]
    assert settings["photon_endpoint"] == "row-clipped"
    with pytest.raises(ValueError, match="bound to a different spectral request"):
        forward_replay_rule(pilot, request_sha256="wrong")
    for survival_order, valid in ((None, True), (6, True), (0, False)):
        path.write_text(
            json.dumps(dict(schema=schema, spectral_rule=rule | {"survival_order": survival_order}))
        )
        if valid:
            settings, _ = forward_replay_rule(path)
            assert settings["survival_order"] == survival_order
        else:
            with pytest.raises(ValueError, match="survival_order"):
                forward_replay_rule(path)
    # Records written before the endpoint option keep the shared rule.
    path.write_text(json.dumps(dict(schema=schema, spectral_rule=rule)))
    assert forward_replay_rule(path)[0]["photon_endpoint"] == "shared"
    for endpoint, valid in (("row-clipped", True), ("adaptive", False)):
        path.write_text(
            json.dumps(dict(schema=schema, spectral_rule=rule | {"photon_endpoint": endpoint}))
        )
        if valid:
            assert forward_replay_rule(path)[0]["photon_endpoint"] == endpoint
        else:
            with pytest.raises(ValueError, match="photon endpoint"):
                forward_replay_rule(path)
    # Lab D still needs its bounded ray packets.
    path.write_text(
        json.dumps(dict(schema=schema, spectral_rule=rule | {"escape_angular_frame": "lab"}))
    )
    with pytest.raises(ValueError, match="escape_angle_tile"):
        forward_replay_rule(path)
    # A C-only record needs no D controls, but cannot then score a D request.
    harness = runpy.run_path(str(HERE / "pyrite_bench.py"))
    for endpoint, tile, match in (
        ("shared", None, "escape_angle_tile"),
        ("row-clipped", 8, "row-clipped"),
    ):
        source_only = rule | {
            "workload": "C",
            "escape_angular_frame": "lab",
            "escape_angle_tile": tile,
            "photon_endpoint": endpoint,
        }
        path.write_text(json.dumps(dict(schema=schema, spectral_rule=source_only)))
        settings, _ = forward_replay_rule(path)
        with pytest.raises(ValueError, match=match):
            harness["check_forward_stages"](settings | {"workload": "D"})


def test_paired_forward_scores_require_a_numerical_d_population():
    workload = runpy.run_path(str(HERE / "pyrite_bench.py"))["forward_workload"]
    paired = dict(role="numerical", fine=["source_count", "escape_count"])
    assert workload("D", paired) == "CD"
    assert workload("D", dict(paired, fine=["escape_count"])) == "D"
    for request, population in [
        ("C", paired),
        ("D", dict(paired, role="profiling")),
        ("D", dict(paired, fine=["source_count"])),
    ]:
        with pytest.raises(ValueError, match="fine fields"):
            workload(request, population)
