"""Check deterministic #1661 plans and fail-closed shard resume."""

import json
import runpy
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "checks/geant4_performance"
PILOT = runpy.run_path(str(HARNESS / "benchmark_pilot.py"))


def test_pilot_uses_bounded_populations_and_unique_seeds(tmp_path):
    freeze = PILOT["freeze"]
    arms = [
        ("pyrite-cpu", "cpu", None),
        ("geant4", "cpu", "b" * 64),
        ("pyrite-cuda", "a100-40", None),
        ("pyrite-cuda", "a100-80", None),
        ("pyrite-cuda", "h200", None),
    ]
    plans = [freeze(arm, device, "a" * 40, str(tmp_path), g4) for arm, device, g4 in arms]
    seeds = [task["seed"] for plan in plans for task in plan["tasks"]]
    assert len(set(seeds)) == 15
    for plan in plans:
        arm = plan["arm"]
        assert plan["resources"]["minutes"] == 10
        assert plan["resources"]["concurrency"] == 1
        assert plan["resources"]["gpus"] == (arm == "pyrite-cuda")
        assert [task["histories"] for task in plan["tasks"]] == [
            1000 if arm == "geant4" else 256
        ] * 3
    with pytest.raises(ValueError, match="specific GPU"):
        freeze("pyrite-cuda", "cpu", "a" * 40, str(tmp_path))


def test_completed_shard_is_preserved_and_corruption_refuses_resume(tmp_path):
    plan = PILOT["freeze"]("pyrite-cpu", "cpu", "a" * 40, str(tmp_path))
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(PILOT["encode"](plan))
    assert PILOT["load"](plan_path) == plan
    assert "--array=0%1" in PILOT["dry_run"](plan_path, plan, indices=[0])
    with pytest.raises(ValueError, match="verify shard 0"):
        PILOT["dry_run"](plan_path, plan, indices=range(3))
    with pytest.raises(ValueError, match="verify shard 0"):
        PILOT["run_shard"](plan_path, plan, 1, None)

    task = plan["tasks"][0]
    digest = PILOT["digest"]
    shard = PILOT["output_root"](plan, plan_path) / task["id"]
    shard.mkdir(parents=True)
    scores = shard / "sample.npz"
    scores.write_bytes(b"retained scores")
    (shard / "preflight.json").write_text("{}")
    (shard / "sample.json").write_text(
        json.dumps(
            dict(
                engine=plan["arm"],
                scene={"id": task["scene"]},
                seed=task["seed"],
                histories=task["histories"],
                warmup_histories=task["warmup_histories"],
                purpose="accuracy-only",
                observables={"terminal": {"n": task["histories"]}},
                raw_scores_sha256=digest(scores),
            )
        )
    )
    files = {path.name: digest(path) for path in shard.iterdir()}
    (shard / "receipt.json").write_text(
        PILOT["encode"](dict(plan_sha256=digest(plan_path), shard=task["id"], files=files))
    )

    assert PILOT["pending"](plan, plan_path, range(3)) == [1, 2]
    assert PILOT["dry_run"](plan_path, plan, indices=[0]) == []
    assert "--array=1,2%1" in PILOT["dry_run"](plan_path, plan, indices=range(3))
    scores.write_bytes(b"tampered scores")
    with pytest.raises(ValueError, match="checksum mismatch"):
        PILOT["pending"](plan, plan_path, range(3))


def test_unexpected_affinity_refuses_execution(monkeypatch, tmp_path):
    plan = PILOT["freeze"]("pyrite-cpu", "cpu", "a" * 40, str(tmp_path))
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    monkeypatch.setattr("os.sched_getaffinity", lambda _: {3, 4})
    with pytest.raises(ValueError, match="CPU affinity"):
        PILOT["hardware_evidence"](plan)
    monkeypatch.setenv("PYRITE_SPECTRAL_RUNTIME_SHA256", "c" * 64)
    with pytest.raises(ValueError, match="CPU affinity"):
        PILOT["spectral_runtime_provenance"]()


def test_spectral_runtime_preserves_cpu_layout_without_machine_local_ids(monkeypatch):
    # CPUs 0 and 1 are SMT siblings. CPUs 2 and 3 are separate cores on
    # the same NUMA domain. CPU 4 is on another domain of the same socket.
    topology = "# CPU,Core,Socket,Node\n0,0,0,0\n1,0,0,0\n2,1,0,0\n3,2,0,0\n4,3,0,1\n"

    def lscpu(command, **_):
        if command[-1] == "--json":
            return json.dumps({"lscpu": [{"field": "Model name:", "data": "test CPU"}]})
        return topology

    monkeypatch.setattr("subprocess.check_output", lscpu)
    monkeypatch.setenv("PYRITE_SPECTRAL_RUNTIME_SHA256", "c" * 64)
    monkeypatch.setenv("PYRITE_PILOT_LOCK_SHA256", PILOT["digest"](Path("pixi.lock")))
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "test")
    monkeypatch.setenv("CODE_SHA", "test")
    monkeypatch.setenv("PYRITE_PILOT_ENV", "runtime-cpu")

    def provenance(*cpus):
        monkeypatch.setattr("os.sched_getaffinity", lambda _: set(cpus))
        return PILOT["spectral_runtime_provenance"]()

    two_cores = provenance(0, 2)
    assert provenance(2, 3) == two_cores
    assert two_cores["cpu_layout"] == dict(model="test CPU", threads_per_core=[[[1, 1]]])
    assert provenance(0, 1)["cpu_layout"]["threads_per_core"] == [[[2]]]
    assert provenance(2, 4)["cpu_layout"]["threads_per_core"] == [[[1], [1]]]
    with pytest.raises(ValueError, match="all bound CPUs"):
        provenance(0, 5)


def test_missing_or_stale_lock_digest_refuses_before_submission(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pixi.lock").write_text("pinned lock")
    monkeypatch.delenv("PYRITE_PILOT_LOCK_SHA256", raising=False)
    with pytest.raises(ValueError, match="set PYRITE_PILOT_LOCK_SHA256"):
        PILOT["pinned_lock_digest"]()
    monkeypatch.setenv("PYRITE_PILOT_LOCK_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="disagrees"):
        PILOT["pinned_lock_digest"]()
    expected = PILOT["digest"](tmp_path / "pixi.lock")
    monkeypatch.setenv("PYRITE_PILOT_LOCK_SHA256", expected)
    assert PILOT["pinned_lock_digest"]() == expected


def test_preview_checks_pinned_runtime_and_geant4_inventory(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    inventory = tmp_path / "SHA256SUMS"
    inventory.write_text("pinned inventory")
    freeze = PILOT["freeze"]
    plan = freeze("geant4", "cpu", "a" * 40, str(tmp_path), PILOT["digest"](inventory))
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(PILOT["encode"](plan))
    (tmp_path / "pixi.lock").write_text("pinned lock")
    monkeypatch.setenv("PYRITE_PILOT_LOCK_SHA256", PILOT["digest"](tmp_path / "pixi.lock"))
    monkeypatch.setattr(sys, "argv", ["benchmark_pilot.py", "preview", str(plan_path)])
    monkeypatch.setenv("CODE_SHA", "b" * 40)
    monkeypatch.setenv("PYRITE_PILOT_ENV", "runtime-cpu")
    monkeypatch.setenv("PYRITE_PILOT_PYTHON", sys.executable)

    with pytest.raises(SystemExit, match="2"):
        PILOT["main"]()
    assert "pinned revision or runtime profile disagrees" in capsys.readouterr().err
    monkeypatch.setenv("CODE_SHA", plan["revision"])
    monkeypatch.delenv("PYRITE_PILOT_PYTHON")
    with pytest.raises(SystemExit, match="2"):
        PILOT["main"]()
    assert "absolute interpreter staged" in capsys.readouterr().err
    monkeypatch.setenv("PYRITE_PILOT_PYTHON", sys.executable)
    with pytest.raises(SystemExit, match="2"):
        PILOT["main"]()
    assert "requires --geant4" in capsys.readouterr().err
    sys.argv.extend(["--geant4", str(tmp_path)])
    PILOT["main"]()
    assert "--array=0%1" in capsys.readouterr().out
    inventory.write_text("stale inventory")
    with pytest.raises(SystemExit, match="2"):
        PILOT["main"]()
    assert "staged Geant4 SHA256SUMS mismatch" in capsys.readouterr().err
