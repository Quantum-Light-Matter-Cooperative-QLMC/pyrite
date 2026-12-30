"""Exercise the weekly #344 wrapper with local Git, stub Pixi and no live SLURM."""

import os
import subprocess
from pathlib import Path

import pytest

CHECKS = Path(__file__).parents[2] / "checks"
REPOSITORY = "https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite.git"


def _tool(path: Path, source: str) -> None:
    path.write_text("#!/bin/bash\nset -eu\n" + source + "\n")
    path.chmod(0o755)


def _commit(repo: Path, content: str) -> str:
    (repo / "code").write_text(content)
    subprocess.run(["git", "add", "code"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "--no-gpg-sign",
            "-qm",
            content,
        ],
        cwd=repo,
        check=True,
    )
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


@pytest.fixture
def lab(tmp_path, monkeypatch):
    repo = tmp_path / "upstream"
    tools = tmp_path / "bin"
    tools.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
    monkeypatch.setenv("VALIDATION_344_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("PYRITE_REMOTE_TARGET", "unrelated")
    monkeypatch.delenv("CODE_SHA", raising=False)
    # Use a real fetch while making any non-local transport impossible.
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{repo.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", REPOSITORY)
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    _tool(tools / "squeue", ":")
    _tool(tools / "sinfo", "echo 'up mix'")
    _tool(tools / "hostname", "echo test-king")
    _tool(
        tools / "pixi",
        r"""
        [[ "$*" == "run --locked -e runtime-cpu pyrite remote sync --pin" ]]
        [[ -z "${PYRITE_REMOTE_TARGET:-}" && "$PYRITE_REMOTE_HOST" == test-king ]]
        [[ "$PYRITE_CATALOG" == "$PWD/src/pyrite/data/catalog" ]]
        revision=$(git rev-parse HEAD)
        dest="$PYRITE_REMOTE_DIR/deployments/${revision:0:12}"
        mkdir -p "$dest"
        echo "$revision" > "$dest/expected"
        printf '%s\n' '#!/bin/bash' '[[ "$CODE_SHA" == "$(cat expected)" ]]' > "$dest/preflight"
        chmod +x "$dest/preflight"
        echo "$revision" >> "$HOME/synced"
        """,
    )
    _tool(
        tools / "sbatch",
        r"""
        printf '%s\n' "$PWD" "${CODE_SHA:-}" "${!#}" >> "$HOME/launched"
        echo 456
        """,
    )
    return repo


def _schedule(*args):
    return subprocess.run(
        ["bash", str(CHECKS / "schedule_cuda_parity.sh"), "--main", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_weekly_rejects_extra_arguments_before_submission(lab, tmp_path):
    _commit(lab, "first")
    assert _schedule("--unexpected").returncode == 2
    assert not (tmp_path / "launched").exists()


def test_weekly_tracks_main_and_records_the_exact_deployment(lab, tmp_path):
    revisions = []
    for version in ("first", "second"):
        revision = _commit(lab, version)
        revisions.append(revision)
        result = _schedule()
        assert result.returncode == 0, result.stderr
        cwd, exported, batch = (tmp_path / "launched").read_text().splitlines()[-3:]
        assert Path(cwd).parts[-2:] == ("deployments", revision[:12])
        assert exported == revision and Path(batch) == CHECKS / "scheduled_cuda_parity.sbatch"
    rows = (tmp_path / "results" / "submissions.tsv").read_text().splitlines()
    assert [row.split("\t")[1:] for row in rows] == [["456", rev] for rev in revisions]
    assert (tmp_path / "synced").read_text().splitlines() == revisions


@pytest.mark.parametrize("state", ["mix-", "plnd", "alloc-"])
def test_weekly_can_queue_behind_a_backfill_reservation(lab, tmp_path, state):
    _commit(lab, "first")
    _tool(tmp_path / "bin" / "sinfo", f"echo 'up {state}'")
    result = _schedule()
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "launched").exists()


@pytest.mark.parametrize(
    "failure", ["queue", "busy", "drain", "unresponsive", "fetch", "sync", "preflight"]
)
def test_weekly_never_submits_stale_code(lab, tmp_path, failure):
    _commit(lab, "first")
    tools = tmp_path / "bin"
    if failure == "queue":
        _tool(tools / "squeue", "exit 1")
    elif failure == "busy":
        _tool(tools / "squeue", "echo 999")
    elif failure == "drain":
        _tool(tools / "sinfo", "echo 'up drain'")
    elif failure == "unresponsive":
        _tool(tools / "sinfo", "echo 'up mix*'")
    elif failure == "fetch":
        lab.rename(tmp_path / "offline")
    elif failure == "sync":
        _tool(tools / "pixi", "exit 1")
    else:
        with (tools / "pixi").open("a") as stream:
            stream.write('echo stale > "$dest/expected"\n')
    result = _schedule()
    assert (result.returncode == 0) == (failure == "busy"), result.stderr
    assert not (tmp_path / "launched").exists()
    assert not (tmp_path / "results" / "submissions.tsv").exists()
    if failure != "preflight":
        assert not (tmp_path / "synced").exists()


@pytest.mark.parametrize("failure", ["offline", "dirty", "wrong-origin"])
def test_weekly_failure_after_a_pass_does_not_reuse_the_pin(lab, tmp_path, failure):
    _commit(lab, "first")
    result = _schedule()
    assert result.returncode == 0, result.stderr
    source = tmp_path / "results" / "weekly" / "source"
    if failure == "offline":
        lab.rename(tmp_path / "offline")
    elif failure == "dirty":
        (source / "code").write_text("local changes")
    else:
        subprocess.run(["git", "remote", "set-url", "origin", "other"], cwd=source, check=True)
    assert _schedule().returncode != 0
    if failure == "dirty":
        assert (source / "code").read_text() == "local changes"
    assert len((tmp_path / "launched").read_text().splitlines()) == 3
    assert len((tmp_path / "results" / "submissions.tsv").read_text().splitlines()) == 1


def test_batch_rechecks_pin_before_installing(lab, tmp_path):
    _tool(tmp_path / "preflight", "echo checked > checked; exit 1")
    _tool(tmp_path / "bin" / "pixi", "touch installed")
    result = subprocess.run(
        ["bash", str(CHECKS / "scheduled_cuda_parity.sbatch")],
        env={
            **os.environ,
            "SLURM_JOB_ID": "123",
            "SLURM_SUBMIT_DIR": str(tmp_path),
            "CODE_SHA": "a" * 40,
        },
        check=False,
    )
    assert result.returncode != 0
    assert (tmp_path / "checked").is_file() and not (tmp_path / "installed").exists()


@pytest.mark.parametrize("pinned", [False, True])
def test_batch_uses_selected_catalog_and_locked_environment(lab, tmp_path, pinned):
    env = {**os.environ, "SLURM_JOB_ID": "123", "SLURM_SUBMIT_DIR": str(tmp_path)}
    if pinned:
        env["CODE_SHA"] = "a" * 40
        (tmp_path / ".pyrite-deployment.json").touch()
        _tool(tmp_path / "preflight", 'echo verified >> "$PWD/events"')
    _tool(
        tmp_path / "bin" / "pixi",
        """
        [[ "$PYRITE_CATALOG" == "$PWD/src/pyrite/data/catalog" ]]
        [[ "$PYRITE_USER_CATALOG" == "$PWD/user-catalog" && "$PYRITE_HOME" == "$PWD" ]]
        if [[ -n "${CODE_SHA:-}" ]]; then
            [[ "$PYRITE_CACHE_DIR" == "$PWD/cache" && "$PYRITE_DATA_DIR" == "$PWD" ]]
        fi
        echo "$*" >> "$PWD/events"
        """,
    )
    subprocess.run(["bash", str(CHECKS / "scheduled_cuda_parity.sbatch")], env=env, check=True)
    expected = ["verified"] if pinned else []
    expected.append("install --locked -e nvidia")
    if not pinned:
        expected.append("run --as-is -e nvidia pyrite tables fetch")
    expected.append(
        "run --as-is -e nvidia python checks/scheduled_cuda_parity.py "
        f"--output-dir {tmp_path}/results/123"
    )
    assert (tmp_path / "events").read_text().splitlines() == expected
