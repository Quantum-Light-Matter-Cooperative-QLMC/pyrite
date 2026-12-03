"""Performance pull across the base checkout and pinned deployments (#1630)."""

import shutil
import subprocess

import pytest

from pyrite.remote import _deployments, config, lifecycle, performance, transport
from tests.helpers.cli import invoke

SHA_A = "a" * 12
SHA_B = "b" * 12


def _artifact(root, job, profile, name, *, deployment=None):
    base = root / "deployments" / deployment if deployment else root
    path = base / "pyrite-output" / "performance" / job / profile / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"{deployment}:{job}:{name}".encode())
    return path


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """Run rendered remote shell locally against a base checkout with spaces."""
    base = tmp_path / "remote base"
    base.mkdir()
    commands = []

    def capture(command, **_kwargs):
        commands.append(command)
        result = subprocess.run(
            ["bash", "-c", command], capture_output=True, text=True, check=False
        )
        if result.returncode:
            raise SystemExit(result.stderr.strip())
        return result.stdout

    def download(command, destination, **_kwargs):
        commands.append(command)
        result = subprocess.run(["bash", "-c", command], capture_output=True, check=True)
        destination.write_bytes(result.stdout)

    monkeypatch.setattr(config, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(transport, "_ssh_capture", capture)
    monkeypatch.setattr(transport, "_ssh_download", download)
    monkeypatch.setattr(config, "transfer_host", lambda: "test-host")
    with config.use_target(config.RemoteTarget(host="test-host", remote_dir=str(base))):
        yield base, commands


def _rows(base, profile="p"):
    listing = transport._ssh_capture(performance._listing_command(profile))
    return [tuple(line.split("\t")) for line in listing.splitlines()]


def test_listing_covers_base_and_deployments_but_not_staging_or_objects(remote):
    base, _commands = remote
    _artifact(base, "job-1", "p", "x.ndjson")
    _artifact(base, "job-1", "p", "x.tmp")
    _artifact(base, "job-2", "other", "x.ndjson")
    _artifact(base, "job-3", "p", "y.gpu-report.json", deployment=SHA_A)
    _artifact(base, "job-1", "p", "x.ndjson", deployment=SHA_B)
    _artifact(base, "job-4", "p", "z.ndjson", deployment=".objects")
    _artifact(base, "job-5", "p", "z.ndjson", deployment=".stage-0123")
    _artifact(base, "job-6", "p", "z.ndjson", deployment="notahash")
    _artifact(base, "job-7", "p", "z.ndjson", deployment="A" * 12)

    assert _rows(base) == [
        ("base", "job-1", "x.ndjson"),
        (SHA_A, "job-3", "y.gpu-report.json"),
        (SHA_B, "job-1", "x.ndjson"),
    ]


def test_listing_without_deployments_matches_base_only_pull(remote):
    base, _commands = remote
    _artifact(base, "job-1", "p", "x.ndjson")

    assert _rows(base) == [("base", "job-1", "x.ndjson")]
    assert _rows(base, "missing") == []


def test_listing_with_no_output_tree_is_empty(remote):
    assert _rows(remote[0]) == []


@pytest.mark.skipif(shutil.which("zsh") is None, reason="zsh not installed")
def test_listing_survives_zsh_login_shell_without_deployments(remote):
    base, _commands = remote
    _artifact(base, "job-1", "p", "x.ndjson")

    result = subprocess.run(
        ["zsh", "-f", "-c", performance._listing_command("p")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "base\tjob-1\tx.ndjson\n"


def test_pinned_context_still_lists_the_base_checkout_and_siblings(remote):
    base, _commands = remote
    _artifact(base, "job-1", "p", "x.ndjson")
    _artifact(base, "job-2", "p", "x.ndjson", deployment=SHA_A)

    with _deployments.use_pinned(SHA_A):
        assert config.remote_dir() == f"{base}/deployments/{SHA_A}"
        assert _deployments.deployment_base() == str(base)
        assert _rows(base) == [("base", "job-1", "x.ndjson"), (SHA_A, "job-2", "x.ndjson")]


def test_pull_keeps_same_named_artifacts_from_different_revisions(remote, capsys):
    base, commands = remote
    _artifact(base, "job-1", "p", "x.ndjson")
    _artifact(base, "job-1", "p", "x.ndjson", deployment=SHA_A)
    _artifact(base, "job-1", "p", "x.gpu-capture.tar.gz", deployment=SHA_B)

    pulled = lifecycle.pull_performance_profile("p")

    root = config.LOCAL_ROOT / "pyrite-output" / "performance" / "p"
    assert pulled == [
        root / "job-1" / "x.ndjson",
        root / SHA_A / "job-1" / "x.ndjson",
        root / SHA_B / "job-1" / "x.gpu-capture.tar.gz",
    ]
    assert pulled[0].read_bytes() == b"None:job-1:x.ndjson"
    assert pulled[1].read_bytes() == f"{SHA_A}:job-1:x.ndjson".encode()
    assert not list(root.rglob(".*.part"))
    out = capsys.readouterr().out
    assert f"pulled {SHA_A}/job-1/x.ndjson ->" in out
    assert "pulled job-1/x.ndjson ->" in out
    downloads = [c for c in commands if c.startswith("cat ")]
    assert any(
        f"deployments/{SHA_A}/pyrite-output/performance/job-1/p/x.ndjson" in c for c in downloads
    )


def test_revision_filter_selects_one_source(remote):
    base, _commands = remote
    _artifact(base, "job-1", "p", "x.ndjson")
    _artifact(base, "job-2", "p", "x.ndjson", deployment=SHA_A)

    only_dep = lifecycle.pull_performance_profile("p", revision=SHA_A + "f" * 28)
    assert [path.parent.name for path in only_dep] == ["job-2"]
    only_base = lifecycle.pull_performance_profile("p", revision="base")
    assert [path.parent.name for path in only_base] == ["job-1"]
    with pytest.raises(SystemExit, match=r"no remote performance artifacts.*revision"):
        lifecycle.pull_performance_profile("p", revision=SHA_B)


@pytest.mark.parametrize("value", ["abc", "xyz" * 5, "base1", "../etc"])
def test_revision_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="12 hex digits"):
        performance.normalize_revision(value)


def test_cli_revision_option_dispatch_and_usage_error(monkeypatch):
    from pyrite.cli.commands import remote as remote_cli

    calls = []
    monkeypatch.setattr(
        lifecycle,
        "pull_performance_profile",
        lambda profile, revision=None: calls.append((profile, revision)),
    )

    ok = invoke(remote_cli.command, ["performance", "pull", "p", "--revision", SHA_A.upper() + "0"])
    assert ok.exit_code == 0
    assert calls == [("p", SHA_A)]
    bad = invoke(remote_cli.command, ["performance", "pull", "p", "--revision", "zzz"])
    assert bad.exit_code == 2
    assert "--revision" in bad.stderr
    invalid_profile = invoke(remote_cli.command, ["performance", "pull", "bad name"])
    assert invalid_profile.exit_code == 2
    assert calls == [("p", SHA_A)]


def test_parse_skips_malformed_rows_and_unsafe_names():
    listing = "\n".join(
        [
            "base\tjob-1\tok.ndjson",
            f"{SHA_A}\tjob-2\tok.sqlite",
            "base\tjob-1\tbad name.ndjson",
            "base\tjob 1\tok.ndjson",
            "base\tjob-1\tok.exe",
            "../x\tjob-1\tok.ndjson",
            "ABCDEF123456\tjob-1\tok.ndjson",
            "job-1\tok.ndjson",
            "base\tjob-1\tok.ndjson\textra",
        ]
    )

    assert performance._parse_listing(listing, None) == [
        ("base", "job-1", "ok.ndjson"),
        (SHA_A, "job-2", "ok.sqlite"),
    ]
    assert performance._parse_listing(listing, SHA_A) == [(SHA_A, "job-2", "ok.sqlite")]


def test_pull_rejects_shell_tokens_before_any_ssh(monkeypatch):
    monkeypatch.setattr(transport, "_ssh_capture", lambda _c: pytest.fail("must not reach ssh"))

    with pytest.raises(SystemExit):
        lifecycle.pull_performance_profile("p; rm -rf /")


def test_gpu_capture_suffixes_are_allowlisted():
    assert {".gpu-report.json", ".gpu-capture.tar.gz"} <= set(performance._SUFFIXES)


def test_inventory_and_list_cover_deployments(remote, capsys):
    base, _commands = remote
    _artifact(base, "job-1", "p", "x.ndjson")
    _artifact(base, "job-1", "p", "y.ndjson", deployment=SHA_A)
    _artifact(base, "job-2", "p", "z.ndjson", deployment=".stage-1")

    inventory = lifecycle.remote_performance_inventory()

    assert [(r.source, r.job, r.profile, r.files) for r in inventory] == [
        ("base", "job-1", "p", 1),
        (SHA_A, "job-1", "p", 1),
    ]
    lifecycle.list_remote_performance()
    out = capsys.readouterr().out
    assert "p/job-1: 1 artifact(s)" in out
    assert f"p/{SHA_A}/job-1: 1 artifact(s)" in out


@pytest.mark.skipif(shutil.which("zsh") is None, reason="zsh not installed")
def test_inventory_survives_zsh_login_shell_without_deployments(remote):
    base, _commands = remote
    _artifact(base, "job-1", "p", "x.ndjson")

    result = subprocess.run(
        ["zsh", "-f", "-c", performance._inventory_command()],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("base\tjob-1\tp\t1\t")


def test_prune_removes_deployment_artifacts_only_for_terminal_jobs(remote, monkeypatch, capsys):
    base, _commands = remote
    kept = _artifact(base, "job-1", "p", "x.ndjson", deployment=SHA_A)
    gone = _artifact(base, "job-1", "q", "x.ndjson", deployment=SHA_A)
    base_file = _artifact(base, "job-1", "p", "x.ndjson")
    scopes = []

    def live():
        scopes.append(config.remote_dir())
        return []

    def job_state(jobid):
        scopes.append(config.remote_dir())
        return "FAILED (exit 1)" if config.PINNED_REVISION.get() == SHA_A else "done [1/1]"

    monkeypatch.setattr(performance.state, "_live_jobs", live)
    monkeypatch.setattr(performance.state, "_job_state", job_state)

    lifecycle.prune_remote_performance(["q"], yes=True)

    assert not gone.exists() and kept.exists() and base_file.exists()
    assert f"{base}/deployments/{SHA_A}" in scopes
    assert f"p/{SHA_A}/job-1" not in capsys.readouterr().out


def test_prune_blocks_when_deployment_job_is_live(remote, monkeypatch):
    base, _commands = remote
    artifact = _artifact(base, "job-1", "p", "x.ndjson", deployment=SHA_A)
    monkeypatch.setattr(
        performance.state,
        "_live_jobs",
        lambda: [("job-1", False, [])] if config.PINNED_REVISION.get() == SHA_A else [],
    )

    with pytest.raises(SystemExit, match=f"live job.*{SHA_A}/job-1"):
        lifecycle.prune_remote_performance(["p"], yes=True)
    assert artifact.exists()
