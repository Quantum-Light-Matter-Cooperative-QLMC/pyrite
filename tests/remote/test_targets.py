"""Target selection, persistence and CLI isolation; no network."""

from dataclasses import replace

import pytest

from pyrite.cli.commands import job, remote_targets, scan
from pyrite.cli.commands import remote as remote_cli
from pyrite.console import config as store
from pyrite.remote import config, scripts, targets
from tests.helpers.cli import assert_clean_result, invoke

_SBATCH_LONG_OPTIONS = "expected space-separated sbatch long options"
_COMMAND_PREFIX = "expected a command prefix such as"


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.delenv("PYRITE_REMOTE_TARGET", raising=False)
    monkeypatch.setattr(config, "_remote_home", lambda host: "/home/remote")
    targets.save_target(
        "nvidia", {"host": "box", "remote_dir": "/srv/nvidia", "pixi": "pixi", "partition": "gpu"}
    )
    targets.save_target(
        "amd",
        {
            "host": "box",
            "remote_dir": "/srv/amd",
            "pixi": "pixi",
            "gpu_vendor": "amd",
            "partition": "gpu-amd",
            "nodelist": "ace",
            "gres": "gpu:amd:1",
        },
    )


def test_named_precedence_and_context_restoration(configured, monkeypatch):
    monkeypatch.setenv("PYRITE_REMOTE_PARTITION", "environment")
    monkeypatch.setenv("PYRITE_REMOTE_TARGET", "nvidia")
    # Only partition/nodelist environment variables outrank stored target fields (#1637).
    assert targets.resolve_target().partition == "environment"
    monkeypatch.delenv("PYRITE_REMOTE_PARTITION")
    assert targets.resolve_target().partition == "gpu"
    with config.use_target("amd"):
        assert config.remote_dir() == "/srv/amd"
        assert config.slurm_partition() == "gpu-amd"
        with config.use_target(replace(targets.resolve_target("nvidia"), host="other")):
            assert config.remote_host() == "other"
        assert config.remote_host() == "box"
    assert config.remote_dir() == "/srv/nvidia"


def test_environment_overrides_target_partition_and_nodelist(configured, monkeypatch):
    monkeypatch.setenv("PYRITE_REMOTE_DIR", "/ignored")
    monkeypatch.setenv("PYRITE_REMOTE_GRES", "gpu:9")
    monkeypatch.setenv("PYRITE_REMOTE_PARTITION", "gpu-nvidia")
    monkeypatch.setenv("PYRITE_REMOTE_NODELIST", "king")
    with config.use_target("amd"):
        script = scripts._slurm_batch_script("j", "true", job_name="n")
        assert "#SBATCH --partition=gpu-nvidia\n#SBATCH --nodelist=king\n" in script
        assert config.remote_dir() == "/srv/amd"
        assert config.slurm_gres() == "gpu:amd:1"
    monkeypatch.setenv("PYRITE_REMOTE_NODELIST", "any")
    with config.use_target("amd"):
        assert "--nodelist" not in scripts._slurm_batch_script("j", "true", job_name="n")
    # Empty variables are unset; stored targets are listed without overrides.
    monkeypatch.setenv("PYRITE_REMOTE_PARTITION", "")
    monkeypatch.setenv("PYRITE_REMOTE_NODELIST", "")
    assert targets.resolve_target("amd").partition == "gpu-amd"
    assert targets.resolve_target("amd").nodelist == "ace"
    monkeypatch.setenv("PYRITE_REMOTE_PARTITION", "gpu-nvidia")
    assert targets.named_targets()["amd"].partition == "gpu-amd"
    monkeypatch.setenv("PYRITE_REMOTE_PARTITION", "bad\ntext")
    with pytest.raises(ValueError, match="invalid environment override for target 'amd'"):
        targets.resolve_target("amd")


def test_remote_equals_named_target_matches_target_option(configured, monkeypatch):
    seen = []
    monkeypatch.setattr(
        remote_cli,
        "_cli_start",
        lambda **kw: seen.append(
            (config.remote_host(), config.remote_dir(), config.slurm_partition())
        ),
    )
    base = ["standard", "-m", "hopg", "--dry-run"]
    assert_clean_result(invoke(scan.command, [*base, "--remote", "--target", "amd"]))
    assert_clean_result(invoke(scan.command, [*base, "--remote=amd"]))
    assert seen[0] == seen[1] == ("box", "/srv/amd", "gpu-amd")
    # A name that is not a stored target stays a legacy SSH host override.
    assert_clean_result(invoke(scan.command, [*base, "--remote=other-host"]))
    assert seen[2][0] == "other-host"
    assert targets.is_named_target("amd") and not targets.is_named_target("other-host")
    mixed = invoke(scan.command, [*base, "--remote=amd", "--target", "nvidia"])
    assert mixed.exit_code == 2
    assert "not --remote=HOST with --target" in mixed.stderr


def test_capture_dry_run_resolves_pinned_target_like_sync_pin(configured, monkeypatch):
    from pyrite.cli.commands import gpu_capture
    from pyrite.remote import _deployments

    monkeypatch.setenv("PYRITE_REMOTE_PARTITION", "gpu-nvidia")
    targets.save_target(
        "cuda",
        {
            "host": "box",
            "remote_dir": "/srv/cuda",
            "pixi": "pixi",
            "partition": "gpu-cuda",
            "nodelist": "queen",
        },
    )
    monkeypatch.setattr(_deployments, "preflight_command", lambda: "true")
    args = ["probe", "--dry-run", "--deployment", "abc123def456", "--", "-m", "m"]
    outputs = []
    for extra in (["--remote", "--target", "cuda"], ["--remote=cuda"]):
        result = invoke(gpu_capture.capture_command, [*args[:1], *extra, *args[1:]])
        assert_clean_result(result)
        outputs.append(result.stdout)
    for out in outputs:
        assert 'cd "/srv/cuda/deployments/abc123def456" || exit 1' in out
        assert "#SBATCH --partition=gpu-nvidia" in out
        assert "#SBATCH --nodelist=queen" in out


def test_legacy_selection(configured, monkeypatch):
    monkeypatch.setattr(config, "HOST", None)
    monkeypatch.setattr(config, "SLURM_PARTITION", None)
    store.set_stored("remote.target", "legacy")
    store.set_stored("remote.partition", "flat")
    monkeypatch.setenv("PYRITE_REMOTE_PARTITION", "environment")
    assert targets.resolve_target().host == "legacy"
    assert targets.resolve_target().partition == "environment"
    monkeypatch.delenv("PYRITE_REMOTE_PARTITION")
    assert targets.resolve_target().partition == "flat"


@pytest.mark.parametrize(
    "values,message",
    [
        ({"host": "-bad"}, "expected host alias"),
        ({"host": "box", "partition": "bad\ntext"}, "invalid target partition"),
        ({"host": "box", "remote_dir": "../relative"}, "remote_dir must be an absolute POSIX path"),
        ({"host": "box", "pixi": "pixi;bad"}, "pixi must be an executable name"),
    ],
)
def test_invalid_target(values, message):
    with pytest.raises(ValueError, match=message):
        targets.RemoteTarget(**values)


def test_unknown_target(configured):
    with pytest.raises(ValueError, match="unknown remote target"):
        targets.resolve_target("absent")


def test_target_crud(configured):
    assert_clean_result(invoke(remote_targets.command, ["use", "amd"]))
    assert targets.resolve_target().name == "amd"
    assert_clean_result(invoke(remote_targets.command, ["edit", "amd", "--partition", "compute"]))
    assert targets.resolve_target().partition == "compute"
    result = invoke(remote_targets.command, ["list", "--output", "json"])
    assert_clean_result(result)
    import json

    assert json.loads(result.stdout)["amd"]["host"] == "box"
    assert_clean_result(invoke(remote_targets.command, ["remove", "amd"]))
    assert "amd" in targets.named_targets()
    assert_clean_result(invoke(remote_targets.command, ["remove", "amd", "--yes"]))
    assert targets.selected_name() is None
    assert "amd" not in targets.named_targets()


def test_run_named_target(configured, monkeypatch):
    seen = []
    monkeypatch.setattr(
        remote_cli, "_cli_start", lambda **kw: seen.append(config.slurm_partition())
    )
    assert_clean_result(
        invoke(scan.command, ["standard", "-m", "hopg", "--remote", "--target", "amd", "--dry-run"])
    )
    assert seen == ["gpu-amd"]
    result = invoke(scan.command, ["standard", "--target", "amd"])
    assert result.exit_code == 2
    assert "--target requires --remote" in result.stderr


def test_remote_commands_and_job_lookup(configured, monkeypatch):
    seen = []
    monkeypatch.setattr(remote_cli, "_cli_sync", lambda **kw: seen.append(config.remote_dir()))
    assert_clean_result(invoke(remote_cli.command, ["sync", "--target", "amd"]))
    with config.use_target("amd"):
        targets.remember_job("testjob")
    targets.default_target("nvidia")
    # job.py imports its action by value.
    monkeypatch.setattr(job, "_cli_status", lambda **kw: seen.append(config.remote_dir()))
    assert_clean_result(invoke(job.command, ["status", "testjob"]))
    assert seen == ["/srv/amd", "/srv/amd"]
    with config.use_target("nvidia"):
        targets.remember_job("testjob")
    result = invoke(job.command, ["status", "testjob"])
    assert result.exit_code == 2
    assert "multiple targets" in result.stderr
    assert_clean_result(invoke(job.command, ["status", "testjob", "--target", "amd"]))


def test_batch_target_and_metadata(configured):
    with config.use_target("amd"):
        script = scripts._slurm_batch_script("job", "true", job_name="test", reservation_stems=[])
        metadata = scripts._write_job_script_command("/srv/amd/jobs/job", "kind: run\n")
    assert "#SBATCH --partition=gpu-amd" in script
    assert "PYRITE_MC_BACKEND=rocm" in script
    assert "target: amd" in metadata


def test_explicit_host_overrides_default_named_target(configured):
    targets.default_target("amd")
    with config.override_remote_host("other"):
        assert config.remote_host() == "other"
        assert config.slurm_partition() == "gpu-amd"
    assert config.remote_host() == "box"


def test_omitted_named_fields_follow_environment_then_flat_keys(configured, monkeypatch):
    monkeypatch.setattr(config, "SLURM_PARTITION", None)
    targets.save_target("minimal", {"host": "box"})
    store.set_stored("remote.partition", "flat")
    assert targets.resolve_target("minimal").partition == "flat"
    monkeypatch.setenv("PYRITE_REMOTE_PARTITION", "environment")
    assert targets.resolve_target("minimal").partition == "environment"
    monkeypatch.setenv("PYRITE_REMOTE_PARTITION", "")
    assert targets.resolve_target("amd").partition == "gpu-amd"


def _hoffman(**extra):
    values = {
        "host": "h2",
        "remote_dir": "/srv/h2",
        "pixi": "pixi",
        "partition": "campus",
        "account": "pi_lab",
        "constraint": "A100|H200|RTXPRO6000Bw",
        "max_time": "1-00:00:00",
    }
    targets.save_target("h2", values | extra)


def test_site_policy_fields_round_trip_through_cli(configured):
    assert_clean_result(
        invoke(
            remote_targets.command,
            [
                "add",
                "h2",
                "--host",
                "h2",
                "--partition",
                "campus",
                "--account",
                "pi_lab",
                "--constraint",
                "A100|H200",
                "--max-time",
                "1-00:00:00",
            ],
        )
    )
    target = targets.resolve_target("h2")
    assert (target.account, target.constraint, target.max_time) == (
        "pi_lab",
        "A100|H200",
        "1-00:00:00",
    )
    assert_clean_result(invoke(remote_targets.command, ["edit", "h2", "--constraint", "H200"]))
    assert targets.resolve_target("h2").constraint == "H200"


@pytest.mark.parametrize(
    "values,message",
    [
        ({"host": "box", "account": "pi lab"}, "expected a SLURM account name"),
        ({"host": "box", "constraint": "A100\n#SBATCH --x"}, "invalid target constraint"),
        ({"host": "box", "constraint": "A100 H200"}, "expected a SLURM feature expression"),
        ({"host": "box", "max_time": "24h"}, "expected a SLURM time limit"),
        ({"host": "box", "mail_type": "END,NEVER"}, "expected comma-separated SLURM mail events"),
        ({"host": "box", "mail_type": "END\n#SBATCH --x"}, "invalid target mail_type"),
        ({"host": "box", "mail_user": "me@lab edu"}, "expected an email address"),
        ({"host": "box", "mail_user": "me@lab.edu\n#SBATCH --x"}, "invalid target mail_user"),
        ({"host": "box", "qos": "high p"}, "expected a SLURM QOS name"),
        (
            {"host": "box", "sbatch_extra": "--exclude=node3\n#SBATCH --x"},
            "invalid target sbatch_extra",
        ),
        ({"host": "box", "sbatch_extra": "-x node3"}, _SBATCH_LONG_OPTIONS),
        ({"host": "box", "sbatch_extra": "--comment='a;b'"}, _SBATCH_LONG_OPTIONS),
        ({"host": "box", "sbatch_extra": "--time=10"}, "--time is not allowed in sbatch_extra"),
        ({"host": "box", "sbatch_extra": "--output=/tmp/x"}, "--output is not allowed"),
        ({"host": "box", "sbatch_extra": "--qos=highp"}, "--qos is not allowed"),
    ],
)
def test_invalid_site_policy_fields(values, message):
    with pytest.raises(ValueError, match=message):
        targets.RemoteTarget(**values)


def test_batch_script_site_policy(configured):
    _hoffman()
    with config.use_target("h2"):
        unlimited = scripts._slurm_batch_script("job", "true", job_name="t", reservation_stems=[])
        chunked = scripts._slurm_batch_script(
            "job", "true", job_name="t", reservation_stems=[], time_limit="1200", chunked=True
        )
    assert "#SBATCH --account=pi_lab\n" in unlimited
    assert "#SBATCH --constraint=A100|H200|RTXPRO6000Bw\n" in unlimited
    assert "#SBATCH --time=1-00:00:00\n" in unlimited
    assert "UNLIMITED" not in unlimited
    assert "#SBATCH --time=1200\n" in chunked


def test_batch_script_rejects_time_over_cap(configured):
    _hoffman()
    with config.use_target("h2"), pytest.raises(SystemExit, match="--chunk-minutes 480 or less"):
        scripts._slurm_batch_script(
            "job", "true", job_name="t", reservation_stems=[], time_limit="1800", chunked=True
        )


def test_mail_settings_round_trip_through_cli(configured):
    assert_clean_result(
        invoke(
            remote_targets.command,
            ["add", "h2", "--host", "h2", "--mail-type", "end, fail", "--mail-user", "me@lab.edu"],
        )
    )
    target = targets.resolve_target("h2")
    assert (target.mail_type, target.mail_user) == ("END,FAIL", "me@lab.edu")
    with config.use_target("h2"):
        script = scripts._slurm_batch_script("job", "true", job_name="t", reservation_stems=[])
    assert "#SBATCH --mail-type=END,FAIL\n#SBATCH --mail-user=me@lab.edu\n" in script


def test_qos_and_sbatch_extra_render_directives(configured):
    _hoffman(qos="highp", sbatch_extra="  --reservation=lab_resv   --exclude=node[3-4] --requeue ")
    target = targets.resolve_target("h2")
    assert target.sbatch_extra == "--reservation=lab_resv --exclude=node[3-4] --requeue"
    with config.use_target("h2"):
        script = scripts._slurm_batch_script("job", "true", job_name="t", reservation_stems=[])
    assert "#SBATCH --account=pi_lab\n#SBATCH --qos=highp\n" in script
    assert (
        "#SBATCH --reservation=lab_resv\n#SBATCH --exclude=node[3-4]\n#SBATCH --requeue\n" in script
    )


def test_sbatch_extra_names_owning_setting():
    with pytest.raises(ValueError, match=r"set remote\.qos instead"):
        targets.RemoteTarget(host="box", sbatch_extra="--qos=highp")


def test_mail_user_without_mail_type_sends_no_mail(configured):
    _hoffman(mail_user="me@lab.edu")
    with config.use_target("h2"):
        script = scripts._slurm_batch_script("job", "true", job_name="t", reservation_stems=[])
    assert "--mail" not in script


def test_batch_script_without_site_policy_is_unchanged(configured):
    with config.use_target("nvidia"):
        script = scripts._slurm_batch_script("job", "true", job_name="t", reservation_stems=[])
    assert "--account" not in script and "--constraint" not in script
    assert "--mail" not in script
    assert "#SBATCH --partition=gpu\n#SBATCH --nodes=1\n" in script
    assert "#SBATCH --time=UNLIMITED\n" in script


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        ("30", 1800),
        ("30:15", 1815),
        ("2:00:00", 7200),
        ("1-00:00:00", 86400),
        ("1-12", 129600),
        ("1-0:30", 88200),
        ("UNLIMITED", None),
    ],
)
def test_slurm_time_seconds(value, seconds):
    assert config.slurm_time_seconds(value) == seconds


def test_host_exec_wraps_host_side_python(configured):
    _hoffman(host_exec="srun --time=00:30:00 --cpus-per-task=2 --mem=8G")
    with config.use_target("nvidia"):
        plain = config.host_run_command()
    assert plain.startswith("PYRITE_DATA_DIR=") and plain.endswith(' "pixi" run --as-is -e nvidia')
    with config.use_target("h2"):
        wrapped = config.host_run_command("PYRITE_REMOTE_DIR=/srv/h2")
        gc = scripts._prune_checkpoint_stems_command("gcjob", ["hopg"], catalog_profile="standard")
    assert wrapped.startswith(
        "srun --time=00:30:00 --cpus-per-task=2 --mem=8G /usr/bin/env PYRITE_DATA_DIR="
    )
    assert wrapped.endswith(' PYRITE_REMOTE_DIR=/srv/h2 "pixi" run --as-is -e nvidia')
    assert "srun --time=00:30:00 --cpus-per-task=2 --mem=8G /usr/bin/env " in gc


@pytest.mark.parametrize(
    "value,message",
    [
        ("srun; rm -rf ~", _COMMAND_PREFIX),
        ("srun $(id)", _COMMAND_PREFIX),
        ("srun 'quoted'", _COMMAND_PREFIX),
        ("srun --x  --y", _COMMAND_PREFIX),
        ("srun\n", "invalid target host_exec: expected printable string"),
    ],
)
def test_host_exec_rejects_shell_text(value, message):
    with pytest.raises(ValueError, match=message):
        targets.RemoteTarget(host="box", host_exec=value)


def test_add_existing_and_edit_missing_name_the_other_command(configured):
    result = invoke(remote_targets.command, ["add", "amd", "--host", "box"])
    assert result.exit_code == 2
    assert "pyrite remote target edit amd" in result.stderr
    result = invoke(remote_targets.command, ["edit", "absent", "--partition", "gpu"])
    assert result.exit_code == 2
    assert "pyrite remote target add absent" in result.stderr


def test_nice_defaults_to_10000_and_zero_omits_it(configured):
    with config.use_target("nvidia"):
        assert config.sbatch_submit_command(nice=True) == "sbatch --parsable --nice=10000"
        assert config.sbatch_submit_command() == "sbatch --parsable"
    _hoffman(nice="0")
    with config.use_target("h2"):
        assert config.sbatch_submit_command(nice=True) == "sbatch --parsable"
        resubmit = scripts._queue_scripts._chunked_queue_tail()
        submit = scripts._submit_slurm_command("job", [], nice=True)
    assert "--nice" not in resubmit and "--nice" not in submit
    targets.save_target("polite", {"host": "box", "nice": "500"})
    with config.use_target("polite"):
        assert config.sbatch_submit_command(nice=True) == "sbatch --parsable --nice=500"


@pytest.mark.parametrize("value", ["-5", "10k", ""])
def test_invalid_nice(value):
    with pytest.raises(
        ValueError, match=r"expected a non-negative SLURM nice value such as 10000, or"
    ):
        targets.RemoteTarget(host="box", nice=value)


def _remember(jobid, target):
    with config.use_target(target):
        targets.remember_job(jobid)


def test_profile_stop_uses_target_that_ran_the_profile(configured, monkeypatch):
    """Regression: `job stop --profile` queried the default target, not the job's."""
    from pyrite.remote import jobs as lifecycle_jobs
    from pyrite.remote import state

    targets.default_target("nvidia")
    _remember("sub_100keV-2", "amd")
    _remember("other", "nvidia")
    seen = []

    def live_jobs():
        seen.append(config.remote_dir())
        return [("sub_100keV-2", False, ["hopg"])]

    monkeypatch.setattr(state, "_live_jobs", live_jobs)
    monkeypatch.setattr(state, "_job_profiles", lambda jobids: dict.fromkeys(jobids, "sub_100keV"))
    monkeypatch.setattr(lifecycle_jobs, "_stop_jobids", lambda jobids: seen.append(jobids))

    assert_clean_result(invoke(job.command, ["stop", "--profile", "sub_100keV", "--yes"]))
    assert seen == ["/srv/amd", ["sub_100keV-2"]]


def test_profile_target_explicit_target_wins(configured):
    _remember("sub_100keV", "amd")
    with config.use_target("nvidia"), targets.selected_for_profile("sub_100keV"):
        assert config.remote_dir() == "/srv/nvidia"


def test_profile_target_ignores_other_profiles_and_rejects_ambiguity(configured):
    _remember("sub_100keV_wide", "amd")
    assert targets.profile_job_target("sub_100keV") is None
    _remember("sub_100keV", "amd")
    assert targets.profile_job_target("sub_100keV").remote_dir == "/srv/amd"
    _remember("sub_100keV-1", "nvidia")
    with pytest.raises(ValueError, match=r"several targets \(amd, nvidia\)"):
        targets.profile_job_target("sub_100keV")


def test_profile_pull_uses_target_that_ran_the_profile(configured, monkeypatch):
    targets.default_target("nvidia")
    _remember("quickstart-2", "amd")
    seen = []
    monkeypatch.setattr(
        remote_cli,
        "_cli_pull",
        lambda **values: seen.append((config.remote_dir(), values["material"])),
    )

    assert_clean_result(invoke(remote_cli.command, ["pull", "quickstart", "-m", "hopg"]))
    assert_clean_result(invoke(remote_cli.command, ["pull", "hopg@quickstart"]))
    assert_clean_result(
        invoke(remote_cli.command, ["pull", "hopg@quickstart", "--target", "nvidia"])
    )
    assert_clean_result(invoke(remote_cli.command, ["pull", "hopg"]))
    assert seen == [
        ("/srv/amd", ["hopg@quickstart"]),
        ("/srv/amd", ["hopg@quickstart"]),
        ("/srv/nvidia", ["hopg@quickstart"]),
        ("/srv/nvidia", ["hopg"]),
    ]


def _store_raw_target(name, values):
    document = store._load_document()
    document.setdefault("remote", {}).setdefault("targets", {})[name] = values
    store._write_document(document)


def test_uv_era_target_fields_load_with_one_warning(configured, monkeypatch, capsys):
    """#1462: a stored target written before the pixi move keeps working."""
    monkeypatch.setattr(targets, "_WARNED", set())
    _store_raw_target("old", {"host": "box", "uv": "~/.local/bin/uv", "extras": "dask"})

    first = targets.resolve_target("old")
    targets.resolve_target("old")

    assert (first.pixi, first.environment) == (config.REMOTE_PIXI, "")
    err = capsys.readouterr().err
    assert err.count("uv-era fields") == 1
    assert "uv -> pixi, extras -> environment" in err
    assert "pyrite remote target edit old --pixi PATH --environment ENV" in err


def test_editing_a_uv_era_target_retires_its_legacy_fields(configured, monkeypatch):
    monkeypatch.setattr(targets, "_WARNED", set())
    _store_raw_target("old", {"host": "box", "uv": "uv", "extras": "dask"})

    assert invoke(remote_targets.command, ["edit", "old", "--environment", "svml"]).exit_code == 0

    stored = store._load_document()["remote"]["targets"]["old"]
    assert dict(stored) == {"host": "box", "environment": "svml"}
    with config.use_target("old"):
        assert config.remote_environment() == "svml"


def test_job_records_from_uv_era_targets_still_resolve(configured):
    document = store._load_document()
    document["remote_jobs"] = {"oldjob": {"k": {"host": "box", "uv": "uv", "extras": ""}}}
    store._write_document(document)

    assert targets.job_target("oldjob").host == "box"


def test_remote_uv_environment_variable_only_warns(configured, monkeypatch, capsys):
    monkeypatch.setattr(targets, "_WARNED", set())
    monkeypatch.setattr(config, "HOST", "box")
    monkeypatch.setenv("PYRITE_REMOTE_UV", "/opt/uv")

    assert targets.resolve_target().pixi == config.REMOTE_PIXI
    assert "PYRITE_REMOTE_UV is ignored" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("option", "replacement"), [("--uv", "--pixi PATH"), ("--extras", "--environment ENV")]
)
def test_retired_target_options_name_their_replacement(configured, option, replacement):
    result = invoke(remote_targets.command, ["edit", "amd", option, "x"])

    assert result.exit_code == 2
    assert f"{option} was removed; use {replacement}" in result.stderr
    assert targets.resolve_target("amd").partition == "gpu-amd"


def test_target_environment_defaults_to_the_gpu_vendor(configured):
    with config.use_target("amd"):
        assert config.remote_environment() == "amd"
        assert config.shell_remote_env_python().endswith('/.pixi/envs/amd/bin/python"')
    with config.use_target("nvidia"):
        assert config.shell_remote_run() == '"pixi" run --as-is -e nvidia'
