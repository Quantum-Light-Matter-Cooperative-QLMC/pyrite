"""Tests for the repository developer command runner."""

import fnmatch
import tomllib
from argparse import Namespace
from types import SimpleNamespace

import pytest

from pyrite.devtools import dev_cli


@pytest.fixture
def dev_module(monkeypatch):
    # The outer CI shard selects this test module, not the suites exercised here.
    monkeypatch.delenv("PYRITE_ONLINE_TEST_SHARD", raising=False)
    return dev_cli


def test_acp_up_stops_bridges_when_interrupted(dev_module, monkeypatch) -> None:
    class Process:
        def poll(self):
            return None

    stopped = []
    monkeypatch.setattr(dev_module, "start_acp_servers", lambda: [Process(), Process()])
    monkeypatch.setattr(dev_module, "stop_acp_servers", lambda: stopped.append(True))
    monkeypatch.setattr(
        dev_module.time, "sleep", lambda _: (_ for _ in ()).throw(KeyboardInterrupt)
    )

    dev_module.cmd_acp_up(None)

    assert stopped == [True]


def test_notebook_commands_only_target_the_legacy_validation_notebook(
    dev_module,
) -> None:
    assert dev_module.iter_notebooks() == [dev_module.ROOT / "checks" / "feranchuk_analysis.ipynb"]


def test_target_maintainer_edits_bundled_catalog_only(dev_module, monkeypatch, tmp_path, capsys):
    from pyrite import _catalog_layout
    from pyrite.cli.commands import target
    from tests.helpers.cli import invoke
    from tests.helpers.user_catalog import copy_full_catalog

    catalog = copy_full_catalog(tmp_path / "catalog")
    target_file = catalog / "targets" / "maintainer-probe.toml"
    target_file.parent.mkdir(exist_ok=True)
    target_file.write_text('kind = "slab"\nmaterial = "hopg"\nthickness_ang = 290.0\n')
    user_catalog = tmp_path / "user"
    monkeypatch.setattr(_catalog_layout, "bundled_catalog", lambda: catalog)
    monkeypatch.setenv("PYRITE_CATALOG", str(catalog))
    monkeypatch.setenv("PYRITE_USER_CATALOG", str(user_catalog))
    args = ["set", "maintainer-probe", "--thickness-ang", "10_000"]

    refused = invoke(target.command, args)
    assert refused.exit_code == 1
    assert "maintainers: 'pyrite-dev target'" in refused.stderr
    assert tomllib.loads(target_file.read_text())["thickness_ang"] == 290.0

    dev_module.main(["target", *args, "--dry-run"])
    assert "+thickness_ang = 10000.0" in capsys.readouterr().out
    assert tomllib.loads(target_file.read_text())["thickness_ang"] == 290.0

    dev_module.main(["target", *args])
    assert tomllib.loads(target_file.read_text())["thickness_ang"] == 10_000
    assert not user_catalog.exists()


def test_nbqa_passes_ruff_subcommand_as_one_shell_command(dev_module, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(dev_module, "run", lambda *args: calls.append(args))

    dev_module.cmd_nbqa(Namespace())

    notebook = str(dev_module.ROOT / "checks" / "feranchuk_analysis.ipynb")
    assert calls == [("-m", "nbqa", "ruff check", notebook, "--nbqa-shell")]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("cmd_lint", ("-m", "ruff", "check", ".")),
        ("cmd_format", ("-m", "ruff", "format", ".")),
        ("cmd_typecheck", ("-m", "ty", "check", "--exit-zero-on-warning")),
        (
            "cmd_precommit",
            ("-m", "pre_commit", "run", "--config", ".github/pre-commit.yaml", "--all-files"),
        ),
    ],
)
def test_quality_commands_use_canonical_invocations(
    dev_module, monkeypatch, command: str, expected: tuple[str, ...]
) -> None:
    calls = []
    monkeypatch.setattr(dev_module, "run", lambda *args: calls.append(args))

    getattr(dev_module, command)(Namespace())

    assert calls == [expected]


@pytest.mark.parametrize(
    ("linkcheck", "builder"),
    [(False, "html"), (True, "linkcheck")],
)
def test_docs_cleans_generated_trees_and_runs_strict_build(
    dev_module, monkeypatch, linkcheck: bool, builder: str
) -> None:
    removed = []
    calls = []
    monkeypatch.setattr(dev_module, "_remove_path", removed.append)
    monkeypatch.setattr(
        "pyrite.devtools.docs_paths.check_doc_paths", lambda root: calls.append(("paths", root))
    )
    monkeypatch.setattr(
        dev_module, "cmd_cli_reference", lambda args: calls.append(("cli-reference", args.check))
    )
    monkeypatch.setattr(dev_module, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    dev_module.cmd_docs(Namespace(linkcheck=linkcheck))

    docs = dev_module.ROOT / "docs"
    assert removed == [docs / "_autosummary", docs / "_build"]
    assert calls == [
        ("paths", dev_module.ROOT),
        ("cli-reference", True),
        (
            (
                "-m",
                "sphinx",
                "-E",
                "-a",
                "-W",
                "--keep-going",
                "-j",
                "auto",
                "-b",
                builder,
                str(docs),
                str(docs / "_build" / builder),
            ),
            {"extra_env": {"PYRITE_MC_BACKEND": "cpu"}},
        ),
    ]


def test_docs_rejects_stale_cli_before_cleaning_or_building(dev_module, monkeypatch) -> None:
    monkeypatch.setattr("pyrite.devtools.docs_paths.check_doc_paths", lambda root: None)

    def stale(args):
        assert args.check is True
        raise SystemExit(2)

    monkeypatch.setattr(dev_module, "cmd_cli_reference", stale)
    removed = []
    built = []
    monkeypatch.setattr(dev_module, "_remove_path", removed.append)
    monkeypatch.setattr(dev_module, "run", lambda *args, **kwargs: built.append(args))
    with pytest.raises(SystemExit, match="2"):
        dev_module.cmd_docs(Namespace(linkcheck=False))
    assert removed == []
    assert built == []


def test_docs_parser_exposes_offline_and_linkcheck_modes(dev_module) -> None:
    offline = dev_module.build_parser().parse_args(["docs"])
    online = dev_module.build_parser().parse_args(["docs", "--linkcheck"])

    assert offline.func is dev_module.cmd_docs
    assert offline.linkcheck is False
    assert online.func is dev_module.cmd_docs
    assert online.linkcheck is True


def test_perf_parser_delegates_remaining_arguments(dev_module) -> None:
    args = dev_module.build_parser().parse_args(["perf", "standard", "--perf-interval", "2"])

    assert args.func is dev_module.cmd_perf
    assert args.command_args == ["standard", "--perf-interval", "2"]


@pytest.mark.parametrize("command", ["performance", "energy-grid"])
def test_relocated_click_help_is_forwarded(dev_module, command: str, capsys) -> None:
    dev_module.main([command, "--help"])

    captured = capsys.readouterr()
    assert captured.out.startswith(f"Usage: pyrite-dev {command} ")
    assert captured.err == ""


def test_test_forwards_pytest_selectors_and_arguments(dev_module, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(dev_module, "run", lambda *args: calls.append(args))

    args = dev_module.build_parser().parse_args(
        ["test", "tests/dev/test_dev.py", "-k", "forward", "-vv"]
    )
    args.func(args)

    assert calls == [("-m", "pytest", "tests/dev/test_dev.py", "-k", "forward", "-vv")]


def test_test_forwards_pytest_arguments_when_option_comes_first(dev_module, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(dev_module, "cmd_test", lambda args: calls.append(args))

    dev_module.main(["test", "-k", "forward", "-vv"])

    assert calls[0].pytest_args == ["-k", "forward", "-vv"]


def test_main_strips_leading_numba_flag_before_pytest_args(dev_module, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(dev_module, "cmd_test", lambda args: calls.append(args))

    dev_module.main(["test", "--numba", "--cov"])

    assert calls[0].numba is True
    assert calls[0].pytest_args == ["--cov"]


def test_test_numba_sets_disable_jit_env_for_pytest_subprocess(dev_module, monkeypatch) -> None:
    calls = []
    monkeypatch.setenv("PYRITE_TEST_WORKERS", "1")
    monkeypatch.setattr(dev_module, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    dev_module.cmd_test(Namespace(numba=True, pytest_args=["--cov"]))

    assert calls == [(("-m", "pytest", "--cov"), {"extra_env": {"NUMBA_DISABLE_JIT": "1"}})]


def test_test_without_numba_omits_extra_env_kwarg(dev_module, monkeypatch) -> None:
    calls = []
    monkeypatch.setenv("PYRITE_TEST_WORKERS", "1")
    monkeypatch.setattr(dev_module, "run", lambda *args: calls.append(args))

    dev_module.cmd_test(Namespace(numba=False, pytest_args=["-k", "forward"]))

    assert calls == [("-m", "pytest", "-k", "forward")]


@pytest.mark.parametrize(
    ("argv", "numba", "pytest_args"),
    [
        (["test", "--slow", "-k", "x"], False, ["-k", "x"]),
        (["test", "--slow", "--numba", "--cov"], True, ["--cov"]),
        (["test", "--numba", "--slow"], True, []),
    ],
)
def test_main_strips_leading_slow_flag_before_pytest_args(
    dev_module, monkeypatch, argv, numba, pytest_args
) -> None:
    calls = []
    monkeypatch.setattr(dev_module, "cmd_test", lambda args: calls.append(args))
    monkeypatch.setattr(dev_module, "cmd_verify", lambda args: calls.append(args))

    dev_module.main(argv)

    assert calls[0].slow is True
    assert calls[0].numba is numba
    assert calls[0].pytest_args == pytest_args


def test_test_slow_sets_opt_in_env_for_pytest_subprocess(dev_module, monkeypatch) -> None:
    calls = []
    monkeypatch.setenv("PYRITE_TEST_WORKERS", "1")
    monkeypatch.setattr(dev_module, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    dev_module.cmd_test(Namespace(numba=False, slow=True, pytest_args=["-x"]))

    assert calls == [(("-m", "pytest", "-x"), {"extra_env": {"PYRITE_SLOW_TESTS": "1"}})]


@pytest.mark.parametrize(
    "argv", [["test-suite", "--slow", "integration"], ["test-suite", "integration", "--slow"]]
)
def test_test_suite_slow_sets_opt_in_env(dev_module, monkeypatch, argv) -> None:
    calls = []
    monkeypatch.setenv("PYRITE_TEST_WORKERS", "1")
    monkeypatch.setattr(dev_module, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    dev_module.main(argv)

    paths = [f"tests/{name}" for name in dev_module.INTEGRATION_TESTS]
    assert calls == [(("-m", "pytest", *paths), {"extra_env": {"PYRITE_SLOW_TESTS": "1"}})]


def test_full_suite_test_run_adds_memory_bounded_xdist_workers(dev_module, monkeypatch) -> None:
    monkeypatch.delenv("PYRITE_TEST_WORKERS", raising=False)
    monkeypatch.setattr(dev_module.os, "cpu_count", lambda: 16)
    available = SimpleNamespace(available=7 * dev_module.TEST_WORKER_MEMORY_BYTES // 2)
    monkeypatch.setattr("psutil.virtual_memory", lambda: available)

    assert dev_module.parallel_pytest_args(["-k", "forward"]) == [
        "-n",
        "3",
        "--dist",
        "worksteal",
        "-k",
        "forward",
    ]


@pytest.mark.parametrize(
    "pytest_args",
    [
        ["tests/dev/test_dev_cli.py"],
        ["tests/dev/test_dev_cli.py::test_run_merges_extra_env_into_subprocess_environment"],
        ["-n", "2"],
        ["-n4"],
        ["--numprocesses=2"],
        ["-p", "no:xdist"],
    ],
)
def test_targeted_or_explicit_test_runs_keep_their_worker_choice(
    dev_module, monkeypatch, pytest_args
) -> None:
    monkeypatch.setenv("PYRITE_TEST_WORKERS", "4")

    assert dev_module.parallel_pytest_args(pytest_args) == pytest_args


@pytest.mark.parametrize(("override", "expected"), [("1", []), ("0", []), ("5", ["-n", "5"])])
def test_test_workers_env_override(dev_module, monkeypatch, override, expected) -> None:
    monkeypatch.setenv("PYRITE_TEST_WORKERS", override)

    assert dev_module.parallel_pytest_args([])[:2] == expected


def test_run_merges_extra_env_into_subprocess_environment(dev_module, monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr(
        dev_module.subprocess,
        "run",
        lambda args, cwd, check, env: captured.update(args=args, env=env),
    )
    monkeypatch.setenv("EXISTING_VAR", "kept")

    dev_module.run("-m", "pytest", extra_env={"NUMBA_DISABLE_JIT": "1"})

    assert captured["env"]["NUMBA_DISABLE_JIT"] == "1"
    assert captured["env"]["EXISTING_VAR"] == "kept"


def test_domain_suites_partition_every_test_module_once(dev_module) -> None:
    all_tests = set((dev_module.ROOT / "tests").rglob("test_*.py"))
    selected = [
        path
        for suite in dev_module.PRIMARY_TEST_SUITE_NAMES
        for path in dev_module.test_files_for_suite(suite)
    ]

    assert set(selected) == all_tests
    assert len(selected) == len(set(selected))


def test_ci_runs_every_primary_suite_once(dev_module) -> None:
    import yaml

    from pyrite.devtools.suite_inventory import ci_matrices

    workflow = yaml.safe_load((dev_module.ROOT / ".github/workflows/ci.yml").read_text())
    for full, environments in ((False, ["default"]), (True, ["default", "py314"])):
        matrices = ci_matrices(full=full)
        matrix = matrices["focused"]
        assert set(matrix["suite"]) == set(dev_module.PRIMARY_TEST_SUITE_NAMES) - {"quantum"}
        assert len(matrix["suite"]) == len(set(matrix["suite"]))
        assert matrix["environment"] == environments
        assert matrices["quantum"]["environment"] == environments
    for job in ("focused", "quantum"):
        assert workflow["jobs"][job]["strategy"]["matrix"] == (
            "${{ fromJSON(needs.changes.outputs." + job + "_matrix) }}"
        )


def test_numba_online_shards_run_every_primary_suite_once(dev_module) -> None:
    import yaml

    from pyrite.devtools.suite_inventory import ci_matrices

    workflow = yaml.safe_load((dev_module.ROOT / ".github/workflows/ci.yml").read_text())
    job = workflow["jobs"]["numba-online"]
    assert job["strategy"]["matrix"] == "${{ fromJSON(needs.changes.outputs.online_matrix) }}"
    from pyrite.devtools.test_suites import online_suite_paths, test_files_for_suite

    rows = ci_matrices()["online"]["include"]
    assert len({row["shard"] for row in rows}) == len(rows)
    for row in rows:
        suites = row["suites"].split()
        assert suites and set(suites) <= set(dev_module.PRIMARY_TEST_SUITE_NAMES)
    for suite in dev_module.PRIMARY_TEST_SUITE_NAMES:
        owned = test_files_for_suite(suite)
        online = [
            path
            for row in rows
            if suite in row["suites"].split()
            for path in online_suite_paths(suite, row["shard"], owned)
        ]
        assert sorted(online) == sorted(owned)
    assert job["env"]["PYRITE_ONLINE_TEST_SHARD"] == "${{ matrix.shard }}"
    runner = next(step for step in job["steps"] if "PYRITE_TEST_DIAGNOSTICS" in step.get("run", ""))
    assert "timeout-minutes" in runner
    assert job["env"]["NUMBA_DISABLE_JIT"] == "1"
    upload = next(step for step in job["steps"] if "upload-artifact" in step.get("uses", ""))
    assert upload["if"] == "always()"
    assert "numba-diagnostics/" in upload["with"]["path"]
    assert any(
        'PYRITE_TEST_DIAGNOSTICS="numba-diagnostics/$suite"' in step.get("run", "")
        for step in job["steps"]
    )


@pytest.mark.parametrize(
    ("shard", "modules"),
    [
        ("runner-cone-split", ("test_cone_split_option.py",)),
        (
            "runner-replay",
            (
                "test_adaptive_cutoffs_cache.py",
                "test_cone_split_recovery.py",
                "test_fiber_adaptive_1503.py",
                "test_reflection_selection_spectrum.py",
                "test_shard_scoring.py",
            ),
        ),
    ],
)
def test_test_suite_passes_only_the_selected_online_modules_to_pytest(
    dev_module, monkeypatch, shard, modules
) -> None:
    calls = []
    monkeypatch.setenv("PYRITE_ONLINE_TEST_SHARD", shard)
    monkeypatch.setenv("PYRITE_TEST_WORKERS", "1")
    monkeypatch.setattr(dev_module, "run", lambda *args: calls.append(args))

    dev_module.main(["test-suite", "transport-runner"])

    expected = [f"tests/montecarlo/runner/{module}" for module in modules]
    assert calls == [("-m", "pytest", *expected)]


def test_grouped_shard_rejects_partial_and_wrong_suite_selections(dev_module) -> None:
    from pyrite.devtools.test_suites import online_suite_paths, test_files_for_suite

    owned = test_files_for_suite("transport-runner")
    partial = [path for path in owned if path.name != "test_shard_scoring.py"]
    for suite, paths in (("transport-runner", partial), ("transport", owned)):
        with pytest.raises(dev_module.AgentToolingError, match="invalid online test shard"):
            online_suite_paths(suite, "runner-replay", paths)


@pytest.mark.parametrize(
    ("base", "expected"),
    [("main", True), ("issue-680", True), ("issue-681-execution", True), ("release", False)],
)
def test_ci_accepts_stacked_issue_pr_bases(dev_module, base, expected) -> None:
    from fnmatch import fnmatchcase

    import yaml

    workflow = yaml.load(
        (dev_module.ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader
    )
    patterns = workflow["on"]["pull_request"]["branches"]
    assert any(fnmatchcase(base, pattern) for pattern in patterns) is expected


def test_formatter_regenerates_and_commits_cli_reference(dev_module) -> None:
    import yaml

    workflow = yaml.safe_load((dev_module.ROOT / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"]["format"]["steps"]
    reference = next(step for step in steps if step.get("name") == "Regenerate CLI reference")
    commit = next(
        step
        for step in steps
        if step.get("name") == "Commit formatting and generated-reference fixes"
    )

    assert reference["run"] == "pixi run --locked -e py314 cli-reference-write"
    assert "'docs/repo-design/cli/cli-reference*.md'" in commit["run"]
    assert "style: apply Ruff formatting and regenerate CLI reference" in commit["run"]


@pytest.mark.parametrize(
    ("path", "owner"),
    [
        ("montecarlo/transport/test_transport_per_electron.py", "transport"),
        ("montecarlo/test_cone_split.py", "transport"),
        ("montecarlo/cascades/test_coupled_radiative_runner.py", "transport-cascades"),
        ("montecarlo/cascades/test_radiative_moments.py", "transport-cascades"),
        ("montecarlo/cascades/test_radiative_moments_cuda.py", "transport-cascades"),
        ("montecarlo/cascades/test_shell_secondary_transport.py", "transport-cascades"),
        ("montecarlo/cascades/test_pair_production.py", "transport-cascades"),
        ("montecarlo/collisions/test_shell_partition.py", "transport-collisions"),
        ("montecarlo/collisions/test_straggling_surface.py", "transport-collisions"),
        ("montecarlo/runner/test_trajectory_capture.py", "transport-runner"),
        ("montecarlo/runner/test_gpu_oom_retry.py", "transport-runner"),
        ("montecarlo/brem/test_brem_events.py", "spectrum-brem"),
        ("montecarlo/brem/test_positron_brems.py", "spectrum-brem"),
        ("montecarlo/spectrum/test_beam_energy_spread_grid.py", "spectrum"),
        ("montecarlo/coherent/test_coherent_emission.py", "spectrum-coherent"),
        ("montecarlo/coherent/test_temporal_profile.py", "spectrum-coherent"),
        ("montecarlo/spectrum/test_transition_radiation.py", "spectrum"),
        ("montecarlo/spectrum/test_optical_finite_screen.py", "spectrum"),
        ("montecarlo/spectrum/test_optical_cuda_parity.py", "spectrum"),
        ("montecarlo/spectrum/test_dtr_history.py", "spectrum"),
        ("montecarlo/spectrum/test_dtr_production.py", "spectrum"),
        ("montecarlo/brem/test_dielectric_suppression.py", "spectrum-brem"),
        ("montecarlo/cascades/test_dielectric_radiative.py", "transport-cascades"),
        ("montecarlo/cascades/test_dielectric_radiative_cuda.py", "transport-cascades"),
        ("montecarlo/cascades/test_dielectric_runner_scorer.py", "transport-cascades"),
        ("montecarlo/collisions/test_dielectric_loss.py", "transport-collisions"),
        ("montecarlo/channeling/test_channeling_handoff.py", "channeling"),
        ("montecarlo/channeling/test_channeling_replay.py", "channeling"),
        ("montecarlo/quantum/test_channeling_emission.py", "quantum"),
        ("montecarlo/quantum/test_channeling_density.py", "quantum"),
        ("montecarlo/quantum/test_channeling_axial.py", "quantum"),
        ("montecarlo/quantum/test_channeling_axial_dissipator.py", "quantum"),
        ("montecarlo/quantum/test_channeling_axial_emission.py", "quantum"),
        ("montecarlo/quantum/test_channeling_states.py", "quantum"),
        ("montecarlo/quantum/test_channeling_vortex.py", "quantum"),
        ("montecarlo/channeling/test_channeling_bloch.py", "quantum"),
        ("montecarlo/channeling/test_channeling_entry.py", "channeling"),
        ("materials/test_channeling_profile.py", "channeling"),
        ("energy-grid/test_coherent_line_grid.py", "energy-grid"),
        ("materials/test_crystallography.py", "materials"),
        ("xsgen/test_sbethe.py", "xsgen"),
        ("checkpoint/test_io.py", "core"),
        ("energy-grid/test_cli.py", "cli"),
        ("remote/test_remote_command_run.py", "cli"),
        ("remote/test_remote_command_sync.py", "cli"),
        ("montecarlo/test_output_noise.py", "cli"),
        ("materials/test_validation_background.py", "apps"),
        ("montecarlo/test_exports.py", "packaging"),
    ],
)
def test_domain_suite_ownership(dev_module, path, owner) -> None:
    assert dev_module.ROOT / "tests" / path in dev_module.test_files_for_suite(owner)


def test_remote_command_modules_belong_to_cli(dev_module) -> None:
    paths = sorted((dev_module.ROOT / "tests/remote").glob("test_remote_command_*.py"))
    assert paths
    for path in paths:
        assert dev_module.test_suite_owner(path.relative_to(dev_module.ROOT / "tests")) == "cli"


def test_new_modules_join_their_domain_or_core(dev_module, tmp_path) -> None:
    for relative in ("montecarlo/transport/test_new_transport.py", "test_new_shared.py"):
        path = tmp_path / "tests" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    assert dev_module.test_files_for_suite("transport", tmp_path) == [
        tmp_path / "tests/montecarlo/transport/test_new_transport.py"
    ]
    assert dev_module.test_files_for_suite("core", tmp_path) == [
        tmp_path / "tests/test_new_shared.py"
    ]


def test_directory_suites_name_primary_suites(dev_module) -> None:
    owners = list(dev_module.TEST_SUITE_DIRECTORIES.values())

    assert set(owners) <= set(dev_module.PRIMARY_TEST_SUITE_NAMES)
    assert len(owners) == len(set(owners))


def test_every_primary_suite_has_an_owner_rule(dev_module) -> None:
    owners = {*dev_module.TEST_SUITE_PATTERNS, *dev_module.TEST_SUITE_DIRECTORIES.values()}

    assert owners == set(dev_module.PRIMARY_TEST_SUITE_NAMES) - {"core"}


def test_montecarlo_root_holds_only_listed_exceptions(dev_module) -> None:
    """Monte Carlo modules live in suite directories; the root is for exceptions."""
    root = dev_module.ROOT / "tests" / "montecarlo"
    unlisted = [
        path.name
        for path in root.glob("test_*.py")
        if not any(
            fnmatch.fnmatchcase(f"montecarlo/{path.name}", pattern)
            for patterns in dev_module.TEST_SUITE_PATTERNS.values()
            for pattern in patterns
        )
    ]

    assert unlisted == []


@pytest.mark.parametrize("directory", sorted(dev_cli.TEST_SUITE_DIRECTORIES))
def test_new_module_in_suite_directory_routes_without_edits(
    dev_module, tmp_path, directory
) -> None:
    path = tmp_path / "tests" / directory / "test_brand_new_unlisted.py"
    path.parent.mkdir(parents=True)
    path.touch()

    owner = dev_module.TEST_SUITE_DIRECTORIES[directory]
    assert dev_module.test_files_for_suite(owner, tmp_path) == [path]


def test_empty_suite_never_falls_back_to_all_tests(dev_module, monkeypatch) -> None:
    monkeypatch.setattr(dev_module, "test_files_for_suite", lambda name: [])
    calls = []
    monkeypatch.setattr(dev_module, "_run_pytest", lambda *args: calls.append(args))

    with pytest.raises(dev_module.AgentToolingError, match="contains no test modules"):
        dev_module.cmd_test_suite(Namespace(suite="transport"))

    assert calls == []


def test_test_suite_forwards_stable_paths_and_pytest_arguments(dev_module, monkeypatch) -> None:
    calls = []
    monkeypatch.setenv("PYRITE_TEST_WORKERS", "1")
    monkeypatch.setattr(dev_module, "run", lambda *args: calls.append(args))

    args = dev_module.build_parser().parse_args(["test-suite", "integration", "-k", "export"])
    args.func(args)

    assert calls == [
        (
            "-m",
            "pytest",
            "-k",
            "export",
            *[f"tests/{name}" for name in dev_module.INTEGRATION_TESTS],
        )
    ]


@pytest.mark.parametrize("suite", dev_cli.TEST_SUITE_NAMES)
def test_test_suite_uses_memory_bounded_workers(dev_module, monkeypatch, suite) -> None:
    calls = []
    monkeypatch.setenv("PYRITE_TEST_WORKERS", "3")
    for name in dev_module.BLAS_THREAD_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(dev_module, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    dev_module.cmd_test_suite(Namespace(suite=suite, pytest_args=[]))

    paths = [
        str(path.relative_to(dev_module.ROOT)) for path in dev_module.test_files_for_suite(suite)
    ]
    blas = dict.fromkeys(dev_module.BLAS_THREAD_VARS, "1")
    marker = dev_module.SUITE_MARKERS.get(suite)
    marks = ("-m", marker) if marker else ()
    assert calls == [
        (("-m", "pytest", "-n", "3", "--dist", "worksteal", *marks, *paths), {"extra_env": blas})
    ]


def test_identity_pin_suite_owns_every_identity_pin_module(dev_module) -> None:
    """A module requesting the ``identity_pin`` fixture must be in the suite (#1316)."""
    import re

    tests_dir = dev_module.ROOT / "tests"
    users = {
        path.relative_to(tests_dir).as_posix()
        for path in tests_dir.rglob("test_*.py")
        if any(
            re.search(r"\bidentity_pin\b", params)
            for params in re.findall(r"def test_\w+\(([^)]*)\)", path.read_text(encoding="utf-8"))
        )
    }
    assert users == set(dev_module.IDENTITY_PIN_TESTS)


def test_identity_pin_suite_selects_pins_and_forwards_update(dev_module, monkeypatch) -> None:
    calls = []
    monkeypatch.setenv("PYRITE_TEST_WORKERS", "1")
    monkeypatch.setattr(dev_module, "run", lambda *args: calls.append(args))

    args = dev_module.build_parser().parse_args(["test-suite", "identity-pins", "--update-pins"])
    args.func(args)

    paths = [f"tests/{name}" for name in dev_module.IDENTITY_PIN_TESTS]
    assert calls == [("-m", "pytest", "-m", "identity_pin", "--update-pins", *paths)]


@pytest.mark.parametrize("pytest_args", [["-n", "2"], ["-p", "no:xdist"]])
def test_test_suite_respects_explicit_worker_choice(dev_module, monkeypatch, pytest_args) -> None:
    calls = []
    monkeypatch.setenv("PYRITE_TEST_WORKERS", "3")
    for name in dev_module.BLAS_THREAD_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(dev_module, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    dev_module.cmd_test_suite(Namespace(suite="integration", pytest_args=pytest_args))

    paths = [f"tests/{name}" for name in dev_module.INTEGRATION_TESTS]
    # An explicit ``-n 2`` is still parallel and gets the cap; no xdist gets none.
    kwargs = (
        {"extra_env": dict.fromkeys(dev_module.BLAS_THREAD_VARS, "1")}
        if "-n" in pytest_args
        else {}
    )
    assert calls == [(("-m", "pytest", *pytest_args, *paths), kwargs)]


@pytest.mark.parametrize(
    ("pytest_args", "workers"),
    [
        ((), 1),
        (("-n", "4"), 4),
        (("-n4",), 4),
        (("--numprocesses=3",), 3),
        (("-n", "auto"), 16),
        (("-p", "no:xdist"), 1),
        (("tests/dev/test_dev_cli.py",), 1),
    ],
)
def test_xdist_worker_count_from_pytest_args(dev_module, monkeypatch, pytest_args, workers):
    monkeypatch.setattr(dev_module.os, "cpu_count", lambda: 16)

    assert dev_module._xdist_workers(pytest_args) == workers


def test_blas_thread_cap_only_for_parallel_runs(dev_module, monkeypatch) -> None:
    for name in dev_module.BLAS_THREAD_VARS:
        monkeypatch.delenv(name, raising=False)

    assert dev_module.blas_thread_env(("-n", "1")) == {}
    assert dev_module.blas_thread_env(("tests/dev/test_dev_cli.py",)) == {}
    assert dev_module.blas_thread_env(("-n", "2")) == dict.fromkeys(
        dev_module.BLAS_THREAD_VARS, "1"
    )


def test_blas_thread_cap_respects_caller_environment(dev_module, monkeypatch) -> None:
    for name in dev_module.BLAS_THREAD_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")

    env = dev_module.blas_thread_env(("-n", "3"))

    assert "OPENBLAS_NUM_THREADS" not in env
    assert env == {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


@pytest.mark.parametrize("argv", [["verify"], ["verify", "--skip-tests"]])
def test_verify_checks_without_separate_notebook_regeneration(
    dev_module, monkeypatch, argv
) -> None:
    calls = []
    for name in (
        "cmd_imports",
        "cmd_docs",
        "cmd_lint",
        "cmd_typecheck",
        "cmd_check_lines",
        "cmd_complexity",
        "cmd_api",
    ):
        monkeypatch.setattr(dev_module, name, lambda _args, name=name: calls.append(name))
    monkeypatch.setattr(dev_module, "run", lambda *args: calls.append(args))
    monkeypatch.setattr(dev_module, "cmd_test", lambda _args: pytest.fail("tests ran"))

    dev_module.main(argv)

    assert calls == [
        "cmd_typecheck",
        "cmd_lint",
        ("-m", "ruff", "format", "--check", "."),
        "cmd_check_lines",
        "cmd_complexity",
        "cmd_api",
        "cmd_docs",
        "cmd_imports",
    ]
    # The compatibility command and the Pixi graph must enforce the same gates.
    pixi = tomllib.loads((dev_module.ROOT / "pyproject.toml").read_text())["tool"]["pixi"]
    tasks = {**pixi["feature"]["lint"]["tasks"], **pixi["feature"]["docs"]["tasks"]}
    commands = {
        "cmd_typecheck": "python -m ty check --exit-zero-on-warning",
        "cmd_lint": "python -m ruff check .",
        ("-m", "ruff", "format", "--check", "."): "python -m ruff format --check .",
        "cmd_check_lines": "pyrite-dev check-lines",
        "cmd_complexity": "pyrite-dev complexity --check",
        "cmd_api": "pyrite-dev api check",
        "cmd_docs": "pyrite-dev docs",
        "cmd_imports": "lint-imports --no-cache",
    }
    full = tasks["verify"]["depends-on"]
    quick = tasks["verify-quick"]["depends-on"]
    assert [tasks[name]["cmd"] for name in full] == [commands[call] for call in calls]
    assert quick == [name for name in full if name != "docs"]
    for name in (*full, "verify", "verify-quick"):
        assert not {"inputs", "outputs"} & tasks[name].keys()


def test_pixi_task_feature_scopes(dev_module) -> None:
    pixi = tomllib.loads((dev_module.ROOT / "pyproject.toml").read_text())["tool"]["pixi"]
    features = pixi["feature"]
    for name, environment in pixi["environments"].items():
        active = set(environment["features"])
        tasks = {} if environment.get("no-default-feature") else dict(pixi["tasks"])
        for feature in active:
            additions = features.get(feature, {}).get("tasks", {})
            assert not tasks.keys() & additions.keys(), name
            tasks.update(additions)
        assert ("test" in tasks) == ("test" in active), name
        assert ("verify" in tasks) == ("lint" in active), name
        assert ("docs" in tasks) == ("docs" in active), name
        if name.startswith("runtime-"):
            assert set(tasks) == {"fetch-tables", "quickstart"}, name
        for task in tasks.values():
            assert set(task.get("depends-on", ())) <= tasks.keys(), name
    assert features["test"]["tasks"]["test-cpu"]["env"] == {"PYRITE_MC_BACKEND": "cpu"}
    assert "env" not in features["test"]["tasks"]["test-suite"]
    assert "env" not in features["test"]["tasks"]["test"]


@pytest.mark.parametrize("imports", [False, True])
def test_api_check_dispatches_import_mode(dev_module, monkeypatch, capsys, imports) -> None:
    from pyrite.devtools import api_surface

    calls = []
    monkeypatch.setattr(
        api_surface, "check", lambda root, **kwargs: calls.append((root, kwargs)) or []
    )
    dev_module.main(["api", "check", *(["--imports"] if imports else [])])
    assert calls == [(dev_module.ROOT, {"imports": imports})]
    captured = capsys.readouterr()
    assert captured.out == "API root namespace inventory OK\n"
    assert captured.err == ""


def test_api_check_reports_violations_on_stderr(dev_module, monkeypatch, capsys) -> None:
    from pyrite.devtools import api_surface

    monkeypatch.setattr(api_surface, "check", lambda *args, **kwargs: ["Beam: missing target"])
    with pytest.raises(SystemExit, match="1"):
        dev_module.main(["api", "check"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "api: Beam: missing target\n"


@pytest.mark.parametrize("args", [["-k", "example"], ["--slow"], ["--numba"], ["tests"]])
def test_verify_rejects_pytest_arguments(dev_module, monkeypatch, args) -> None:
    monkeypatch.setattr(dev_module, "cmd_verify", lambda _args: pytest.fail("verify ran"))

    with pytest.raises(SystemExit, match="2"):
        dev_module.main(["verify", *args])


def test_verify_help_explains_checks_without_running_them(dev_module, monkeypatch, capsys) -> None:
    monkeypatch.setattr(dev_module, "cmd_verify", lambda _args: pytest.fail("verify ran"))

    with pytest.raises(SystemExit, match="0"):
        dev_module.main(["verify", "--help"])

    output = capsys.readouterr().out
    assert "no tests run" in output
    assert "Check types, lint, formatting" in output
    assert "Regenerate" not in output
    assert "--skip-tests" not in output


@pytest.mark.parametrize(
    ("relative_path", "source", "limit"),
    [
        ("oversized.py", "# line\n" * 1_251, 1_250),
        ("apps/oversized.py", "app = marimo.App()\n" + "# cell\n" * 4_000, 4_000),
    ],
)
def test_check_lines_reports_oversized_source_path(
    dev_module, monkeypatch, tmp_path, relative_path, source, limit
) -> None:
    package = tmp_path / "src/pyrite"
    path = package / relative_path
    path.parent.mkdir(parents=True)
    path.write_text(source)
    monkeypatch.setattr(dev_module, "ROOT", tmp_path)

    with pytest.raises(dev_module.AgentToolingError, match=r"oversized\.py") as error:
        dev_module.main(["check-lines"])
    assert f": {limit + 1} (limit {limit})" in str(error.value)


def test_source_line_budget_accepts_limit_and_ignores_non_python(tmp_path) -> None:
    from pyrite.devtools.source_checks import oversized_source_modules

    (tmp_path / "at_limit.py").write_text("# line\n" * 1_250)
    (tmp_path / "large.txt").write_text("text\n" * 2_000)

    assert oversized_source_modules(tmp_path) == {}


def test_source_line_budget_distinguishes_notebooks_from_helpers(tmp_path) -> None:
    from pathlib import Path

    from pyrite.devtools.source_checks import NOTEBOOK_LINE_LIMIT, oversized_source_modules

    apps = tmp_path / "apps"
    apps.mkdir()
    notebook = "import marimo\napp = marimo.App()\n"
    at_limit = apps / "notebook.py"
    at_limit.write_text(notebook + "# cell\n" * (NOTEBOOK_LINE_LIMIT - 2))
    (apps / "too_large.py").write_text(notebook + "# cell\n" * (NOTEBOOK_LINE_LIMIT - 1))
    (apps / "helper.py").write_text("import marimo\n" + "# helper\n" * 1_250)
    (tmp_path / "engine.py").write_text(notebook + "# source\n" * 1_249)

    assert oversized_source_modules(tmp_path) == {
        Path("apps/helper.py"): 1_251,
        Path("apps/too_large.py"): NOTEBOOK_LINE_LIMIT + 1,
        Path("engine.py"): 1_251,
    }


def test_smoke_forwards_material_and_output_directory(dev_module, monkeypatch) -> None:
    from pyrite.devtools import smoke

    calls = []
    monkeypatch.setattr(smoke, "main", lambda args: calls.append(args) or 0)

    args = dev_module.build_parser().parse_args(
        ["smoke", "--material", "hopg", "--output-dir", "/tmp/pyrite-smoke"]
    )
    args.func(args)

    assert calls == [["--material", "hopg", "--output-dir", "/tmp/pyrite-smoke"]]


def test_package_smoke_uses_importable_devtool(dev_module, monkeypatch) -> None:
    from pyrite.devtools import package_smoke

    calls = []
    monkeypatch.setattr(package_smoke, "main", lambda: calls.append(True))

    dev_module.cmd_package_smoke(Namespace())

    assert calls == [True]


def test_repo_map_groups_present_vendor_directories_as_agent_tooling(dev_module, capsys) -> None:
    dev_module.cmd_repo_map(Namespace())

    output = capsys.readouterr().out
    assert (
        "Agent tooling:\n  .agents/\n  .claude/\n  .agents/records/\n\nCanonical commands:"
        in output
    )


def test_repo_map_write_and_check_delegate_to_importable_generator(dev_module, monkeypatch) -> None:
    from pyrite.devtools import repo_map

    calls = []
    monkeypatch.setattr(
        repo_map,
        "write_or_check",
        lambda *, root, check: calls.append((root, check)) or True,
    )

    dev_module.cmd_repo_map(Namespace(write=True, check=False))
    dev_module.cmd_repo_map(Namespace(write=False, check=True))

    assert calls == [(dev_module.ROOT, False), (dev_module.ROOT, True)]


def test_repo_map_json_is_machine_readable(dev_module, monkeypatch, capsys) -> None:
    import json

    from pyrite.devtools import repo_map

    report = {"schema": "pyrite.package-dependencies.v1", "summary": {"package_count": 2}}
    monkeypatch.setattr(repo_map, "dependency_report", lambda _: report)
    args = dev_module.build_parser().parse_args(["repo-map", "--json"])
    args.func(args)

    assert json.loads(capsys.readouterr().out) == report
    with pytest.raises(SystemExit):
        dev_module.build_parser().parse_args(["repo-map", "--json", "--check"])


def test_repo_map_check_reports_stale_document(dev_module, monkeypatch, capsys) -> None:
    from pyrite.devtools import repo_map

    monkeypatch.setattr(repo_map, "write_or_check", lambda **_: False)

    with pytest.raises(SystemExit, match="1"):
        dev_module.cmd_repo_map(Namespace(write=False, check=True))

    assert "pyrite-dev repo-map --write" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "module_name", "target_name"),
    [
        ("cmd_cli_reference", "cli_reference", "cli-reference.md"),
        ("cmd_cli_deprecations", "cli_deprecations", "cli-deprecations.md"),
    ],
)
def test_cli_doc_commands_use_canonical_targets(
    dev_module, monkeypatch, command: str, module_name: str, target_name: str
) -> None:
    module = __import__(f"pyrite.devtools.{module_name}", fromlist=["main"])
    calls = []
    monkeypatch.setattr(module, "main", lambda args: calls.append(args) or 0)

    getattr(dev_module, command)(Namespace(check=True))

    assert calls == [
        [
            "--check",
            str(dev_module.ROOT / "docs" / "repo-design" / "cli" / target_name),
        ]
    ]


@pytest.mark.parametrize("command", ["cli-reference", "cli-deprecations"])
def test_cli_doc_parsers_accept_explicit_write_mode(dev_module, command: str) -> None:
    args = dev_module.build_parser().parse_args([command, "--write"])

    assert args.write is True
    assert args.check is False


def _fake_checkout(path):
    (path / "src" / "pyrite").mkdir(parents=True)
    (path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    return path


def test_repo_root_follows_the_invoking_worktree_not_pyrite_home(monkeypatch, tmp_path) -> None:
    from pyrite.devtools import repo_root

    main = _fake_checkout(tmp_path / "main")
    worktree = _fake_checkout(main / ".worktrees" / "issue-1-task")
    (worktree / "tests").mkdir()
    monkeypatch.setenv("PYRITE_HOME", str(main))
    monkeypatch.chdir(worktree / "tests")

    assert repo_root() == worktree.resolve()


def test_repo_root_outside_a_checkout_uses_this_source_tree(tmp_path) -> None:
    from pathlib import Path

    from pyrite.devtools import repo_root

    assert repo_root(tmp_path) == Path(dev_cli.__file__).resolve().parents[3]


def test_dev_cli_root_is_the_checkout_holding_its_tests() -> None:
    from pathlib import Path

    assert dev_cli.ROOT == Path(__file__).resolve().parents[2]
