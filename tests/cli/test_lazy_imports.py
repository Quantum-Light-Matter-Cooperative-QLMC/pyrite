"""CLI import boundaries in fresh interpreters, not pytest's module cache."""

import json
import os
import subprocess
import sys

import pytest

_PROBE = """
import json
import sys
from pyrite.cli import main

try:
    main(sys.argv[1:])
except SystemExit as exc:
    if exc.code not in (0, None):
        raise
print(json.dumps(sorted(sys.modules)), file=sys.stderr)
"""


def _probe(*args):
    env = os.environ.copy()
    # Test the ordinary installed CLI, not the global all-imports experiment.
    env.pop("PYTHON_LAZY_IMPORTS", None)
    flags = ["-X", "lazy_imports=normal"] if sys.version_info >= (3, 15) else []
    proc = subprocess.run(
        [sys.executable, *flags, "-c", _PROBE, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert proc.stdout.strip()
    return set(json.loads(proc.stderr.splitlines()[-1]))


def _assert_unloaded(modules, forbidden):
    loaded = {
        name
        for name in modules
        if any(name == root or name.startswith(root + ".") for root in forbidden)
    }
    assert not loaded, sorted(loaded)


@pytest.mark.parametrize("args", [("--help",), ("--version",)])
def test_root_cli_does_not_load_physics(args):
    _assert_unloaded(_probe(*args), ("numpy", "scipy", "numba", "cupy", "h5py"))


@pytest.mark.parametrize("args", [("profile", "--help"), ("profile", "list")])
def test_profile_metadata_does_not_load_human_renderer(args):
    _assert_unloaded(_probe(*args), ("pyrite.cli.commands._profile_show",))


@pytest.mark.skipif(sys.version_info < (3, 15), reason="PEP 810 needs CPython 3.15")
@pytest.mark.parametrize(
    ("args", "forbidden"),
    [
        (("run", "--help"), ("pyrite.runs.scan", "pyrite.remote.lifecycle", "h5py")),
        (
            ("profile", "--help"),
            ("pyrite.campaign.observation", "pyrite.cli.commands._profile_show"),
        ),
        (("profile", "list"), ("pyrite.campaign.observation", "pyrite.cli.commands._profile_show")),
        (("remote", "--help"), ("pyrite.remote.lifecycle", "pyrite.validation._zhai")),
        (("remote", "job", "--help"), ("pyrite.remote.lifecycle", "pyrite.validation._zhai")),
    ],
)
def test_python315_help_and_list_defer_implementation(args, forbidden):
    _assert_unloaded(_probe(*args), forbidden)


def test_material_catalog_works_with_selective_imports():
    # Global lazy_imports=all previously failed in Gemmi's extension exports.
    # Exercise the real catalog, including crystal construction, in normal mode.
    _assert_unloaded(_probe("material", "list"), ("pyrite.materials.authoring",))


def test_remote_facade_resolves_original_objects():
    from pyrite import remote
    from pyrite.remote import client, config, lifecycle, scripts, state, transport, viewer

    assert remote.RemoteTarget is config.RemoteTarget
    assert remote.submit is client.submit
    assert remote.pull is lifecycle.pull
    assert remote._queue_script is scripts._queue_script
    assert remote._job_state is state._job_state
    assert remote._ssh_capture is transport._ssh_capture
    assert remote.attach is viewer.attach


@pytest.mark.parametrize(
    "args",
    [("profile", "--help"), ("profile", "list"), ("beam", "list"), ("detector", "list")],
)
def test_catalog_metadata_avoids_scientific_models(args):
    _assert_unloaded(
        _probe(*args),
        (
            "pyrite._numerics",
            "pyrite._config_presets",
            "pyrite.catalog_edit",
            "pyrite.campaign.observation",
            "pyrite.campaign.profile_summary",
            "pyrite.detectors.editing",
            "numpy",
            "scipy",
            "numba",
            "sqlalchemy",
            "gemmi",
        ),
    )


def test_numerics_vocabulary_matches_typed_model():
    from dataclasses import fields

    from pyrite import _config_presets, _numerics, _numerics_vocabulary, _preset_vocabulary

    assert _numerics_vocabulary.PHYSICS_FIELDS == tuple(f.name for f in fields(_numerics.Physics))
    assert _numerics.PHYSICS_KEYS is _numerics_vocabulary.PHYSICS_KEYS
    assert _numerics.TRANSPORT_KEYS is _numerics_vocabulary.TRANSPORT_KEYS
    assert _config_presets.KINDS is _preset_vocabulary.KINDS
    assert _config_presets.PresetKind is _preset_vocabulary.PresetKind


@pytest.mark.parametrize(
    "args",
    [("remote", "--help"), ("remote", "job", "--help"), ("remote", "trajectories", "--help")],
)
def test_remote_help_does_not_initialize_subsystem(args):
    _assert_unloaded(
        _probe(*args),
        ("pyrite.remote", "pyrite.validation._zhai", "numpy", "h5py", "scipy", "numba"),
    )
