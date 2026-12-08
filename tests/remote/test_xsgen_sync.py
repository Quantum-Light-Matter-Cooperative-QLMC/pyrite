"""Remote sync of xsgen tables: inventory, skip-if-present, tamper, preflight."""

import hashlib
import tarfile

import pytest

from pyrite.remote import _queue_scripts, config, transport

KEY_A = "a" * 64
KEY_B = "b" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tables(tmp_path, keys=(KEY_A, KEY_B)):
    root = tmp_path / "tables"
    root.mkdir()
    found = {}
    for key in keys:
        (root / f"{key}.npz").write_bytes(b"payload-" + key.encode())
        (root / f"{key}.json").write_bytes(b'{"key": "' + key.encode() + b'"}')
        found[f"{key}.npz"] = root / f"{key}.npz"
        found[f"{key}.json"] = root / f"{key}.json"
    return found


def _digests(found):
    return {name: _sha(path.read_bytes()) for name, path in found.items()}


def test_inventory_parsing_keeps_only_table_names_and_fails_closed():
    out = f"{'c' * 64}  ./{KEY_A}.npz\n{'d' * 64}  ./notes.txt\n\n{'e' * 64} *./{KEY_A}.json\n"
    assert transport._parse_xsgen_inventory(out) == {
        f"{KEY_A}.npz": "c" * 64,
        f"{KEY_A}.json": "e" * 64,
    }
    with pytest.raises(SystemExit, match="invalid remote xsgen table inventory"):
        transport._parse_xsgen_inventory("garbage\n")


def test_one_round_trip_carries_both_inventories(monkeypatch):
    monkeypatch.setattr(config, "REMOTE_DIR", "/remote")
    digest = "9" * 64
    artifact = f"{digest}  /remote/src/pyrite/data/catalog/energy-grid-artifacts/99/{digest}.json\n"
    commands = []

    def capture(command):
        commands.append(command)
        return artifact + transport._XSGEN_SECTION_MARK + f"\n{'c' * 64}  ./{KEY_A}.npz\n"

    monkeypatch.setattr(transport, "_ssh_capture", capture)

    artifacts, tables, datasets, sdbase, rsync = transport._remote_inventories(
        artifacts=True, tables=True
    )

    assert len(commands) == 1
    assert "energy-grid-artifacts" in commands[0] and "/remote/xsgen/tables" in commands[0]
    assert ".local/share}/pyrite/xsgen/tables" in commands[0]  # legacy migration
    assert artifacts == frozenset({digest})
    assert tables == {f"{KEY_A}.npz": "c" * 64}
    assert datasets == {} and sdbase == {} and rsync is False


def test_missing_section_marker_fails_closed(monkeypatch):
    monkeypatch.setattr(transport, "_ssh_capture", lambda command: "")
    with pytest.raises(SystemExit, match="invalid remote xsgen table inventory"):
        transport._remote_inventories(artifacts=False, tables=True)


def test_missing_remote_pixi_fails_before_transfer(monkeypatch):
    commands = []

    def capture(command):
        commands.append(command)
        return transport._PIXI_MISSING_MARK + "\n"

    monkeypatch.setattr(transport, "_ssh_capture", capture)
    with pytest.raises(SystemExit, match="pixi not found on remote-host at pixi"):
        transport._remote_inventories(artifacts=False, tables=True)
    assert len(commands) == 1 and commands[0].startswith('command -v "pixi" ')


def test_ships_only_missing_or_differing_pairs_payload_first(tmp_path):
    local = _tables(tmp_path)
    digests = _digests(local)
    remote = {  # A is intact, B's payload is truncated and its manifest absent
        f"{KEY_A}.npz": digests[f"{KEY_A}.npz"],
        f"{KEY_A}.json": digests[f"{KEY_A}.json"],
        f"{KEY_B}.npz": "0" * 64,
    }

    shipped = transport._xsgen_to_ship(local, digests, remote)

    assert [arc for arc, _ in shipped] == [
        f"xsgen/tables/{KEY_B}.npz",
        f"xsgen/tables/{KEY_B}.json",
    ]


def test_second_sync_transfers_no_table_bytes(tmp_path):
    local = _tables(tmp_path)
    digests = _digests(local)
    assert transport._xsgen_to_ship(local, digests, dict(digests)) == []


def test_tampered_remote_file_is_replaced(tmp_path):
    local = _tables(tmp_path)
    digests = _digests(local)
    remote = dict(digests)
    remote[f"{KEY_A}.json"] = _sha(b"edited on the box")

    shipped = transport._xsgen_to_ship(local, digests, remote)

    assert [arc for arc, _ in shipped] == [
        f"xsgen/tables/{KEY_A}.npz",
        f"xsgen/tables/{KEY_A}.json",
    ]


def test_tables_digest_is_order_free_and_content_sensitive(tmp_path):
    digests = _digests(_tables(tmp_path))
    reordered = dict(reversed(list(digests.items())))
    assert transport._xsgen_tables_digest(digests) == transport._xsgen_tables_digest(reordered)
    changed = {**digests, f"{KEY_A}.npz": "0" * 64}
    assert transport._xsgen_tables_digest(changed) != transport._xsgen_tables_digest(digests)


def test_stamp_renders_tables_digest_only_when_present():
    base = transport.SyncStamp("d" * 64, "rev", False, "t", "s")
    assert "code_tables_digest" not in base.render()
    with_tables = transport.SyncStamp("d" * 64, "rev", False, "t", "s", "f" * 64)
    assert with_tables.render().endswith(f"code_tables_digest: {'f' * 64}\n")


def _sync(
    tmp_path,
    monkeypatch,
    local,
    remote,
    datasets=None,
    remote_datasets=None,
    sdbase=None,
    remote_sdbase=None,
):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src" / "m.py").write_text("X = 1\n")
    monkeypatch.setattr(config, "LOCAL_ROOT", root)
    monkeypatch.setattr(config, "SYNC_PATHS", ["src"])
    monkeypatch.setattr(config, "REMOTE_DIR", "/remote")
    monkeypatch.setattr(transport, "_local_xsgen_tables", lambda: local)
    monkeypatch.setattr(transport, "_local_datasets", lambda: datasets or {})
    monkeypatch.setattr(transport, "_local_sdbase", lambda: sdbase or {})
    captured = []

    def capture(command):
        if "squeue" in command:
            return ""
        captured.append(command)
        body = "".join(f"{d}  ./{n}\n" for n, d in remote.items())
        out = transport._XSGEN_SECTION_MARK + "\n" + body
        if transport._DATASET_SECTION_MARK in command:
            out += transport._DATASET_SECTION_MARK + "\n"
            out += "".join(f"{d}  {n}\n" for n, d in (remote_datasets or {}).items())
        if transport._SDBASE_SECTION_MARK in command:
            out += transport._SDBASE_SECTION_MARK + "\n"
            out += "".join(f"{d}  {n}\n" for n, d in (remote_sdbase or {}).items())
        return out

    monkeypatch.setattr(transport, "_ssh_capture", capture)
    archived, commands = [], []
    contents = {}

    def fake_run(argv, **kwargs):
        commands.append(argv)
        if argv[0] == "scp":
            with tarfile.open(argv[1], "r:gz") as bundle:
                archived.extend(bundle.getnames())
                for member in bundle.getmembers():
                    if member.name.startswith(("datasets/", "xsgen/")):
                        contents[member.name] = bundle.extractfile(member).read()

    monkeypatch.setattr(transport, "_run", fake_run)
    transport.sync_code()
    _sync.contents = contents
    return archived, commands, captured


def test_sync_ships_missing_tables_once_and_stamps_the_inventory(tmp_path, monkeypatch):
    local = _tables(tmp_path)
    digests = _digests(local)

    archived, commands, captured = _sync(tmp_path, monkeypatch, local, {})
    assert sorted(n for n in archived if n.startswith("xsgen/")) == sorted(
        f"xsgen/tables/{name}" for name in local
    )
    assert len(captured) == 1
    stamp = f"code_tables_digest: {transport._xsgen_tables_digest(digests)}"
    assert stamp in commands[-1][3]

    archived, _, captured = _sync(tmp_path, monkeypatch, local, digests)
    assert not [n for n in archived if n.startswith("xsgen/")]
    assert len(captured) == 1


def test_sync_replaces_a_stub_payload_with_an_unchanged_manifest(tmp_path, monkeypatch):
    local = _tables(tmp_path)
    remote = _digests(local)
    remote[f"{KEY_A}.npz"] = _sha(b"five-angle stub")

    archived, _, captured = _sync(tmp_path, monkeypatch, local, remote)

    assert sorted(n for n in archived if n.startswith("xsgen/")) == [
        f"xsgen/tables/{KEY_A}.json",
        f"xsgen/tables/{KEY_A}.npz",
    ]
    assert _sync.contents[f"xsgen/tables/{KEY_A}.npz"] == local[f"{KEY_A}.npz"].read_bytes()
    assert "/remote/xsgen/tables" in captured[0]


def test_remote_runtime_resolves_the_inventoried_tier_over_ambient_workspace(tmp_path, monkeypatch):
    import shlex

    from pyrite.console import config as console_config
    from pyrite.xsgen.store import packaged_table_dir, search_dirs, user_table_dir

    ambient = tmp_path / "ambient-workspace"
    console_config.set_stored("workspace.root", str(ambient))
    monkeypatch.setenv("PYRITE_HOME", str(ambient))
    monkeypatch.setenv("PYRITE_DATA_DIR", str(tmp_path / "local-data"))
    assert user_table_dir() == tmp_path / "local-data/xsgen/tables"
    synced = tmp_path / "synced checkout"
    monkeypatch.setattr(config, "REMOTE_DIR", str(synced))
    for assignment in shlex.split(config.remote_runtime_env()):
        name, value = assignment.split("=", 1)
        monkeypatch.setenv(name, value)

    assert search_dirs() == (synced / "xsgen/tables", packaged_table_dir())
    assert str(synced / "xsgen/tables") in transport._xsgen_inventory_command()


def test_sync_refuses_when_a_pinned_table_is_missing_locally(monkeypatch):
    from pyrite.xsgen import verify

    monkeypatch.setattr(
        verify,
        "pinned_tables",
        lambda codes=verify.CODES: [("elsepa", "Z=29", "f" * 64, "0" * 64)],
    )
    monkeypatch.setattr("pyrite.xsgen.verify.resolve", lambda key: None)

    with pytest.raises(SystemExit, match=r"pyrite tables fetch elsepa --archive PATH"):
        transport._real_local_xsgen_tables()


def test_local_tables_skip_packaged_tier_and_unpaired_files(tmp_path, monkeypatch):
    from pyrite.xsgen import store, verify

    user = tmp_path / "user"
    user.mkdir()
    (user / f"{KEY_A}.npz").write_bytes(b"x")
    (user / f"{KEY_A}.json").write_bytes(b"{}")
    (user / f"{KEY_B}.json").write_bytes(b"{}")  # no payload
    packaged = tmp_path / "packaged"
    packaged.mkdir()
    (packaged / f"{'c' * 64}.npz").write_bytes(b"x")
    (packaged / f"{'c' * 64}.json").write_bytes(b"{}")
    monkeypatch.setattr(verify, "pinned_tables", lambda codes=verify.CODES: [])
    monkeypatch.setattr(store, "search_dirs", lambda: (user, packaged))
    monkeypatch.setattr(store, "packaged_table_dir", lambda: packaged)

    found = transport._real_local_xsgen_tables()

    assert sorted(found) == [f"{KEY_A}.json", f"{KEY_A}.npz"]


def test_job_script_preflights_tables_and_fails_fast_before_the_sweep():
    block = _queue_scripts._tables_preflight_block()
    assert "pyrite tables verify --require elsepa,sbethe-tables,eedl,eadl,epdl,sbethe" in block
    assert 'echo "FAILED (tables)' in block
    assert "exit 1" in block
    assert "PYRITE_HOME=" in block


@pytest.mark.parametrize("chunked", [False, True])
def test_generated_script_stops_in_preflight_before_any_transport(monkeypatch, tmp_path, chunked):
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash unavailable")
    jobdir = tmp_path / "jobs" / "j"
    jobdir.mkdir(parents=True)
    ran = tmp_path / "ran"
    fake_pixi = tmp_path / "pixi"
    fake_pixi.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = install ]; then exit 0; fi\n'
        'case "$*" in *"pyrite._device_launch"*) exit 0 ;; esac\n'
        'case "$*" in *"tables verify"*) echo "missing: elsepa Z=6"; exit 1 ;; esac\n'
        f'echo transport >> "{ran.as_posix()}"\n'
    )
    fake_pixi.chmod(0o755)
    monkeypatch.setattr(config, "REMOTE_DIR", tmp_path.as_posix())
    monkeypatch.setattr(config, "REMOTE_PIXI", fake_pixi.as_posix())
    from pyrite import remote

    script = (
        remote._chunked_queue_script("j", ["hopg"], False, None, 10)
        if chunked
        else remote._queue_script("j", ["hopg"], quick=False, workers=None)
    )

    result = subprocess.run([bash, "-c", script], capture_output=True, text=True)

    assert result.returncode == 1
    assert (jobdir / "state").read_text().startswith("FAILED (tables)")
    assert "missing: elsepa Z=6" in (jobdir / "log").read_text()
    assert not ran.exists()
    assert not (jobdir / ".tables_ok").exists()


# --- fetched datasets ----------------------------------------------------------

EEDL_ARC = "datasets/eedl/EEDL.endf"
EADL_ARC = "datasets/eadl/EADL2025.ALL"


def _datasets(tmp_path):
    root = tmp_path / "datasets"
    found = {}
    for arc, data in ((EEDL_ARC, b"eedl record\r\n"), (EADL_ARC, b"eadl record\r\n")):
        path = tmp_path / arc
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        found[arc] = path
    assert root.is_dir()
    return found


def test_dataset_inventory_migrates_legacy_copies_and_parses_known_names(monkeypatch):
    monkeypatch.setattr(config, "REMOTE_DIR", "/remote")
    command = transport._dataset_inventory_command()
    assert "cd /remote" in command
    assert "cp -n src/pyrite/data/characteristic_cross_sections/EEDL.endf" in command
    assert "datasets/eedl/EEDL.endf" in command
    out = f"{'c' * 64}  {EEDL_ARC}\n{'d' * 64}  datasets/eedl/notes.txt\n"
    assert transport._parse_dataset_inventory(out) == {EEDL_ARC: "c" * 64}
    with pytest.raises(SystemExit, match="invalid remote dataset inventory"):
        transport._parse_dataset_inventory("garbage\n")


def test_missing_dataset_marker_fails_closed(monkeypatch):
    monkeypatch.setattr(
        transport, "_ssh_capture", lambda command: transport._XSGEN_SECTION_MARK + "\n"
    )
    with pytest.raises(SystemExit, match="invalid remote dataset inventory"):
        transport._remote_inventories(artifacts=False, tables=True, datasets=True)


def test_sync_ships_datasets_verbatim_once_and_stamps_them(tmp_path, monkeypatch):
    datasets = _datasets(tmp_path)
    digests = {arc: _sha(path.read_bytes()) for arc, path in datasets.items()}

    archived, commands, captured = _sync(tmp_path, monkeypatch, {}, {}, datasets, {})
    assert sorted(n for n in archived if n.startswith("datasets/")) == [EADL_ARC, EEDL_ARC]
    assert _sync.contents[EEDL_ARC] == b"eedl record\r\n"  # CRLF kept: pins cover it
    assert len(captured) == 1 and transport._DATASET_SECTION_MARK in captured[0]
    stamp = f"code_tables_digest: {transport._xsgen_tables_digest(digests)}"
    assert stamp in commands[-1][3]

    tampered = {**digests, EADL_ARC: "0" * 64}
    archived, _, _ = _sync(tmp_path, monkeypatch, {}, {}, datasets, tampered)
    assert [n for n in archived if n.startswith("datasets/")] == [EADL_ARC]

    archived, _, _ = _sync(tmp_path, monkeypatch, {}, {}, datasets, digests)
    assert not [n for n in archived if n.startswith("datasets/")]


def test_sync_refuses_when_a_dataset_is_missing_locally(monkeypatch, tmp_path):
    from pyrite import datasets

    monkeypatch.setattr(datasets, "datasets_dir", lambda: tmp_path)
    with pytest.raises(SystemExit, match=r"fix: pyrite tables fetch eedl"):
        transport._real_local_datasets()


def test_local_datasets_map_arcnames_to_verified_files(monkeypatch, tmp_path):
    from pyrite import datasets

    monkeypatch.setattr(datasets, "datasets_dir", lambda: tmp_path)
    monkeypatch.setattr(datasets, "verify_dataset", lambda name: datasets.OK)

    found = transport._real_local_datasets()

    assert found == {
        EEDL_ARC: tmp_path / "eedl" / "EEDL.endf",
        EADL_ARC: tmp_path / "eadl" / "EADL2025.ALL",
        "datasets/epdl/epdl2025_mf23.npz": tmp_path / "epdl" / "epdl2025_mf23.npz",
        "datasets/epdl-differential/epdl2025_differential.npz": (
            tmp_path / "epdl-differential" / "epdl2025_differential.npz"
        ),
        "datasets/brem-lattice-share/brem_lattice_share_kernel.npz": (
            tmp_path / "brem-lattice-share" / "brem_lattice_share_kernel.npz"
        ),
        "datasets/bote-salvat/xione.jl": tmp_path / "bote-salvat" / "xione.jl",
    }


def test_local_datasets_skip_an_opt_in_dataset_that_is_not_installed(monkeypatch, tmp_path):
    from pyrite import datasets

    monkeypatch.setattr(datasets, "datasets_dir", lambda: tmp_path)
    monkeypatch.setattr(
        datasets,
        "verify_dataset",
        lambda name: datasets.MISSING if name == "bote-salvat" else datasets.OK,
    )

    found = transport._real_local_datasets()

    assert "datasets/bote-salvat/xione.jl" not in found
    assert EEDL_ARC in found


# --- SBETHE sdbase/ --------------------------------------------------------------

SDBASE = "xsgen/reference-data/sbethe/sdbase"


def _sdbase(tmp_path):
    root = tmp_path / "sdbase"
    found = {}
    for name, data in (("pdatconf.p14", b"shells\n"), ("elements/z029.dat", b"cu\r\n")):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        found[f"{SDBASE}/{name}"] = path
    return found


def test_sdbase_inventory_migrates_a_legacy_box_copy_and_parses_its_files(monkeypatch):
    monkeypatch.setattr(config, "REMOTE_DIR", "/remote")
    command = transport._sdbase_inventory_command()
    assert "cd /remote" in command
    assert ".local/share}/pyrite/xsgen/reference-data/sbethe/sdbase" in command
    assert f"mv {SDBASE}.partial {SDBASE}" in command  # never a partial target
    out = f"{'c' * 64}  {SDBASE}/pdatconf.p14\n{'d' * 64}  elsewhere/x\n"
    assert transport._parse_sdbase_inventory(out) == {f"{SDBASE}/pdatconf.p14": "c" * 64}
    with pytest.raises(SystemExit, match="invalid remote sdbase inventory"):
        transport._parse_sdbase_inventory("garbage\n")


def test_missing_sdbase_marker_fails_closed(monkeypatch):
    monkeypatch.setattr(transport, "_ssh_capture", lambda command: "")
    with pytest.raises(SystemExit, match="invalid remote sdbase inventory"):
        transport._remote_inventories(artifacts=False, tables=False, sdbase=True)


def test_sync_ships_sdbase_verbatim_once_and_stamps_it(tmp_path, monkeypatch):
    sdbase = _sdbase(tmp_path)
    digests = {arc: _sha(path.read_bytes()) for arc, path in sdbase.items()}

    archived, commands, captured = _sync(tmp_path, monkeypatch, {}, {}, sdbase=sdbase)
    assert sorted(n for n in archived if n.startswith(SDBASE)) == sorted(sdbase)
    assert _sync.contents[f"{SDBASE}/elements/z029.dat"] == b"cu\r\n"
    assert len(captured) == 1 and transport._SDBASE_SECTION_MARK in captured[0]
    stamp = f"code_tables_digest: {transport._xsgen_tables_digest(digests)}"
    assert stamp in commands[-1][3]

    tampered = {**digests, f"{SDBASE}/pdatconf.p14": "0" * 64}
    archived, _, _ = _sync(tmp_path, monkeypatch, {}, {}, sdbase=sdbase, remote_sdbase=tampered)
    assert [n for n in archived if n.startswith(SDBASE)] == [f"{SDBASE}/pdatconf.p14"]

    archived, _, _ = _sync(tmp_path, monkeypatch, {}, {}, sdbase=sdbase, remote_sdbase=digests)
    assert not [n for n in archived if n.startswith(SDBASE)]


def test_sync_refuses_when_sdbase_is_missing_locally(monkeypatch, tmp_path):
    from pyrite.xsgen import sources

    monkeypatch.setattr(sources, "installed_data_dir", lambda code, name: tmp_path / "absent")
    with pytest.raises(
        SystemExit, match=r"sdbase/ is not intact locally.*\n.*fix: pyrite tables fetch sbethe"
    ):
        transport._real_local_sdbase()


def test_local_sdbase_maps_every_file_to_its_box_arcname(monkeypatch, tmp_path):
    from pyrite.xsgen import sources, verify

    root = tmp_path / "sdbase"
    expected = dict(_sdbase(tmp_path).items())
    monkeypatch.setattr(sources, "installed_data_dir", lambda code, name: root)
    monkeypatch.setattr(
        verify, "verify_pinned", lambda codes: [verify.TableCheck("sbethe", "x", "k", verify.OK)]
    )

    assert transport._real_local_sdbase() == expected
