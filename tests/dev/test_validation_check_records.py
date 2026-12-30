"""Contracts for standalone-check machine-readable evidence."""

from pathlib import Path

import pytest

from pyrite.validation.check_records import (
    CHECK_LEDGER_IDS,
    SYNC_STAMP_NAME,
    ValidationRecord,
    _revision_for,
    current_revision,
    read_records,
    write_records,
)


def test_records_round_trip(tmp_path) -> None:
    record = ValidationRecord.create(
        ledger_id="anchor",
        measured_value=1.0,
        reference_value=1.0,
        tolerance=0.1,
        verdict="pass",
        revision="abc123",
        check="checks/anchor.py",
        recorded_at="2026-09-14T00:00:00+00:00",
    )
    path = tmp_path / "check-records" / "anchor.jsonl"
    write_records(path, [record])
    assert read_records(path.parent) == (record,)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("schema_revision", True),
        ("recorded_at", "2026-12-30"),
        ("recorded_at", "2026-12-30T00:00:00-08:00"),
        ("reference_value", float("inf")),
        ("tolerance", False),
    ],
)
def test_record_reader_rejects_invalid_values(field, bad):
    from dataclasses import asdict

    from pyrite.validation.check_records import records_for_exit

    row = asdict(records_for_exit("checks/mosaic_mc_check.py", 0, "abc")[0])
    row[field] = bad
    with pytest.raises(ValueError, match="validation record"):
        ValidationRecord.from_json(row)


def test_current_revision_is_a_git_sha() -> None:
    assert len(current_revision()) == 40


def _write_stamp(root: Path, **fields: str) -> None:
    (root / SYNC_STAMP_NAME).write_text(
        "".join(f"{key}: {value}\n" for key, value in fields.items()), encoding="utf-8"
    )


def test_revision_falls_back_to_the_synced_stamp_outside_a_git_checkout(tmp_path) -> None:
    """The box runs an exported tree, so `git rev-parse` there exits nonzero and
    used to abort `pyrite-dev validation-records` outright."""
    _write_stamp(tmp_path, code_digest="a" * 64, code_revision="f" * 40, code_dirty="False")

    assert _revision_for(tmp_path) == "f" * 40


def test_pinned_deployment_never_reports_the_enclosing_git_checkout(tmp_path, monkeypatch):
    """The lab's deployments/ lives inside a separate developer checkout."""
    from types import SimpleNamespace

    from pyrite.validation import check_records

    (tmp_path / ".git").mkdir()
    # Ordinary rev-parse in either directory below walks up to this parent.
    monkeypatch.setattr(
        check_records.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="a" * 40)
    )
    root = tmp_path / "deployments" / ("b" * 12)
    root.mkdir(parents=True)
    _write_stamp(root, code_revision="b" * 40, code_dirty="False")
    assert _revision_for(root) == "b" * 40
    (root / SYNC_STAMP_NAME).unlink()
    with pytest.raises(RuntimeError, match="not a git checkout"):
        _revision_for(root)
    # A worktree root itself owns its .git file, even with a stale stamp.
    (root / ".git").touch()
    _write_stamp(root, code_revision="c" * 40)
    assert _revision_for(root) == "a" * 40


def test_stamped_revision_marks_a_dirty_payload(tmp_path) -> None:
    """Evidence must not claim a clean revision for an uncommitted working tree."""
    _write_stamp(tmp_path, code_digest="a" * 64, code_revision="f" * 40, code_dirty="True")

    assert _revision_for(tmp_path) == f"{'f' * 40}-dirty"


def test_stamped_revision_falls_back_to_the_payload_digest(tmp_path) -> None:
    _write_stamp(tmp_path, code_digest="a" * 64, code_revision="unknown", code_dirty="True")

    assert _revision_for(tmp_path) == f"synced-{'a' * 64}"


def test_revision_reports_a_tree_with_neither_git_nor_a_stamp(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="not a git checkout"):
        _revision_for(tmp_path)


def test_git_revision_wins_over_a_stale_local_stamp() -> None:
    """A developer checkout that has synced carries a stamp; git still decides."""
    assert len(_revision_for(Path(__file__).parents[2])) == 40


def test_exit_records_cover_each_mapped_claim() -> None:
    from pyrite.validation.check_records import records_for_exit

    records = records_for_exit("checks/mosaic_mc_check.py", 2, "abc123")

    assert [record.ledger_id for record in records] == list(
        CHECK_LEDGER_IDS["checks/mosaic_mc_check.py"]
    )
    assert {record.verdict for record in records} == {"skip"}


def test_temporary_failure_records_skipped_claims() -> None:
    from pyrite.validation.check_records import records_for_exit

    records = records_for_exit("checks/feranchuk_vs_zhai_check.py", 75, "abc123")

    assert {record.verdict for record in records} == {"skip"}


def test_check_failure_records_failed_claims() -> None:
    from pyrite.validation.check_records import records_for_exit

    records = records_for_exit("checks/kinematic_validity_check.py", 1, "abc123")

    assert {record.verdict for record in records} == {"fail"}


def test_mapping_covers_maintained_checks_and_known_ledger_ids() -> None:
    from pyrite.devtools.validation_ledger import parse_ledger_parts

    root = Path(__file__).parents[2]
    check_paths = {path.relative_to(root).as_posix() for path in (root / "checks").glob("*.py")}
    ledger = root / "docs" / "validation" / "physics-validation-ledger.md"
    ledger_ids = {entry.validation_id for entry in parse_ledger_parts(ledger)}

    # Root checks require exhaustive registration; explicitly maintained nested
    # helpers may also register without enrolling every historical subdirectory.
    all_check_paths = {
        path.relative_to(root).as_posix() for path in (root / "checks").rglob("*.py")
    }
    assert check_paths <= set(CHECK_LEDGER_IDS) <= all_check_paths
    assert set().union(*CHECK_LEDGER_IDS.values()) <= ledger_ids


def test_check_guide_lists_each_mapped_check() -> None:
    root = Path(__file__).parents[2]
    guide = (root / "checks" / "README.md").read_text(encoding="utf-8")

    assert all(f"`{Path(check).name}`" in guide for check in CHECK_LEDGER_IDS)


def test_readmes_name_every_checks_and_scripts_entry() -> None:
    root = Path(__file__).parents[2]
    for name in ("checks", "scripts"):
        directory = root / name
        guide = (directory / "README.md").read_text(encoding="utf-8")
        entries = {
            path.name
            for path in directory.iterdir()
            if path.name not in {"README.md", "__pycache__"} and not path.name.startswith(".")
        }
        missing = {entry for entry in entries if entry not in guide}

        assert not missing, f"{name}/README.md omits {sorted(missing)}"


def test_validation_records_command_writes_mapped_result(tmp_path, monkeypatch) -> None:
    from pyrite.devtools import dev_cli

    monkeypatch.setattr(dev_cli, "ROOT", tmp_path)
    (tmp_path / "checks").mkdir()
    (tmp_path / "checks" / "dans_diffraction_oracle.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(dev_cli, "current_revision", lambda: "unused", raising=False)
    monkeypatch.setattr(
        dev_cli.subprocess,
        "run",
        lambda *args, **kwargs: type("Result", (), {"returncode": 2})(),
    )
    monkeypatch.setattr("pyrite.validation.check_records.current_revision", lambda: "abc123")

    parser = dev_cli.build_parser()
    args = parser.parse_args(
        [
            "validation-records",
            "--output-dir",
            str(tmp_path / "records"),
            "--",
            "checks/dans_diffraction_oracle.py",
        ]
    )
    try:
        args.func(args)
    except SystemExit as exc:
        assert exc.code == 2  # noqa: PT017 - exiting is optional; only its code is pinned

    records = read_records(tmp_path / "records")
    assert [(record.ledger_id, record.verdict) for record in records] == [
        ("dans-diffraction-oracle", "skip")
    ]
