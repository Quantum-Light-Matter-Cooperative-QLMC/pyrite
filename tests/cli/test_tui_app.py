"""Keyboard and resize contracts for the optional terminal configuration workspace."""

import asyncio

import pytest

pytest.importorskip("textual")

from textual.widgets import Input, Static

from pyrite._catalog_layout import bundled_catalog, read_raw
from pyrite.cli.tui.app import CampaignApp, CatalogScreen
from pyrite.cli.tui.forms import DetectorForm, Materials, ProfileForm, RunForm
from pyrite.cli.tui.runner import RunPlan
from pyrite.cli.tui.screens import ReadScreen, Review
from tests.helpers.user_catalog import copy_full_catalog


def snapshot(path):
    return {file: file.read_bytes() for file in path.rglob("*") if file.is_file()}


def message(app):
    return str(app.screen.query_one("#message", Static).content)


def test_narrow_no_color_keyboard_navigation_and_help(monkeypatch, _isolate_user_catalog):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("SSH_TTY", "/dev/pts/3")
    before = snapshot(_isolate_user_catalog)
    app = CampaignApp(bundled_catalog(), "trajectory_demo")

    async def exercise():
        async with app.run_test(size=(40, 14)) as pilot:
            assert app.no_color
            assert app.home.selected() == "trajectory_demo"
            assert app.screen.query_one("#shortcuts").display
            await pilot.press("i")
            assert str(_isolate_user_catalog) in app.screen.text
            assert "backend.default" in app.screen.text
            await pilot.press("escape", "enter")
            assert isinstance(app.screen, ReadScreen)
            assert "cxr_histories" in app.screen.text and "n_electrons" not in app.screen.text
            await pilot.press("escape", "question_mark")
            assert "Ctrl+G" in app.screen.text
            await pilot.press("escape", "e")
            assert "read-only" in message(app)
            await pilot.resize_terminal(100, 28)
            assert not app.screen.query_one("#shortcuts").display
            await pilot.press("c", "f2", "tab", "tab", "tab")
            assert isinstance(app.focused, Materials)
            assert app.focused.members == ["hopg"]
            await pilot.press("space")
            assert "Selected (0)" in str(app.screen.query_one("#chosen", Static).content)
            await pilot.press("escape", "q")

    asyncio.run(exercise())
    assert app.return_value is None
    assert snapshot(_isolate_user_catalog) == before


def test_clone_sweep_review_cancel_revise_and_save(_isolate_user_catalog):
    target = _isolate_user_catalog / "profiles/quickstart_copy.toml"
    app = CampaignApp(bundled_catalog())

    async def exercise():
        async with app.run_test(size=(80, 24)) as pilot:
            assert app.home.selected() == "quickstart"
            await pilot.press("c", "f3", "5", "0", "ctrl+r")
            assert isinstance(app.screen, Review)
            assert "50 keV" in app.screen.text and "+energy_keV" in app.screen.text
            await pilot.press("ctrl+g", "escape")
            assert isinstance(app.screen, ProfileForm)
            assert app.screen.query_one("#f-energy", Input).value == "50"
            assert not target.exists()
            await pilot.press("f3", "4", "0", "ctrl+r", "ctrl+s")
            assert app.home.selected() == "quickstart_copy"
            assert "Saved quickstart_copy" in message(app)
            await pilot.press("q")

    asyncio.run(exercise())
    assert target.exists()
    assert read_raw(bundled_catalog())["profiles"]["quickstart_copy"]["energy_keV"]["values"] == [
        40
    ]


def test_invalid_detector_then_interrupt_does_not_write(_isolate_user_catalog):
    before = snapshot(_isolate_user_catalog)
    app = CampaignApp(bundled_catalog())

    async def exercise():
        async with app.run_test(size=(66, 19)) as pilot:
            await pilot.press("d", "n", "x", "tab", "tab", "tab", "2", "0", "0", "ctrl+r")
            assert isinstance(app.screen, DetectorForm)
            assert "180" in message(app) and app.focused.id == "f-observation_angle_deg"
            await pilot.press("f1")
            assert isinstance(app.screen, ReadScreen) and "180" in app.screen.text
            await pilot.press("escape")
            assert "180" in str(
                app.screen.query_one("#error-observation_angle_deg", Static).content
            )
            await pilot.press("ctrl+c")

    asyncio.run(exercise())
    assert app.return_value is None and app.return_code == 130
    assert snapshot(_isolate_user_catalog) == before


def test_keyboard_planar_creation_and_review(_isolate_user_catalog):
    target = _isolate_user_catalog / "detectors/chip.toml"
    app = CampaignApp(bundled_catalog())

    async def exercise():
        async with app.run_test(size=(40, 14)) as pilot:
            await pilot.press("d", "n", *"chip", "tab", "enter", "down", "enter")
            assert app.screen.kind == "planar"
            await pilot.press("tab", "tab", *"10", "space", "c", "m", "ctrl+r")
            assert isinstance(app.screen, Review)
            assert "distance_mm = 100" in app.screen.text
            assert "pyrite detector create planar chip" in app.screen.text
            assert not target.exists()
            await pilot.press("ctrl+s")
            assert app.screen.selected() == "chip"
            await pilot.press("escape", "q")

    asyncio.run(exercise())
    assert target.is_file()
    assert read_raw(bundled_catalog())["detectors"]["chip"]["distance_mm"] == 100


def test_saved_beam_is_available_to_profile_without_restart(_isolate_user_catalog):
    app = CampaignApp(bundled_catalog())

    async def exercise():
        async with app.run_test() as pilot:
            await pilot.press("b", "c", *"lab", "ctrl+r", "ctrl+s")
            assert app.screen.selected() == "lab"
            await pilot.press("escape", "c", "f2")
            assert "lab" in app.screen.model.document["beams"]
            await pilot.press("enter", "l", "a", "b", "enter", "ctrl+r")
            assert isinstance(app.screen, Review)
            assert '+beam = "lab"' in app.screen.text
            await pilot.press("escape", "escape", "q")

    asyncio.run(exercise())
    assert (_isolate_user_catalog / "beams/lab.toml").exists()
    assert not (_isolate_user_catalog / "profiles/quickstart_copy.toml").exists()


def test_detector_details_keep_explicit_units_separate(tmp_path):
    root = copy_full_catalog(tmp_path / "catalog")
    (root / "detectors/chip.toml").write_text('distance_mm = "10 cm"\n')
    screen = CatalogScreen(root, "detectors")
    assert "Distance [mm]   10 cm" in screen._details("chip").splitlines()


def test_external_changes_while_reviewing_block_save(tmp_path):
    root = copy_full_catalog(tmp_path / "catalog")
    target = root / "profiles/quickstart.toml"
    app = CampaignApp(root)

    async def exercise():
        async with app.run_test() as pilot:
            await pilot.press("e", "f3", "6", "0", "ctrl+r")
            assert isinstance(app.screen, Review)
            assert str(root) in app.screen.text
            updated = target.read_text() + "\n# other editor\n"
            target.write_text(updated)
            await pilot.press("ctrl+s")
            assert "changed while editing" in message(app)
            assert target.read_text() == updated
            await pilot.press("ctrl+q")

    asyncio.run(exercise())
    assert app.return_value is None


def test_run_confirmation_rechecks_the_reviewed_catalog(tmp_path, monkeypatch):
    root = copy_full_catalog(tmp_path / "catalog")
    monkeypatch.setenv("PYRITE_CATALOG", str(root))
    target = root / "profiles/quickstart.toml"
    app = CampaignApp(root)

    async def exercise():
        async with app.run_test() as pilot:
            await pilot.press("r", "ctrl+r")
            assert isinstance(app.screen, Review) and app.screen.launch
            target.write_text(target.read_text().replace("30.0", "40.0"))
            await pilot.press("ctrl+g")
            assert isinstance(app.screen, Review)
            assert "changed while editing" in message(app)
            await pilot.press("ctrl+q")

    asyncio.run(exercise())
    assert app.return_value is None
    assert not (tmp_path / "pyrite-output").exists()


@pytest.mark.parametrize("confirm", [False, True])
def test_run_review_requires_separate_confirmation(confirm, tmp_path, monkeypatch):
    app = CampaignApp(bundled_catalog())
    monkeypatch.setattr(RunPlan, "launch", lambda _: pytest.fail("run while terminal active"))

    async def exercise():
        async with app.run_test(size=(64, 18)) as pilot:
            await pilot.press("r", "tab", "0", "tab", "1", "ctrl+r")
            assert isinstance(app.screen, Review)
            assert app.screen.launch and "run quickstart" in app.screen.text
            await pilot.press("ctrl+s")
            assert isinstance(app.screen, Review) and app.return_value is None
            if confirm:
                await pilot.press("ctrl+g")
            else:
                await pilot.press("escape")
                assert isinstance(app.screen, RunForm)
                await pilot.press("escape", "q")

    asyncio.run(exercise())
    assert not (tmp_path / "pyrite-output").exists()
    if confirm:
        plan = app.return_value
        assert isinstance(plan, RunPlan) and plan.profile == "quickstart"
        assert plan.workers == 0 and plan.max_minutes == 1
    else:
        assert app.return_value is None
