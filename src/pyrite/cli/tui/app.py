"""Keyboard-first campaign workspace over PyRITE's selected catalog."""

import os
from pathlib import Path
from typing import ClassVar

import click
import tomlkit
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Container, VerticalScroll
from textual.content import Content
from textual.screen import Screen
from textual.widgets import Footer, OptionList, Static
from textual.widgets.option_list import Option

from pyrite._catalog_layout import is_layered, object_sources
from pyrite._cxr_vocabulary import translate_catalog_text
from pyrite.campaign.configuration_editor import ConfigurationEditor
from pyrite.catalog_edit import CatalogDraft

from .detector_form import FIELDS, DetectorSession
from .forms import BeamForm, DetectorForm, ProfileForm, RunForm
from .profiles import profile_summary
from .runner import RunPlan, workspace_info
from .screens import INPUT_ERRORS, ReadScreen, heading, status

HELP = """Choose a profile with ↑ and ↓. Enter shows the saved TOML.
Start with quickstart for a single material. Standard is a large sweep.

Profiles
  R       Review a local run of the highlighted saved profile
  B / D   Manage beams / detectors
  I       Inspect catalog locations, defaults and output workspace
  F2–F4   In a profile form jump to instruments, sweep or sampling

All catalogs
  N       New object
  C       Clone the selection into the writable layer
  E       Edit a writable object
  Ctrl+L  Reload saved values
  Esc     Back to profiles
  Q       Quit from profiles

Editing
  Tab / Shift+Tab   Move between fields
  Enter             Open a list or advance from a text field
  Type in a list    Jump to a matching choice in an open drop-down
  Space             Toggle a material
  Ctrl+R            Validate and review
  Ctrl+S            Save a reviewed change
  Ctrl+G            Launch a reviewed run and leave the editor
  Esc               Back from review or discard an edit
  Ctrl+Q            Quit without saving pending changes

New profiles start with the standard ranges and membership. Cloning a profile
omits material overrides. Clone a bundled detector or beam, save it, then
choose its name in a profile. Editing a shared object affects every reference.

Use the units on each label or include a unit with each quantity. Separate
measured bin edges with commas. To remove a detector section use
pyrite detector reset NAME SECTION. Plotting stays in pyrite app."""


class CatalogScreen(Screen[None]):
    """A focused list and scrollable summary. A form always uses the displayed snapshot."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("c", "clone", "Clone"),
        Binding("e", "edit", "Edit"),
        Binding("n", "new", "New"),
        Binding("escape", "dismiss", "Back"),
        Binding("question_mark", "app.help", "Help"),
        Binding("ctrl+l", "reload", "Reload", show=False, priority=True),
    ]

    def __init__(self, path: Path, table: str, initial: str | None = None):
        super().__init__()
        self.path = path
        self.table = table
        self.initial = initial
        self.session = None
        self._read()
        if initial and initial not in self.rows:
            raise click.UsageError(f"Unknown profile {initial!r}. Use pyrite profile list.")

    def _read(self) -> None:
        if self.table == "detectors":
            session = DetectorSession(self.path)
            self.session = session
            self.rows = session.rows()
            self.sources = session.sources
        else:
            draft = CatalogDraft.open(self.path)
            draft.validate()
            sources = object_sources(self.path, self.table)
            self.draft = draft
            self.rows = draft.document.get(self.table, {})
            self.sources = sources
        self.names = list(self.rows)

    def compose(self) -> ComposeResult:
        yield heading(self.table.title())
        catalog = (
            "Bundled catalog + user layer" if is_layered(self.path) else f"Catalog   {self.path}"
        )
        yield Static(catalog, classes="catalog", markup=False)
        with Container(id="workspace"):
            yield OptionList(id="objects", markup=False)
            with VerticalScroll(id="summary"):
                yield Static("", id="details", markup=False)
        yield status()
        if self.table == "profiles":
            yield Static(
                "C Clone  E Edit  N New  I Info  ? Help\nR Run   B Beams   D Detectors   Q Quit",
                id="shortcuts",
            )
        yield Footer(compact=True)

    def on_mount(self) -> None:
        initial = self.initial or ("quickstart" if self.table == "profiles" else None)
        self._fill(initial)

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 72, "narrow")
        self.set_class(event.size.height < 18, "short")

    def _fill(self, name=None):
        listing = self.query_one("#objects", OptionList)
        listing.clear_options()
        listing.add_options(Option(Content(key)) for key in self.names)
        listing.border_title = f"{self.table.title()} · {len(self.names)}"
        if self.names:
            listing.highlighted = self.names.index(name) if name in self.names else 0
        listing.focus()
        self._describe()

    def selected(self) -> str | None:
        index = self.query_one("#objects", OptionList).highlighted
        return self.names[index] if index is not None and index < len(self.names) else None

    def _entry(self, name):
        assert self.session is not None
        return next(entry for entry in self.session.entries() if entry.name == name)

    def _describe(self) -> None:
        pane = self.query_one("#summary", VerticalScroll)
        name = self.selected()
        if name is None:
            pane.border_title = "Empty"
            text = f"No {self.table} yet. Press N to create one."
        else:
            source = self.sources[name]
            pane.border_title = Content(f"{name} · {source}")
            if source == "bundled":
                hint = "Read-only · C to clone"
            else:
                hint = "Writable · E to edit"
            try:
                text = self._details(name)
            except INPUT_ERRORS as exc:
                text = f"Error: {exc}"
            text = f"{hint}\n\n{text}"
        self.query_one("#details", Static).update(text)
        pane.scroll_home(animate=False)

    def _details(self, name):
        if self.table == "profiles":
            return profile_summary(ConfigurationEditor(self.draft, name))
        row = self.rows[name]
        if self.session:
            values = self.session.form(name)
            lines = [f"{self._entry(name).kind.title()} detector", row.get("label", ""), ""]
            for spec in FIELDS:
                if spec.key in values:
                    lines.append(f"{spec.caption}   {values[spec.key]}")
            return "\n".join(lines)
        return f"{row.get('source', 'analytic').title()} beam\n\n{tomlkit.dumps(row.unwrap())}"

    def on_option_list_option_highlighted(self) -> None:
        self._describe()

    def on_option_list_option_selected(self) -> None:
        name = self.selected()
        if name:
            text = translate_catalog_text(tomlkit.dumps(self.rows[name]), canonical=True)
            self.app.push_screen(ReadScreen(f"{self.table} / {name}", text))

    def feedback(self, text):
        self.query_one("#message", Static).update(text)

    def _open(self, action):
        name = self.selected()
        if action != "new" and not name:
            self.feedback("Press N to create an entry first.")
            return
        if action == "edit" and self.sources.get(name) == "bundled":
            self.feedback(f"{name} is read-only. Press C to clone it.")
            return
        try:
            if self.session:
                screen = DetectorForm(self.session, action, self._entry(name) if name else None)
            elif self.table == "beams":
                screen = BeamForm(self.draft, action, name)
            else:
                screen = ProfileForm(ConfigurationEditor(self.draft, name or "standard"), action)
        except INPUT_ERRORS as exc:
            self.feedback(f"Error: {exc}")
            return
        self.app.push_screen(screen, self._edited)

    def action_clone(self) -> None:
        self._open("clone")

    def action_edit(self) -> None:
        self._open("edit")

    def action_new(self) -> None:
        self._open("new")

    def action_reload(self) -> None:
        self._reload(self.selected(), "Reloaded catalog.")

    def _edited(self, name: str | None) -> None:
        self._reload(name or self.selected(), f"Saved {name}." if name else "Edit cancelled.")

    def _reload(self, name, message):
        try:
            self._read()
            self._fill(name)
            self.feedback(message)
        except INPUT_ERRORS as exc:
            self.feedback(f"Reload failed: {exc}")


class Profiles(CatalogScreen):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "run", "Run"),
        Binding("b", "open_catalog('beams')", "Beams"),
        Binding("d", "open_catalog('detectors')", "Detectors"),
        Binding("i", "info", "Info"),
        Binding("q", "app.quit", "Quit"),
        Binding("escape", "app.quit", "Quit", show=False),
    ]

    def action_open_catalog(self, table: str) -> None:
        try:
            screen = CatalogScreen(self.path, table)
        except INPUT_ERRORS as exc:
            self.feedback(f"Error: {exc}")
            return
        self.app.push_screen(screen, lambda _: self.action_reload())

    def action_info(self) -> None:
        try:
            info = workspace_info(self.draft)
        except INPUT_ERRORS as exc:
            self.feedback(f"Error: {exc}")
            return
        self.app.push_screen(ReadScreen("Workspace", info))

    def action_run(self) -> None:
        name = self.selected()
        if name:
            editor = ConfigurationEditor(self.draft, name)
            try:
                self.draft.require_current()
                profile_summary(editor)
            except INPUT_ERRORS as exc:
                self.feedback(f"Error: {exc} · Ctrl+L to reload")
                return
            self.app.push_screen(RunForm(editor))


class CampaignApp(App[RunPlan]):
    TITLE = "PyRITE"
    ENABLE_COMMAND_PALETTE = False
    CSS_PATH = "workspace.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+c", "interrupt", "Interrupt", show=False, priority=True),
        Binding("f1", "help", "Help", show=False),
    ]

    def __init__(self, path: Path, profile: str | None = None):
        super().__init__(ansi_color=True if "NO_COLOR" in os.environ else None)
        self.home = Profiles(path.resolve(), "profiles", profile)

    def on_mount(self) -> None:
        self.push_screen(self.home)

    def action_help(self) -> None:
        if self.screen.query("#message"):
            message = str(self.screen.query_one("#message", Static).content)
            if message.startswith("Error"):
                self.push_screen(ReadScreen("Error details", message + "\n\n" + HELP))
                return
        self.push_screen(ReadScreen("Help", HELP))

    def action_interrupt(self) -> None:
        self.exit(return_code=130)
