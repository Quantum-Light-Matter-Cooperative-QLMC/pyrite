"""Shared keyboard navigation, form fields and explicit review step."""

from collections.abc import Callable, Iterable
from typing import ClassVar

import click
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Input, Label, Select, Static
from tomlkit.exceptions import ParseError

from pyrite.catalog_edit import CatalogDraft

INPUT_ERRORS = (OSError, ValueError, OverflowError, ParseError, click.ClickException)


def heading(title: str) -> Label:
    return Label(f"PyRITE   /   {title}", classes="heading", markup=False)


def note(text: str) -> Static:
    return Static(text, classes="note", markup=False)


def section(name: str) -> Label:
    return Label(name, classes="section", markup=False)


def text_field(key, label, value="", hint="", *, disabled=False) -> ComposeResult:
    yield Label(label, markup=False)
    yield Input(str(value), placeholder=hint, id=f"f-{key}", disabled=disabled, compact=True)


def choice(key, label, options: Iterable[tuple[str, str]], value: str) -> ComposeResult:
    # Select searches Text prompts by their literal text. Plain strings would
    # also interpret markup in external catalog entries.
    choices = [(Text(title), name) for title, name in options]
    if not any(name == value for _, name in choices):
        # A stored value unknown to this form must survive unrelated edits.
        choices.append((Text(f"{value} (stored)"), value))
    yield Label(label, markup=False)
    yield Select(choices, value=value, allow_blank=False, id=f"f-{key}", compact=True)


def status(message="") -> Static:
    return Static(message, id="message", markup=False)


class ReadScreen(Screen[None]):
    """A scrollable reference that returns to the previous position."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape,q,question_mark,f1", "dismiss", "Back")
    ]

    def __init__(self, title: str, text: str):
        super().__init__()
        self.heading_text = title
        self.text = text

    def compose(self) -> ComposeResult:
        yield heading(self.heading_text)
        with VerticalScroll(classes="body"):
            yield Static(self.text, markup=False)
        yield Footer(compact=True)


class Review(Screen[bool]):
    """The only route to a write or launch. Back retains all unsaved fields."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+s", "save", "Save", priority=True, show=False),
        Binding("ctrl+g", "launch", "Run", priority=True, show=False),
        Binding("escape", "dismiss", "Back"),
        Binding("pagedown", "more", "Scroll", priority=True),
    ]

    def __init__(self, title: str, text: str, confirm: Callable, *, launch=False):
        super().__init__()
        self.heading_text = title
        self.text = text
        self.confirm = confirm
        self.launch = launch

    @classmethod
    def change(cls, draft: CatalogDraft, save: Callable, *, description="", commands=""):
        diff = draft.diff()
        if not diff:
            raise ValueError("No changes to save.")
        parts = [f"Write to   {draft.destination}", description, diff, commands]
        return cls("Review changes", "\n\n".join(item for item in parts if item), save)

    def compose(self) -> ComposeResult:
        yield heading(self.heading_text)
        with VerticalScroll(classes="body", id="review-body"):
            yield Static(self.text, markup=False)
        yield status()
        with Horizontal(classes="buttons"):
            label = "Run (Ctrl+G)" if self.launch else "Save (Ctrl+S)"
            yield Button(label, id="confirm", variant="primary", compact=True)
            yield Button("Back (Esc)", id="back", compact=True)
        yield Footer(compact=True)

    def on_mount(self) -> None:
        self.query_one("#review-body").focus()

    def action_more(self) -> None:
        self.query_one("#review-body", VerticalScroll).scroll_page_down()

    def action_save(self) -> None:
        if not self.launch:
            self._confirm()

    def action_launch(self) -> None:
        if self.launch:
            self._confirm()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "confirm":
            self._confirm()
        else:
            self.dismiss(False)

    def _confirm(self) -> None:
        try:
            self.confirm()
        except INPUT_ERRORS as exc:
            self.query_one("#message", Static).update(f"Error (F1 for details): {exc}")
            return
        self.dismiss(True)


class FormScreen(Screen[str | None]):
    """Stage typed inputs, preserving the edit across a review or validation error."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+r", "review", "Review", priority=True, show=False),
        Binding("escape", "dismiss", "Cancel"),
    ]

    def __init__(self, title: str, *, name: str | None = None, editing=False):
        super().__init__()
        self.heading_text = title
        self.object_name = name
        self.editing = editing

    def compose(self) -> ComposeResult:
        yield heading(self.heading_text)
        with VerticalScroll(classes="body", id="form"):
            if self.object_name is not None:
                yield from text_field(
                    "name",
                    "Name",
                    self.object_name,
                    "Letters, digits, dot, - or _",
                    disabled=self.editing,
                )
            yield from self.fields()
        yield status()
        with Horizontal(classes="buttons"):
            yield Button("Review (Ctrl+R)", id="review", variant="primary", compact=True)
            yield Button("Cancel (Esc)", id="cancel", compact=True)
        yield Footer(compact=True)

    def fields(self) -> ComposeResult:
        raise NotImplementedError

    def on_mount(self) -> None:
        self.query_one("#form Input:enabled, #form Select:enabled").focus()

    def on_input_submitted(self) -> None:
        self.focus_next()

    def values(self) -> dict[str, str]:
        return {
            widget.id.removeprefix("f-"): str(widget.value)
            for widget in self.query("Input, Select")
            if isinstance(widget, Input | Select) and widget.id and widget.id.startswith("f-")
        }

    def review(self, values: dict[str, str]) -> Review:
        raise NotImplementedError

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "review":
            self.action_review()
        elif event.button.id == "cancel":
            self.dismiss(None)

    def action_review(self) -> None:
        message = self.query_one("#message", Static)
        values = self.values()
        try:
            screen = self.review(values)
        except INPUT_ERRORS as exc:
            message.update(f"Error (F1 for details): {exc}")
            for key in getattr(exc, "fields", {}):
                self.query_one(f"#f-{key}").focus()
                break
            return
        message.update("")
        self.app.push_screen(screen, self._reviewed)

    def _reviewed(self, confirmed: bool | None) -> None:
        if confirmed:
            self.dismiss(self.values()["name"].strip())
