"""Profile, instrument and run controls. All validation precedes the review screen."""

from itertools import groupby
from shlex import join
from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.widgets import Input, OptionList, Select, Static
from textual.widgets.option_list import Option

from .beams import beam_fields, stage_beam
from .detector_form import BY_KEY, FIELDS, KINDS, FormError, fields_for, parse_field
from .profiles import ADAPTIVE, AXES, COUNTS, ProfileEdit, profile_summary, target_notice
from .runner import RunPlan, profile_members
from .screens import FormScreen, Review, choice, note, section, text_field


def _options(names, blank: str | None = None):
    if blank is not None:
        yield blank, ""
    for name in names:
        yield name, name


def _name(action, source):
    if action == "clone":
        return f"{source}_copy"
    return source if action == "edit" else ""


class Materials(OptionList):
    """Explicit check marks stay legible on terminals with all color removed."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("space", "select", "Toggle", show=False)]

    def __init__(self, names, selected):
        self.members = list(selected)
        self.names = [*self.members, *(name for name in names if name not in selected)]
        super().__init__(
            *(Option(self._prompt(name)) for name in self.names),
            id="materials",
            markup=False,
            compact=True,
        )

    def _prompt(self, name):
        mark = "x" if name in self.members else " "
        return Content(f"[{mark}] {name}")

    def toggle(self, index: int) -> None:
        name = self.names[index]
        if name in self.members:
            self.members.remove(name)
        else:
            self.members.append(name)
        self.replace_option_prompt_at_index(index, self._prompt(name))


class ProfileForm(FormScreen):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("f2", "jump('beam')", "Setup"),
        Binding("f3", "jump('energy')", "Sweep"),
        Binding("f4", "jump('sampling')", "Counts"),
    ]

    def __init__(self, editor, action):
        super().__init__(
            f"{action.title()} profile",
            name=_name(action, editor.profile),
            editing=action == "edit",
        )
        self.model = ProfileEdit(editor, action)

    def action_jump(self, key: str) -> None:
        field = self.query_one(f"#f-{key}")
        field.focus()
        if isinstance(field, Input):
            field.select_all()

    def fields(self) -> ComposeResult:
        model = self.model
        values = model.values
        if model.action == "clone":
            yield note(
                f"Copying {model.editor.profile} without material overrides, as in profile create --from."
            )
        if model.action == "new":
            yield note("Starts with the standard sweep. Choose a beam and detector before running.")
        yield section("Instruments")
        yield from self._reference("beam", "Beam", "beams", model.row.get("beam"))
        for index, (key, detector) in enumerate(model.detectors.items()):
            if key == "physical" and "detectors" not in model.row:
                yield note(
                    "Inline physical detector preserved. Use pyrite profile detector migrate to name it."
                )
                continue
            yield from self._reference(
                f"detector-{index}", f"Detector · {key}", "detectors", detector
            )
        yield section("Materials")
        yield from choice(
            "scope",
            "Membership",
            [
                ("Choose materials", "selected"),
                ("All catalog materials, including future additions", "all"),
            ],
            "all" if model.members is None else "selected",
        )
        with Vertical(id="membership", classes="group"):
            yield note("Space toggles a material. Tab moves to the sweep.")
            members = list(model.members or [])
            yield Materials(model.document["materials"], members)
            yield Static(self._chosen(members), id="chosen", markup=False)
        yield section("Sweep")
        if notice := target_notice(model.row):
            yield note(notice)
        yield note(
            "Separate values with commas or use start:stop:step. Units can follow every number."
        )
        for key, label in AXES.items():
            if key == "thickness" and "thickness_layers" in model.row:
                yield note("Layer-count thickness is preserved. See the saved TOML for its grid.")
                continue
            yield from text_field(key, label, values[key], "Keep inherited or custom grid")
        yield section("Models and presets")
        yield note("Explicit profile fields take precedence over preset values.")
        for key in ("physics", "numerics"):
            options = _options(model.document.get(key, {}), "No preset")
            yield from choice(key, f"{key.title()} preset", options, values[key])
        yield from choice(
            "emission",
            "Emission",
            _options(["incoherent", "coherent", "both"], "Inherit"),
            values["emission"],
        )
        yield from choice(
            "energy_model",
            "Transport energy model",
            _options(["frozen", "midpoint"], "Inherit"),
            values["energy_model"],
        )
        yield from choice(
            "straggling",
            "Energy-loss straggling",
            [("Inherit", ""), ("On", "True"), ("Off", "False")],
            values["straggling"],
        )
        yield section("Sampling")
        yield note("Trajectory capture and counting detectors require fixed counts.")
        yield from choice(
            "sampling",
            "History counts",
            [
                ("Inherit from presets or defaults", "inherit"),
                ("Fixed counts", "fixed"),
                ("Adaptive policy", "adaptive"),
            ],
            values["sampling"],
        )
        with Vertical(id="fixed", classes="group"):
            for key, label in COUNTS.items():
                yield from text_field(
                    key, label, values[key], "Positive integers, separated by commas"
                )
        with Vertical(id="adaptive", classes="group"):
            yield note(
                "Enter a target RSE as a fraction, e.g. 0.05 for 5%. Omit new limits to use defaults."
            )
            for key, (label, _) in ADAPTIVE.items():
                yield from text_field(key, label, values[key])

    def _reference(self, key, label, table, current):
        blank = (
            None if isinstance(current, str) else "Keep inline settings" if current else "Not set"
        )
        options = _options(self.model.document.get(table, {}), blank)
        yield from choice(key, label, options, self.model.values[key])

    @staticmethod
    def _chosen(members) -> str:
        return f"Selected ({len(members)})   " + (", ".join(members) or "none")

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if isinstance(event.option_list, Materials):
            event.option_list.toggle(event.option_index)
            self.query_one("#chosen", Static).update(self._chosen(event.option_list.members))

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "f-scope":
            self.query_one("#membership").display = event.value == "selected"
        if event.select.id == "f-sampling":
            for key in ("adaptive", "fixed"):
                self.query_one(f"#{key}").display = event.value == key

    def review(self, values) -> Review:
        selected = self.query_one(Materials).members
        members = selected if values["scope"] == "selected" else None
        # Preserve the original membership order when only another field changed.
        if (
            members is not None
            and self.model.members is not None
            and set(members) == set(self.model.members)
        ):
            members = self.model.members
        staged = self.model.stage(values["name"], values, members)
        return Review.change(staged.draft, staged.save, description=profile_summary(staged))


class BeamForm(FormScreen):
    def __init__(self, draft, action, source):
        super().__init__(
            f"{action.title()} beam", name=_name(action, source), editing=action == "edit"
        )
        self.draft = draft
        self.operation = action
        self.source = source
        self.row = {} if action == "new" else draft.document["beams"][source]
        self.controls = beam_fields(self.row)

    def fields(self) -> ComposeResult:
        yield from text_field("label", "Display label", self.row.get("label", ""))
        yield section("Analytic beam")
        yield note(
            "Use the displayed units or include units, e.g. 10 um. Nested source policies are preserved."
        )
        for key, label in self.controls.items():
            yield from text_field(key, label, self.row.get(key, ""))

    def review(self, values) -> Review:
        draft = stage_beam(
            self.draft, values["name"].strip(), values, action=self.operation, source=self.source
        )
        return Review.change(draft, draft.save)


class DetectorForm(FormScreen):
    def __init__(self, session, action, entry):
        source = entry.name if entry else ""
        super().__init__(
            f"{action.title()} detector", name=_name(action, source), editing=action == "edit"
        )
        self.session = session
        self.operation = "create" if action == "new" else action
        self.source = source
        self.kind = "scalar" if action == "new" else entry.kind
        self.initial = {} if action == "new" else session.form(source)

    def fields(self) -> ComposeResult:
        if self.operation == "create":
            yield from choice("kind", "Geometry", _options(KINDS), self.kind)
        else:
            yield note(f"{self.kind.title()} geometry · {self.source}")
        yield from text_field("label", "Display label", self.initial.get("label", ""))
        yield note("For a scalar run fill all three acceptance fields. Planar requires distance.")
        yield note(
            "Other blank new fields use defaults. Pairs take two numbers, with optional units."
        )
        specs = FIELDS if self.operation == "create" else fields_for(self.kind)
        for (kind, title), fields in groupby(specs, key=lambda item: (item.kind, item.section)):
            with Vertical(classes=f"group kind-{kind}"):
                yield section(title)
                for spec in fields:
                    label = f"{spec.caption}   {spec.flag}"
                    value = self.initial.get(spec.key, "")
                    if spec.choices:
                        choices = _options(spec.choices, "Default")
                        yield from choice(spec.key, label, choices, value)
                    else:
                        yield from text_field(spec.key, label, value, spec.help)
                        yield Static("", id=f"error-{spec.key}", classes="error", markup=False)

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "f-kind":
            self.kind = str(event.value)
            for group in self.query(".group"):
                group.display = group.has_class(f"kind-{self.kind}")

    def on_input_changed(self, event: Input.Changed) -> None:
        key = (event.input.id or "").removeprefix("f-")
        if key not in BY_KEY:
            return
        try:
            parse_field(key, event.value)
            message = ""
        except FormError as exc:
            message = f"Error: {exc}"
        self.query_one(f"#error-{key}", Static).update(message)

    def review(self, values) -> Review:
        staged = self.session.stage(
            self.operation,
            values["name"],
            values,
            kind=self.kind,
            source=self.source,
            initial=self.initial,
        )
        commands = "\n".join(join(["pyrite", *args]) for args in staged.cli_commands())
        return Review.change(
            staged.draft, lambda: self.session.save(staged), commands=f"Equivalent CLI\n{commands}"
        )


class RunForm(FormScreen):
    def __init__(self, editor):
        super().__init__(f"Local run   /   {editor.profile}")
        self.editor = editor
        self.plan = None

    def fields(self) -> ComposeResult:
        members = profile_members(self.editor)
        count = len(members)
        scope = f"All profile materials ({count})" if count else "No materials selected"
        yield from choice("material", "Run scope", _options(members, scope), "")
        yield from text_field("workers", "Workers", hint="Auto · 0 runs serially")
        yield from text_field("max_minutes", "Time budget [min]", hint="No time limit")
        yield from text_field("checkpoints", "Checkpoint directory", hint="Workspace default")
        yield from text_field(
            "trajectories",
            "Trajectory directory (fixed counts)",
            hint="Off · large files if enabled",
        )
        yield section("Saved profile")
        yield Static(profile_summary(self.editor), markup=False)
        yield note("Review the command before launching. Ctrl+C interrupts the foreground run.")

    def review(self, values) -> Review:
        values["material"] = values["material"] or None
        self.plan = RunPlan.prepare(self.editor, **values)
        return Review(
            "Launch local run?", self.plan.summary, self.plan.require_current, launch=True
        )

    def _reviewed(self, confirmed: bool | None) -> None:
        if confirmed:
            self.app.exit(self.plan)
