"""Click parameter types for physical options: bare number or explicit unit string (#810).

A bare number keeps the option's canonical unit and is validated by the wrapped
base type exactly as before. A string carrying a unit (``"0.1 mm"``) is parsed
through :func:`pyrite._units.parse_unit_string`, converted to the canonical
unit, then handed to the same base type, so range checks, their messages, and
Click's help range hint apply to the converted magnitude. Pint stays unimported
until a unit string is seen.

The result is a copy of the base type whose class also mixes in
:class:`_UnitConversion`, so ``isinstance`` checks inside Click (range hints)
and the base type's metavar and name are unchanged.

Comma-separated lists (:func:`unit_csv`, #1333) convert item by item and hand
canonical text to the base type. Units go on every number, including each part
of a ``start:stop:step`` range (``"10 um:50 um:10 um"``), or on none: a bare
number always means the canonical unit, so ``"10,20,30 um"`` would read as
10 angstrom, 20 angstrom, 30 um and is refused. Zero needs no unit. A list
without units reaches the base type byte for byte; text-preserving types
therefore store or relay canonical numbers, never the unit spelling.
"""

from __future__ import annotations

import re
from functools import cache
from types import new_class
from typing import cast

import click

from .._units import parse_unit_string


class _UnitConversion(click.ParamType):
    """Mixin converting ``"<number> <unit>"`` to the canonical float before ``convert``."""

    unit: str
    expected: str
    unit_kind: str | None

    def convert(self, value, param, ctx):
        if isinstance(value, str):
            text = value.strip()
            try:
                float(text)
            except ValueError:
                value = self._to_canonical(text, param, ctx)
        return super().convert(value, param, ctx)

    def _to_canonical(self, text, param, ctx):
        field = param.opts[0] if param is not None and param.opts else "value"
        try:
            magnitude = parse_unit_string(
                text, self.unit, field=field, expected=self.expected, kind=self.unit_kind
            )
            return float(magnitude)
        except (ValueError, TypeError) as exc:
            self.fail(f"{exc}; or give a bare number in {self.unit}", param, ctx)


class _UnitListConversion(_UnitConversion):
    """Mixin converting each number of a comma/colon list to canonical text."""

    def convert(self, value, param, ctx):
        if isinstance(value, str):
            value = self._canonical_list(value, param, ctx)
        return super(_UnitConversion, self).convert(value, param, ctx)

    def _canonical_list(self, value, param, ctx):
        parts = re.split(r"([,:])", value)
        bare = None
        converted = False
        for index in range(0, len(parts), 2):
            text = parts[index].strip()
            if not text:
                continue  # the base type reports missing items
            try:
                number = float(text)
            except ValueError:
                parts[index] = repr(self._to_canonical(text, param, ctx))
                converted = True
            else:
                if number != 0 and bare is None:
                    bare = text
        if not converted:
            return value
        if bare is not None:
            self.fail(
                f"{value!r} mixes bare numbers and units ({bare!r} has no unit); give every "
                f"item and range part a unit, or use bare numbers in {self.unit}",
                param,
                ctx,
            )
        return "".join(parts)


@cache
def _unit_class(base_class: type, mixin: type[_UnitConversion]) -> type[_UnitConversion]:
    return cast(
        "type[_UnitConversion]",
        new_class(f"Unit{base_class.__name__}", (mixin, base_class)),
    )


def unit_float(
    base: click.ParamType | type,
    unit: str,
    expected: str,
    kind: str | None = None,
) -> click.ParamType:
    """Make ``base`` also accept an explicit unit string.

    ``unit`` is the canonical Pint unit the option stores; ``expected`` names
    the dimension in errors (``"length"``). ``kind`` selects the stricter
    ``normalize_unit`` guards (``"angle"``, ``"solid_angle"``, ``"emittance"``)
    so radians, steradians and bare ratios are never implicitly exchanged.
    Declaration shorthand: ``unit_float(POSITIVE_FLOAT, "mm", "length")``.
    """
    return _with_unit(base, _UnitConversion, unit, expected, kind)


def unit_csv(
    base: click.ParamType | type,
    unit: str,
    expected: str,
    kind: str | None = None,
) -> click.ParamType:
    """Make a comma-separated ``base`` also accept a unit on every item.

    Arguments are those of :func:`unit_float`. ``base`` receives canonical
    numeric text, so its domain checks, ``start:stop:step`` expansion and
    text-preserving behavior apply unchanged.
    """
    return _with_unit(base, _UnitListConversion, unit, expected, kind)


def _with_unit(base, mixin, unit, expected, kind) -> click.ParamType:
    source = click.types.convert_type(base)
    unit_class = _unit_class(type(source), mixin)
    clone = unit_class.__new__(unit_class)
    for klass in type(source).__mro__:
        for slot in getattr(klass, "__slots__", ()):
            if hasattr(source, slot):
                setattr(clone, slot, getattr(source, slot))
    getattr(clone, "__dict__", {}).update(getattr(source, "__dict__", {}))
    clone.unit = unit
    clone.expected = expected
    clone.unit_kind = kind
    return clone


def unit_pair(
    base: click.ParamType | type, unit: str, expected: str, kind: str | None = None
) -> click.Tuple:
    """Two-component option (``--size-mm X Y``) whose entries each accept units."""
    item = unit_float(base, unit, expected, kind)
    return click.Tuple((item, item))


def canonical_unit(param_type: click.ParamType) -> str | None:
    """Canonical unit of a unit-aware option type, or ``None``."""
    return param_type.unit if isinstance(param_type, _UnitConversion) else None
