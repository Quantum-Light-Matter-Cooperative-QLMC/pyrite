"""Shared output and error handling for instrument catalog operations."""

from contextlib import contextmanager

from tomlkit.exceptions import ParseError

from pyrite.console import json as cli_json
from pyrite.console.output import CLIError, emit_json_result


@contextmanager
def catalog_result(schema, json_output, payload):
    """Emit one machine result on success or a structured runtime failure."""
    try:
        yield
    except (ValueError, OSError, ParseError, CLIError) as exc:
        if json_output:
            emit_json_result(cli_json.failure(schema, payload, str(exc)))
        raise CLIError(str(exc)) from None
    if json_output:
        emit_json_result(cli_json.JsonResult(schema, payload))


def curve_summary(curve):
    return {
        "quantity": curve.quantity,
        "abscissa": curve.abscissa,
        "abscissa_unit": curve.abscissa_unit,
        "abscissa_range": curve.abscissa_range,
        "points": len(curve.value),
        "confidential": curve.confidential,
    }


def range_text(summary):
    low, high = summary["abscissa_range"]
    return f"{low:g}–{high:g} {summary['abscissa_unit']}"
