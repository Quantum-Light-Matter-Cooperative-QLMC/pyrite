"""Map typed CLI input errors to form controls without importing Textual."""

import click


class FormError(ValueError):
    """Invalid editor input. The first failing control receives keyboard focus."""

    def __init__(self, message, fields=None):
        self.fields = dict(fields or {})
        super().__init__(message)


def convert_field(key, label, parser, raw):
    """Keep the CLI's units and domain errors, adding the visible field label."""
    try:
        return parser.convert(raw, None, None)
    except click.BadParameter as exc:
        raise FormError(f"{label}: {exc.message}", {key: exc.message}) from None
