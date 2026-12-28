"""Terminal-cell layout shared by job status and the live viewers."""

from wcwidth import width as cells
from wcwidth import wrap


def wrap_cell(text, width):
    """Honor explicit line breaks and keep wide glyphs and SGR sequences intact."""
    if width is None:
        return text.split("\n")
    lines = []
    for line in text.split("\n"):
        if cells(line) <= width:
            lines.append(line)
        else:
            lines.extend(wrap(line, max(1, width), break_on_hyphens=False) or [""])
    return lines


def pack(parts, width, *, separator=" · "):
    """Break between complete phrases before wrapping a single long phrase."""
    lines = []
    for part in parts:
        if not part:
            continue
        if lines and cells(lines[-1] + separator + part) <= width:
            lines[-1] += separator + part
        else:
            lines.extend(wrap_cell(part, width))
    return lines


def _table_widths(headers, rows, available):
    natural = [
        max(cells(line) for row in (headers, *rows) for line in row[i].split("\n"))
        for i in range(len(headers))
    ]
    if available is None or sum(natural) <= available:
        return natural
    # Preserve short numeric cells and header words before squeezing long text.
    minimum = [
        min(size, max([5, *(cells(word) for word in header.split())]))
        for size, header in zip(natural, headers, strict=True)
    ]
    if sum(minimum) > available:
        return None
    widths = [min(size, available) for size in natural]
    while sum(widths) > available:
        i = max(range(len(widths)), key=lambda i: widths[i] - minimum[i])
        widths[i] -= 1
    return widths


def _table_row(row, widths, indent):
    columns = [wrap_cell(value, width) for value, width in zip(row, widths, strict=True)]
    lines = []
    for index in range(max(map(len, columns))):
        values = [cell[index] if index < len(cell) else "" for cell in columns]
        padded = [
            value + " " * (width - cells(value))
            for value, width in zip(values, widths, strict=True)
        ]
        lines.append((indent + "  ".join(padded)).rstrip())
    return lines


def format_table(headers, rows, *, indent="", width=None):
    """Aligned columns with hanging cell wraps and a narrow-screen fallback."""
    headers = tuple(str(header) for header in headers)
    string_rows = [tuple(str(value) for value in row) for row in rows]
    available = None if width is None else width - cells(indent) - 2 * (len(headers) - 1)
    widths = _table_widths(headers, string_rows, available)
    if widths is None:
        return "\n\n".join(
            format_fields(list(zip(headers, row, strict=True)), indent=indent, width=width)
            for row in string_rows
        )
    lines = _table_row(headers, widths, indent)
    lines.extend(_table_row(tuple("-" * w for w in widths), widths, indent))
    for row in string_rows:
        lines.extend(_table_row(row, widths, indent))
    return "\n".join(lines)


def format_metrics(headers, rows, width, *, inline=False):
    """Keep values with labels on small screens and transpose wide comparisons."""
    if width is not None and (inline or width < 60):
        lines = []
        for name, *values in rows:
            prefix = f"  {name:<4}  "
            parts = [
                f"{label} {value}"
                for label, value in zip(headers[1:], values, strict=True)
                if value != "—"
            ]
            lines.extend(prefix + part for part in pack(parts, width - cells(prefix)))
        return "\n".join(lines)
    natural = _table_widths(headers, rows, None)
    if width is not None and (width < 80 or sum(natural) + 2 * len(headers) > width):
        names, *rows = zip(*rows, strict=True)
        rows = [(label, *values) for label, values in zip(headers[1:], rows, strict=True)]
        headers = ("METRIC", *names)
    return format_table(headers, rows, indent="  ", width=width)


def format_fields(rows, *, indent="  ", width=None):
    """Aligned labels and values with hanging continuation lines."""
    if not rows:
        return ""
    label_width = max(cells(str(label)) for label, _value in rows)
    pad = indent + " " * (label_width + 2)
    available = None if width is None else width - cells(pad)
    lines = []
    for label, value in rows:
        if width is not None and available is not None and available < 12:
            lines.extend(
                indent + line for line in wrap_cell(str(label), max(1, width - cells(indent)))
            )
            lines.extend(
                indent + "  " + line
                for line in wrap_cell(str(value), max(1, width - cells(indent) - 2))
            )
            continue
        if available is not None and " · " in str(value) and "\n" not in str(value):
            wrapped = pack(str(value).split(" · "), available) or [""]
        else:
            wrapped = wrap_cell(str(value), available)
        head, *rest = wrapped
        padding = " " * (label_width - cells(str(label)) + 2)
        lines.append(f"{indent}{label}{padding}{head}")
        lines.extend(f"{pad}{extra}" for extra in rest)
    return "\n".join(lines)


def material_lines(rows, width):
    """Align short measures and let long activity use the whole next line."""
    names = min(max(cells(row[0]) for row in rows), width // 3)
    counts = max(len(row[2]) for row in rows)
    # Align the numeric column for the whole group, even at the breakpoint
    # where a track would fit a short "done" row but not a "running" row.
    track = all(
        10 + names + cells(accent) + counts + cells(percent) + cells(state) <= width
        for _, accent, _, percent, state, _ in rows
    )
    lines = []
    for label, accent, count, percent, state, activity in rows:
        name = label + " " * (names - cells(label))
        measures = f"{count:>{counts}}  {percent}  {state}"
        line = f"  {name}  {accent}  {measures}" if track else f"  {name}  {measures}"
        if cells(line) > width:
            lines.extend("  " + part for part in pack([label, measures], width - 2, separator="  "))
        elif "\n" not in activity and cells(line) + 2 + cells(activity) <= width:
            lines.append(f"{line}  {activity}".rstrip())
            continue
        else:
            lines.append(line)
        for detail in activity.splitlines():
            lines.extend("    " + part for part in pack(detail.split(" · "), width - 4))
    return "\n".join(lines)
