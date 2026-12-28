"""Page a shared status report within a live terminal, leaving full reports intact."""

import shutil
import sys

from .layout import pack, wrap_cell
from .render import _status_blocks, paint, style_states


def _paginate(blocks, limit):
    """Keep a heading with its first row and repeat it after a page break."""
    pages = [[]]
    for heading, lines in blocks:
        if len(heading) >= limit:
            # At extremely small sizes even a heading can span a page.
            lines = [*heading, *lines]
            heading = []
        offset = 0
        while offset < len(lines):
            page = pages[-1]
            gap = int(bool(page and heading))
            room = limit - len(page) - gap - len(heading)
            remaining = len(lines) - offset
            if room < 1 or (room < min(3, remaining) and page):
                pages.append([])
                continue
            if room > 2 and remaining == room + 1:
                room -= 1  # don't strand the last row of a group on its own
            if gap:
                page.append("")
            page.extend(heading)
            page.extend(lines[offset : offset + room])
            offset += room
    return pages


def _report_pages(blocks, width, height, *, prioritize_work):
    """Use space for the report first. Reserve a footer only on overflow."""
    groups = [
        (wrap_cell(heading, width) if heading else [], wrap_cell(body, width))
        for heading, body in blocks
    ]
    count = sum(len(head) + len(body) for head, body in groups) + max(0, len(groups) - 1)
    if count <= height:
        return _paginate(groups, height)
    limit = max(1, height - 1)
    # On short screens put active work ahead of a long metadata block.
    if prioritize_work and len(groups) > 1 and not groups[0][0] and len(groups[0][1]) + 5 > limit:
        groups[0], groups[1] = groups[1], (wrap_cell("JOB SUMMARY", width), groups[0][1])
    return _paginate(groups, limit)


class LiveView:
    """Page position belongs to the viewer, never to a job or SSH stream."""

    def __init__(self):
        self.page = 0
        self.pages = 1

    def key(self, key):
        if key == "v":
            self.page = 0
        elif key in ("n", "b"):
            self.page = (self.page + (1 if key == "n" else -1)) % self.pages

    def frame(self, sections, detail, banner, *, keys_active, role="inactive"):
        width, rows = shutil.get_terminal_size((100, 24))
        height = max(1, rows - 1)  # render_frame terminates the last line
        title, blocks = _status_blocks(sections, detail, width, live=True)
        identity = wrap_cell(title, width)
        hints = [part for line in banner.splitlines() for part in pack(line.split(" · "), width)]
        # Keep the confirmation prompt and job visible. Unusually long state
        # messages and hosts still travel with the report on tiny terminals.
        pinned = min(len(identity), max(1, height - len(hints) - 3))
        shown = min(len(hints), max(1, height - pinned - 3))
        overflow = identity[pinned:] + hints[shown:]
        if overflow:
            blocks = [*blocks, ("", "\n".join(overflow))]
        header = [paint(line, role) for line in hints[:shown]]
        header.append(style_states("\n".join(identity[:pinned])))
        capacity = height - pinned - shown
        if capacity < 1:
            return "\n".join(header[:height])
        pages = _report_pages(
            blocks, width, capacity, prioritize_work=bool(sections.get("PROGRESS"))
        )
        self.pages = len(pages)
        self.page = min(self.page, self.pages - 1) if keys_active else 0
        body = pages[self.page]
        if self.pages > 1 and capacity > 1:
            footer = (
                f"b/n page {self.page + 1}/{self.pages}"
                if keys_active
                else "more · enlarge terminal"
            )
            body.append(paint(wrap_cell(footer, width)[0], "inactive"))
        return "\n".join([*header, style_states("\n".join(body))])


def render_frame(frame, *, tty):
    """Clear only the visible screen. Keep scrollback and append piped snapshots."""
    if tty:
        sys.stdout.write("\x1b[H\x1b[2J" + frame + "\n")
        sys.stdout.flush()
    else:
        print(frame)
        print("─" * 60)
