"""Markdown as terminal text, for an agent's answer in the ``jaz`` console.

:func:`render` turns the Markdown a model writes into lines styled with terminal attributes:
``**bold**`` and ``*italic*`` are shown as such, a code span and a fenced code block in the
colour of Python, a heading in bold, a list item under a bullet, a block quote behind a bar, a
link as its text with the address after it, and a table as a grid with its header in bold.
The markers themselves are not shown. Lines are wrapped at word boundaries to the width given,
so that a caller can indent them, and a line that opens with ``→`` wraps under the text after
the arrow.

Known limitations
-----------------
- **It is a subset, read line by line.** A paragraph keeps the line breaks it was written
  with; an image and raw HTML are shown as written; a block nested in a list item
  or a block quote is shown as text, apart from a table under a list item, which is drawn
  as one at the left edge.
- **A table is one whose second line is its row of dashes**, with as many cells as the
  first has, and it ends at the first line with no ``|`` in it. Its columns are narrowed and their cells wrapped until it fits the width, and a
  table with more columns than fit even at four characters each is shown as written. A row
  with fewer cells than the header is filled out, and one with more loses the rest. A
  ``|`` inside a code span ends the cell unless it is written ``\\|``.
- **Underscores are never emphasis.** ``_x_`` and ``__x__`` are left alone, so that a name
  such as ``__init__.py`` or ``snake_case`` is never restyled. ``*`` and ``**`` are emphasis
  only around whole words: ``un*frigging*believable`` is left alone too.
- **A backslash is an ordinary character**, so ``\\*`` does not stop an emphasis.
- **Code is not syntax-highlighted.**
- **An emoji written as several characters, a flag aside, is not counted as a terminal
  shows it.** A family or an emoji with a skin tone is counted wider, and one with a
  variation selector (a red heart, a keycap) narrower, so a line holding one may be
  broken early or late, and a table row holding one is not as wide as the rows around
  it. The full-screen view counts a family and a flag differently again.
"""

# The emoji limitation is #1917, which has the widths measured. What a terminal shows is
# inferred from wcwidth 0.6.0's `wcswidth`, not observed on one.
#
# Implementation choices, not decided by the user. Hand-written rather than taken from a
# Markdown library, to keep the console's install free of a dependency for what an answer
# usually holds, and because the text here is an agent's answer, not a document: where the two
# differ, the text is left as it was written. That is why the underscore forms and backslash
# escapes are not read at all (see the docstring): a wrong guess restyles a file name, and a
# missed one costs two visible markers.

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator

from . import _console_theme as theme

_RESET = "\x1b[0m"

#: What each kind of text is shown with: terminal attributes as SGR parameters, and the kind
#: of text whose colour it takes in the console's theme (:data:`jaz._console_theme.TOKENS`).
STYLES: dict[str, tuple[str, str | None]] = {
    "bold": ("1", "mark"),
    "italic": ("3", None),
    "strike": ("9", None),
    "code": ("", "python"),
    "heading": ("1", None),
    "title": ("1;4", None),
    "link": ("4", "mark"),
    "address": ("", "muted"),
    "quote": ("3", "muted"),
    "marker": ("", "muted"),
}
# Implementation choices, not decided by the user, who asked (2026-11-23) that the console
# use the website's style: emphasis is bold and teal and a link is teal, as on the website
# (https://github.com/jaz-lang/jaz-website/blob/54bb6d51691d6b90721d7bb292849021921db156/src/styles/starlight.css#L117-L123,
# https://github.com/jaz-lang/jaz-website/blob/16126941bdc064611d2366082cadd0e897f8d078/src/styles/theme.css#L23-L27);
# code is the colour Python has everywhere else in the console; and what recedes (a link's
# address, a quote, a bullet) is the website's grey.


def sgr(*kinds: str) -> str:
    """The escape sequence that starts text of every one of ``kinds``."""
    codes = theme.active().codes
    params = [
        param
        for attributes, colour in (STYLES[kind] for kind in kinds)
        for param in (attributes, codes[colour] if colour else "")
        if param
    ]
    return f"\x1b[{';'.join(params)}m"


_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})\s*([^`]*?)\s*$")
_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
_RULE = re.compile(r"^ {0,3}([-*_])(?:\s*\1){2,}\s*$")
# Not `>>`: a line of a Python session (`>>> x = 1`) is far likelier in an answer here than a
# quote within a quote. And not `+` as a bullet, which with `-` would turn the two sides of an
# unfenced diff into the same list.
_QUOTE = re.compile(r"^ {0,3}>(?!>)\s?(.*)$")
_ITEM = re.compile(r"^(\s*)([-*]|\d{1,9}[.)])\s+(.*)$")

# One inline construct. Tried in this order at each position, so a code span's content is
# never read as emphasis and `**` is tried before `*`.
#
# Emphasis is read more narrowly than CommonMark reads it, which permits `*` emphasis inside
# a word (https://spec.commonmark.org/0.31.2/#emphasis-and-strong-emphasis, examples 355 and
# 356), because a `*` in an agent's answer is as likely a glob, a product or an unpacking as
# a marker. It opens only at the start of a word (after a space or an opening bracket or
# quote, and not before `/`, or before `.` for a single `*`) and closes only at the end of
# one, and `*italic*` holds no other `*`.
_OPENS = r"""(?<![^\s(\[{"'])"""
_CLOSES = r"""(?![^\s.,;:!?)\]}"'])"""
_INLINE = re.compile(
    r"(?P<ticks>`+)(?P<code>.+?)(?P=ticks)(?!`)"
    r"|\[(?P<text>[^\]\n]+)\]\((?P<address>[^)\s]*[/:.#][^)\s]*)\)"
    rf"|{_OPENS}\*\*(?=[^\s*/])(?P<bold>.+?)(?<=[^\s*])\*\*{_CLOSES}"
    rf"|{_OPENS}\*(?=[^\s*/.])(?P<italic>[^*\n]+?)(?<=\S)\*{_CLOSES}"
    rf"|{_OPENS}~~(?=\S)(?P<strike>.+?)(?<=\S)~~{_CLOSES}"
)

_Span = tuple[tuple[str, ...], str]


def render(text: str, width: int) -> list[str]:
    """``text``'s Markdown as lines of terminal text, none wider than ``width`` columns
    unless a single word or a line of code is."""
    lines: list[str] = []
    fence: str | None = None
    source = text.split("\n")
    skip = 0
    for at, line in enumerate(source):
        if fence is not None:
            closing = _FENCE.match(line)
            if closing and closing.group(1).startswith(fence) and not closing.group(2):
                fence = None
            else:
                lines.append(_paint([(("code",), line)]))
            continue
        if skip:
            skip -= 1  # a row of the table drawn at its first line
        elif opening := _FENCE.match(line):
            fence = opening.group(1)
        elif (rows := _table_rows(source, at)) and (
            grid := _table(rows, _aligned(source[at + 1]), width)
        ):
            lines.extend(grid)
            skip = len(rows)
        elif heading := _HEADING.match(line):
            kind = "title" if len(heading.group(1)) == 1 else "heading"
            lines.extend(_wrapped(_inline(heading.group(2), (kind,)), width))
        elif _RULE.match(line):
            lines.append(_paint([(("marker",), "─" * min(width, 40))]))
        elif quote := _QUOTE.match(line):
            bar = [(("marker",), "│ ")]
            lines.extend(_wrapped(_inline(quote.group(1), ("quote",)), width, bar, bar))
        elif item := _ITEM.match(line):
            indent, marker, rest = item.groups()
            # A bullet is drawn as one; a number is kept as written, since a line may begin
            # with one ("2024. A year...") without being an item.
            mark: _Span = (("marker",), "• ") if marker in "-*" else ((), f"{marker} ")
            first = [((), indent), mark]
            hang: list[_Span] = [((), " " * (len(indent) + len(mark[1])))]
            lines.extend(_wrapped(_inline(rest, ()), width, first, hang))
        else:
            indent = line[: len(line) - len(line.lstrip(" "))]
            lead: list[_Span] = [((), indent)] if indent else []
            rest = line[len(indent) :]
            # A line that opens with an arrow, such as an answer under its prompt in a saved
            # session's summary, wraps after the arrow, so the arrow stands out on its own.
            # Executive call (user, 2026-11-30): chosen over writing the answer as a nested
            # list item and over wrapping under the arrow.
            hang = [((), indent + "  ")] if rest.startswith("→ ") else lead
            lines.extend(_wrapped(_inline(rest, ()), width, lead, hang))
    return lines


# A table as GitHub's Markdown has it (https://github.github.com/gfm/#tables-extension-): its
# second line "consists of cells whose only content are hyphens (`-`), and optionally, a
# leading or trailing colon (`:`)"; "The header row must match the delimiter row in the
# number of cells. If not, a table will not be recognized"; a short row has "empty cells
# ... inserted" and of a long one "the excess is ignored". Two departures, which are
# implementation choices, not decided by the user: a table ends here at the first line with
# no bar in it, where there it "is broken at the first empty line, or beginning of another
# block-level structure", so that a sentence written straight under a table is not a row of
# it; and a bar inside a code span ends the cell unless it is escaped, where there escaping
# is how one is written "including inside other inline spans".
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
_CELL_BREAK = re.compile(r"(?<!\\)\|")

#: The narrowest a table's column is made to fit it in the width.
_COLUMN_MIN = 4


def _cells(line: str) -> list[str]:
    """The cells of one line of a table. A tab in one is a space: it would be shown as the
    columns to its next stop, which is not the room the grid gives it."""
    line = line.replace("\t", " ").strip().removeprefix("|")
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [cell.strip().replace("\\|", "|") for cell in _CELL_BREAK.split(line)]


def _table_rows(source: list[str], at: int) -> list[list[str]]:
    """The rows of the table that starts at line ``at`` of ``source``, its header first and
    without its row of dashes; none when no table starts there."""
    if at + 1 >= len(source) or "|" not in source[at]:
        return []
    rule = source[at + 1]
    header = _cells(source[at])
    if (
        "-" not in rule
        or not _TABLE_RULE.match(rule)
        or len(_cells(rule)) != len(header)
    ):
        return []
    rows = [header]
    for line in source[at + 2 :]:
        if "|" not in line or not line.strip():
            break
        cells = _cells(line)
        rows.append((cells + [""] * len(header))[: len(header)])
    return rows


def _aligned(rule: str) -> list[str]:
    """How each column of a table is aligned, from its row of dashes: ``"left"``,
    ``"right"`` or ``"center"``."""
    return [
        "center"
        if cell.startswith(":") and cell.endswith(":")
        else "right"
        if cell.endswith(":")
        else "left"
        for cell in _cells(rule)
    ]


def _cell_lines(spans: list[_Span], width: int) -> list[list[_Span]]:
    """``spans`` as the lines of a cell ``width`` columns wide, broken at spaces, and inside
    a word that is wider than the cell."""
    lines: list[list[_Span]] = [[]]
    used = 0
    for styles, word in _words(spans):
        if word.isspace():
            # Not at the start of a line. One that would end a line is not shown, and breaks
            # it, so the word after it starts the next line rather than joining the one before.
            if used and used + len(word) < width:
                lines[-1].append((styles, word))
                used += len(word)
            elif used:
                lines.append([])
                used = 0
            continue
        while word:
            cells = _columns([(styles, word)])
            if used + cells <= width:
                lines[-1].append((styles, word))
                used += cells
                break
            if used:
                lines.append([])
                used = 0
                continue
            # As much of the word as the cell is wide, and at least a character of it.
            taken = 1
            while (
                taken < len(word) and _columns([(styles, word[: taken + 1])]) <= width
            ):
                taken += 1
            lines[-1].append((styles, word[:taken]))
            word = word[taken:]
            lines.append([])
    return [line for line in lines if line] or [[]]


def _table(rows: list[list[str]], aligns: list[str], width: int) -> list[str]:
    """``rows`` (a header, then the body) as the lines of a grid no wider than ``width``;
    none when even its narrowest columns do not fit."""
    cells = [
        [_inline(cell, ("heading",) if at == 0 else ()) for cell in row]
        for at, row in enumerate(rows)
    ]
    widths = [
        max(1, *(_columns(row[column]) for row in cells))
        for column in range(len(rows[0]))
    ]
    # Each column between a space either side, and a bar before each and after the last.
    room = width - (3 * len(widths) + 1)
    while sum(widths) > room:
        widest = max(range(len(widths)), key=widths.__getitem__)
        if widths[widest] <= _COLUMN_MIN:
            return []
        widths[widest] -= 1

    def rule(left: str, cross: str, right: str) -> str:
        return _paint(
            [(("marker",), left + cross.join("─" * (w + 2) for w in widths) + right)]
        )

    bar = _paint([(("marker",), "│")])
    laid = [
        [_cell_lines(cell, w) for cell, w in zip(row, widths, strict=True)]
        for row in cells
    ]
    # A table with a cell that takes several lines has a rule between its rows, which are
    # otherwise hard to tell apart.
    ruled = any(len(cell) > 1 for row in laid for cell in row)
    lines = [rule("┌", "┬", "┐")]
    for at, row in enumerate(laid):
        if at == 1 or (at > 1 and ruled):
            lines.append(rule("├", "┼", "┤"))
        for part in range(max(len(cell) for cell in row)):
            shown = []
            for cell, w, align in zip(row, widths, aligns, strict=True):
                spans = cell[part] if part < len(cell) else []
                text = _paint(spans)
                # Counted without the spaces a line of the cell ends on, as it is painted.
                ends = "".join(piece for _, piece in spans).rstrip(" ")
                spare = w - _columns([((), ends)])
                before = (
                    spare
                    if align == "right"
                    else spare // 2
                    if align == "center"
                    else 0
                )
                shown.append(f" {' ' * before}{text}{' ' * (spare - before)} ")
            lines.append(bar + bar.join(shown) + bar)
    lines.append(rule("└", "┴", "┘"))
    return lines


def _inline(text: str, styles: tuple[str, ...]) -> list[_Span]:
    """``text`` as spans, each with the styles it is shown in: ``styles``, and those of the
    constructs it lies in."""
    spans: list[_Span] = []
    at = 0
    for found in _INLINE.finditer(text):
        if found.start() > at:
            spans.append((styles, text[at : found.start()]))
        at = found.end()
        if (code := found["code"]) is not None:
            # One space inside each end is not part of the span, as in CommonMark, where it
            # is how a span that starts or ends with a backtick is written
            # (https://spec.commonmark.org/0.31.2/#code-spans).
            if code[:1] == code[-1:] == " " and code.strip():
                code = code[1:-1]
            spans.append(((*styles, "code"), code))
        elif (shown := found["text"]) is not None:
            spans.extend(_inline(shown, (*styles, "link")))
            if found["address"] != shown:
                spans.append(((*styles, "address"), f" ({found['address']})"))
        else:
            kind = found.lastgroup
            assert kind is not None
            spans.extend(_inline(found[kind], (*styles, kind)))
    if at < len(text):
        spans.append((styles, text[at:]))
    return spans


def _wrapped(
    spans: list[_Span],
    width: int,
    first: list[_Span] | None = None,
    hang: list[_Span] | None = None,
) -> Iterator[str]:
    """``spans`` as lines no wider than ``width``, broken at spaces: the first after
    ``first``, each later one after ``hang``."""
    lead = first or []
    line = list(lead)
    used = room = _columns(lead)
    broken = False
    for styles, word in _words(spans):
        cells = _columns([(styles, word)])
        if word.isspace():
            if used == room:
                continue  # spaces before a line's first word (`>   quoted`) are not shown
            if used + cells >= width:
                # The spaces that would end the line are where it breaks, and are not shown.
                broken = True
            else:
                line.append((styles, word))
                used += cells
            continue
        if used > room and (broken or used + cells > width):
            yield _paint(line)
            line = list(hang or [])
            used = room = _columns(line)
        broken = False
        line.append((styles, word))
        used += cells
    yield _paint(line)


def _words(spans: list[_Span]) -> Iterator[_Span]:
    """Each run of spaces and each run of anything else, with its span's styles."""
    for styles, text in spans:
        for word in re.findall(r" +|[^ ]+", text):
            yield styles, word


def _columns(spans: list[_Span]) -> int:
    return sum(
        0
        if unicodedata.category(ch).startswith("M")
        else 2
        if unicodedata.east_asian_width(ch) in "WF"
        else 1
        for _, text in spans
        for ch in text
    )


def _paint(spans: list[_Span]) -> str:
    """``spans`` as terminal text, without the spaces a line would end on."""
    runs: list[_Span] = []
    for styles, text in spans:
        if runs and runs[-1][0] == styles:
            runs[-1] = (styles, runs[-1][1] + text)
        elif text:
            runs.append((styles, text))
    while runs and not runs[-1][1].rstrip(" "):
        runs.pop()
    if runs:
        runs[-1] = (runs[-1][0], runs[-1][1].rstrip(" "))
    return "".join(
        f"{sgr(*styles)}{text}{_RESET}" if styles else text for styles, text in runs
    )
