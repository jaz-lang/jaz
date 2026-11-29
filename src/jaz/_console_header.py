"""The header an interactive ``jaz`` session opens with: the name in block letters, the
JAZBERRY landing beside it on a thin rule, and a tagline typed under them.

The berry arrives in one of the :data:`LANDINGS`. :func:`frame` is the header as it stands
a given time after it began, and :func:`duration` is how long it takes to settle. Every
landing ends on the same header.

Known limitations
-----------------
- **The artwork is** :data:`WIDTH` **columns wide.** Each row is cut at the width it is
  drawn for, so on a narrower terminal the berry is the first thing lost. A tagline longer
  than ``WIDTH - 2`` characters makes its own row wider than that.
- **A landing takes under two seconds with the console's own taglines.** A longer tagline
  takes as long as it takes to type.
- **Colours are those of** :mod:`jaz._console_theme`. Without 24-bit colour the berry and
  its shine are the terminal's own magenta and bright magenta.
"""

# Executive calls (user, 2026-11-26), made over rendered mock-ups of each alternative:
#
# - The berry drops in beside the wordmark ("I like the animation in 1 the best"), over a
#   mascot with a face that says the tagline in a speech bubble, and over a berry that
#   rolls across grey letters and turns them berry.
# - A session plays one of three landings, picked at random ("build a version that randomly
#   selects out of A, B, and C"): `bounce`, `thud` and `float`. The fourth shown, in which
#   the letters drop in too, was left out.
# - The letters are drawn as the berry is ("the style of JAZ text and the berry seem a bit
#   mismatched"): the old wordmark's letter shapes without the box-drawing outline it had,
#   so that both are the same square pixels.
# - The berry is one flat colour with seeds and a leaf crown ("the patterns on the berry
#   are ... confusing. Given the pixel nature of it I would just focus on making it clear
#   it's a berry"), over the two-shade facets of the website's low-poly logo.
#
# Implementation choices, not decided by the user:
#
# - The leaves are the teal. The website's logo is the berry all over
#   (https://github.com/jaz-lang/jaz-website/blob/1079fc2d9e8271a4f3bfc30f5a807aa8d9224980/public/jazberry.svg),
#   and at this size leaves in a second shade of it read as part of the fruit. The website
#   keeps white, paper or ink between its teal and its berry
#   (https://github.com/jaz-lang/jaz-website/blob/16126941bdc064611d2366082cadd0e897f8d078/src/styles/theme.css#L29-L31),
#   which is what the empty row of pixels under the crown is for
#   (`test_no_leaf_touches_the_berry`). The mock-ups had a switch between the two and the
#   user chose neither.
# - The seeds are gaps, so they are the terminal's background, whatever it is.
# - The rule is one thin line where the old one was double, and grey as it was.
# - The timings, and that the shine and the sparkle from the first mock-up end every
#   landing.
# - The tagline is typed while the berry lands, at the 0.03 s a character it was typed at
#   when nothing else moved.
#
# Each pixel is half a character cell: `▀` is the upper half block, `▄` the lower half
# and `█` the full block, and `▁`, which the rule dips to, the lower one eighth
# (https://www.unicode.org/Public/16.0.0/ucd/NamesList.txt, 2580 to 2588). A cell is about twice as tall as
# it is wide in most terminal fonts (inferred from the fonts this was looked at in, not a
# rule), which is what makes half of one a square.
#
# The colours without 24-bit colour: SGR 35 is "Set foreground color to Magenta", and 95 the
# same among the "aixterm colors [that] are the bright versions of the ISO colors"
# (https://invisible-island.net/xterm/ctlseqs/ctlseqs.html, "Functions using CSI, ordered by
# the final character(s)", under `CSI Pm m`).

from __future__ import annotations

import math
from collections.abc import Sequence

from . import _console_theme as theme

#: The ways the berry arrives: it drops and hops once (``bounce``), drops so hard that the
#: rule dips and each letter jumps in turn (``thud``), or drifts down on its leaves
#: (``float``).
LANDINGS: tuple[str, ...] = ("bounce", "thud", "float")

#: The seconds between two frames.
FRAME = 0.05

#: The rows of text :func:`frame` returns, and the columns the artwork takes.
ROWS = 10
WIDTH = 50

#: Seconds before the tagline's first character, and for each one after it.
_TYPING_STARTS = 0.15
_TYPING_STEP = 0.03

_Sprite = tuple[str, ...]

# One character a pixel: `a` the berry, `l` a leaf, `o` a seed (a gap), `.` nothing.
_BERRY: _Sprite = (
    ".....l.....",
    ".ll..l..ll.",
    "..lllllll..",
    "...........",
    ".aaaaaaaaa.",
    "aaoaaoaaoaa",
    "aaaaaaaaaaa",
    "aaaoaaaoaaa",
    ".aaaaaaaaa.",
    "..aaaoaaa..",
    "...aaaaa...",
    "....aaa....",
)
#: The first row of `_BERRY` that is fruit.
_FRUIT_ROW = 4
_LETTERS: tuple[_Sprite, ...] = (
    (
        "...aaaaa",
        "...aaaaa",
        ".....aa.",
        ".....aa.",
        ".....aa.",
        ".....aa.",
        ".....aa.",
        "aa...aa.",
        "aa...aa.",
        "aa...aa.",
        "aaaaaaa.",
        ".aaaaa..",
    ),
    (
        "..aaaa..",
        ".aaaaaa.",
        "aa....aa",
        "aa....aa",
        "aa....aa",
        "aa....aa",
        "aaaaaaaa",
        "aaaaaaaa",
        "aa....aa",
        "aa....aa",
        "aa....aa",
        "aa....aa",
    ),
    (
        "aaaaaaaa",
        "aaaaaaaa",
        "......aa",
        ".....aaa",
        "....aaa.",
        "...aaa..",
        "..aaa...",
        ".aaa....",
        "aaa.....",
        "aa......",
        "aaaaaaaa",
        "aaaaaaaa",
    ),
)


def _without_rows(sprite: _Sprite, *rows: int) -> _Sprite:
    return tuple(line for at, line in enumerate(sprite) if at not in rows)


def _with_leaves(sprite: _Sprite, leaves: _Sprite) -> _Sprite:
    return (*leaves, *sprite[len(leaves) :])


# A pixel taller as it falls, one shorter as it lands, and two shorter and one wider when it
# lands hard. Each change is to rows and columns of the fruit that hold no seed.
_STRETCHED = (*_BERRY[:7], *_BERRY[6:])
_SQUASHED = _without_rows(_BERRY, 6)
_FLAT = tuple(line[:5] + line[4:] for line in _without_rows(_BERRY, 6, 8))
# The leaves as wings, raised and spread.
_WINGS_UP = _with_leaves(_BERRY, (".l...l...l.", "..l..l..l..", "...lllll..."))
_WINGS_OUT = _with_leaves(_BERRY, (".....l.....", ".....l.....", ".lllllllll."))

# Where things stand, in columns and in pixels down from the top of the header: the
# letters and the berry on the pixels from `_TOP` to `_GROUND`, with two pixels of room
# above them for a letter to jump into.
_INDENT = 4
_LETTER_PITCH = 10
_BERRY_AT = 36
_TOP = 2
_GROUND = 14
_RULE_ROW = 7
_RULE_ENDS = 48
_SPARKLE_AT = (0, 49)
_TAGLINE_AT = (9, 2)

#: The tick each landing's berry is at rest from, after which the shine crosses it.
_SETTLED = {"bounce": 18, "thud": 14, "float": 22}
#: Ticks from rest to the shine, the shine's own, from rest to the sparkle, and the
#: sparkle's own.
_SHINE_AFTER, _SHINE_TICKS = 2, 6
_SPARKLE_AFTER, _SPARKLE_TICKS = 6, 8

#: The kind of text (:data:`jaz._console_theme.TOKENS`) each pixel is drawn as.
_KINDS = {"a": "agent", "h": "shine", "l": "mark"}


def _fall(tick: int, first: int, last: int, start: int, end: int) -> int:
    """Where something falling from ``start`` to ``end`` is at ``tick``: faster as it goes."""
    share = (tick - first) / (last - first + 1)
    return round(start + (end - start) * share * share)


def _hop(tick: int, first: int, ticks: int, height: int) -> int:
    return round(height * math.sin(math.pi * (tick - first) / ticks))


def _berry(landing: str, tick: int) -> tuple[_Sprite, int, int] | None:
    """The berry at ``tick`` of ``landing``: its shape, how far right of its place it is,
    and the pixel its first row is on. ``None`` before it comes into view."""
    if tick < 2:
        return None
    if tick >= _SETTLED[landing]:
        return _BERRY, 0, _TOP
    if landing == "float":
        if tick >= 20:
            return _SQUASHED, 0, _TOP + 1
        share = (tick - 2) / 18
        wings = _WINGS_UP if tick % 4 < 2 else _WINGS_OUT
        sway = round(1.2 * math.sin(math.pi * (tick - 2) / 6))
        return wings, sway, round(-12 + 14 * (1 - (1 - share) ** 1.4))
    if tick < 8:
        return _STRETCHED, 0, _fall(tick, 2, 7, -13, _TOP - 1)
    if landing == "thud":
        return (_FLAT, 0, _TOP + 2) if tick < 12 else (_STRETCHED, 0, _TOP - 1)
    if tick < 10 or tick >= 16:
        return _SQUASHED, 0, _TOP + 1
    return _BERRY, 0, _TOP - _hop(tick, 10, 6, 2)


def _letter_tops(landing: str, tick: int) -> tuple[int, int, int]:
    """The pixel each letter's first row is on: a hard landing reaches the Z first."""
    if landing != "thud":
        return (_TOP, _TOP, _TOP)
    jump = (1, 2, 1)
    j, a, z = (
        _TOP - (jump[tick - first] if 0 <= tick - first < len(jump) else 0)
        for first in (13, 11, 9)
    )
    return (j, a, z)


def _shone(sprite: _Sprite, step: int) -> _Sprite:
    """``sprite`` with the shine ``step`` ticks into its way across the fruit. It crosses a
    whole cell at a time, both of the cell's pixels, so that no cell is two colours."""
    return tuple(
        "".join(
            "h" if pixel == "a" and (x + (y - _FRUIT_ROW) // 2) // 2 == step else pixel
            for x, pixel in enumerate(line)
        )
        for y, line in enumerate(sprite)
    )


def _typed(tagline: str, elapsed: float) -> str:
    if math.isinf(elapsed):
        return tagline
    return tagline[: max(0, int((elapsed - _TYPING_STARTS) / _TYPING_STEP + 1e-9))]


def _last_tick(landing: str, tagline: str) -> int:
    """The first tick at which nothing of the header moves any more."""
    sparkle_ends = _SETTLED[landing] + _SPARKLE_AFTER + _SPARKLE_TICKS
    typed = _TYPING_STARTS + len(tagline) * _TYPING_STEP
    return max(sparkle_ends, math.ceil(typed / FRAME - 1e-9))


def duration(landing: str, tagline: str) -> float:
    """The seconds ``landing`` takes with ``tagline``: from its first frame until the berry
    is still, the sparkle has gone and the tagline is typed.

    Raises ``KeyError`` for a ``landing`` that is not one of :data:`LANDINGS`.
    """
    return _last_tick(landing, tagline) * FRAME


def _pixels(landing: str, tick: int) -> list[list[str]]:
    """The artwork at ``tick`` of ``landing``, a row of pixels at a time: each pixel a key
    of ``_KINDS``, or a space where there is none."""
    pixels = [[" "] * WIDTH for _ in range(_GROUND)]

    def stamp(sprite: Sequence[str], left: int, top: int) -> None:
        for y, line in enumerate(sprite, top):
            for x, pixel in enumerate(line, left):
                if 0 <= y < _GROUND and 0 <= x < WIDTH and pixel not in ".o":
                    pixels[y][x] = pixel

    for at, (letter, top) in enumerate(
        zip(_LETTERS, _letter_tops(landing, tick), strict=True)
    ):
        stamp(letter, _INDENT + at * _LETTER_PITCH, top)
    berry = _berry(landing, tick)
    if berry is not None:
        sprite, right, top = berry
        shine = tick - _SETTLED[landing] - _SHINE_AFTER
        if 0 <= shine < _SHINE_TICKS:
            sprite = _shone(sprite, shine)
        stamp(sprite, _BERRY_AT + right, top)
    return pixels


def frame(
    landing: str, tagline: str, elapsed: float, *, columns: int, styled: bool
) -> str:
    """The header ``elapsed`` seconds after it began, as :data:`ROWS` rows of text with a
    newline after each, cut to ``columns`` columns. ``styled`` writes it in the colours of
    the theme in use.

    At or after :func:`duration` it is the header at rest, which ``math.inf`` asks for
    outright. Raises ``KeyError`` for a ``landing`` that is not one of :data:`LANDINGS`.
    """
    last = _last_tick(landing, tagline)
    tick = last if math.isinf(elapsed) else min(int(elapsed / FRAME + 1e-9), last)
    pixels = _pixels(landing, tick)

    # A row is a list of (character, kind) cells, the kind empty for a blank.
    rows: list[list[tuple[str, str]]] = []
    for upper, lower in zip(pixels[::2], pixels[1::2], strict=True):
        row = []
        for above, below in zip(upper, lower, strict=True):
            if above == below:
                row.append(("█" if above != " " else " ", _KINDS.get(above, "")))
            elif below == " ":
                row.append(("▀", _KINDS[above]))
            else:
                # A cell holds one colour. No frame has a cell of two
                # (`test_no_cell_is_two_colours`), and one that did would be drawn in its
                # lower pixel's.
                row.append(("▄" if above == " " else "█", _KINDS[below]))
        rows.append(row)
    rows += [[] for _ in range(ROWS - len(rows))]

    def write(row: int, column: int, text: str, kind: str) -> None:
        cells = rows[row]
        cells += [(" ", "")] * (column + len(text) - len(cells))
        cells[column : column + len(text)] = [(char, kind) for char in text]

    dipped = landing == "thud" and 8 <= tick < 12
    write(_RULE_ROW, _INDENT, "─" * (_RULE_ENDS - _INDENT), "muted")
    if dipped:
        write(_RULE_ROW, _BERRY_AT, "▁" * (_RULE_ENDS - _BERRY_AT), "muted")
    sparkle = tick - _SETTLED[landing] - _SPARKLE_AFTER
    if 0 <= sparkle < _SPARKLE_TICKS:
        write(*_SPARKLE_AT, "✦" if 2 <= sparkle < _SPARKLE_TICKS - 2 else "·", "agent")
    write(*_TAGLINE_AT, _typed(tagline, elapsed), "mark")

    lines = []
    for cells in rows:
        cells = cells[: max(columns, 0)]
        while cells and cells[-1][0] == " ":
            cells.pop()
        line, run, run_kind = "", "", ""
        for char, kind in [*cells, ("", "end")]:
            if kind != run_kind and run:
                line += theme.paint(run_kind, run) if styled and run_kind else run
                run = ""
            run, run_kind = run + char, kind
        lines.append(line)
    return "".join(f"{line}\n" for line in lines)
