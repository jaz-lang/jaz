"""The colours of the ``jaz`` console: the JAZ website's palette, as terminal text.

Each kind of text the console shows has one colour, and :data:`TOKENS` says which:

- ``agent``: a prompt for the agent and the mark over its answer, in the website's berry;
- ``python``: Python, whether typed at the prompt, inside a prompt's ``{braces}`` or in an
  answer's code, in the website's teal;
- ``command``: a slash command, in the teal on a pale fill of it;
- ``mark``: what gives the screen its structure (a step's rail and ``✓``, a menu's pointer,
  emphasis, a link), in the teal;
- ``muted``: what is beside the point (a prompt's ``>>> ``, a step's number and time, a
  hint), in the website's one grey;
- ``error``: an error the console reports, in the terminal's own red;
- ``shine``: the light that crosses the berry in the header's artwork
  (:mod:`jaz._console_header`), in the berry mixed toward white.

:func:`active` is the theme in use, which :func:`detect` chooses for a session.

Known limitations
-----------------
- **The website's own colours need a terminal that says it shows 24-bit colour**, by
  ``COLORTERM=truecolor`` or ``24bit``, and that says what its background is. On any other,
  the terminal's own magenta, cyan and dim stand in for the berry, the teal and the grey,
  and follow the terminal's theme. ``COLORTERM`` is often not passed on by ``ssh`` or
  ``sudo``.
- **The background is asked of the terminal once, when an interactive session starts**, and
  the answer is waited for at most half a second. Keys typed between the start of ``jaz`` and
  the answer are lost. An answer that comes later than that is read as if it had been
  typed. A session whose input is not a terminal, or that runs in the background, does not
  ask.
"""

# Executive call (user, 2026-11-23): "make sure all of the console uses the style (color and
# all) as defined in the jaz-website", with a prompt for the agent in an "agent" colour, the
# text in its `{}` in "the python color", "repl commands ... of non-white color" and a slash
# command "of different color". This replaced colours taken from the terminal's own 16,
# which followed its theme.
#
# Executive call (user, 2026-11-26): a slash command stays the teal on the pale teal fill
# the website gives a pill (`--jaz-accent-soft`,
# https://github.com/jaz-lang/jaz-website/blob/16126941bdc064611d2366082cadd0e897f8d078/src/styles/theme.css#L51-L58),
# "Keep as is", over a stronger fill and a third colour. The website has two hues and
# derives every other colour from them, so a command had been given no third; asked
# because the fill is then all that tells `/login` from Python, at a contrast with the
# background of 1.17:1 on `#000000`, 1.28:1 on `#1e1e1e` and 1.13:1 on `#ffffff` (WCAG
# contrast ratio, computed from the values below).
#
# Implementation choices, not decided by the user:
#
# - "repl commands" is read as the Python a user types, which is why that is the teal.
# - Which token each kind of text takes (`TOKENS`). The website spends its berry on `invoke`
#   and its teal on keywords, links, emphasis and controls, and has one grey for "REPL output
#   and prompts, comments, line numbers, small metadata"
#   (https://github.com/jaz-lang/jaz-website/blob/16126941bdc064611d2366082cadd0e897f8d078/src/styles/theme.css#L13-L34,
#   .../src/styles/theme.css#L89-L95 at the same commit). So the agent is berry and Python is
#   teal.
# - A step's rail and `✓` are teal and its number and time grey, as the website's replay of the
#   console draws them
#   (https://github.com/jaz-lang/jaz-website/blob/433b3c011ca5f9d0fb9a50f700e886304322bc02/src/components/ConsoleDemo.astro#L310-L324).
# - An error stays red: the website keeps red for danger and defines no red of its own
#   (https://github.com/jaz-lang/jaz-website/blob/54bb6d51691d6b90721d7bb292849021921db156/src/styles/starlight.css#L43-L45).
# - The website's ink is not written: the terminal's own foreground is the ink, since its
#   background is the page.
# - Without 24-bit colour, or without knowing the background, the terminal's own 16 and not
#   a fixed colour: which of them is readable depends on a background the console does not
#   know there. On white, the dark palette's grey would be at 1.76:1 and its teal at 2.29:1
#   (WCAG contrast ratio, computed from the values below).
#
# `COLORTERM`: "VTE, Konsole and iTerm2 all advertise truecolor support by placing
# `COLORTERM=truecolor` in the environment", S-Lang checks for "truecolor" or "24bit", and "by
# default it is not forwarded via sudo, ssh, etc"
# (https://github.com/termstandard/colors#checking-for-colorterm).

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TextIO

_RESET = "\x1b[0m"


@dataclass(frozen=True)
class Palette:
    """One of the website's two sets of colours, each ``#rrggbb``."""

    berry: str
    teal: str
    grey: str
    ink: str
    #: The surface a box is drawn on, and the one a step deeper.
    cell: str
    raised: str
    #: How much of the teal is in the pale fill, the rest being the background.
    soft: float


# The values of `--jaz-berry`, `--jaz-accent`, `--jaz-fg-subtle`, `--jaz-fg`, `--jaz-bg` and
# `--jaz-bg-subtle`, and the share of the accent in `--jaz-accent-soft`, in each theme
# (https://github.com/jaz-lang/jaz-website/blob/16126941bdc064611d2366082cadd0e897f8d078/src/styles/theme.css#L133-L176
# for the dark one, .../src/styles/theme.css#L35-L95 for the light). The website mixes the
# fill with `color-mix(in srgb, …)`; `_mix` blends the two colours channel by channel.
DARK = Palette(
    berry="#ff80c1",
    teal="#36bcc6",
    grey="#cabfd4",
    ink="#f1ecf3",
    cell="#1a161f",
    raised="#211c27",
    soft=0.14,
)
LIGHT = Palette(
    berry="#b6397a",
    teal="#105c66",
    grey="#6e6872",
    ink="#17131b",
    cell="#ffffff",
    raised="#f4efeb",
    soft=0.08,
)

#: The colour each kind of text takes: a website token, ``shine`` for a tint of one, or
#: ``red`` for the terminal's own.
TOKENS: Mapping[str, str] = {
    "agent": "berry",
    "python": "teal",
    "command": "teal on soft",
    "mark": "teal",
    "muted": "grey",
    "error": "red",
    "shine": "shine",
}

#: How much of the berry is in the shine, the rest being white.
_SHINE_SHARE = 0.55
# An implementation choice, not decided by the user. The website derives a tint from a hue
# with `color-mix` and picks none by hand
# (https://github.com/jaz-lang/jaz-website/blob/16126941bdc064611d2366082cadd0e897f8d078/src/styles/theme.css#L33-L34),
# so the shine is the berry mixed, and toward white in both palettes: lighter than the berry
# is what reads as light on it, whichever way the background lies.


@dataclass(frozen=True)
class Theme:
    """How each kind of text is shown.

    ``codes`` holds, for each key of :data:`TOKENS`, the SGR parameters that start it in text
    written to a terminal. ``styles`` holds the same as prompt_toolkit styles, and those of
    the full-screen view's own parts: ``hover`` (the line under the mouse), ``step`` (an
    agent's steps as they run, the line they contract to, and their rail),
    ``steps.<part>.<level>`` (the parts
    of a step shown in full: its ``ink``, a ``keyword``, ``invoke``, and the ``grey`` of a
    comment and of what the step printed, at level ``1`` for a turn's own steps and ``2``
    for a sub-agent's, which are dimmer), ``band.agent`` and ``band.python``
    (the band behind a line the user entered, empty where there is none), and the completion
    menu (``menu``, ``menu.current``, ``menu.meta``, and its scrollbar's ``menu.track`` and
    ``menu.thumb``, each empty to leave prompt_toolkit's).
    """

    codes: Mapping[str, str]
    styles: Mapping[str, str]
    #: Whether the colours are 24-bit ones, which the view has to be drawn in to show.
    truecolor: bool = False

    def sgr(self, kind: str, *, bold: bool = False) -> str:
        """The escape sequence that starts ``kind`` of text."""
        return f"\x1b[{'1;' if bold else ''}{self.codes[kind]}m"

    def paint(self, kind: str, text: str, *, bold: bool = False) -> str:
        """``text`` as ``kind`` of text, with the reset after it."""
        return f"{self.sgr(kind, bold=bold)}{text}{_RESET}"


def _channels(colour: str) -> tuple[int, int, int]:
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def _mix(colour: str, ground: str, share: float) -> str:
    """``share`` of ``colour`` in ``ground``."""
    return "#" + "".join(
        f"{round(a * share + b * (1 - share)):02x}"
        for a, b in zip(_channels(colour), _channels(ground), strict=True)
    )


#: How much of the grey an agent's steps keep, the rest being the background.
_STEP_SHARE = 0.75

#: How much of its colour each part of a step shown in full keeps, at each level: a hue and
#: the ink, then the grey.
_STEP_SHARES = ((0.8, 0.7), (0.6, 0.5))
# Implementation choices, not decided by the user, who asked (2026-11-25) to "make
# everything in steps dimmer, and subagent steps even dimmer": the shares, and that the grey
# (a comment, what a step printed) keeps less than the ink, so that output stays behind the
# code that printed it. On the dark palette the dimmest, a sub-agent's grey, is at 3.44:1
# on the cell and the ink of a turn's own steps at 10.07:1; on the light one the same two
# are at 2.06:1 and 9.87:1, since a grey mixed toward white loses contrast faster (WCAG
# contrast ratios, computed from the palettes above).
#
# Without 24-bit colour (`ANSI`) there is one grey and one faint to dim with. `dim` is
# written as SGR 2 (observed: prompt_toolkit 3.0.52, `Vt100_Output`'s escape codes;
# https://github.com/prompt-toolkit/python-prompt-toolkit/blob/3.0.52/src/prompt_toolkit/output/vt100.py#L288-L289).
# How faint a terminal draws it is the terminal's own choice, and has not been looked at in
# one.


def _is_light(colour: str) -> bool:
    red, green, blue = _channels(colour)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue > 127.5


def site_theme(palette: Palette, background: str | None = None) -> Theme:
    """The theme of ``palette``, for a terminal whose background is ``background`` (the
    palette's own, when the terminal did not say)."""
    ground = background or palette.cell
    soft = _mix(palette.teal, ground, palette.soft)
    colours = {
        "berry": palette.berry,
        "teal": palette.teal,
        "grey": palette.grey,
        "soft": soft,
        "shine": _mix(palette.berry, "#ffffff", _SHINE_SHARE),
    }

    def code(token: str) -> str:
        if token == "red":
            return "91"
        fore, _, back = token.partition(" on ")
        params = "38;2;{};{};{}".format(*_channels(colours[fore]))
        if back:
            params += ";48;2;{};{};{}".format(*_channels(colours[back]))
        return params

    def style(token: str) -> str:
        if token == "red":
            return "fg:ansibrightred"
        fore, _, back = token.partition(" on ")
        return f"fg:{colours[fore]}" + (f" bg:{colours[back]}" if back else "")

    return Theme(
        codes={kind: code(token) for kind, token in TOKENS.items()},
        styles={
            **{kind: style(token) for kind, token in TOKENS.items()},
            "hover": f"bg:{soft}",
            # Implementation choices, not decided by the user: the steps are the grey at
            # `_STEP_SHARE` of its strength on the background, and each band is its hue at
            # the share the website gives the pale teal fill (`Palette.soft`).
            "step": f"fg:{_mix(palette.grey, ground, _STEP_SHARE)}",
            **{
                f"steps.{part}.{level}": f"fg:{_mix(colour, ground, share)}"
                for level, (strong, faint) in enumerate(_STEP_SHARES, 1)
                for part, colour, share in (
                    ("ink", palette.ink, strong),
                    ("keyword", palette.teal, strong),
                    ("invoke", palette.berry, strong),
                    ("grey", palette.grey, faint),
                )
            },
            "band.agent": f"bg:{_mix(palette.berry, ground, palette.soft)}",
            "band.python": f"bg:{soft}",
            "menu": f"bg:{palette.raised} fg:{palette.ink}",
            # The label on a filled teal control is the cell's colour
            # (.../src/styles/theme.css#L59-L61 at the commit above).
            "menu.current": f"noreverse bg:{palette.teal} fg:{palette.cell}",
            "menu.meta": f"bg:{palette.raised} fg:{palette.grey}",
            "menu.track": f"bg:{palette.raised}",
            "menu.thumb": f"bg:{palette.grey}",
        },
        truecolor=True,
    )


#: The terminal's own colours standing in for the website's.
ANSI = Theme(
    codes={
        "agent": "35",
        "python": "36",
        "command": "7;36",
        "mark": "36",
        "muted": "2",
        "error": "91",
        "shine": "95",
    },
    styles={
        "agent": "fg:ansimagenta",
        "python": "fg:ansicyan",
        "command": "fg:ansicyan reverse",
        "mark": "fg:ansicyan",
        "muted": "fg:ansibrightblack",
        "error": "fg:ansibrightred",
        "shine": "fg:ansibrightmagenta",
        "hover": "bg:ansibrightblack fg:ansiwhite",
        "step": "fg:ansibrightblack",
        # The terminal's one faint for a turn's own steps and its grey for what they
        # printed; a sub-agent's steps all in the grey, which is as dim as these 16 go.
        "steps.ink.1": "dim",
        "steps.keyword.1": "fg:ansicyan dim",
        "steps.invoke.1": "fg:ansimagenta dim",
        "steps.grey.1": "fg:ansibrightblack",
        "steps.ink.2": "fg:ansibrightblack",
        "steps.keyword.2": "fg:ansibrightblack",
        "steps.invoke.2": "fg:ansibrightblack",
        "steps.grey.2": "fg:ansibrightblack",
        # No band: a fill is a colour a little off the background, which is not known here.
        "band.agent": "",
        "band.python": "",
        "menu": "",
        "menu.current": "",
        "menu.meta": "",
        "menu.track": "",
        "menu.thumb": "",
    },
)

# What is in use until a session chooses: the one that asks nothing of the terminal.
_active = ANSI


def active() -> Theme:
    """The theme in use."""
    return _active


def use(theme: Theme) -> None:
    """Make ``theme`` the one in use."""
    global _active
    _active = theme


def sgr(kind: str, *, bold: bool = False) -> str:
    """:meth:`Theme.sgr` of the theme in use."""
    return _active.sgr(kind, bold=bold)


def paint(kind: str, text: str, *, bold: bool = False) -> str:
    """:meth:`Theme.paint` of the theme in use."""
    return _active.paint(kind, text, bold=bold)


def detect(stdin: TextIO, stdout: TextIO) -> Theme:
    """The theme for a session on these streams: the website's colours, in the palette
    that suits the terminal's background, where the terminal says it shows 24-bit colour and
    what its background is; else the terminal's own."""
    if os.environ.get("COLORTERM") not in ("truecolor", "24bit"):
        return ANSI
    background = _background(stdin, stdout)
    if background is None:
        return ANSI
    return site_theme(LIGHT if _is_light(background) else DARK, background)


#: How long the terminal's answer about its background is waited for, in seconds.
_REPLY_WAIT = 0.5

_COLOUR_REPLY = re.compile(
    rb"\x1b\]11;rgba?:([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})"
)
_ATTRIBUTES_REPLY = re.compile(rb"\x1b\[\?[0-9;]*c")


def _background(stdin: TextIO, stdout: TextIO) -> str | None:
    """The terminal's background colour as ``#rrggbb``, or ``None`` when it does not say or
    the streams are not a terminal that can be asked."""
    # Asked with OSC 11: "If a "?" is given rather than a name or RGB specification, xterm
    # replies with a control sequence of the same form"
    # (https://invisible-island.net/xterm/ctlseqs/ctlseqs.html, "Operating System Commands").
    # A terminal that does not know the question says nothing, so a second question every
    # terminal answers is sent after it, and its answer ends the wait: `CSI c`, "request
    # attributes from terminal", answered `CSI ? 1 ; 2 c` or the like (same page, "Functions
    # using CSI"). Inferred, not on that page: that the colour comes back as
    # `rgb:RRRR/GGGG/BBBB` with one to four hexadecimal digits each (the page says only "as
    # per XParseColor"), and that every terminal answers `CSI c`. Not run in a terminal
    # application: observed on a pty whose other end answered as written here
    # (tests/test_console_theme.py), macOS, CPython 3.14.3. Observed there too: an answer
    # that comes after the wait is echoed to the screen and is the next input read.
    try:
        import select
        import termios
        import tty

        if not (stdin.isatty() and stdout.isatty()):
            return None
        fd = stdin.fileno()
        # A process in the background is stopped for changing the terminal's mode: "If
        # tcsetattr() is called from a process which is a member of a background process
        # group on a fildes associated with its controlling terminal", then unless it
        # blocks or ignores the signal, "a SIGTTOU signal shall be sent to the process
        # group"
        # (https://pubs.opengroup.org/onlinepubs/9699919799/functions/tcsetattr.html,
        # DESCRIPTION). Observed (macOS, CPython 3.14.3): asked from a background group on
        # a pty, the process was stopped by SIGTTOU. A terminal that is not this
        # process's controlling one has no such rule, and cannot be asked for its
        # foreground group either (observed there: `tcgetpgrp` raises ENOTTY).
        try:
            if os.tcgetpgrp(fd) != os.getpgrp():
                return None
        except OSError:
            pass
        saved = termios.tcgetattr(fd)
    except Exception:  # noqa: BLE001 - no termios (Windows), or streams that only say they are terminals
        return None
    reply = b""
    try:
        # Without echo or line editing, so that the answer is neither shown nor held back
        # for an Enter. Ctrl-C still interrupts.
        tty.setcbreak(fd)
        stdout.write("\x1b]11;?\x1b\\\x1b[c")
        stdout.flush()
        deadline = time.monotonic() + _REPLY_WAIT
        while not _ATTRIBUTES_REPLY.search(reply):
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                break
            chunk = os.read(fd, 1024)
            if not chunk:
                break
            reply += chunk
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    found = _COLOUR_REPLY.search(reply)
    if found is None:
        return None
    return "#" + "".join(
        f"{round(int(digits, 16) * 255 / (16 ** len(digits) - 1)):02x}"
        for digits in found.groups()
    )
