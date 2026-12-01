"""The full-screen ``jaz`` console: what ``jaz`` starts at a terminal.

The same session as the plain console (``jaz --plain``) — the same two modes, slash commands
and Python — drawn on the terminal's alternate screen, so that what is on screen can change
after it was written:

- **The entry is framed at the foot of the screen**, between two rules, with a status row
  under it that says what the line being typed is and, at its right, the session's model.
  The transcript takes the rows above.
- **A rail down the left of the transcript says whose rows they are**, and a blank row
  is between one kind of block and the next. A line the user
  entered has a heavy one (``┃``). For a prompt and for Python the
  rail is in the colour of the line's kind, on a band of that tint where the terminal
  shows 24-bit colour; a command's is grey, with no band. An agent's steps have a
  dotted one (``┊``) and are dimmer than the rest. What came back (an answer, what a line printed, a
  value, a traceback) has none, and is indented to the same column.
- **A line shows whose it is as it is typed.** A prompt for the agent, Python and a slash
  command each have a colour (:mod:`jaz._console_theme`), and the prompt, the rules and the
  status row take the colour of what the line is: the agent's in text mode, Python's in
  Python mode.
- **``!`` on an empty line switches the mode as it is typed**, and in Python mode so do
  ``Esc``, ``Backspace`` and ``Ctrl-U`` on an empty line, back to text.
- **A prompt may be several lines.** ``\\`` then ``Enter``, ``Ctrl-J`` or ``Alt-Enter`` adds
  a line, and a pasted block goes in whole: in text mode several lines are one prompt,
  whatever the first starts with, short of a ``!``. The braces of what was pasted reach the
  agent as braces and not as interpolations. In Python mode a pasted block's lines are
  entered one after another, until the last or until ``Ctrl-C``.
- **Text is selected with the mouse and copied when the button is released**, wherever on
  the screen that is. A double click selects a word and a triple click a row. At a prompt
  ``Ctrl-C`` copies the selection again and clears it, and so do the next press of the
  mouse and whatever is typed next. What is copied leaves out the indentation the selected
  lines share, and a line the view broke at its edge is one line again.
- **What a line gave back has a** ``copy`` **chip at the end of its first row.** An answer's
  copies it as the agent returned it, its Markdown unrendered (``/copy`` does the same from
  the keyboard). The chip of anything else copies the whole block as text, without its
  colours. It is on the block's first row with anything on it. A row with no room for a
  chip shows it over its last columns while the mouse is on the row, where a click is a
  click on the chip.
- **``Ctrl-V`` pastes the clipboard**, as the terminal's own paste key does.
- **A line may be entered while another runs.** A prompt entered while a prompt turn runs is
  a message for that turn's agent, which reads it before its next step; it is shown at once,
  and stays under the turn's steps line. Anything else (Python, a command, a capture, or a
  prompt while Python runs) is entered when the session next reads a line, and shown then.
  The status row says which Enter will do.
- **A finished turn's steps are one line that a click expands in place**, and a second click
  on the line contracts again. The line is highlighted while the mouse is over it. ``/steps``
  still prints the last turn's steps, as the plain console does. Anything else written while
  the turn ran (a warning on stderr, a question it asked and the answer) stays, under that
  line.
- **Expanded, each step is its code after** ``In [n]`` **and what it printed after**
  ``Out[n]``, where ``n`` is the number ``/steps`` gives the step. Keywords, calls,
  ``invoke`` and comments are told apart by colour, and what the step printed is in the
  colours it was printed in. ``✓`` or ``✗`` and the time the step took are at the end of
  its first row, and after them a ``copy`` chip for that step's code. A line too long for
  the view goes on under its own column, after ``↪``. A turn's steps are dimmer than the
  rest of the transcript, and a sub-agent's dimmer again.
- **A sub-agent's steps are one row under the code of the step that started it**
  (``↳ ▸ sub-agent · 2 steps``), which a click opens and a second click closes. What a
  step printed past its tenth line is under a row that counts the rest
  (``▸ 12 more lines``), the same way. A click on a row inside either closes it: the
  innermost of them, where one is open inside another. On a row of one of the turn's own
  steps it contracts the block.
- **A slash command's suggestions come up as it is typed**: the commands, then what the
  command takes (a provider, a model). ``Tab`` or the arrow keys pick one.
- **The view scrolls itself**, with the mouse wheel or ``PgUp``/``PgDn``, and follows new
  output until it is scrolled up. Scrolled up, a ``Jump to bottom`` chip over its foot
  returns it to the end when clicked, as entering a line does.
- **The session is written to the terminal when it ends**, since the alternate screen leaves
  nothing in the terminal's own scrollback.

Known limitations
-----------------
- **Cmd-C does not reach the view.** The terminal keeps that key, so what is selected is
  copied when the mouse button is released, and is on the clipboard by the time the key is
  pressed. A selection made with the terminal's own modifier key (``Option``, ``Shift`` or
  ``Fn``, depending on the terminal) is the terminal's, and Cmd-C copies that one.
- **A selection reaches as far as the screen.** The view does not scroll while the mouse is
  dragged past its edge, and a selection is dropped whenever rows that were shown are
  replaced by others: when the view changes width, when a steps line or a fold inside it
  is opened or closed, when a turn's steps contract, when a line is written again from its
  start (a progress bar).
- **A selection inside an answer keeps the view's line breaks.** An answer's paragraphs are
  wrapped when its Markdown is rendered, and are copied as the lines they are shown as; the
  chip copies the answer as it was returned. A tab is copied as the spaces it is shown as.
- **A row of an expanded steps block cannot be selected along**: a press and release on one
  row of it is a click that folds, as above. A drag across rows selects.
- **A line of what a step printed is cut at 2,000 characters**, and says how many more it
  has. ``copy code+output`` copies all of it. Opened, what a step printed is laid out
  whole, however many lines it is.
- **A sub-agent's row is under all of the step's code**, not at the line that called
  ``invoke``. It says how many steps the sub-agent took, and not how long it took or
  whether it failed.
- **Code is coloured as it reads, token by token**: a name before ``(`` counts as a call,
  which the name a ``def`` gives its function is too. Code that does not parse is coloured
  up to where it stops reading.
- **Without 24-bit colour a sub-agent's code and what it printed are in the terminal's one
  grey**, and the code of a turn's own steps is in its faint. Under ``NO_COLOR`` nothing is
  dimmed, and the lanes and rails alone tell the parts apart. Without 24-bit colour, what
  a step printed in a colour of its own keeps that colour and a ``✗`` keeps its red; under
  ``NO_COLOR`` nothing is in colour.
- **On a light background the dimmest text is faint**: against white, what a turn's own
  steps printed is at 2.9:1 and what a sub-agent's printed at 2.1:1.
- **While a line runs, Ctrl-C interrupts it** whether or not text is selected, and drops
  the lines that were entered to wait for it.
- **A line that waits is not shown until it is entered**: the status row says for a moment
  that it was queued. One that starts with ``!`` is read then as a prompt's line is, the
  ``!`` switching the mode, and is shown with its ``!``.
- **Copying needs a way to the clipboard** (:func:`jaz._console._copy_to_clipboard`), and
  ``Ctrl-V`` needs a command that reads it, which over SSH there is none of: paste with the
  terminal's own key there.
- **A paste's braces are text only while the paste stands as it was pasted.** Edit inside
  it and its braces are interpolations again. Recalled from the history, the prompt has
  them doubled, which is how it was sent.
- **Text selected in the entry is not copied**: only the transcript's is.
- **Under** ``NO_COLOR`` **an answer is printed as the plain console prints it there**, its
  Markdown as written, and its chip copies it as it is shown, as any other output's does.
- **What an agent's step printed has no chip of its own.** It is part of the steps, which
  are copied together by the two chips on their line, which gives up its ``click to
  expand`` for a ``▸`` where it has not room for both, and has no chips where it has not
  room for them at all (under 42 columns for ``2 steps``):
  ``copy code`` copies every step's code as one block, and ``copy code+output`` the code
  with what each step showed under it as ``#>`` comments. ``/copy code`` and ``/copy
  steps`` do the same for the last turn. A step's own chip copies its code alone, and is
  left out of a view too narrow for it and 16 columns of code.
- **The plain console has no rails.**
- **The terminal's scrollback and search do not see the session** until it ends.
- **Slash commands that prompt run on the ordinary screen**, where their menus
  and prompts work as in the plain console, and wait for Enter before the view returns
  (``/login``, ``/logout``, ``/model``).
  ``input()`` and a question an agent's request raises are asked there too, and the view
  returns once they are answered. Other code that reads the terminal directly (``getpass``,
  a subprocess that prompts) is not handled: it and the view both read the keyboard.
  ``help(x)`` prints its text into the view instead of paging it, and ``help()`` asks at
  its own prompt on the ordinary screen.
- **Ctrl-C reaches a child process only if it is in the terminal's foreground group**, as on
  a terminal. A line that is running is interrupted either way.
- **The whole session is kept in memory** until it ends.
- **Output is shown as text.** Colours are kept; any other escape sequence is dropped, and a
  carriage return starts the line again. A program that redraws the screen (a pager, a curses
  application) is not shown.
- **A subprocess's own output is not kept.** Only what is written through ``sys.stdout`` and
  ``sys.stderr`` reaches the view. A child process that inherits the terminal
  (``os.system("ls")``) writes over the view instead, and Ctrl-L redraws the view without it.
- **Suggestions close on Backspace** and come back with the next character typed. The models
  suggested for ``/model`` are the menu's, not every id a backend takes.
- **A turn's steps are not animated**, and a step taller than the screen is shown whole.
- **Not run on Windows.**
"""

# Open gaps, each with its issue: a child process's output is not kept (#1899); slash
# commands and questions leave the view (#1900); the session is kept whole in memory
# (#1901); a line entered while another runs is queued but not shown as queued (#1902);
# and the choice in `_interrupt_foreground` is to be revisited (#1897). The view's own
# selection and copy answer #1898.
#
# The rails. Executive call (user, 2026-11-25): "it is not easy to tell apart commands from
# steps from output in the console right now ... Please brainstorm a distinctive style", and
# of the three shown (a band behind the user's line, rails, numbered turns), "I agree rails
# is the way to go"; and "any stdout from the repl, both agent and non agent, should have
# copy button". Then (the same day): "there needs to be more spacing between blocks", of a
# turn whose steps ran straight into its answer; and, asked whether what a step printed
# should have a chip: "leave it, but add ability to (1) copy code only for all the steps
# (combined into a single code "block") and (2) copy both code and stdout for the all steps
# combined (in some neat format)". Implementation choices, not decided by the user: the
# band is drawn as well where the terminal shows 24-bit colour; the blank row is wherever
# one kind of block follows another, so lines the user entered one after another, with
# nothing given back between them, have none between them; and a chip with no room
# on its row is shown over the row's end while the mouse is on the row, since narrowing
# every output by the chip's width would break lines that fit the terminal.
#
# A turn's steps, shown in full. Executive call (user, 2026-11-25): "steps when expanded in
# the console are (1) unreadable (2) impossible to distinguish between code, output, and
# steps vs other blocks". Of four mock-ups of the expanded block (a filled panel, layers
# that open one at a time, lanes labelled `In [n]` and `Out[n]`, and the layers with the
# lanes inside): "I like options C and D", then "implement some version of design C", the
# lanes. The user's as well: "we will just have inputs and output for now like how it
# currently is", over a step titled with the comment its code opens with; a sub-agent's
# steps folded, by "whatever is easiest for now, where it is having an extra sub-agent line
# or foldable invoke"; "make everything in steps dimmer, and subagent steps even dimmer,
# just to make it more distinguishable"; the two chips on the contracted line as on the
# expanded one; asked whether each step should have a chip for its own code, "sure"; and,
# asked whether a click on a row of an opened sub-agent's steps should close that sub-agent
# where it contracted the whole turn, "yes it should close the deepest fold".
#
# Implementation choices, not decided by the user:
#
# - The sub-agent's row, of the two the user allowed. It needs only the step that started
#   the sub-agent, which `InvokeEnter` says (`parent_repl_iteration`); the `invoke(...)`
#   line as the fold needs the line that made the call, which no event says.
# - What "the deepest fold" takes in. The lines under an opened row that counts hidden
#   output are inside that fold, and a click on one closes it. A row of one of the turn's
#   own steps has only the block around it, and contracts it as every row of the block did
#   (#1895's description, section 7, records that among what was "left as they are, by the
#   author's answers"; the answer itself is not on the PR's threads). A row with a fold of
#   its own takes the click for that fold, and a step's chip the click on it. A fold closed
#   from a row below a view its own row had scrolled out of has that row brought to the
#   top, so that what the click did is on screen.
# - The row that counts hidden output is over the lines it opens, as a sub-agent's row is
#   over its steps, so that it is under the mouse still once they are shown.
# - A line of output is cut at 2,000 characters (`_LINE_CHARACTERS`), the number `/steps`
#   cuts a whole step's output at (`jaz._console._STEP_OUTPUT_CAP`): one line may be all
#   of a large value printed, and every character of it is laid out on the view's thread.
# - The steps line gives up its words before its chips: the chips are the only way to what
#   they copy with the mouse, and at 62 columns a line of `7 steps · 41.2s` had neither
#   (reported by the user, 2026-11-25: "I don't see a way to copy all the code blocks and
#   code+outputs like before").
# - `n` is the step's iteration, the number `/steps` and the live display give it.
# - The colours of code are the website's: "Keywords and calls take the teal, `invoke` the
#   berry; everything else is the INK, and only comments take the one grey"
#   (https://github.com/jaz-lang/jaz-website/blob/16126941bdc064611d2366082cadd0e897f8d078/src/styles/theme.css#L63-L73).
#   The standard library's `tokenize` tells them apart, Pygments not being a dependency.
# - What a step printed keeps its colours, as any other output in the view does
#   (`_printable`), where `/steps` shows the escape sequences as text. Under `NO_COLOR`
#   none is drawn (observed: prompt_toolkit 3.0.52, where `ColorDepth.from_env()` is
#   `DEPTH_1_BIT` with `NO_COLOR` set and a `Vt100_Output` at that depth writes `ansired`
#   text with no colour code).
# - Ten lines of a step's output before the fold (`_OUTPUT_LINES`), a row ended at a space
#   (`_broken`), a blank row between one step and the next, and the mark on a step's first
#   row, where it is read before the step is.
# - How much dimmer each level is, and what stands in without 24-bit colour
#   (`jaz._console_theme`).
#
# Observed through the view's rows and a scripted turn with a sub-agent
# (tests/test_console_fullscreen.py; prompt_toolkit 3.0.52, CPython 3.14, macOS). Not run
# in a terminal application.
#
# The frame. Executive call (user, 2026-11-25): "having a box or lines around the commands
# like with claude code or open code ... whichever is better visually". Rules above and
# below, as Claude Code draws its entry, are an implementation choice, not decided by the
# user, over the filled panel opencode draws (both observed: the screenshots of the two the
# user attached to that request, which name no version): a fill is a colour a little off the
# terminal's background, which the console knows only on a terminal that shows 24-bit colour
# and says what its background is (`jaz._console_theme`), and has none of under `NO_COLOR`,
# where a rule is still a rule. The entry stays at the foot of the screen as Claude Code's
# does ("The input box stays fixed at the bottom of the screen instead of moving as output
# streams in", https://code.claude.com/docs/en/fullscreen#what-changes), and the chip that
# returns a scrolled view to its end is that page's "`Jump to bottom` button [that] floats
# over the bottom edge of the transcript while you're scrolled up" (#auto-follow).
#
# Why a second screen rather than a click on the plain console's summary line.
#
# Implementation choice, not decided by the user (2026-11-21), who asked for a click that
# expands the steps "similar to that of claude code or similar CLIs". The agent CLIs that have
# it all draw on the alternate screen and keep the rows they drew, and their modes that write
# into the terminal's scrollback leave the mouse alone:
#
# - Claude Code documents click-to-expand under its fullscreen renderer, which "draws the
#   interface on the terminal's alternate screen buffer"
#   (https://code.claude.com/docs/en/fullscreen#use-the-mouse).
# - Codex captures the mouse "only when the TUI owns the screen", and its inline mode truncates
#   output with a pointer at a transcript overlay instead
#   (https://github.com/openai/codex/blob/ccf9be8cc458bd6b8336fe84d68d8893f2691a5e/codex-rs/tui/src/tui.rs#L701-L720,
#   .../codex-rs/tui/src/exec_cell/render.rs#L355 at the same commit).
# - opencode's inline `run` mode creates its renderer with `useMouse: false`
#   (https://github.com/anomalyco/opencode/blob/f4e363c8295fa90a03dddc451882fffe8fbce357/packages/opencode/src/cli/cmd/run/runtime.lifecycle.ts#L181-L194),
#   and describes that mode as one where "scrollback is immutable (append-only) and the footer
#   is the only region that can repaint" (.../packages/opencode/src/cli/cmd/run/footer.ts#L1-L5
#   at the same commit). That the second is the reason for the first is inferred.
#
# Chosen over reporting the mouse on the ordinary screen and redrawing from the clicked line
# down. That needs the screen row of a line written earlier, which is the prompt's row less
# every row written since, and a terminal reports no such count: output this process did not
# write (a subprocess, a typed answer's echo) moves the line without a trace once the screen
# has scrolled. It also takes the mouse wheel from the terminal's scrollback, which on the
# ordinary screen is the only way to scroll.
#
# What the others have that this lacks: input while a turn runs. The modifier key in the
# docstring is what Claude Code documents for a terminal's own selection, with the key for
# each terminal (https://code.claude.com/docs/en/fullscreen#keep-native-text-selection).
# That a terminal's own search does not see the alternate screen is from the same page
# (#search-and-review-the-conversation).
#
# Observed: found by running the console on a pty with the `pyte` 0.8.2 terminal emulator on
# the other end (prompt_toolkit 3.0.52 and 3.0.53, CPython 3.14.3, macOS) and sending it keys
# and mouse reports: the click, the highlight, the wheel, the questions asked on the ordinary
# screen, and a child process's output scrolling the screen under the view until Ctrl-L.
# The frame, the two modes and their keys, a pasted block, a drag, a double click, the copy
# chip and the jump chip were observed the same way with `pyte` 0.8.3, prompt_toolkit 3.0.52
# and CPython 3.14.7 on macOS 15.6, with a stand-in for `pbcopy` first on `PATH`. Not run in
# a terminal application.
#
# Why the view runs on a second thread. The session's code stays on the main thread, where it
# has always run: a step's time limit interrupts it there (`jaz.repl._exec_guards`), and Ctrl-C
# has to reach it there. So the prompt_toolkit application, which needs a running event loop to
# read the keyboard and redraw, has a thread of its own, and the two meet in three places: a
# queue of entered lines (`FullscreenUI.read_line`), the transcript both write and read under
# its lock, and `FullscreenUI.terminal`, which parks the view while the main thread uses the
# terminal itself.

from __future__ import annotations

import asyncio
import builtins
import io
import keyword
import math
import os
import pydoc
import queue
import random
import re
import rlcompleter
import shutil
import signal
import sys
import threading
import time
import tokenize
from collections import deque
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Set,
)
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TextIO, cast

from prompt_toolkit.application import Application
from prompt_toolkit.application.run_in_terminal import in_terminal
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples, to_formatted_text
from prompt_toolkit.formatted_text.utils import fragment_list_width
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import Input, create_input
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import (
    ConditionalContainer,
    Float,
    FloatContainer,
    HSplit,
    Layout,
    VSplit,
    Window,
    WindowAlign,
)
from prompt_toolkit.layout.controls import (
    BufferControl,
    FormattedTextControl,
    UIContent,
    UIControl,
)
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.lexers import Lexer
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import ColorDepth, Output, create_output
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from . import _console_header
from . import _console_theme as theme
from ._console import (
    _ANSWER_MARK,
    _ANSWER_MIN_WIDTH,
    _ANSWERS,
    _CAPTURE_START,
    _COPIED_STEPS,
    _EXIT_WORDS,
    _LABEL_WAITING,
    _NO_CLIPBOARD,
    _SGR_SEQUENCE,
    _SPINNER_FRAMES,
    FLAVOR_TEXTS,
    ConsoleProgress,
    JazConsole,
    _answer_text,
    _banner,
    _clipboard_text,
    _command_suggestions,
    _copied,
    _copy_to_clipboard,
    _displayable,
    _line_kind,
    _line_spans,
    _other_mode,
    _painted,
    _parse_sigil,
    _prompt_kind,
    _reads_as_python,
    _session_model,
    _Step,
    _steps_label,
    _styled,
)
from ._console_markdown import render as _render_markdown

if TYPE_CHECKING:
    from prompt_toolkit.key_binding.key_bindings import NotImplementedOrNone

# A CSI sequence, an OSC sequence, or an escape with any other final character, which
# covers the two-character ones (save cursor, say).
_ESCAPE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[ -/]*[0-~]"
)
# What a write may end on that the next write completes: the start of a CSI sequence, or a
# carriage return whose line feed has yet to come.
_UNFINISHED = re.compile(r"(?:\x1b(?:\[[0-?]*[ -/]*)?|\r)$")

#: The lines and the characters one text entry holds before the next write starts another, at
#: the end of a line. A write lays out only the entry it adds to, so this bounds that work,
#: except while a single line longer than this is still being written.
_ENTRY_LINES = 200
_ENTRY_CHARACTERS = 16_000

#: The rows one notch of the mouse wheel scrolls.
_WHEEL_ROWS = 3

#: How long a line runs before the status row says so, so that a line that prints and returns
#: does not flash it.
_BUSY_AFTER = 0.3

#: How long a lone Escape waits before it is taken for the key itself, in seconds, and how
#: long it then waits for the key that would make it an Alt chord.
_ESCAPE_WAIT = 0.1
_CHORD_WAIT = 0.2

#: How long the status row says what was just done (a copy, a paste that could not be).
_FLASH_SECONDS = 3.0

#: How often the view is redrawn while the status row changes with the clock, in seconds.
_TICK = 0.1

#: Two releases of the button on one spot within this long are a double click.
_DOUBLE_CLICK = 0.4

#: The most rows the entry takes before it scrolls.
_ENTRY_ROWS = 12

#: What is clicked, at the end of the first row of what a line gave back, to copy it.
_CHIP = " copy "

#: What runs down the left of the transcript, and says by its weight whose rows they are:
#: heavy before a line the user entered, dotted before an agent's steps, and nothing but the
#: same two columns before what came back.
_RAIL_COMMAND = "┃ "
_RAIL_STEPS = "┊ "
_OUTPUT_INDENT = "  "

#: How many lines of what a step printed are under it until the row that counts the rest
#: is clicked.
_OUTPUT_LINES = 10

#: The characters of one line of what a step printed that are shown: the rest are counted.
_LINE_CHARACTERS = 2000

#: What starts a row that goes on with the line of code or output above it.
_GOES_ON = "↪ "

#: What is clicked, at the end of a step's first row, to copy its code.
_STEP_CHIP = " copy "

#: The fewest columns a step's first row keeps for its code beside its mark and its chip:
#: narrower than that, the chip goes first and then the mark.
_STEP_ROOM = 16

#: The kinds of line that are drawn on a band of their tint.
_BANDED = ("agent", "python")

#: What is clicked, over the foot of a view that is scrolled up, to return to its end.
_JUMP = " Jump to bottom ↓ "

# Under `NO_COLOR`: the highlight of the line under the mouse, a selection, and what is
# clicked, which have no other way to show.
_UNSTYLED = {
    "jaz.hover": "reverse",
    "jaz.selected": "reverse",
    "jaz.jump": "reverse",
    "jaz.chip": "underline",
    "jaz.chip.hover": "reverse",
}

#: What the status row says while a line of each kind is being typed
#: (:func:`jaz._console._line_kind`).
_STATUS = {
    "agent": "to the agent · {braces} pass a variable · \\ then enter adds a line",
    "python": "Python · ! or esc returns to the agent",
    "command": "console command · tab picks a suggestion",
}

#: What it says at an empty line in text mode, where nothing is yet for the agent.
_STATUS_TEXT_MODE = "ask the agent · ! for Python · / for commands"

#: What Enter does while a line runs, as the status row says it: for a prompt during a
#: prompt turn, and for anything else.
_STATUS_ENTER_SAYS = "enter tells the agent"
_STATUS_ENTER_QUEUES = "enter queues a line"

#: What the status row says for a moment once Enter was pressed while a line ran.
_STATUS_SAID = "Sent: the agent reads it before its next step."
_STATUS_QUEUED = "Queued: entered when this line finishes."

#: What it says instead of a line for the agent that is Python as it stands.
_STATUS_PYTHON_TYPED = (
    "this reads as Python · start the line with ! to run it as Python"
)

# What a double click selects around the character under it: a word, or a path or an
# address as one. Claude Code's double click "selects a word, matching iTerm2's word
# boundaries so a file path selects as one unit"
# (https://code.claude.com/docs/en/fullscreen#use-the-mouse); which characters those are is
# an implementation choice.
_WORD = re.compile(r"[\w./~:@%+#=-]+")


def _styles() -> dict[str, str]:
    """The view's styles in the colours of the theme in use."""
    styles = theme.active().styles
    return {
        "jaz.hover": styles["hover"],
        "jaz.selected": "reverse",
        "jaz.chip": styles["muted"],
        "jaz.chip.hover": styles["command"],
        "jaz.jump": styles["command"],
        # The entry line, as `FullscreenUI._echo` shows a line once it is entered.
        "jaz.typed": "bold",
        **{f"jaz.{kind}": styles[kind] for kind in theme.TOKENS},
        "jaz.status": styles["muted"],
        "jaz.status.agent": styles["agent"],
        "jaz.status.python": styles["python"],
        # An agent's steps, behind both the user's lines and what came back; and the band
        # behind a line the user entered, in the tint of the line's kind.
        "jaz.step": styles["step"],
        **{
            f"jaz.{part}": style
            for part, style in styles.items()
            if part[:6] == "steps."
        },
        "jaz.band.agent": styles["band.agent"],
        "jaz.band.python": styles["band.python"],
        "completion-menu": styles["menu"],
        "completion-menu.completion.current": styles["menu.current"],
        "completion-menu.meta.completion": styles["menu.meta"],
        "completion-menu.meta.completion.current": styles["menu.meta"],
        "scrollbar.background": styles["menu.track"],
        "scrollbar.button": styles["menu.thumb"],
    }


_EOF = object()
_INTERRUPT = object()


def _printable(text: str) -> str:
    """``text`` with its colour codes, and without any other escape sequence or control
    character than a newline, a carriage return and a tab."""
    kept = _ESCAPE.sub(
        lambda match: match.group() if _SGR_SEQUENCE.fullmatch(match.group()) else "",
        text,
    )
    plain = _SGR_SEQUENCE.split(kept)
    codes = [*_SGR_SEQUENCE.findall(kept), ""]
    return "".join(
        "".join(ch for ch in part if ch in "\n\r\t" or ch.isprintable()) + code
        for part, code in zip(plain, codes, strict=True)
    )


class _Continued(list[Any]):
    """A row that goes on with the line of the row above it, which was too long for the
    view. A selection that runs over the two copies them as the one line they are."""


def _wrap(text: str, width: int) -> list[StyleAndTextTuples]:
    """``text`` (with colour codes) as the rows it takes on a view ``width`` columns wide."""
    rows: list[StyleAndTextTuples] = []
    row: StyleAndTextTuples = []
    used = 0
    for style, piece, *_ in to_formatted_text(ANSI(text)):
        for ch in piece:
            if ch == "\n":
                rows.append(row)
                row, used = [], 0
                continue
            if ch == "\t":
                ch = " " * (8 - used % 8)
            cells = get_cwidth(ch)
            if used and used + cells > width:
                rows.append(row)
                row, used = _Continued(), 0
            if row and row[-1][0] == style:
                row[-1] = (style, row[-1][1] + ch)
            else:
                row.append((style, ch))
            used += cells
    if row or not text.endswith("\n"):
        rows.append(row)
    return rows


@dataclass(eq=False)
class _Text:
    """What a line gave back, or an agent's steps as they run: text with colour codes, as
    written."""

    text: str = ""
    #: Whether the live step display wrote it, so that the turn's steps block replaces it.
    live: bool = False
    #: The entry that starts the block of output this one goes on with, when it is not the
    #: first of it: a long output is kept as several entries (``_ENTRY_LINES``).
    head: _Text | None = None
    #: The rows it was last laid out as, with the width they were laid out for.
    rows: tuple[int, list[StyleAndTextTuples]] | None = None
    #: The row of ``rows`` that is its first for the mouse (:func:`_lead`).
    lead: int = 0
    #: Whether a blank row is above it: it is another kind of block than the one before.
    spaced: bool = False

    def render(self) -> str:
        return self.text


@dataclass(eq=False)
class Command:
    """A line the user entered, as it is shown once entered: after its prompt, in the colours
    of what it is, and over several rows when it is a prompt of several lines."""

    #: The line with its prompt and colour codes.
    text: str
    #: What the line is (:func:`jaz._console._line_kind`), which its rail and band show.
    kind: str
    rows: tuple[int, list[StyleAndTextTuples]] | None = None
    #: The row of ``rows`` that is its first for the mouse (:func:`_lead`).
    lead: int = 0
    #: Whether a blank row is above it: it is another kind of block than the one before.
    spaced: bool = False

    def render(self) -> str:
        return f"{self.text}\n"


@dataclass(frozen=True)
class _StepRow:
    """What the view knows of one row of a steps block, besides what it draws there."""

    #: The column what the row says starts at, after its rails and its lane.
    start: int
    #: The column that ends what it says, where a mark or a chip follows on the row.
    end: int | None = None
    #: What a click on the row opens or closes, when the row has a fold of its own: ``""``
    #: on the block's line, else a member of :attr:`StepsBlock.opened`.
    fold: Hashable | None = None
    #: What a click on the row closes when it has no fold of its own: the innermost thing
    #: open around it, which is the block (``""``) for a row of one of the turn's own steps.
    within: Hashable = ""
    #: The chip on the row: its first column, the column after it, and what it copies
    #: (:meth:`_View.copied_text`).
    chip: tuple[int, int, Hashable] | None = None


def _code_lines(code: str) -> list[list[tuple[str, str]]]:
    """``code`` line by line, each as its parts and what each is: a ``keyword`` (or the
    name a call is made by), ``invoke``, ``grey`` for a comment, and ``ink`` for the rest.
    Code that does not parse is told apart as far as it reads."""
    lines = code.splitlines() or [""]
    kinds = [["ink"] * len(line) for line in lines]
    tokens: list[tokenize.TokenInfo] = []
    try:
        tokens.extend(tokenize.generate_tokens(io.StringIO("\n".join(lines)).readline))
    except (tokenize.TokenError, SyntaxError):
        pass
    # Not `strict`: with no token read at all there is nothing to pair.
    for token, after in zip(tokens, [*tokens[1:], None], strict=False):
        if token.type == tokenize.COMMENT:
            kind = "grey"
        elif token.type != tokenize.NAME:
            continue
        elif token.string == "invoke":
            kind = "invoke"
        elif keyword.iskeyword(token.string) or (
            after is not None and after.exact_type == tokenize.LPAR
        ):
            kind = "keyword"
        else:
            continue
        (row, start), (_, end) = token.start, token.end
        if row <= len(kinds):
            kinds[row - 1][start:end] = [kind] * len(kinds[row - 1][start:end])
    parted = []
    for line, line_kinds in zip(lines, kinds, strict=True):
        parts: list[tuple[str, str]] = []
        for ch, kind in zip(line, line_kinds, strict=True):
            if parts and parts[-1][0] == kind:
                parts[-1] = (kind, parts[-1][1] + ch)
            else:
                parts.append((kind, ch))
        parted.append([(kind, _displayable(text)) for kind, text in parts])
    return parted


def _output_lines(
    output: str, limit: int | None
) -> tuple[list[StyleAndTextTuples], int]:
    """The first ``limit`` lines of what a step printed (all of them for ``None``), each in
    the colours it was printed in and cut at ``_LINE_CHARACTERS``, and how many lines
    there are."""
    lines = output.strip("\n").split("\n")
    kept = _printable("\n".join(lines[:limit])).split("\n")
    # A line is cut as it stands once its carriage returns have started it again: a
    # progress bar is its last state, however many it went through.
    cut = [_cut_long(_rewritten(line)) for line in kept]
    shown: list[StyleAndTextTuples] = [[]]
    for style, piece, *_ in to_formatted_text(ANSI("\n".join(text for text, _ in cut))):
        for ch in piece:
            if ch == "\n":
                shown.append([])
            elif shown[-1] and shown[-1][-1][0] == style:
                shown[-1][-1] = (style, shown[-1][-1][1] + ch)
            else:
                shown[-1].append((style, ch))
    # The count of what a line was cut of is added to its row here, and not written into
    # the text: in the text it would need a reset before it, which would end every colour
    # still open for the lines after.
    for row, (_, more) in zip(shown, cut, strict=True):
        if more:
            row.append(("", f" … {more:,} more character{'' if more == 1 else 's'}"))
    return shown, len(lines)


def _rewritten(line: str) -> str:
    """``line`` (with colour codes) as it stands once each carriage return in it has
    started it again: what follows the last return that has text after it, in the colours
    set before that."""
    if "\r" not in line:
        return line
    parts = line.split("\r")
    last = max(
        (at for at, part in enumerate(parts) if _SGR_SEQUENCE.sub("", part)), default=0
    )
    # What is after `last` is colour codes and no text.
    codes = _SGR_SEQUENCE.findall("".join(parts[:last]))
    return "".join([*codes, *parts[last:]])


def _cut_long(line: str) -> tuple[str, int]:
    """``line`` (with colour codes) up to the first ``_LINE_CHARACTERS`` characters it
    shows, with every colour code of the rest, and how many characters were left out."""
    if len(line) <= _LINE_CHARACTERS:
        return line, 0
    pieces = _SGR_SEQUENCE.split(line)
    codes = [*_SGR_SEQUENCE.findall(line), ""]
    more = sum(map(len, pieces)) - _LINE_CHARACTERS
    if more <= 0:
        return line, 0
    kept: list[str] = []
    room = _LINE_CHARACTERS
    for piece, code in zip(pieces, codes, strict=True):
        kept += [piece[:room], code]
        room -= len(kept[-2])
    return "".join(kept), more


def _broken(
    line: StyleAndTextTuples, first: int, later: int
) -> list[StyleAndTextTuples]:
    """``line`` as the rows it takes with ``first`` columns for its first row and ``later``
    for each one after. A row ends after its last space, where it has one past the
    line's indentation, and at its last column where it has none."""
    cells: list[tuple[str, str, int]] = []
    used = 0
    for style, text, *_ in line:
        for ch in text:
            if ch == "\t":
                ch = " " * (8 - used % 8)
            cells.append((style, ch, get_cwidth(ch)))
            used += cells[-1][2]
    rows: list[StyleAndTextTuples] = []
    room = max(first, 1)
    # Where the line's indentation ends: a row is not ended inside it, which would leave
    # the row blank.
    indent = next((at for at, cell in enumerate(cells) if not cell[1].isspace()), 0)
    start = 0
    while True:
        take, columns = start, 0
        while take < len(cells) and columns + cells[take][2] <= room:
            columns += cells[take][2]
            take += 1
        if take < len(cells):
            # A character wider than the row still goes on one.
            take = max(take, start + 1)
            floor = max(indent, start)
            take = next(
                (at for at in range(take, floor, -1) if cells[at - 1][1].isspace()),
                take,
            )
        row: StyleAndTextTuples = []
        for style, ch, _ in cells[start:take]:
            if row and row[-1][0] == style:
                row[-1] = (style, row[-1][1] + ch)
            else:
                row.append((style, ch))
        rows.append(row)
        start = take
        if start >= len(cells):
            return rows
        room = max(later, 1)


def _steps_rows(
    steps: Sequence[_Step],
    opened: Set[Hashable],
    width: int,
    rail: StyleAndTextTuples,
) -> list[tuple[StyleAndTextTuples, _StepRow]]:
    """A turn's ``steps`` in full, as rows ``width`` columns wide that each start with
    ``rail``: every step's code after ``In [n]`` and what it printed after ``Out[n]``, with
    the steps of each sub-agent a step started on a row between the two, shown when that
    row is in ``opened``."""
    at = {id(step): index for index, step in enumerate(steps)}
    ran = {(step.invoke_id, step.iteration) for step in steps if step.invoke_id}
    started: dict[tuple[str, int], dict[str, list[_Step]]] = {}
    own: list[_Step] = []
    for step in steps:
        if step.started_by is not None and step.started_by in ran:
            by_invoke = started.setdefault(step.started_by, {})
            by_invoke.setdefault(step.invoke_id, []).append(step)
        else:
            # A step whose starter is not among them (the display began mid-turn) is
            # shown beside the turn's own.
            own.append(step)
    rows: list[tuple[StyleAndTextTuples, _StepRow]] = []

    def lay(
        group: list[_Step], before: StyleAndTextTuples, level: int, within: Hashable
    ) -> None:
        styles = {
            part: f"class:jaz.steps.{part}.{level}"
            for part in ("ink", "keyword", "invoke", "grey")
        }
        hue, grey = styles["keyword"], styles["grey"]
        lane = max(len(f"Out[{step.iteration}]") for step in group) + 1
        start = fragment_list_width(before) + lane
        room = width - start
        blank: StyleAndTextTuples = [("", " " * lane)]
        goes_on: StyleAndTextTuples = [
            ("", " " * (lane - len(_GOES_ON))),
            (grey, _GOES_ON),
        ]

        def lined(
            label: StyleAndTextTuples,
            lines: list[StyleAndTextTuples],
            right: StyleAndTextTuples,
            chip: Hashable | None,
            inside: Hashable,
        ) -> None:
            """``lines`` after ``label``, each under the lane once it is past its first
            row, with ``right`` at the end of the first row of them all. ``inside`` is
            what is open around them (:attr:`_StepRow.within`)."""
            for nth, line in enumerate(lines):
                taken = fragment_list_width(right) + 1 if right and not nth else 0
                broken = _broken(line, room - taken, room)
                for row, said in enumerate(broken):
                    lead = goes_on if row else blank if nth else label
                    parts: StyleAndTextTuples = [*before, *lead, *said]
                    end = fragment_list_width(parts)
                    if taken and not row:
                        fill = max(width - end - fragment_list_width(right), 1)
                        parts += [("", " " * fill), *right]
                    on_chip = chip is not None and bool(taken) and not row
                    mark = _StepRow(
                        start,
                        end if taken and not row else None,
                        chip=(width - len(_STEP_CHIP), width, chip)
                        if on_chip
                        else None,
                        within=inside,
                    )
                    rows.append((_Continued(parts) if row else parts, mark))

        for nth, step in enumerate(group):
            if nth:
                rows.append((list(before), _StepRow(start, within=within)))
            if step.ok is None:
                status: StyleAndTextTuples = [(grey, "did not finish")]
            else:
                took = "" if step.seconds is None else f" {step.seconds:.1f}s"
                status = [
                    (hue, "✓") if step.ok else ("class:jaz.error", "✗"),
                    (grey, took),
                ]
            chipped = [*status, ("", " "), ("class:jaz.chip", _STEP_CHIP)]
            fits = [
                right
                for right in (chipped, status)
                if room - fragment_list_width(right) - 1 >= _STEP_ROOM
            ]
            right = fits[0] if fits else []
            lined(
                [(hue, f"In [{step.iteration}]".ljust(lane))],
                [
                    [(styles[kind], text) for kind, text in line]
                    for line in _code_lines(step.code)
                ],
                right,
                ("code", at[id(step)]) if right is chipped else None,
                within,
            )
            subs = started.get((step.invoke_id, step.iteration), {})
            for invoke_id, sub in subs.items():
                key = ("sub", invoke_id)
                count = f" · {len(sub)} step{'' if len(sub) == 1 else 's'}"
                rows.append(
                    (
                        [
                            *before,
                            *blank,
                            (grey, "↳ "),
                            (hue, "▾ " if key in opened else "▸ "),
                            (styles["ink"], "sub-agent"),
                            (grey, count),
                        ],
                        _StepRow(start, fold=key, within=within),
                    )
                )
                if key in opened:
                    lay(sub, [*before, *blank, (grey, "│ ")], 2, key)
            if not step.output.strip():
                continue
            key = ("out", at[id(step)])
            limit = None if key in opened else _OUTPUT_LINES
            lines, count = _output_lines(step.output, limit)
            printed: list[StyleAndTextTuples] = [
                [(f"{grey} {style}".rstrip(), text) for style, text, *_ in line]
                for line in lines
            ]
            label: StyleAndTextTuples = [(grey, f"Out[{step.iteration}]".ljust(lane))]
            lined(label, printed[:_OUTPUT_LINES], [], None, within)
            if count > _OUTPUT_LINES:
                # The row is over the lines it opens, so that it is where it was once
                # they are shown and a second click on the spot closes them.
                rest = count - _OUTPUT_LINES
                fold = f"{'▾' if key in opened else '▸'} {rest} more line"
                rows.append(
                    (
                        [*before, *blank, (grey, fold + ("" if rest == 1 else "s"))],
                        _StepRow(start, fold=key, within=within),
                    )
                )
                lined(blank, printed[_OUTPUT_LINES:], [], None, key)

    lay(own, rail, 1, "")
    return rows


@dataclass(eq=False)
class StepsBlock:
    """A finished turn's steps: one line while contracted, every step while expanded."""

    steps: list[_Step]
    label: str
    expanded: bool = False
    #: What is open inside it while it is expanded: the steps of a sub-agent
    #: (``("sub", invoke_id)``) and all of what a step printed (``("out", n)`` for the
    #: ``n``\ th of ``steps``).
    opened: set[Hashable] = field(default_factory=set)
    rows: tuple[int, list[StyleAndTextTuples]] | None = None
    #: The row of ``rows`` that is its first for the mouse (:func:`_lead`).
    lead: int = 0
    #: Whether a blank row is above it: it is another kind of block than the one before.
    spaced: bool = False
    #: What the view knows of each row of ``rows``; none for the blank row above it.
    marks: list[_StepRow | None] = field(default_factory=list)

    def _line(self) -> str:
        # The mark of the plain console's line is the rail here.
        label = self.label.removeprefix(_ANSWER_MARK)
        return f"{label} · click to {'collapse' if self.expanded else 'expand'}"

    def render(self) -> str:
        if not self.expanded:
            return f"{self._line()}\n"
        room = shutil.get_terminal_size().columns - len(_RAIL_STEPS)
        said = [
            "".join(text for style, text, *_ in row if "jaz.chip" not in style).rstrip()
            for row, _ in _steps_rows(self.steps, self.opened, max(room, 1), [])
        ]
        return "\n".join([self._line(), *said]) + "\n"

    def mark(self, row: int) -> _StepRow | None:
        """What the view knows of row ``row`` of :attr:`rows`."""
        # A row the view drew may be past the end once a fold has closed and nothing has
        # been drawn since.
        return self.marks[row] if 0 <= row < len(self.marks) else None

    def lay_out(self, width: int) -> list[StyleAndTextTuples]:
        """The rows it takes on a view ``width`` columns wide, each after its rail; what
        the view knows of each is left in :attr:`marks`."""
        rail = _gutter(self)
        start = fragment_list_width(rail)
        rows: list[StyleAndTextTuples] = []
        marks: list[_StepRow | None] = []
        # Where the view has not room for the line's words and its chips both, the words
        # that say what a click does give way to a mark that says it, as on a fold inside
        # the block: the chips are the only way to what they copy with the mouse.
        line = self._line()
        short = (
            f"{'▾' if self.expanded else '▸'} {self.label.removeprefix(_ANSWER_MARK)}"
        )
        chips = sum(len(label) + 1 for _, label in _STEPS_CHIPS) - 1
        if width - start - len(line) <= chips < width - start - len(short):
            line = short
        for row in _wrap(f"{line}\n", max(width - start, 1)):
            parts = [
                *rail,
                *((f"class:jaz.step {style}", part) for style, part, *_ in row),
            ]
            rows.append(_Continued(parts) if isinstance(row, _Continued) else parts)
            marks.append(_StepRow(start, fold=""))
        if self.expanded:
            for parts, mark in _steps_rows(self.steps, self.opened, width, rail):
                rows.append(parts)
                marks.append(mark)
        if self.spaced:
            rows.insert(0, [])
            marks.insert(0, None)
        self.marks = marks
        return rows


@dataclass(eq=False)
class _Reflowed:
    """Text that is written again for each width it is shown at: the banner, which is laid
    out for the terminal's width and would be broken mid-word if the view wrapped it."""

    layout: Callable[[int], str]
    rows: tuple[int, list[StyleAndTextTuples]] | None = None
    #: The row of ``rows`` that is its first for the mouse (:func:`_lead`).
    lead: int = 0
    #: Whether a blank row is above it: it is another kind of block than the one before.
    spaced: bool = False
    #: Whether rows of it may be drawn in a box (``╭─╮``, ``│ … │``, ``╰─╯``), which a
    #: selection then copies without (:func:`_unboxed`).
    boxed: bool = False

    def render(self, width: int | None = None) -> str:
        return self.layout(
            shutil.get_terminal_size().columns if width is None else width
        )


@dataclass(eq=False)
class AnswerBlock:
    """An agent's text answer, its Markdown rendered and laid out for each width it is shown
    at (:mod:`jaz._console_markdown`), with room at the end of its rows for what is clicked
    to copy it."""

    #: The answer as the agent returned it, which is what is copied.
    text: str
    rows: tuple[int, list[StyleAndTextTuples]] | None = None
    #: The row of ``rows`` that is its first for the mouse (:func:`_lead`).
    lead: int = 0
    #: Whether a blank row is above it: it is another kind of block than the one before.
    spaced: bool = False

    def render(self, width: int | None = None) -> str:
        columns = shutil.get_terminal_size().columns if width is None else width
        room = max(columns - len(_CHIP) - 1, _ANSWER_MIN_WIDTH)
        # An answer may render to no lines at all (one that is only an empty code fence).
        lines = _render_markdown(_answer_text(self.text).rstrip("\n"), room) or [""]
        return "\n".join(lines) + "\n"


_Entry = _Text | Command | StepsBlock | _Reflowed | AnswerBlock


def _gutter(entry: _Entry) -> StyleAndTextTuples:
    """What is before each row of ``entry``: its rail, or the columns one would take."""
    if isinstance(entry, Command):
        return [(f"class:jaz.{_prompt_kind(entry.kind)}", _RAIL_COMMAND)]
    if isinstance(entry, StepsBlock) or (isinstance(entry, _Text) and entry.live):
        return [("class:jaz.step", _RAIL_STEPS)]
    if isinstance(entry, _Reflowed):
        return []
    return [("", _OUTPUT_INDENT)]


def _laid_out(entry: _Entry, width: int) -> list[StyleAndTextTuples]:
    """The rows ``entry`` takes on a view ``width`` columns wide, each after its gutter."""
    if isinstance(entry, StepsBlock):
        return entry.lay_out(width)
    gutter = _gutter(entry)
    room = max(width - fragment_list_width(gutter), 1)
    text = (
        entry.render(room)
        if isinstance(entry, (_Reflowed, AnswerBlock))
        else entry.render()
    )
    # An agent's steps as they run are behind everything else, as their rail is: the grey
    # is under each part's own style, so that what a step colours itself (its marks) keeps
    # its colour.
    under = "class:jaz.step " if isinstance(entry, _Text) and entry.live else ""
    rows: list[StyleAndTextTuples] = []
    for row in _wrap(text, room):
        parts = [*gutter, *((f"{under}{style}", part) for style, part, *_ in row)]
        rows.append(_Continued(parts) if isinstance(row, _Continued) else parts)
    # One blank row, not two: what starts with a blank line of its own (an interrupted
    # turn's message, the session's last word) is set off by that one.
    if entry.spaced and rows and _row_text(rows[0]).strip():
        rows.insert(0, [])
    return rows


def _kind(entry: _Entry) -> str:
    """The kind of block ``entry`` is part of: a line the user entered, an agent's steps,
    an answer, anything else that came back, or the banner. A blank row is left where one
    kind follows another."""
    if isinstance(entry, Command):
        return "command"
    if isinstance(entry, StepsBlock) or (isinstance(entry, _Text) and entry.live):
        return "steps"
    if isinstance(entry, _Reflowed):
        return "banner"
    # An answer is a block of its own, set off from what a turn wrote besides it (a warning
    # kept from its steps), which has a chip of its own.
    return "answer" if isinstance(entry, AnswerBlock) else "output"


#: The chips of a finished turn's steps: what each copies, and what it says.
_STEPS_CHIPS = (("code", " copy code "), ("steps", " copy code+output "))


def _chips(entry: _Entry) -> tuple[tuple[str, str], ...]:
    """The chips at the end of the first row of ``entry``, each as what it copies and what
    it says."""
    if isinstance(entry, StepsBlock):
        return _STEPS_CHIPS
    return (("copy", _CHIP),) if _copies(entry) else ()


def _copies(entry: _Entry) -> bool:
    """Whether ``entry`` starts something a chip copies: an answer, or a block of what a
    line gave back."""
    if isinstance(entry, AnswerBlock):
        return True
    return (
        isinstance(entry, _Text)
        and not entry.live
        and entry.head is None
        and bool(entry.text.strip())
    )


def _row_text(row: StyleAndTextTuples) -> str:
    return "".join(text for _, text, *_ in row)


def _cut(text: str, start: int, end: int | None = None) -> str:
    """The characters of ``text`` that start in columns ``start`` up to ``end``."""
    kept = []
    column = 0
    for ch in text:
        if end is not None and column >= end:
            break
        if column >= start:
            kept.append(ch)
        column += get_cwidth(ch)
    return "".join(kept)


def _unboxed(row: StyleAndTextTuples) -> tuple[StyleAndTextTuples, int]:
    """``row`` as a selection reads it when it may be a row of a box, with the columns its
    left edge takes: a top or bottom edge as no text, joined to the row above it, and a row
    between them with its right edge and the space before it left out."""
    # Executive call (user, 2026-11-29): a selection of the banner copies its text without
    # the box, over copying the box's glyphs with it (as a terminal's own selection does in
    # the plain console) and over the view drawing only a left edge, as a gutter.
    # The left edge is given as a rail's columns are (`_View._rows`) rather than cut, so that
    # a column of the row is still the column the mouse is at (`_View.word_at`) and the
    # edge is gone before the indentation the selected rows share is measured
    # (`_View.selected_text`); a selection that runs on past the box then copies its rows
    # as deep as it would with no box.
    text = _row_text(row)
    if text[:1] in ("╭", "╰") and text.rstrip()[-1:] in ("╮", "╯"):
        return _Continued(), 0
    if not (text.startswith("│ ") and text.rstrip().endswith(" │")):
        return row, 0
    return _clipped(row, sum(map(get_cwidth, text.rstrip())) - 2)[:-1], 2


def _indent(text: str) -> int:
    """The columns ``text`` is indented by."""
    return len(text) - len(text.lstrip(" "))


def _lead(rows: list[StyleAndTextTuples]) -> int:
    """The row of an entry laid out as ``rows`` that is its first for the mouse, and the one
    its chips are on: the first with anything on it. (There may be a blank row above the
    entry, and an interrupted turn's message starts with a blank line.)"""
    return next((at for at, row in enumerate(rows) if _row_text(row).strip()), 0)


def _head(entry: _Entry | None) -> _Text | None:
    """The entry that starts the block of output ``entry`` is part of."""
    return (entry.head or entry) if isinstance(entry, _Text) else None


def _clipped(line: StyleAndTextTuples, end: int) -> StyleAndTextTuples:
    """``line`` up to column ``end``, and filled with spaces to it."""
    kept: StyleAndTextTuples = []
    column = 0
    for style, text, *_ in line:
        for ch in text:
            if column + get_cwidth(ch) > end:
                break
            if kept and kept[-1][0] == style:
                kept[-1] = (style, kept[-1][1] + ch)
            else:
                kept.append((style, ch))
            column += get_cwidth(ch)
        else:
            continue
        break
    return [*kept, ("", " " * (end - column))]


def _marked(
    line: StyleAndTextTuples, start: int, end: int, style: str
) -> StyleAndTextTuples:
    """``line`` with ``style`` added to what is in columns ``start`` up to ``end``."""
    marked: StyleAndTextTuples = []
    column = 0
    for own, text, *_ in line:
        for ch in text:
            inside = start <= column < end
            used = f"{own} {style}" if inside else own
            if marked and marked[-1][0] == used:
                marked[-1] = (used, marked[-1][1] + ch)
            else:
                marked.append((used, ch))
            column += get_cwidth(ch)
    return marked


def _spacing(entries: Iterable[_Entry]) -> Iterator[bool]:
    """Whether each of ``entries`` has a blank row above it: it is another kind of block than
    the entry before it (:func:`_kind`). Lines the user entered one after another stay
    together, as do the entries of one long output."""
    before = None
    for entry in entries:
        kind = _kind(entry)
        yield before is not None and kind != before
        before = kind


class Transcript:
    """What the session has shown, in order: text and the steps blocks between it.

    Written by the session's thread and read by the view's, under :attr:`lock`.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.entries: list[_Entry] = []
        #: Changes whenever an entry does, so a reader can tell its layout is stale.
        #: :meth:`refresh` is the exception: an entry it lays out again in as many rows
        #: as it had changes neither this nor :attr:`reshaped`.
        self.version = 0
        #: Changes whenever rows that were shown are replaced by others, and not only added
        #: to, so a reader can tell that a row it remembers is no longer that row.
        self.reshaped = 0
        #: Whether :meth:`dump` writes the rails in their colours.
        self.styled = False
        # Whether the last entry takes the next write.
        self._open = False
        self._held = ""

    def write(self, text: str, *, live: bool = False) -> None:
        """Add ``text`` at the end. A carriage return starts the current line again. ``live``
        marks it as the live step display's, for :meth:`collapse` to replace."""
        with self.lock:
            text = self._held + text
            unfinished = _UNFINISHED.search(text)
            self._held = unfinished.group() if unfinished else ""
            if unfinished:
                text = text[: unfinished.start()]
            text = _printable(text).replace("\r\n", "\n")
            if not text:
                return
            last = self.entries[-1] if self._open and self.entries else None
            # An entry is the live display's or it is not, so a write of the other kind
            # starts a new one, in the middle of a line too: the line is broken there, in the
            # view and in `dump` alike.
            if (
                not isinstance(last, _Text)
                or last.live != live
                or last.text.endswith("\n")
                and (
                    len(last.text) >= _ENTRY_CHARACTERS
                    or last.text.count("\n") >= _ENTRY_LINES
                )
            ):
                # One that only goes on with a long output is part of the block that output
                # is, and the first entry of it is what its chip stands on.
                goes_on = isinstance(last, _Text) and last.live == live
                last = _Text(live=live, head=_head(last) if goes_on else None)
                self.entries.append(last)
                self._open = True
            first, *restarts = text.split("\r")
            last.text += first
            for restart in restarts:
                last.text = last.text[: last.text.rfind("\n") + 1] + restart
            last.rows = None
            self.version += 1
            # A line written again is another row than the one that was shown.
            self.reshaped += bool(restarts)

    def append(self, entry: Command | StepsBlock | _Reflowed | AnswerBlock) -> None:
        """Add ``entry`` at the end, after everything written so far."""
        with self.lock:
            self.entries.append(entry)
            self._open = False
            self.version += 1

    def refresh(self, entry: _Reflowed) -> None:
        """Lay ``entry`` out again at the width it was last laid out for: what it shows has
        changed. Nothing is done for one that has not been shown yet."""
        # Not counted in `version` or `reshaped` while it takes as many rows as it did:
        # no other entry moves, and a header that changes twenty times a second would
        # have every reader of `version` see a change each time. What those rows say is
        # other text, so a selection over them stays where it was and marks the new text.
        with self.lock:
            if entry.rows is None:
                return
            width, old = entry.rows
            rows = _laid_out(entry, width)
            entry.rows, entry.lead = (width, rows), _lead(rows)
            if len(rows) != len(old):
                self.version += 1
                self.reshaped += 1

    def block_text(self, head: _Text) -> str:
        """The block of output ``head`` starts, as text without its colour codes."""
        with self.lock:
            parts = [
                entry.text
                for entry in self.entries
                if isinstance(entry, _Text) and (entry is head or entry.head is head)
            ]
        return _SGR_SEQUENCE.sub("", "".join(parts)).strip("\n")

    def mark(self) -> int:
        """A place :meth:`collapse` can return to: everything written from now on comes after
        it."""
        with self.lock:
            self._open = False
            return len(self.entries)

    def collapse(self, mark: int, block: StepsBlock) -> None:
        """Replace what the live step display wrote since ``mark`` with ``block``. Anything
        else written since then stays, after the block."""
        # Kept by the user's call, over letting it go with the live display, where it was gone
        # for good once the turn ended since the block holds only the steps. Asked "whether the
        # full-screen view should keep a warning or approval question printed mid-turn, or
        # drop it as now", after an example with a provider's warning under the steps line,
        # the user answered (2026-11-22) "Ok keep the warning then". That everything
        # else the live display did not write is kept the same way (an `input()` exchange) is
        # an implementation choice, not decided by the user.
        with self.lock:
            kept = [
                entry
                for entry in self.entries[mark:]
                if not (isinstance(entry, _Text) and entry.live)
            ]
            self.entries[mark:] = [block, *kept]
            self._open = False
            self.version += 1
            self.reshaped += 1

    def dump(self) -> str:
        """The whole transcript as text, each steps block as it was left, and each entry on
        lines of its own after its rail, as the view shows it."""
        with self.lock:
            texts = [
                self._dumped(entry, spaced)
                for entry, spaced in zip(
                    self.entries, _spacing(self.entries), strict=True
                )
            ]
        return "".join(
            text if text.endswith("\n") or at == len(texts) - 1 else f"{text}\n"
            for at, text in enumerate(texts)
        )

    def _dumped(self, entry: _Entry, spaced: bool) -> str:
        """``entry`` as :meth:`dump` writes it, under a blank line when ``spaced``."""
        text = entry.render()
        gutter = "".join(part for _, part, *_ in _gutter(entry))
        above = "\n" if spaced and not text.startswith("\n") else ""
        if not gutter:
            return f"{above}{text}"
        if self.styled and gutter.strip():
            kind = _prompt_kind(entry.kind) if isinstance(entry, Command) else "muted"
            gutter = theme.paint(kind, gutter.rstrip()) + " "
        if isinstance(entry, StepsBlock) and self.styled:
            text = "\n".join(
                theme.paint("muted", line) if line else line
                for line in text.split("\n")
            )
        ends = text.endswith("\n")
        lines = text.removesuffix("\n").split("\n")
        # A blank line is blank, and not the columns of a rail.
        dumped = "\n".join(f"{gutter}{line}" if line else "" for line in lines)
        return f"{above}{dumped}" + ("\n" if ends else "")


class _View:
    """The rows of a :class:`Transcript` and which of them are on screen."""

    # Rows are kept per entry and counted, never gathered into one list of them all: a write
    # changes one entry, and drawing needs a screenful. Gathered, each write cost as much as
    # the whole session had printed (printing 100,000 lines three times took 13, 26 and 42
    # seconds).

    def __init__(self, transcript: Transcript) -> None:
        self._transcript = transcript
        #: The first row on screen, when the view does not follow the end.
        self.top = 0
        self.follow = True
        #: The steps block the mouse is over, or what a chip copies when the mouse is on its
        #: first row.
        self.hover: _Entry | None = None
        #: What the chip under the mouse copies (:func:`_chips`, :attr:`_StepRow.chip`), and
        #: ``""`` off a chip.
        self.on_chip: Hashable = ""
        #: What a click on the row under the mouse folds (:attr:`_StepRow.fold`), if
        #: anything.
        self.on_fold: Hashable | None = None
        #: The two ends of what is selected, each a row of the whole transcript and a
        #: column, in the order they were set.
        self.selection: tuple[tuple[int, int], tuple[int, int]] | None = None
        # The rows on screen, each with its entry, whether it is that entry's first (its
        # first with anything on it, for what a chip copies: `_lead`), and which of the
        # entry's rows it is.
        self._shown: list[tuple[StyleAndTextTuples, _Entry, bool, int]] = []
        self._width = 1
        self.height = 0
        # What the rows a selection names were laid out for: a width, and a shape.
        self._laid_out = (1, 0)
        # The last count of every entry's rows, and the width and version it was made at.
        self._counted: tuple[int, int, list[int]] | None = None

    def _counts(self, width: int) -> list[int]:
        """How many rows each entry takes ``width`` columns wide, laying out those that have
        changed. Called under the transcript's lock."""
        version = self._transcript.version
        if self._counted is not None and self._counted[:2] == (width, version):
            return self._counted[2]
        counts = []
        entries = self._transcript.entries
        for entry, spaced in zip(entries, _spacing(entries), strict=True):
            stale = entry.rows is None or entry.rows[0] != width
            if stale or entry.spaced != spaced:
                entry.spaced = spaced
                rows = _laid_out(entry, width)
                # Worked out with the rows, and not when they are drawn: drawing reads the
                # rows on screen and no others.
                entry.rows, entry.lead = (width, rows), _lead(rows)
            assert entry.rows is not None
            counts.append(len(entry.rows[1]))
        self._counted = (width, version, counts)
        return counts

    def rows(self, width: int) -> int:
        """How many rows the transcript takes ``width`` columns wide."""
        with self._transcript.lock:
            return sum(self._counts(max(width, 1)))

    def lines(self, width: int, height: int) -> list[StyleAndTextTuples]:
        """The rows on a screen of ``width`` by ``height``."""
        width = max(width, 1)
        with self._transcript.lock:
            counts = self._counts(width)
            limit = max(sum(counts) - height, 0)
            self.top = limit if self.follow else min(self.top, limit)
            self.follow = self.top >= limit
            self._width, self.height = width, height
            # A selection names rows, which are other rows once the view is another width
            # or a block among them has changed its size.
            laid_out = (width, self._transcript.reshaped)
            if laid_out != self._laid_out:
                self._laid_out, self.selection = laid_out, None
            shown = []
            start = 0
            for entry, count in zip(self._transcript.entries, counts, strict=True):
                if start >= self.top + height:
                    break
                assert entry.rows is not None
                first = max(self.top - start, 0)
                last = min(self.top + height - start, count)
                shown.extend(
                    (entry.rows[1][row], entry, row == entry.lead, row)
                    for row in range(first, last)
                )
                start += count
            self._shown = shown
            return [
                self._drawn(line, entry, first, self.top + at, index)
                for at, (line, entry, first, index) in enumerate(shown)
            ]

    def _drawn(
        self,
        line: StyleAndTextTuples,
        entry: _Entry,
        first: bool,
        row: int,
        index: int,
    ) -> StyleAndTextTuples:
        """One row as it is drawn: with what is selected of it marked, on its band when it
        is a line the user entered, lit when it is the row of what a click under the
        mouse would fold, and with its copy chip when it starts what a line gave back."""
        width = self._width
        if self.selection is not None:
            (top, left), (bottom, right) = sorted(self.selection)
            if top <= row <= bottom:
                start = left if row == top else 0
                end = right if row == bottom else width
                line = _marked(line, start, end, "class:jaz.selected")
        if not line:
            return line  # the blank row above a block
        room = width - fragment_list_width(line)
        if isinstance(entry, Command):
            # A line for the agent and a line of Python have a band. A command has none.
            band = f"class:jaz.band.{entry.kind}" if entry.kind in _BANDED else ""
            return [
                *((f"{style} {band}".strip(), text) for style, text, *_ in line),
                (band, " " * max(room, 0)),
            ]
        chips = _chips(entry) if first and _row_text(line).strip() else ()
        if chips:
            pointed = entry is self.hover
            parts: StyleAndTextTuples = []
            for key, label in chips:
                lit = pointed and self.on_chip == key
                parts += [
                    ("", " "),
                    (f"class:jaz.chip{'.hover' if lit else ''}", label),
                ]
            parts = parts[1:]
            taken = fragment_list_width(parts)
            if room > taken:
                line = [*line, ("", " " * (room - taken)), *parts]
            elif pointed and len(chips) == 1:
                # A row with no room for one shows it over its end while the mouse is on it.
                line = [*_clipped(line, width - taken), *parts]
        mark = entry.mark(index) if isinstance(entry, StepsBlock) else None
        if mark is None or entry is not self.hover:
            return line
        if mark.chip is not None and mark.chip[2] == self.on_chip:
            return _marked(line, *mark.chip[:2], "class:jaz.chip.hover")
        if mark.fold is not None and mark.fold == self.on_fold:
            return _lit(line, width)
        return line

    @property
    def width(self) -> int:
        """The columns the view was last drawn at."""
        return self._width

    def entry_at(self, row: int) -> _Entry | None:
        """The entry drawn on screen row ``row`` of the view; none for the blank row
        between two blocks, which is neither's to click."""
        if not 0 <= row < len(self._shown) or not self._shown[row][0]:
            return None
        return self._shown[row][1]

    def copies_at(self, row: int) -> _Entry | None:
        """What a chip copies, when screen row ``row`` is its first."""
        if not 0 <= row < len(self._shown):
            return None
        line, entry, first, _ = self._shown[row]
        # A row with something on it: the first row of an entry with nothing in it (an
        # answer that renders to nothing) is blank, and has nothing to copy.
        on = first and bool(_row_text(line).strip())
        return entry if on and _copies(entry) else None

    def fold_at(self, row: int) -> tuple[StepsBlock, Hashable] | None:
        """What a click on screen row ``row`` folds: the steps block the row is of, and
        which fold of it. That is the row's own (:attr:`_StepRow.fold`), and for a row
        with none the innermost thing open around it (:attr:`_StepRow.within`)."""
        if not 0 <= row < len(self._shown):
            return None
        _, entry, _, index = self._shown[row]
        mark = entry.mark(index) if isinstance(entry, StepsBlock) else None
        if mark is None:
            return None
        assert isinstance(entry, StepsBlock)
        return entry, mark.within if mark.fold is None else mark.fold

    def chip_at(self, row: int, column: int) -> tuple[_Entry, Hashable] | None:
        """The chip at ``column`` of screen row ``row``: the entry it is on, and what of it
        the chip copies."""
        if not 0 <= row < len(self._shown):
            return None
        line, entry, first, index = self._shown[row]
        mark = entry.mark(index) if isinstance(entry, StepsBlock) else None
        if mark is not None and mark.chip is not None:
            start, end, key = mark.chip
            return (entry, key) if start <= column < end else None
        chips = _chips(entry) if first and _row_text(line).strip() else ()
        if not chips:
            return None
        # As `_drawn` decides whether the row shows them.
        taken = sum(len(label) for _, label in chips) + len(chips) - 1
        room = self._width - fragment_list_width(line)
        if room <= taken and not (len(chips) == 1 and entry is self.hover):
            return None
        end = self._width
        for key, label in reversed(chips):
            if end - len(label) <= column < end:
                return entry, key
            end -= len(label) + 1
        return None

    def copied_text(self, entry: _Entry, key: Hashable) -> tuple[str, str]:
        """What the chip ``key`` of ``entry`` copies, and a few words for what that is."""
        if isinstance(entry, StepsBlock):
            if isinstance(key, tuple):
                return entry.steps[key[1]].code.strip("\n"), "the step's code"
            assert isinstance(key, str)
            render, what = _COPIED_STEPS[key]
            return render(entry.steps), what
        if isinstance(entry, AnswerBlock):
            return entry.text, "the answer"
        assert isinstance(entry, _Text)
        return self._transcript.block_text(entry), "the output"

    def _rows(self, first: int, last: int) -> list[tuple[StyleAndTextTuples, int]]:
        """Rows ``first`` to ``last`` of the whole transcript, as last laid out, each with
        the columns its rail takes. A row of a step is what it says of the step's code or
        output, and the columns its rails and its lane take."""
        with self._transcript.lock:
            rows: list[tuple[StyleAndTextTuples, int]] = []
            start = 0
            counts = self._counts(self._width)
            for entry, count in zip(self._transcript.entries, counts, strict=True):
                if start > last:
                    break
                assert entry.rows is not None
                gutter = fragment_list_width(_gutter(entry))
                for at in range(max(first - start, 0), min(last + 1 - start, count)):
                    row = entry.rows[1][at]
                    mark = entry.mark(at) if isinstance(entry, StepsBlock) else None
                    if isinstance(entry, _Reflowed) and entry.boxed:
                        row, edge = _unboxed(row)
                        rows.append((row, gutter + edge))
                        continue
                    if mark is None:
                        rows.append((row, gutter))
                        continue
                    if mark.end is not None:
                        ended = _clipped(row, mark.end)[:-1]
                        row = (
                            _Continued(ended) if isinstance(row, _Continued) else ended
                        )
                    rows.append((row, mark.start))
                start += count
            return rows

    def word_at(self, row: int, column: int) -> tuple[int, int] | None:
        """The columns of the word at ``column`` of row ``row`` of the transcript."""
        ((line, _),) = self._rows(row, row) or [([], 0)]
        text = _row_text(line)
        for found in _WORD.finditer(text):
            start = fragment_list_width([("", text[: found.start()])])
            end = start + fragment_list_width([("", found.group())])
            if start <= column < end:
                return start, end
        return None

    def selected_text(self) -> str:
        """What is selected, as text to paste elsewhere: without the rail before each row,
        with a line the view broke as the one line it is, and without the indentation every
        selected line shares or the spaces a line ends in."""
        if self.selection is None:
            return ""
        (top, left), (bottom, right) = sorted(self.selection)
        rows = self._rows(top, bottom)
        if not rows:
            return ""
        # Each row from where its own rail ends, and the selection's ends counted from there:
        # a row of the banner has no rail, so what the rows share is not the place to lose one.
        texts = [_cut(_row_text(row), gutter) for row, gutter in rows]
        left, right = max(left - rows[0][1], 0), max(right - rows[-1][1], 0)
        # The first row counts only where the selection takes its indentation too.
        shared = min(
            (
                _indent(text)
                for at, ((row, _), text) in enumerate(zip(rows, texts, strict=True))
                if text.strip()
                and not (at and isinstance(row, _Continued))
                and (at or left <= _indent(text))
            ),
            default=0,
        )
        copied = ""
        for at, ((row, _), text) in enumerate(zip(rows, texts, strict=True)):
            goes_on = bool(at) and isinstance(row, _Continued)
            start = left if at == 0 else 0
            # A first row that starts past its own indentation had no say in what is
            # shared, and is copied from where the selection starts.
            if not goes_on and (at or left <= _indent(text)):
                start = max(start, shared)
            if at and not goes_on:
                copied += "\n"
            copied += _cut(text, start, right if at == len(rows) - 1 else None)
        return "\n".join(line.rstrip() for line in copied.split("\n")).strip("\n")

    def scroll(self, rows: int) -> None:
        """Scroll by ``rows``, down when positive. Scrolled to the end, the view follows it."""
        self.follow = False
        self.top = max(self.top + rows, 0)

    def toggle(self, block: StepsBlock, fold: Hashable = "") -> None:
        """Expand or contract ``block``, and bring as much of it into view as fits under its
        first row; or open or close ``fold`` inside it (:attr:`StepsBlock.opened`), with
        the fold's own row keeping its place among the transcript's rows, and brought to
        the top of the view when it was above it."""
        with self._transcript.lock:
            if fold == "":
                block.expanded = not block.expanded
            else:
                block.opened ^= {fold}
            block.rows = None
            self._transcript.version += 1
            self._transcript.reshaped += 1
            # The first row of what is folded keeps its place among the rows and the rows
            # after it move, so the view stops following the end.
            self.follow = False
            entries = self._transcript.entries
            counts = self._counts(self._width)
            at = next((i for i, entry in enumerate(entries) if entry is block), None)
            if at is None:
                return
            start = sum(counts[:at])
            if fold != "":
                # Closed by a click on a row inside it, its own row may be above the view.
                rows = (
                    row
                    for row, mark in enumerate(block.marks)
                    if mark is not None and mark.fold == fold
                )
                self.top = min(self.top, start + next(rows, self.top - start))
                return
            # Its line, under the blank row above the block.
            line = start + block.lead
            self.top = min(max(self.top, start + counts[at] - self.height), line)


def _lit(line: StyleAndTextTuples, width: int) -> StyleAndTextTuples:
    """``line`` highlighted across the whole row."""
    lit: StyleAndTextTuples = [
        (f"{style} class:jaz.hover", text) for style, text, *_ in line
    ]
    lit.append(("class:jaz.hover", " " * max(width - fragment_list_width(line), 0)))
    return lit


class _TranscriptControl(UIControl):
    """Draws a :class:`_View` and takes the mouse on it.

    ``copy`` is called with what a selection or a click on a chip copies, and a few words
    for what that is.
    """

    # Executive call (user, 2026-11-25): "Claude code for instance allows you to highlight
    # and copy text directly via command/ctrl + C, so we should allow that as well", and
    # "we should probably have copy buttons for easy copying of outputs". What Claude Code
    # documents for its full-screen view is followed: "Click and drag to select text",
    # "Triple-click selects the line", and "Selected text copies to your clipboard
    # automatically on mouse release"
    # (https://code.claude.com/docs/en/fullscreen#use-the-mouse). The last is what makes
    # Cmd+C seem to work there: "On terminals that support the kitty keyboard protocol ...
    # Cmd+c also works" (the same section), and that any other terminal keeps the key to
    # itself is inferred from that sentence. So the copy is made before the key is pressed.
    #
    # A terminal reports a drag as the mouse moving with the left button held
    # (https://github.com/prompt-toolkit/python-prompt-toolkit/blob/3.0.52/src/prompt_toolkit/key_binding/bindings/mouse.py#L105),
    # which prompt_toolkit asks for with the any-event mode
    # (.../src/prompt_toolkit/output/vt100.py#L553-L562 at the same tag).

    def __init__(
        self, view: _View, copy: Callable[[str, str], None] | None = None
    ) -> None:
        self._view = view
        self._copy = copy or (lambda text, what: None)
        # What the left button went down on, and the row: an entry with, for a chip of it,
        # what the chip copies, and for a row of a steps block that folds, that fold under
        # `"fold"`.
        self._pressed: tuple[tuple[_Entry, Hashable], int] | None = None
        # Where it went down, as an end of a selection.
        self._anchor: tuple[int, int] | None = None
        # The last click that did nothing else: when, where, and how many it makes.
        self._clicks: tuple[float, tuple[int, int], int] = (0.0, (-1, -1), 0)

    def preferred_height(
        self,
        width: int,
        max_available_height: int,
        wrap_lines: bool,
        get_line_prefix: Any,
    ) -> int | None:
        return min(self._view.rows(width), max_available_height)

    def create_content(self, width: int, height: int) -> UIContent:
        # Each row is filled to the width of the view, so that the mouse is reported where
        # it is: on a cell with nothing drawn in it prompt_toolkit reports the nearest cell
        # to its left that has something, and the first cell of the view when the row has
        # none
        # (https://github.com/prompt-toolkit/python-prompt-toolkit/blob/3.0.52/src/prompt_toolkit/layout/containers.py#L1815-L1867).
        lines = [
            [*line, ("", " " * room)]
            if (room := width - fragment_list_width(line)) > 0
            else line
            for line in self._view.lines(width, height)
        ]
        return UIContent(
            get_line=lambda i: lines[i], line_count=len(lines), show_cursor=False
        )

    def mouse_handler(self, mouse_event: MouseEvent) -> NotImplementedOrNone:
        view = self._view
        kind = mouse_event.event_type
        if kind in (MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN):
            view.scroll(
                -_WHEEL_ROWS if kind == MouseEventType.SCROLL_UP else _WHEEL_ROWS
            )
            return None
        row, column = mouse_event.position.y, mouse_event.position.x
        at = (view.top + row, column)
        entry = view.entry_at(row)
        chip = view.chip_at(row, column)
        fold = view.fold_at(row)
        # A chip takes the click. Off its chips, a row of a steps block folds something:
        # what the row is the fold of (the block's line, a sub-agent's row, the row that
        # counts hidden output), else the innermost thing open around it.
        target: tuple[_Entry, Hashable] | None = chip or (
            (fold[0], ("fold", fold[1])) if fold is not None else None
        )
        if kind == MouseEventType.MOUSE_MOVE:
            dragging = (
                self._anchor is not None and mouse_event.button == MouseButton.LEFT
            )
            # A drag along the line that was pressed is still a click on it.
            if dragging and (self._pressed is None or self._pressed[1] != row):
                assert self._anchor is not None
                view.selection = (self._anchor, at)
                return None
            # Under the mouse: a steps block, or the first row of what a chip copies.
            over = entry if target is not None else view.copies_at(row)
            on_chip = chip[1] if chip is not None else ""
            on_fold = fold[1] if fold is not None else None
            # The row that is lit is the one of what a click would close, and a click on a
            # step's chip closes nothing. (The steps line is lit under its own chips too.)
            if chip is not None and isinstance(chip[1], tuple):
                on_fold = None
            # A row with no room for its chip shows it once the mouse is on the row, which
            # may be where the chip will be.
            if (
                not on_chip
                and over is not None
                and not isinstance(over, StepsBlock)
                and column >= view.width - len(_CHIP)
            ):
                on_chip = "copy"
            under = (over, on_chip, on_fold)
            if dragging or under == (view.hover, view.on_chip, view.on_fold):
                return NotImplemented  # nothing to redraw
            view.hover, view.on_chip, view.on_fold = under
            return None
        if kind == MouseEventType.MOUSE_DOWN:
            left = mouse_event.button == MouseButton.LEFT
            self._pressed = (target, row) if target is not None and left else None
            self._anchor = at if left else None
            if left and view.selection is not None:
                view.selection = None
                return None
            return NotImplemented
        if kind == MouseEventType.MOUSE_UP:
            pressed, self._pressed = self._pressed, None
            anchor, self._anchor = self._anchor, None
            # A click: released on the row it was pressed on, and on what it was pressed
            # on. A drag across the block is not; nor is one from a steps line onto one of
            # its chips or back, which does nothing and selects nothing.
            if target is not None and pressed is not None and pressed[1] == row:
                (on, was), (clicked, key) = pressed[0], target
                if on is clicked:
                    view.selection = None
                    if key != was:
                        return None
                    if fold is not None and chip is None:
                        view.toggle(*fold)
                    else:
                        self._copy(*view.copied_text(clicked, key))
                    return None
            if anchor is None:
                return NotImplemented
            if anchor != at:
                view.selection = (anchor, at)
                self._copy_selection()
                return None
            return self._clicked(at)
        return NotImplemented

    def release(self) -> None:
        """The left button came up somewhere else than on the transcript: what a drag from
        here selected on its way is copied, as it is when the drag ends here."""
        anchor, self._anchor, self._pressed = self._anchor, None, None
        if anchor is not None and self._view.selection is not None:
            self._copy_selection()

    def leave(self) -> bool:
        """The mouse is somewhere else than on the transcript: nothing in it is under the
        mouse any more. Whether that changed what is drawn."""
        view = self._view
        was = view.hover is not None
        view.hover, view.on_chip, view.on_fold = None, "", None
        return was

    def _clicked(self, at: tuple[int, int]) -> NotImplementedOrNone:
        """A click that is on nothing to click: the second on a spot selects the word
        there, and the third its row."""
        view = self._view
        then, where, count = self._clicks
        now = time.monotonic()
        count = count + 1 if where == at and now - then < _DOUBLE_CLICK else 1
        self._clicks = (now, at, count)
        row, column = at
        if count == 2 and (word := view.word_at(row, column)) is not None:
            view.selection = ((row, word[0]), (row, word[1]))
        elif count == 3:
            view.selection = ((row, 0), (row, view.width))
        else:
            return NotImplemented
        self._copy_selection()
        return None

    def _copy_selection(self) -> None:
        text = self._view.selected_text()
        if text:
            self._copy(text, f"{len(text):,} characters")


# What stands for a brace of pasted text while a line's parts are told apart, so that it is
# not read as the start or the end of an interpolation.
_PASTED_BRACES = str.maketrans({"{": "\ue000", "}": "\ue001"})
_BRACES_BACK = str.maketrans({"\ue000": "{", "\ue001": "}"})


#: What was pasted into the entry, and where in its text.
_Paste = tuple[int, str]


def _pasted_ranges(text: str, pastes: Iterable[_Paste]) -> list[tuple[int, int]]:
    """Where each of ``pastes`` still stands in ``text`` as it was pasted: of the places its
    text is found, the nearest to where it went in that no other paste has taken. Typing
    before a paste moves it, so the place it went in is where to start looking and not
    where it must be."""
    ranges: list[tuple[int, int]] = []
    for placed, paste in pastes:
        found = []
        at = text.find(paste) if paste else -1
        while at >= 0:
            end = at + len(paste)
            if not any(at < taken_end and taken < end for taken, taken_end in ranges):
                found.append(at)
            at = text.find(paste, at + 1)
        if found:
            nearest = min(found, key=lambda start: abs(start - placed))
            ranges.append((nearest, nearest + len(paste)))
    return ranges


def _in_ranges(
    text: str, ranges: Iterable[tuple[int, int]], change: Callable[[str], str]
) -> str:
    """``text`` with ``change`` applied to what is inside each of ``ranges``."""
    for start, end in sorted(set(ranges), reverse=True):
        text = text[:start] + change(text[start:end]) + text[end:]
    return text


def _literal(text: str, pastes: Iterable[_Paste]) -> str:
    """``text`` as it is handed to the console when it is a prompt: with each brace of what
    was pasted into it doubled, which is how a prompt spells a brace that is only a
    brace."""
    return _in_ranges(
        text,
        _pasted_ranges(text, pastes),
        lambda pasted: pasted.replace("{", "{{").replace("}", "}}"),
    )


def _entry_spans(
    text: str, continues: str | None, mode: str | None, pastes: Iterable[_Paste] = ()
) -> list[list[tuple[str | None, str]]]:
    """What is in the entry, line by line, as the kinds of text each line holds
    (:func:`jaz._console._line_spans`). A prompt is one entry however many lines it has,
    and the braces of what was pasted into it are its text; anything else is entered a
    line at a time, so each line is told apart on its own."""
    kind = _line_kind(text, continues, mode)
    if kind != "agent":
        return [_line_spans(line, continues, mode) for line in text.split("\n")]
    masked = _in_ranges(
        text,
        _pasted_ranges(text, pastes),
        lambda pasted: pasted.translate(_PASTED_BRACES),
    )
    first, *rest = masked.split("\n")
    lines = [_line_spans(first, continues, mode)]
    lines += [_line_spans(line, "agent") for line in rest]
    return [
        [(kind, part.translate(_BRACES_BACK)) for kind, part in line] for line in lines
    ]


class _PassesRelease:
    """A control under the transcript that says when a mouse button comes up over it, so
    that a drag which began in the transcript and ended on it is finished there."""

    # A terminal reports a button's release to whatever is under the pointer, and
    # prompt_toolkit hands it to that window's control alone
    # (https://github.com/prompt-toolkit/python-prompt-toolkit/blob/3.0.52/src/prompt_toolkit/layout/containers.py#L1815-L1867).
    released: Callable[[], None] = staticmethod(lambda: None)
    #: Called with the mouse over it: whatever was under the mouse in the transcript no
    #: longer is. Returns whether that is to be drawn.
    entered: Callable[[], bool] = staticmethod(lambda: False)

    def mouse_handler(self, mouse_event: MouseEvent) -> NotImplementedOrNone:
        if mouse_event.event_type == MouseEventType.MOUSE_UP:
            self.released()
        redraw = self.entered()
        handled = super().mouse_handler(mouse_event)  # type: ignore[misc]
        return None if redraw else handled


class _EntryControl(_PassesRelease, BufferControl):
    """The entry."""


class _RowControl(_PassesRelease, FormattedTextControl):
    """A row of text under the transcript: a rule of the frame, the status row."""


class _LineLexer(Lexer):
    """Colours the entry as it is typed, each part by what it is (:func:`_entry_spans`)."""

    def __init__(
        self,
        continues: Callable[[], str | None],
        mode: Callable[[], str | None] = lambda: None,
        pastes: Callable[[], Iterable[_Paste]] = lambda: (),
    ) -> None:
        self._continues = continues
        self._mode = mode
        self._pastes = pastes

    def lex_document(self, document: Document) -> Callable[[int], StyleAndTextTuples]:
        lines: list[StyleAndTextTuples] = [
            [(f"class:jaz.{kind}" if kind else "", text) for kind, text in line]
            for line in _entry_spans(
                document.text, self._continues(), self._mode(), self._pastes()
            )
        ]
        return lambda number: lines[number] if number < len(lines) else []

    def invalidation_hash(self) -> tuple[str | None, str | None]:
        # A line's colours are kept for its text
        # (https://github.com/prompt-toolkit/python-prompt-toolkit/blob/3.0.52/src/prompt_toolkit/layout/controls.py#L648-L653),
        # and the same text is another kind of line inside an open prompt, or in the other
        # mode.
        return self._continues(), self._mode()


class _LineCompleter(Completer):
    """Completes a slash command's name and argument, and otherwise the name or attribute
    before the cursor from the session's namespace."""

    def __init__(
        self,
        namespace: dict[str, Any],
        continues: Callable[[], str | None],
        mode: Callable[[], str | None] = lambda: None,
        slash_names: Callable[[], Mapping[str, str]] = dict,
    ) -> None:
        self._complete = rlcompleter.Completer(namespace).complete
        self._continues = continues
        self._mode = mode
        self._slash_names = slash_names

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        line = document.text_before_cursor.lstrip()
        if (
            line.startswith("/")
            and "\n" not in document.text
            and (
                _line_kind(document.text, self._continues(), self._mode()) == "command"
            )
        ):
            name, space, argument = line[1:].partition(" ")
            for word, about in _command_suggestions(line[1:], self._slash_names()):
                yield Completion(
                    word,
                    start_position=-len(argument.lstrip() if space else name),
                    display=word if space else f"/{word}",
                    display_meta=about,
                )
            return
        match = re.search(r"[\w.]+$", document.text_before_cursor)
        # Names are completed where Python is typed: in a line of Python, and inside the
        # braces of a prompt. In a prompt's own words Tab would offer every name that starts
        # as the word does.
        before = document.text_before_cursor
        in_python = _line_kind(
            document.text, self._continues(), self._mode()
        ) == "python" or before.count("{") > before.count("}")
        if match is None or not (in_python or self._mode() is None):
            return
        word = match.group()
        seen: set[str] = set()
        state = 0
        while (found := self._complete(word, state)) is not None:
            state += 1
            if found not in seen:
                seen.add(found)
                yield Completion(found, start_position=-len(word))


class _Stream(io.TextIOBase):
    """A ``sys.stdout`` that writes into the view, or onto the terminal while the view has
    left it (:meth:`FullscreenUI.terminal`)."""

    def __init__(self, ui: FullscreenUI, terminal: TextIO) -> None:
        self._ui = ui
        self._terminal = terminal

    @property
    def terminal(self) -> TextIO:
        """The terminal this stands in for, which is where a sequence for the terminal
        itself goes (:func:`jaz._console._copy_to_clipboard`)."""
        return self._terminal

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return self._terminal.encoding

    @property
    def errors(self) -> str | None:  # type: ignore[override]
        return self._terminal.errors

    @property
    def columns(self) -> int:
        """The columns a line written here has before it wraps: in the view, the terminal's
        but the gutter before what came back; on the terminal, all but its last."""
        columns = shutil.get_terminal_size().columns
        if self._ui.suspended:
            return columns - 1
        return columns - len(_OUTPUT_INDENT)

    def isatty(self) -> bool:
        # What it writes to is drawn like a terminal's: colour codes are shown as colour.
        return True

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        if self._ui.suspended:
            self._terminal.write(text)
            self._terminal.flush()
        else:
            self._ui.write(text)
        return len(text)


class _TranscriptProgress(ConsoleProgress):
    """The live step display of the full-screen session: steps are written into the view as
    they run, and a finished prompt turn's become a :class:`StepsBlock`."""

    # The events and what is kept of each step are `ConsoleProgress`'s. Only where the display
    # goes is replaced, and none of its row counting is needed: the view keeps what it drew.

    def __init__(self, ui: FullscreenUI) -> None:
        super().__init__(stream=ui.out, char_delay=0, contract=True)
        self._ui = ui
        self._mark: int | None = None
        self._question: Any = None

    def _emit(self, text: str, shows: str | None = None) -> None:
        self._ui.write(text, live=True)

    def _start_spinner(self, depth: int, label: str = _LABEL_WAITING) -> None:
        self._label = label
        # Read on every redraw, since a retry relabels a spinner that is already running.
        self._ui.waiting = lambda: self._label

    def _stop_spinner(self) -> None:
        self._ui.waiting = None

    def _make_room(
        self, first: str, hang: str, lines: list[str]
    ) -> tuple[list[str], int]:
        return lines, 0

    def note_output(self, text: str, *, questions: int = 0) -> None:
        # A question that waits for its answer is read from the terminal itself, so the view
        # leaves it for as long. The question was written to the view; `text` is it again, for
        # the terminal.
        if questions > 0 and self._question is None:
            self._question = self._ui.terminal()
            self._question.__enter__()
            self._ui.terminal_out.write(text)
            self._ui.terminal_out.flush()
        elif questions < 0 and self._question is not None:
            question, self._question = self._question, None
            question.__exit__(None, None, None)
        elif not questions and text:
            self._ui.write(text)

    def begin_turn(self) -> None:
        super().begin_turn()
        self._mark = self._ui.transcript.mark()

    def contract_turn(self) -> None:
        self._stop_spinner()
        took = self._elapsed()
        steps, _ = self._close_turn()
        mark, self._mark = self._mark, None
        if steps and mark is not None:
            block = StepsBlock(steps, _steps_label(steps, took))
            self._ui.transcript.collapse(mark, block)
            self._ui.invalidate()


class _FullscreenConsole(JazConsole):
    """The console of a full-screen session: lines come from the view."""

    def __init__(
        self, ui: FullscreenUI, locals: dict[str, Any], *, save: bool = False
    ) -> None:
        super().__init__(locals=locals, mode="text", save=save)
        self._ui = ui

    def raw_input(self, prompt: str = "") -> str:
        return self._ui.read_line(prompt)

    def write(self, data: str) -> None:
        # The read loop says an abandoned line was interrupted on a line of its own
        # (https://github.com/python/cpython/blob/v3.14.7/Lib/code.py#L277-L278). The line
        # is an entry of the view's here, and what is written after one starts a row.
        super().write(data.removeprefix("\n") if data == _INTERRUPTED else data)

    def _run_sigil(
        self, kind: str, target: str | None, rtype: str | None, text: str
    ) -> None:
        # A command that may prompt or draw a menu does so on the ordinary screen (see the
        # module docstring).
        # A skill's or command's turn runs in the view, as any prompt's does.
        if (
            kind == "command"
            and text.split()[0].lower() not in _COMMANDS_IN_VIEW
            and self._command_prompt(text) is None
        ):
            with self._ui.terminal(pause=True):
                super()._run_sigil(kind, target, rtype, text)
        else:
            super()._run_sigil(kind, target, rtype, text)

    def _show_answer(self, value: object) -> None:
        # A text answer is an entry of its own, laid out again for each width and copied
        # whole by its chip. Under `NO_COLOR` it is printed as the plain console prints it.
        if type(value) is not str or not _styled(self._ui.out):
            super()._show_answer(value)
            return
        self._ui.transcript.append(AnswerBlock(value))
        self._ui.invalidate()
        builtins.__dict__["_"] = value
        _ANSWERS.append(value)


#: What ``code.InteractiveConsole.interact`` writes when a line is abandoned with Ctrl-C.
_INTERRUPTED = "\nKeyboardInterrupt\n"

#: The slash commands that neither prompt nor draw a menu, and so run in the view.
_COMMANDS_IN_VIEW = frozenset({"vars", "steps", "copy", "clear", "exit"})


class _Help:
    """``help`` for a full-screen session: about something, printed into the view; with no
    argument, its own prompt on the ordinary screen, where what it prints is seen between one
    ``help>`` and the next. Shown as the ``help`` it stands in for is, which is how a bare
    ``help`` says what it takes."""

    def __init__(self, ui: FullscreenUI, real: Callable[..., Any]) -> None:
        self._ui = ui
        self._real = real

    def __repr__(self) -> str:
        return repr(self._real)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if args or kwargs:
            return self._real(*args, **kwargs)
        with self._ui.terminal():
            # On the ordinary screen its text is paged as it is in the plain console.
            plain, pydoc.pager = pydoc.pager, self._ui.real_pager
            try:
                return self._real()
            finally:
                pydoc.pager = plain


class FullscreenUI:
    """The full-screen view of one interactive session, and the session's side of it.

    Args:
        input: Where keys and mouse reports are read from; the terminal by default.
        output: Where the view is drawn; the terminal by default.
    """

    def __init__(
        self, *, input: Input | None = None, output: Output | None = None
    ) -> None:
        self.transcript = Transcript()
        #: The terminal itself, which ``sys.stdout`` and ``sys.stderr`` are when this is built.
        self.terminal_out: TextIO = sys.stdout
        self.terminal_err: TextIO = sys.stderr
        #: The streams that write into the view.
        self.out = cast("TextIO", _Stream(self, sys.stdout))
        self.err = cast("TextIO", _Stream(self, sys.stderr))
        #: The label of the wait in progress (for a model's reply), when there is one.
        self.waiting: Callable[[], str] | None = None
        #: Whether the view has left the terminal to the session (:meth:`terminal`).
        self.suspended = False
        self._view = _View(self.transcript)
        self._input = input
        self._output = output
        # Whether keys come from the terminal itself, where Ctrl-C is the user's to all of
        # the session's processes (`_interrupt`).
        self._on_terminal = input is None
        self._app: Application[None] | None = None
        self._buffer = Buffer(multiline=False, complete_while_typing=False)
        # The session's console, whose open prompt or statement the next line continues.
        self._console: JazConsole | None = None
        # What the session is waiting to read: a line, with this prompt.
        self._reading = False
        self._prompt = ""
        self._busy_since = time.monotonic()
        self._lines: queue.SimpleQueue[object] = queue.SimpleQueue()
        # The lines of a pasted block after its first, entered without being asked for.
        self._pasted: deque[str] = deque()
        # Held while the session's thread decides between a waiting line and reading one,
        # and while the view's thread decides between queuing a line and entering it. Apart,
        # a line queued between the session's look at `_pasted` and its `_reading = True`
        # would wait for the user's next entry and run after it.
        self._entering = threading.Lock()
        # What was pasted into the entry with a brace in it, and where, whose braces are
        # text if the entry is a prompt (`_literal`).
        self._pastes: list[_Paste] = []
        # What the status row says for a moment, and until when.
        self._flash: tuple[str, float] = ("", 0.0)
        # The session's model, as the status row names it.
        self._model = ""
        self._real_input = builtins.input
        #: ``pydoc``'s own pager, which the session replaces with one that only prints.
        self.real_pager = pydoc.pager

    def progress(self) -> ConsoleProgress:
        """The live step display that draws in this view."""
        return _TranscriptProgress(self)

    # -- the session's side (its own thread) ----------------------------------
    def run(self, namespace: dict[str, Any], *, save: bool = False) -> int:
        """Run the interactive session in the view until it ends; return its exit status.
        ``save`` saves the session (:class:`~jaz._console.JazConsole`)."""
        console = self._console = _FullscreenConsole(self, namespace, save=save)
        with self._session(namespace):
            # Read here, on the session's thread, so the suggestions for `/` have the
            # user's skills and commands from the first line.
            console.session.reload_context()
            styled = self.transcript.styled = _styled(self.out)
            landing = random.choice(_console_header.LANDINGS)
            tagline = random.choice(FLAVOR_TEXTS)
            began = time.monotonic()
            settled = threading.Event()

            def header(width: int) -> str:
                elapsed = math.inf if settled.is_set() else time.monotonic() - began
                return _console_header.frame(
                    landing, tagline, elapsed, columns=width, styled=styled
                )

            # The header is part of the banner's entry and not something a line gave back.
            # The banner is the view's own entry, laid out again when the width changes.
            entry = _Reflowed(
                lambda width: f"{header(width)}\n{_banner(width, styled=styled)}\n",
                boxed=True,
            )
            self.transcript.append(entry)

            def land() -> None:
                # The view is not redrawn on a clock while a session waits at its prompt
                # (`_tick`), so each frame asks for its own drawing.
                length = _console_header.duration(landing, tagline)
                while not settled.wait(_console_header.FRAME):
                    if time.monotonic() - began >= length:
                        settled.set()
                    self.transcript.refresh(entry)
                    self.invalidate()

            threading.Thread(
                target=land, name="jaz-console-header", daemon=True
            ).start()
            try:
                console.interact(banner="", exitmsg="Goodbye!")
            finally:
                # A session that ends while the header moves is written to the terminal
                # with its header at rest.
                settled.set()
        return 0

    @contextmanager
    def _session(self, namespace: dict[str, Any]) -> Iterator[None]:
        """Show the view, and send ``sys.stdout``, ``sys.stderr`` and ``input()`` through it,
        for the length of the block; then write the transcript to the terminal."""
        app = self._app = self._build(namespace)
        started = threading.Event()
        failure: list[BaseException] = []

        def show() -> None:
            try:
                app.run(pre_run=started.set, handle_sigint=False)
            except BaseException as exc:  # noqa: BLE001 - reported on the session's thread
                failure.append(exc)
            finally:
                started.set()
                # A view that is gone can enter no line, so the session ends as on Ctrl-D.
                self._lines.put(_EOF)

        thread = threading.Thread(target=show, name="jaz-console-view", daemon=True)
        thread.start()
        started.wait()
        if failure:
            raise failure[0]
        saved = sys.stdout, sys.stderr, builtins.input, pydoc.pager
        self._real_input, self.real_pager = builtins.input, pydoc.pager
        sys.stdout, sys.stderr, builtins.input = self.out, self.err, self._ask
        # `help(x)` pages its text when `sys.stdin` and `sys.stdout` say they are terminals
        # (https://github.com/python/cpython/blob/v3.14.3/Lib/_pyrepl/pager.py#L17-L24), as
        # the view's stream does, and a pager would draw over the view and read the same
        # keyboard. Printed instead, the text is in the view, which scrolls.
        pydoc.pager = pydoc.plainpager
        # `help` is a builtin only when the `site` module added it
        # (https://docs.python.org/3.14/library/constants.html#constants-added-by-the-site-module).
        real_help = getattr(builtins, "help", None)
        if real_help is not None:
            builtins.help = _Help(self, real_help)
        try:
            yield
        finally:
            sys.stdout, sys.stderr, builtins.input, pydoc.pager = saved
            if real_help is not None:
                builtins.help = real_help
            loop = app.loop
            if app.is_running and loop is not None:
                loop.call_soon_threadsafe(app.exit)
            thread.join(timeout=5)
            self._app = None
            self.terminal_out.write(self.transcript.dump())
            self.terminal_out.flush()
        if failure:
            # The view stopped on an error of its own, which ended the session as Ctrl-D does.
            raise failure[0]

    def read_line(self, prompt: str) -> str:
        """The next line the user enters at ``prompt``.

        Raises:
            EOFError: Ctrl-D on an empty line, or the view has closed.
            KeyboardInterrupt: Ctrl-C at the prompt.
        """
        with self._entering:
            waiting = self._pasted.popleft() if self._pasted else None
            if waiting is None:
                self._model = _session_model()
                self._prompt = prompt
                self._reading = True
        if waiting is not None:
            self.transcript.append(self._command(self._shown_prompt(prompt), waiting))
            self.invalidate()
            _remember(waiting)
            return waiting
        self._repaint()
        line = self._lines.get()
        if line is _EOF:
            raise EOFError
        if line is _INTERRUPT:
            raise KeyboardInterrupt
        assert isinstance(line, str)
        _remember(line)
        return line

    def write(self, text: str, *, live: bool = False) -> None:
        """Add ``text`` to the view, as the live step display's with ``live``
        (:meth:`Transcript.write`). Safe from any thread."""
        self.transcript.write(text, live=live)
        self.invalidate()

    def invalidate(self) -> None:
        """Have the view redrawn. Safe from any thread."""
        app = self._app
        if app is not None and app.is_running:
            app.invalidate()

    def _repaint(self) -> None:
        """Have the view drawn again in full, over whatever the screen holds. Safe from any
        thread."""
        # Done each time the view waits for a line, which a queued pasted line skips. The view
        # redraws only what changed since its last frame, so anything written to the terminal
        # behind its back stays on the screen, and shifts what is drawn after it: a child
        # process writing to the stderr it inherited left stray text and misplaced rows that
        # `/vars` then drew among (observed: `subprocess.run('echo x >&2', shell=True)` in the
        # Python mode, the screen read through pyte 0.8.2). Executive call (user, 2026-11-30):
        # a full repaint after each run, over also sending what child processes write into
        # the transcript, which would show their output but change how the view owns the
        # terminal. Known limitation: what a child process writes is still not shown, and the
        # damage stays until the view next waits for a line.
        #
        # Not `Renderer.clear`, which Ctrl-L calls (prompt_toolkit 3.0.52's `clear-screen`,
        # `key_binding/bindings/named_commands.py:152`, bound in `basic.py:155`; read in the
        # installed package): it leaves the alternate screen before erasing, so it wipes the
        # screen the user had before `jaz` (observed: it writes `\x1b[?1049l` before
        # `\x1b[2J`). The screen is erased and the cursor put at its corner by absolute
        # moves, since the renderer's own `erase` moves it relative to where it last left it,
        # which stray output has changed. Not flushed here, so that the erase goes out with
        # the frame in the render's one write: flushed apart, the terminal would show a blank
        # screen until the frame came.
        app = self._app
        loop = app.loop if app is not None else None
        if app is None or loop is None or not app.is_running or self.suspended:
            return

        def repaint() -> None:
            # A click before the next frame is drawn goes to the frame on the screen: `reset`
            # empties the mouse handlers (`self.mouse_handlers = MouseHandlers()`, renderer.py
            # line 396 in 3.0.52), which lost such a click (inferred from that line, after a CI
            # run on 3.14 timed out waiting for a chip's copy just after a line ran).
            handlers = app.renderer.mouse_handlers
            app.renderer.reset(leave_alternate_screen=False)
            app.renderer.mouse_handlers = handlers
            app.output.erase_screen()
            app.output.cursor_goto(0, 0)
            app.invalidate()

        loop.call_soon_threadsafe(repaint)

    @contextmanager
    def terminal(self, *, pause: bool = False) -> Iterator[None]:
        """Leave the terminal to the session's thread for the length of the block: the view
        goes, the ordinary screen comes back in its usual mode, and ``sys.stdout`` and
        ``sys.stderr`` are the terminal's again (:attr:`out` and :attr:`err` write to it too).
        With ``pause``, wait for Enter before the view returns, so that what the block
        printed can be read."""
        app = self._app
        loop = app.loop if app is not None else None
        if app is None or loop is None or not app.is_running or self.suspended:
            yield
            return
        parked = threading.Event()
        resume = threading.Event()

        async def park() -> None:
            async with in_terminal():
                parked.set()
                await asyncio.get_running_loop().run_in_executor(None, resume.wait)

        parking = asyncio.run_coroutine_threadsafe(park(), loop)
        while not parked.wait(0.05):
            if parking.done():
                parking.result()  # raises what stopped it
                break
        self.suspended = True
        # The terminal's own streams, not the view's passing text through: `input()` reads
        # with readline only when `sys.stdin` and `sys.stdout` are the process's own
        # (https://github.com/python/cpython/blob/v3.14.3/Python/bltinmodule.c#L2370-L2372).
        # What was there is put back as found, which during a turn is the capture of an
        # agent's output.
        streams = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = self.terminal_out, self.terminal_err
        try:
            yield
            if pause:
                try:
                    self._real_input(
                        "\nPress Enter to return to the full-screen view. "
                    )
                except (EOFError, KeyboardInterrupt):
                    pass
        finally:
            sys.stdout, sys.stderr = streams
            self.suspended = False
            resume.set()
            parking.result()

    def _ask(self, prompt: object = "") -> str:
        """``input()`` for the session: asked on the ordinary screen, then shown in the
        view."""
        if self.suspended:
            # Already on the ordinary screen (a slash command's own prompt): nothing to leave,
            # and the view shows none of what is written there.
            return self._real_input(prompt)
        with self.terminal():
            answer = self._real_input(prompt)
        self.write(f"{prompt}{answer}\n")
        return answer

    def _continues(self) -> str | None:
        """What the line being typed continues (:attr:`JazConsole.continues`)."""
        console = self._console
        return console.continues if console is not None else None

    def _typing_continues(self) -> str | None:
        """What the line in the entry line continues. While a line runs, nothing: what is
        typed then is for the next prompt, and the statement that is running is still in
        the console's buffer, where it would read as one left open."""
        return self._continues() if self._reading else None

    def _slash_names(self) -> Mapping[str, str]:
        """The user's skills and commands, each with what it is, as last read: the
        suggestions read no file, since they are made on the view's thread."""
        console = self._console
        context = console.session.loaded_context if console is not None else None
        return context.slash_names if context is not None else {}

    def _mode(self) -> str | None:
        """The session's mode (:attr:`JazConsole.mode`)."""
        console = self._console
        return console.mode if console is not None else None

    def _typing(self) -> str:
        """The kind of line in the entry line, as far as it is typed."""
        return _line_kind(self._buffer.text, self._typing_continues(), self._mode())

    def _shown_prompt(self, prompt: str) -> str:
        """The prompt of the line being read, given the one the read loop asked with
        (:meth:`JazConsole.prompt_for`)."""
        console = self._console
        return console.prompt_for(prompt) if console is not None else prompt

    def _echo(self, prompt: str, text: str, pastes: Iterable[_Paste] = ()) -> str:
        """What was entered at ``prompt`` as the view shows it: its first line after the
        prompt, and the others under it."""
        hang = " " * len(prompt)
        if not _styled(self.out):
            return f"{prompt}{text}".replace("\n", f"\n{hang}")
        first, *rest = _entry_spans(text, self._continues(), self._mode(), pastes)
        # The prompt in the colour of what the whole entry is, then each line's parts.
        kind = _prompt_kind(_line_kind(text, self._continues(), self._mode()))
        lines = [f"{theme.paint(kind, prompt)}{_painted(first, bold=True)}"]
        lines += [f"{hang}{_painted(line, bold=True)}" for line in rest]
        return "\n".join(lines)

    def _command(
        self, prompt: str, text: str, pastes: Iterable[_Paste] = ()
    ) -> Command:
        """What was entered at ``prompt`` as an entry of the transcript."""
        kind = _line_kind(text, self._continues(), self._mode())
        return Command(self._echo(prompt, text, pastes), kind)

    def flash(self, text: str) -> None:
        """Say ``text`` in the status row for a moment. Safe from any thread."""
        self._flash = (text, time.monotonic() + _FLASH_SECONDS)
        self.invalidate()

    def copy(self, text: str, what: str) -> None:
        """Copy ``text`` to the clipboard and say in the status row that ``what`` was
        copied, or that it could not be."""
        how = _copy_to_clipboard(text, self.terminal_out)
        self.flash(
            f"Could not copy: {_NO_CLIPBOARD}." if how is None else _copied(how, what)
        )

    def _paste(self, text: str) -> None:
        """Put ``text`` into the entry as pasted."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        placed = self._buffer.cursor_position
        self._buffer.insert_text(text)
        if "{" in text or "}" in text:
            self._pastes.append((placed, text))

    def _switch_mode(self) -> None:
        """Change the session's mode, as a line that starts with ``!`` does."""
        console = self._console
        if console is not None and console.mode is not None:
            console.mode = _other_mode(console.mode)

    # -- the view's side (the application's thread) ---------------------------
    def _build(self, namespace: dict[str, Any]) -> Application[None]:
        self._buffer = Buffer(
            multiline=False,
            # A slash command's suggestions come up as it is typed. Names from the
            # namespace wait for Tab, as in a Python session.
            complete_while_typing=Condition(
                lambda: (
                    self._typing() == "command"
                    and self._buffer.text.lstrip().startswith("/")
                )
            ),
            completer=_LineCompleter(
                namespace, self._typing_continues, self._mode, self._slash_names
            ),
            history=_history(),
        )
        view = self._view

        def prefix(line: int, wraps: int) -> StyleAndTextTuples:
            # The prompt before the first row, in the colour of what the entry is
            # (`_prompt_kind`) and not bold as what is typed after it is, which is how the
            # line is shown once entered; and its width before every other row.
            prompt = self._shown_prompt(self._prompt) if self._reading else ""
            if line or wraps:
                return [("", " " * len(prompt))]
            return [(f"class:jaz.{_prompt_kind(self._typing())} nobold", prompt)]

        transcript = _TranscriptControl(view, self.copy)

        def under(control: Any) -> Any:
            control.released = transcript.release
            control.entered = transcript.leave
            return control

        # A selection is dropped by what is typed next, as by the next press of the mouse.
        self._buffer.on_text_changed += lambda _: setattr(view, "selection", None)
        entry = Window(
            under(
                _EntryControl(
                    self._buffer,
                    lexer=_LineLexer(
                        self._typing_continues, self._mode, lambda: self._pastes
                    ),
                )
            ),
            style="class:jaz.typed",
            wrap_lines=True,
            dont_extend_height=True,
            height=Dimension(min=1, max=_ENTRY_ROWS),
            get_line_prefix=prefix,
        )

        def frame() -> str:
            # The rules take the colour of what the entry is, as its prompt does, and are
            # beside the point while a line runs.
            return f"class:jaz.{_prompt_kind(self._typing()) if self._reading else 'muted'}"

        def rule() -> Window:
            return Window(under(_RowControl("")), char="─", height=1, style=frame)

        def to_the_end(mouse_event: MouseEvent) -> None:
            if mouse_event.event_type == MouseEventType.MOUSE_UP:
                transcript.release()
                view.follow = True

        jump = ConditionalContainer(
            Window(
                FormattedTextControl(lambda: [("class:jaz.jump", _JUMP, to_the_end)]),
                height=1,
                dont_extend_width=True,
            ),
            filter=Condition(lambda: not view.follow),
        )
        # The entry is framed by two rules and stays at the foot of the screen, with the
        # status row under it, and the transcript takes the rows above.
        body = HSplit(
            [
                FloatContainer(
                    Window(transcript, always_hide_cursor=True),
                    floats=[Float(bottom=0, content=jump)],
                ),
                rule(),
                entry,
                rule(),
                VSplit(
                    [
                        Window(under(_RowControl(self._status)), height=1),
                        Window(
                            under(_RowControl(lambda: [("", self._model)])),
                            height=1,
                            dont_extend_width=True,
                            align=WindowAlign.RIGHT,
                        ),
                    ],
                    padding=2,
                    style="class:jaz.status",
                ),
            ]
        )
        menu = Float(xcursor=True, ycursor=True, content=CompletionsMenu(max_height=8))
        app: Application[None] = Application(
            layout=Layout(FloatContainer(body, floats=[menu]), focused_element=entry),
            key_bindings=self._bindings(),
            style=Style.from_dict(_styles() if _styled(self.out) else _UNSTYLED),
            # prompt_toolkit draws in 256 colours unless told otherwise
            # (https://github.com/prompt-toolkit/python-prompt-toolkit/blob/3.0.52/src/prompt_toolkit/output/vt100.py#L738-L760,
            # .../src/prompt_toolkit/output/color_depth.py#L25-L34 at the same tag).
            color_depth=ColorDepth.TRUE_COLOR if theme.active().truecolor else None,
            full_screen=True,
            mouse_support=True,
            # The view runs off the main thread, where prompt_toolkit takes no SIGWINCH and
            # sees a resize only by polling the size, every half second unless set
            # (https://github.com/prompt-toolkit/python-prompt-toolkit/blob/3.0.52/src/prompt_toolkit/application/application.py#L1211-L1231,
            # #L1571-L1574, #L206). A poll redraws only when the size changed.
            terminal_size_polling_interval=_TICK,
            input=self._input or create_input(sys.stdin),
            output=self._output or create_output(stdout=self.terminal_out),
        )

        # The spinner in the status row, on a clock of the view's own rather than
        # `refresh_interval`, which redraws whether anything changed or not
        # (https://github.com/prompt-toolkit/python-prompt-toolkit/blob/3.0.52/src/prompt_toolkit/application/application.py#L545-L557):
        # that kept a session idle at its prompt drawing ten times a second, at about 4% of a
        # core (observed: a session left at its prompt for 10 s took 3.7% of a core before
        # and 0.1% after, prompt_toolkit 3.0.52 on macOS).
        def clock() -> None:
            app.create_background_task(self._tick())

        app.pre_run_callables.append(clock)
        # How long a lone Escape waits to be told from the start of a key's sequence, and
        # then from the first key of an Alt chord, which are half a second and a second
        # unless set
        # (https://github.com/prompt-toolkit/python-prompt-toolkit/blob/3.0.52/src/prompt_toolkit/application/application.py#L286-L301):
        # Escape leaves the Python mode, and a second and a half reads as a key that did
        # nothing.
        app.ttimeoutlen = _ESCAPE_WAIT
        app.timeoutlen = _CHORD_WAIT
        return app

    @property
    def _animates(self) -> bool:
        """Whether what the status row says changes with the clock: while a line runs (its
        spinner, and that it runs once it has run `_BUSY_AFTER`), and while a flash shows."""
        return not self._reading or time.monotonic() < self._flash[1]

    async def _tick(self) -> None:
        """Redraw the view every `_TICK` while the status row changes with the clock, and
        once more after, so that the row is drawn as it stops."""
        # Once more rather than for a `_TICK` past the end: ticks come later than `_TICK`
        # apart by whatever held the loop, so a window that long can fall between two.
        was = False
        while True:
            await asyncio.sleep(_TICK)
            animates = self._animates
            if animates or was:
                self.invalidate()
            was = animates

    def _status(self) -> StyleAndTextTuples:
        waiting = self.waiting
        said, until = self._flash
        if time.monotonic() < until:
            return [("", said)]
        if self._reading or time.monotonic() - self._busy_since < _BUSY_AFTER:
            kind = self._typing()
            style = f"class:jaz.status.{kind}" if kind in ("agent", "python") else ""
            text = self._buffer.text
            # Asked only while the session's thread waits for a line (`_reads_as_python`).
            typed_python = self._reading and kind == "agent" and self._mode() == "text"
            if typed_python and _reads_as_python(text):
                return [(style, _STATUS_PYTHON_TYPED)]
            if kind == "agent" and not text and self._typing_continues() is None:
                return [(style, _STATUS_TEXT_MODE)]
            return [(style, _STATUS[kind])]
        says = self._says(self._buffer.text)
        enter = _STATUS_ENTER_SAYS if says else _STATUS_ENTER_QUEUES
        if waiting is None:
            return [("", f"running… · {enter} · ctrl+c interrupts")]
        frame = _SPINNER_FRAMES[int(time.monotonic() / 0.08) % len(_SPINNER_FRAMES)]
        return [("", f"{frame} {waiting()}… · {enter} · ctrl+c interrupts")]

    def _bindings(self) -> KeyBindings:
        bindings = KeyBindings()
        view = self._view

        @bindings.add("enter")
        def _(event: KeyPressEvent) -> None:
            with self._entering:
                if not self._reading:
                    self._enter_while_running()
                    return
            text = self._buffer.text
            prompt = self._shown_prompt(self._prompt)
            if self._typing() != "agent":
                # Python and commands are entered a line at a time, a pasted block's too.
                first, *rest = text.split("\n")
                self._buffer.reset(append_to_history=True)
                self._pastes.clear()
                self._pasted.extend(rest)
                self._enter(first, self._command(prompt, first))
                return
            if text.endswith("\\") and self._buffer.document.is_cursor_at_the_end:
                # The backslash that continues a prompt onto the next line.
                self._buffer.delete_before_cursor()
                self._buffer.insert_text("\n")
                return
            # A prompt is one entry however many lines it has, and the braces of what was
            # pasted into it reach the agent as braces.
            sent = _literal(text, self._pastes)
            shown = self._command(prompt, text, list(self._pastes))
            if sent.strip():
                self._buffer.history.append_string(sent)
            self._buffer.reset()
            self._pastes.clear()
            self._enter(sent, shown)

        @bindings.add("c-j")
        @bindings.add("escape", "enter")
        def _(event: KeyPressEvent) -> None:
            self._buffer.insert_text("\n")

        # The line ends where a paste does not, so its lines arrive as one event
        # (https://github.com/prompt-toolkit/python-prompt-toolkit/blob/3.0.52/src/prompt_toolkit/key_binding/bindings/basic.py#L234-L246,
        # whose handler this stands in for).
        @bindings.add(Keys.BracketedPaste)
        def _(event: KeyPressEvent) -> None:
            self._paste(event.data)

        # A tester's first try at pasting was this key, which in a full-screen application
        # is prompt_toolkit's page-down
        # (.../src/prompt_toolkit/key_binding/bindings/page_navigation.py#L60 at the same
        # tag, turned on by .../src/prompt_toolkit/application/application.py#L216-L219).
        @bindings.add("c-v")
        def _(event: KeyPressEvent) -> None:
            text = _clipboard_text()
            if text is None:
                self.flash("Could not paste: found no pbpaste, wl-paste or xclip here.")
            else:
                self._paste(text.rstrip("\n"))

        # With text selected at a prompt the key copies it, as it does in Claude Code ("If
        # you have a selection active, Ctrl+c copies instead of cancelling",
        # https://code.claude.com/docs/en/fullscreen#use-the-mouse). While a line runs it
        # interrupts whatever is selected, which is what the status row says it does then:
        # an implementation choice, not decided by the user.
        #
        # Escape is not bound for a selection. Bound, it has to be eager to be prompt, and an
        # eager Escape takes the first key of every Alt chord: with a selection showing,
        # Alt-Enter entered the prompt and Option-Left typed a "b". There Escape "performs
        # the key's usual action … and the selection stays highlighted" (the same section).
        copying = Condition(lambda: view.selection is not None and self._reading)

        @bindings.add("c-c", filter=copying)
        def _(event: KeyPressEvent) -> None:
            text = view.selected_text()
            view.selection = None
            if text:
                self.copy(text, f"{len(text):,} characters")

        @bindings.add("c-c", filter=~copying)
        def _(event: KeyPressEvent) -> None:
            # The lines of a pasted block that were still to be entered go with it.
            self._pasted.clear()
            if self._reading:
                # As the plain console shows it: the line as far as it was typed, with
                # `KeyboardInterrupt` under it (which `interact` writes).
                typed = self._buffer.text
                self._buffer.reset()
                self._pastes.clear()
                prompt = self._shown_prompt(self._prompt)
                self._enter(_INTERRUPT, self._command(prompt, typed))
            else:
                self._interrupt()

        # Where a key changes the mode: at an empty line that starts one, while the session
        # waits for it. Then the session's thread is in `read_line` and reads the mode only
        # once Enter has handed it the line.
        at_a_fresh_line = Condition(
            lambda: (
                self._reading
                and not self._buffer.text
                and self._continues() is None
                and self._mode() is not None
            )
        )
        in_python = at_a_fresh_line & Condition(lambda: self._mode() == "python")

        @bindings.add("!", filter=at_a_fresh_line)
        def _(event: KeyPressEvent) -> None:
            self._switch_mode()

        # Not eager: an Escape that a key follows at once is an Alt chord (Alt-Enter adds a
        # line), and it is taken for the key itself after `_CHORD_WAIT`.
        @bindings.add("escape", filter=in_python)
        @bindings.add("backspace", filter=in_python)
        @bindings.add("c-u", filter=in_python)
        def _(event: KeyPressEvent) -> None:
            self._switch_mode()

        at_empty_prompt = Condition(lambda: self._reading and not self._buffer.text)

        @bindings.add("c-d", filter=at_empty_prompt)
        def _(event: KeyPressEvent) -> None:
            self._enter(_EOF, None)

        @bindings.add("pageup")
        def _(event: KeyPressEvent) -> None:
            view.scroll(-max(view.height - 1, 1))

        @bindings.add("pagedown")
        def _(event: KeyPressEvent) -> None:
            view.scroll(max(view.height - 1, 1))

        indenting = Condition(
            lambda: (
                self._typing() == "python"
                and not self._buffer.document.current_line_before_cursor.strip()
            )
        )

        @bindings.add("tab", filter=indenting)
        def _(event: KeyPressEvent) -> None:
            self._buffer.insert_text("    ")

        return bindings

    def _enter_while_running(self) -> None:
        """Take what is in the entry while a line runs. A prompt is said to the agent of
        the turn that is running, which reads it before its next step. Anything else, and
        a prompt when no turn is running, is entered when the session next reads a line."""
        # Executive call (user, 2026-11-25): a message reaches the agent "at next step
        # boundary", and a Python line or a command typed mid-turn waits for the turn to
        # end. Implementation choices, not decided by the user: what waits is entered as
        # the lines of a pasted block are, so Ctrl-C drops it with them; and a capture
        # (`name <- ...`) waits too, since it asks for a result of its own.
        text = self._buffer.text
        if not text.strip():
            return
        says = self._says(text)
        if says and text.endswith("\\") and self._buffer.document.is_cursor_at_the_end:
            # The backslash that continues a prompt onto the next line.
            self._buffer.delete_before_cursor()
            self._buffer.insert_text("\n")
            return
        console = self._console
        shown = self._command(
            self._shown_prompt(self._prompt), text, list(self._pastes)
        )
        # Said as it was typed: its braces are text, a message being no t-string. The turn
        # may have ended since `_says` looked, and then the message waits as a prompt.
        if says and console is not None and console.session.steer(text.strip()):
            self.transcript.append(shown)
            self._view.follow = True
            self.flash(_STATUS_SAID)
        elif self._typing() == "agent":
            self._pasted.append(_literal(text, self._pastes))
            self.flash(_STATUS_QUEUED)
        else:
            # Python and commands are entered a line at a time.
            self._pasted.extend(text.split("\n"))
            self.flash(_STATUS_QUEUED)
        self._buffer.history.append_string(text)
        self._buffer.reset()
        self._pastes.clear()

    def _says(self, text: str) -> bool:
        """Whether ``text``, entered now, is a message for the agent of a turn that is
        running: in text mode, while a prompt turn runs, a line that is a prompt and
        nothing else (not a capture, a command, an inspection, a ``!`` or an exit word).
        An empty line counts, as the prompt it would become."""
        console = self._console
        if console is None or not console.session.is_turn_running:
            return False
        if self._mode() != "text":
            return False
        typed = text.strip()
        if not typed:
            return True
        if typed.startswith("!") or typed in _EXIT_WORDS:
            return False
        if _CAPTURE_START.fullmatch(text.rstrip()):
            return False  # a capture with its prompt still to be typed
        parsed = _parse_sigil(text, "text")
        return parsed is not None and parsed[:2] == ("prompt", None)

    def _interrupt(self) -> None:
        """Interrupt the line that is running, as Ctrl-C on a terminal does."""
        _interrupt_main()
        app = self._app
        if self._on_terminal and app is not None:
            _interrupt_foreground(app.input.fileno())

    def _enter(self, line: object, shown: Command | None) -> None:
        """Hand ``line`` to the session, with ``shown`` added to the view."""
        self._reading = False
        self._busy_since = time.monotonic()
        self._view.follow = True
        self._view.selection = None
        if shown is not None:
            self.transcript.append(shown)
        self._lines.put(line)


def _interrupt_main() -> None:
    """Interrupt the session's thread as Ctrl-C on a terminal would."""
    # A signal sent to the thread, so that a call it is blocked in (a model's reply) is cut
    # short. Observed on CPython 3.14.3, macOS: `_thread.interrupt_main()` from a second
    # thread ended a `time.sleep(2)` on the main one after 2.0 s, `pthread_kill` after 0.3 s.
    main = threading.main_thread().ident
    if hasattr(signal, "pthread_kill") and main is not None:
        signal.pthread_kill(main, signal.SIGINT)
    else:  # pragma: no cover - not POSIX
        import _thread

        _thread.interrupt_main()


def _interrupt_foreground(terminal: int) -> None:
    """Send the interrupt to every process of the terminal's foreground group, when this
    process is in it."""
    # In its usual mode a terminal sends Ctrl-C's signal to that whole group
    # (https://pubs.opengroup.org/onlinepubs/9699919799/basedefs/V1_chap11.html#tag_11_01_09,
    # INTR); the view has it in raw mode, where Ctrl-C is a key, so the children a line
    # started would never hear of it.
    # Observed on a pty before this was added (CPython 3.14.3, macOS): `os.system("sleep 8")`
    # ran its 8 s through Ctrl-C, and an interrupted `subprocess.run("sleep 47", shell=True)`
    # left the `sleep` running. Sent as well as `_interrupt_main`, not instead of it: a
    # signal to the group goes to any one thread of this process that does not block it
    # (https://pubs.opengroup.org/onlinepubs/9699919799/functions/V2_chap02.html#tag_15_04_01),
    # not to the main one in particular. Observed with both
    # sent from a second thread (same build, 25 runs each): a `time.sleep`, a
    # `subprocess.run` and an `os.system` on the main thread each ended at once, with one
    # `KeyboardInterrupt` and never two (`os.system` returns 2 and raises none, as it does
    # in the plain console).
    try:
        group = os.getpgrp()
        if os.tcgetpgrp(terminal) == group:
            os.killpg(group, signal.SIGINT)
    except OSError:
        pass  # no terminal on that descriptor, or the group is gone


def _history() -> InMemoryHistory:
    """The lines the plain console's history holds, which ``_interactive`` has loaded."""
    history = InMemoryHistory()
    try:
        import readline
    except ImportError:  # pragma: no cover - platform dependent
        return history
    for index in range(1, readline.get_current_history_length() + 1):
        line = readline.get_history_item(index)
        if line:
            history.append_string(line)
    return history


def _remember(line: str) -> None:
    """Add ``line`` to the plain console's history, which is written out when the session
    ends."""
    if not line.strip():
        return
    try:
        import readline
    except ImportError:  # pragma: no cover - platform dependent
        return
    readline.add_history(line)
