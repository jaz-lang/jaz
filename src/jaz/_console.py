"""The interactive ``jaz`` console — an agent to talk to, with a Python session behind it.

After ``pip install jaz-lang`` the ``jaz`` command (registered in ``[project.scripts]``)
opens a session in which a line is a prompt for an agent, much shorter than a full
``jaz.invoke(...)`` call, and ``!`` switches to a Python console that shares the session's
variables. Nothing is pre-imported: ``import jaz`` as in any Python session.

Design principles (settled with the user)
-----------------------------------------
- **A session has two modes, and starts in the text one.** In text mode (prompt ``>``) a
  line is a prompt for the agent. ``!`` enters Python mode (prompt ``>>>``), where a line is
  Python, in a normal ``code.InteractiveConsole``: arbitrary Python runs, variables
  persist, ``_`` holds the last result, history and tab-completion work. The mode stays
  until it is switched back.
- **A sigil line runs directly, and its prompt is a t-string.** The console runs each sigil
  itself rather than rewriting it into Python source, so nothing is bound in the namespace
  for the sigils' sake. A prompt's text is evaluated in the namespace as a literal
  ``t"..."`` and passed to the turn's invoke as the ``task`` input, so ``{var}`` binding,
  ``:name`` binding-name selection and collision handling come from
  :func:`jaz._templates.normalize_inputs` with **zero** duplicated logic. A ``!conversion`` or a
  ``:spec`` that is not a valid identifier raises there, so a typed
  ``summarize {rate:.0%}`` is an error rather than a formatted value. This is
  why the console requires the t-string Python floor (PEP 750 t-strings -> **3.14+**).
- **A session is one conversation, in one Python session.** Every prompt turn continues
  the conversation of the one before, in the same REPL, which is the session's own
  namespace: the agent reads the session's variables by name and what it assigns stays,
  for the user and for its later turns. The Python the user runs between prompts is shown
  to the agent with the next one, with what it printed. A turn only adds to the
  conversation, so each query to the model starts with the messages of the one before.
  ``/clear`` starts a new conversation and keeps the variables.
- **The user can say something to a turn that is running.** In the full-screen view a
  prompt entered while a turn runs is a message the agent reads before its next step; any
  other line entered then is run when the turn ends. The plain console reads no line
  while a turn runs: there Ctrl-C and a new prompt continue the same conversation.
- **One agent, which cannot change its own settings.** A prompt turn's agent gets the ``jaz``
  module as an input, so it can answer questions about jaz and read its source. It and every
  agent it invokes run in a sandbox open to any import, any attribute and any file except the
  console's own: its ``open`` refuses to write anything in ``~/.jaz`` and to read
  ``credentials.json``. ``jaz.configure`` and the credentials store refuse agent code. What
  the agent can do is ask: ``set_model`` switches the model, through the same code as
  ``/model``, and ``write_jaz_file`` writes a file in ``~/.jaz`` (its own ``AGENTS.md`` and
  skills, or the settings), each once the user approves, with the change shown first.
  Nothing else an agent does asks for approval. The
  user's own lines are not sandboxed, and a function keeps the rights of whoever defined
  it: the agent can call a function the user defined, which runs with the user's.
- **The agent follows the instructions and skills the user keeps for coding agents.** JAZ's
  own, ``~/.jaz/AGENTS.md`` and ``~/.jaz/skills``, and, once the user says yes to them, those
  kept for Claude Code, Codex, GitHub Copilot, Cursor and Gemini CLI: an interactive session
  asks about each it finds that it has not asked about before, and ``/import`` asks again.
  They are read where they are each time a conversation starts, and their skills and
  commands are slash commands (:mod:`jaz._console_context`).
- **Every session is saved, and none is resumed.** The ``jaz`` command saves each session it
  runs to ``~/.jaz/sessions`` unless ``--no-save`` is given: its prompts, the Python the user
  ran, the agent's steps (sub-invokes' included) and its answers. A session always starts a
  new conversation in an empty namespace; an earlier one is loaded as a variable, by
  ``/load`` or by the agent's own ``load_session`` (:mod:`jaz._console_sessions`).
- **No hooks by default.** Bare ``jaz`` enables nothing that requires an external service
  (fixing the Jaeger footgun); tracing/logging/budgets are opt-in CLI flags.
- **A session with no usable LLM starts with setup, not a traceback.** jaz ships with no
  model and no key configured, and every prompt sigil is an LLM call, so an interactive
  session with no LLM runs ``/login`` then ``/model`` first. The startup check is
  presence-only and deliberately cheap — no litellm import, no network — and *fails open*:
  a setup it cannot classify is assumed working. Neither command sends a request to check
  the key or model, so a first turn that fails on setup ends with a pointer at ``/login`` or
  ``/model`` (:func:`_llm_setup_hint`) instead of a bare provider traceback.
- **Config via CLI flags + in-session reconfigure.** Startup flags feed ``jaz.configure``;
  because it is a real console, ``jaz.configure(...)`` also works mid-session. Both are
  per-session; defaults that should outlive the session go in ``~/.jaz/settings.json``
  (:mod:`jaz._user_settings`), which ``/model`` writes, and API keys in
  ``~/.jaz/credentials.json``, which ``/login`` writes — prompting with hidden input so the
  key never reaches the history file, and asking before it stores the key.

What a line is
--------------
A ``!`` at the start of a session's line switches from one mode to the other, in both
directions, and the rest of the line is read in the mode switched to. A script and piped
input have no modes: there a line is Python unless it is one of the forms below, and a
prompt's sigil is ``%``. ``-c`` takes one line, which is a prompt unless it is one of them.

Each form begins with a token that is illegal as the start of a Python statement, so
in Python mode and in a script claiming it can never shadow valid Python. In text mode they
are what keeps a line from being a prompt:

===================  ==================================================================
Typed line           Does
===================  ==================================================================
``prompt``           In text mode, and as ``% prompt`` in a script: run one agent turn on
                     ``t"prompt"``, print the result and bind it to
                     ``_``: text as text, anything else as a bare expression would be
                     (see :func:`_show_answer`). The turn continues the session's
                     conversation, in the session's namespace (see :func:`_bind_chat`).
                     (Un-annotated sets no return type -> any
                     value comes back; NOT ``ReturnType(None)``, which would force a
                     ``None`` result.)
``!``                Switch between text mode and Python mode. ``!line`` switches and
                     then reads ``line`` in the new mode. Interactive sessions only.
``target <- prompt`` Run the turn and bind its result to ``target``.
``t: T <- prompt``   Same, with ``ReturnType(T)`` (``T`` eval'd in the ns; ``ReturnType``
                     adds a class in ``T`` as an input, so a session-local
                     ``a: Apology <- ...`` is constructible)
``?expr``            Print what an agent is shown for ``expr`` (eval'd in the ns).
``/login [p]``       Store an API key for provider ``p`` (or check the GitHub Copilot
                     sign-in), then offer the model menu. ``/logout [p]`` removes the key.
``/model [id]``      Switch the session's model and save it as the default. Without an
                     argument, each command offers a menu.
``/import``          Choose which instructions, skills and commands kept for other coding
                     agents the agent is given (:mod:`jaz._console_context`).
``/name [args]``     Run a turn on one of the user's skills or commands, with ``args``
                     filled in as the tool it was written for fills them in. The
                     console's own commands win over a skill or command of the same name.
``/steps``           Print the last turn's steps again. The live display shows them
                     while the turn runs and contracts them to one line when it ends
                     (see :class:`ConsoleProgress`).
``/copy [N]``        Copy the last answer shown to the clipboard, or the ``N``\\ th last.
                     ``/copy code`` copies the code of the last turn's steps, and ``/copy
                     steps`` their code with what each showed under it.
``/vars``            List the session's variables, each with its type and what it is,
                     cut to one line (``?name`` shows one in full).
``/clear``           Start a new conversation with the agent. The session's variables
                     stay.
``/load [id]``       Load a saved session as the variable ``prev`` (``prev2`` and on when
                     it is taken), from a menu without ``id``.
``/exit``            End the session, as Ctrl-D does, and as ``exit`` or ``quit`` (with or
                     without ``()``) does when it is the whole of a line in text mode.
===================  ==================================================================

A prompt line ending in ``\\`` continues onto the next line. In a script a bare ``%`` opens
a multi-line prompt that a blank line closes. Several lines entered at once at a text-mode
prompt, as a pasted block is, are one prompt whatever the first of them starts with, short
of a ``!``.

On a terminal, whose line it is shows, in the colours of the JAZ website
(:mod:`jaz._console_theme`). What the user types is bold: Python in the website's teal, a
prompt for the agent in its berry with each ``{interpolation}`` in the teal (and the target
and type before a ``<-``), and a slash command on a pale fill. The prompt before a line is
in the colour of the line's kind, so ``>`` is the berry and ``>>>`` the teal. An agent's
text answer is
under a berry ``●``, indented, with its Markdown rendered (:mod:`jaz._console_markdown`;
``print(_)`` shows it as it was returned); an error the console reports is red. Setting
``NO_COLOR`` turns all of that off.

At a terminal the interactive session runs full-screen (:mod:`jaz._console_fullscreen`), where
the entry is framed at the foot of the screen, a line takes its colours as it is typed, text
is selected with the mouse and copied when the button is released, and a click on a finished
turn's steps line expands it in place. ``jaz --plain`` runs it line
by line in the terminal's own scrollback instead. So do ``--no-progress``, Windows and a dumb
terminal (``TERM=dumb``), and every run that is not at a terminal.

Known limitations (intentional, v1)
------------------------------------
- **Requires Python 3.14 (PEP 750 t-strings).** A prompt is evaluated as a literal ``t"..."``
  expression, which only compiles on 3.14+, and binding relies on ``normalize_inputs``. Chosen
  deliberately so the console reuses the t-string input path instead of duplicating it;
  installs on 3.12/3.13 cannot ship the console.
- **``<-`` is collision-*minimized*, not collision-*free*.** ``name <- prompt`` is
  technically valid Python (``name < -prompt``), but never a meaningful bare statement, so
  the console claims it. ``%``, ``/`` and ``?`` *are* fully collision-free.
- **In text mode whatever is not another form goes to the agent**, Python typed by mistake
  included: ``x = 5`` is a prompt there, and a turn. The full-screen view says so in its
  status row while such a line is typed; the plain console does not. The other way round, a
  question typed in Python mode is a ``SyntaxError``, with a line under it saying which
  mode the session is in when the line reads as words.
- **A prompt cannot start as another form does.** In text mode a line that starts with
  ``?`` or ``/`` is an inspection or a command (unless the first word after ``/`` has
  another ``/`` in it, which makes it a path), one that starts with ``!`` switches the mode,
  and ``word <-`` or ``word: … <-`` at its start is a capture. Start such a prompt with
  another word.
- **The plain console tells a pasted block from typed lines only by their being there
  already.** After a text-mode line is read, every line that is waiting on the terminal
  is taken as more of it, and the whole as one prompt, which also joins two lines typed
  ahead while a turn ran. A pasted last line with no line break at its end is left typed at the next prompt.
  Braces in what is pasted are interpolations there, as typed ones are; the full-screen view
  passes a paste's braces on as text.
- **The sigil forms are console-only.** They are not valid Python and do not work in a
  ``.py`` file. There a prompt is ``jaz.invoke(task=t"...")``, which runs an agent of its
  own each time: it has no session, and so no conversation or variables to continue.
- **Literal braces in prose must be doubled.** A prompt's text is a t-string, so ``{`` and
  ``}`` mean interpolation. Brace-bearing prose therefore becomes a broken t-string:
  ``explain {} in Python`` becomes an empty interpolation, and ``what does {x} do``
  quietly binds ``x`` as an input the user never meant. Escape literal braces by doubling
  them (``{{``/``}}``). This is inherent to reusing the t-string path — but a lone/empty
  brace that *would* raise a ``SyntaxError`` is now caught and re-raised as a clean
  ``SyntaxError`` (naming the unpaired or empty brace, plus one-line recovery guidance)
  instead of the raw t-string error (:func:`_tstring_brace_error`); the
  ``{x}``-binds-an-unintended-input case is valid syntax and so stays a documented surprise.
- **Double quotes inside ``{...}`` interpolations are not supported by the sugar.** The
  console escapes ``"`` so the prompt's ``t"..."`` literal stays well-formed, which also
  escapes quotes *inside* an interpolation expression. Use single quotes inside ``{...}``
  (``{d['k']}``), or assign the value to a variable first for the rare double-quote case.
- **What the console gives the agent goes by names of the console's own.** Among them:
  the request, as ``task``; what happened in the session since the agent's last step, as
  ``user_activity``; with the first prompt of a conversation, the ``jaz`` module, the
  settings functions (``set_model``) and a ``console_session`` note on the session; where
  answers are shown on a terminal that takes styles, a ``console_display`` note that says
  their text is rendered as Markdown; and for a capture's turn, a ``console_capture``
  note that its result is bound and not shown. These are bound for the
  agent alone and are not variables of the session; a variable the user or the agent
  gives one of the names shadows it for the agent, in every later turn too. The agent is
  asked not to assign them, and nothing stops it. Interpolating a variable spelled like
  one of them (``{jaz}``) is reported as an error that names the ``:`` slot as the way to
  pass it under another name (``{jaz:my_jaz}``).
- **A conversation only grows.** Every step of every turn and every statement the user
  ran stays in it, so each query costs more than the last, and a session long enough
  outgrows the model's context window, where its queries fail. ``/clear`` is the way
  out; nothing compacts a conversation.
- **A saved session keeps text, not values.** What a step printed, an error's type and
  message and an answer's ``repr`` are saved, and no variable is, so a session
  cannot be resumed with its variables. Nothing in a session file is truncated, and no file
  is ever deleted.
- **No variable is protected from the agent.** It may rebind or delete any of them, and
  every name its steps assign stays in the session. ``{expr:name}`` binds ``name`` in the
  session too.
- **What the agent is shown of the user's Python is what the statement wrote through**
  ``sys.stdout`` **and** ``sys.stderr``, which are stand-ins for the length of the
  statement: its output, the value it echoed, its traceback. A child process's output
  is not shown, nor is a statement that did not compile. Each statement's output is cut
  to what the agent is shown of a step's, and of more than 200,000 characters between two
  prompts the oldest statements are left out. A line that calls ``jaz.invoke`` itself runs
  an agent of its own, outside the conversation.
- **A message sent mid-turn is read at the agent's next step**, so a step that runs for
  minutes is not cut short by it: Ctrl-C does that. One that comes after the agent's last
  step is run as the next prompt, with its braces as text.
- **The agent's REPL is described to it as any invoke's is**, as a session that ``return``
  ends and that answers its first message; ``console_session`` tells it how to read that
  here. The description is the conversation's first turn's, and so are the builtins the
  agent's code runs with: a change to the session's REPL settings may not reach the
  agent's own turns before ``/clear``.
- **A session whose REPL is a subclass of** :class:`~jaz.repl.PythonREPL` **keeps its
  settings for the agent's own turns, and not what the subclass overrides**: those turns
  run in the console's own REPL class, which is what puts them in the session's namespace.
- **One-shot mode has no live variables.** ``jaz -c "...{x}"`` has no session namespace,
  so ``{x}`` resolves to an undefined name (interpolation is effectively disabled there).
- **Piped stdin is a *script*, not a prompt.** ``cat script.jaz | jaz`` runs line-by-line
  exactly like ``jaz script.jaz`` (sigils per line; non-sigil lines run as Python). So a
  bare ``echo "capital of France" | jaz`` is a Python ``SyntaxError``, not an agent turn —
  use ``jaz -c "capital of France"`` to send one ad-hoc line to the agent.
- **The agent's limits are rules inside one process, not an operating-system boundary.**
  They stop what an agent writes naturally, not code built to get around them. The agent is
  told which files it may not read or write, and the ``open`` builtin refuses them as they
  are spelled: another route to the filesystem (``os.open``, a subprocess) is not checked,
  which is the limit :class:`~jaz.repl.PythonREPL` documents for every path rule, and on a
  case-insensitive filesystem neither is another capitalisation of the name.
  ``jaz.configure`` and the credentials store refuse a call written in the agent's code, and
  not one that reaches them through another function, jaz's private modules included.
- **What the agent's code left holding** ``invoke`` **still works once its turn has
  ended**: a function it defined that calls it, run from a line of the user's, or a thread
  it started. The sub-agent that starts is the last turn's, and runs under the session's
  own REPL settings and not in the console's sandbox, so it has neither the sandbox's
  open imports and files nor its refusal of the console's own files.
- **Approving a model switch needs a terminal, and an answer within the step's time limit.**
  ``set_model`` asks on stdin when it is a terminal, else on ``/dev/tty``, and refuses when
  there is neither (CI, cron). It asks while the agent's step is running, so an answer that
  comes later than the session's ``exec_timeout`` (30 s by default) is too late: the step
  fails, and on a POSIX system nothing is changed.
- **In the plain console a typed line is coloured by the mode, not by what it is**: in text
  mode it is the agent's colour, a command or a ``!`` line included. Colouring a line by
  what it is, as it is typed, is the full-screen view's.
- **``/copy`` and the full-screen view's copies need a way to the clipboard**: ``pbcopy``
  on macOS, ``wl-copy`` or ``xclip`` on Linux, or a terminal that takes an OSC 52 sequence,
  which is what is used over SSH and which a terminal does not confirm. Inside tmux that
  sequence is refused unless tmux's ``set-clipboard`` option is ``on``. Only answers that
  were shown are kept to copy, the last fifty.
- **Slash commands that prompt need stdin to be a terminal.** ``/login`` prompts for a key
  unless the provider's key is exported or the provider is GitHub Copilot, and ``/login``,
  ``/model`` or ``/logout`` without an argument offer a menu. A script names the model
  (``/model openai/gpt-5-mini``) and supplies keys through the provider's environment
  variable (``OPENAI_API_KEY``).
"""

# The design doc behind the principles above is on PR #476, which was never merged, so the PR
# is where that rationale lives. The calls behind the session's one conversation are above
# `_AGENT_ONLY`. That nothing compacts a conversation is TODO(#1253), and whether the thread
# under it becomes public API is #1916.
#
# Why a console module rather than the one-off `examples/interactive_repl.py` it grew out of: that
# script has no console-script entry point (so `jaz` is not on PATH), unconditionally enters
# `JaegerTracing()` (assuming a collector on localhost:4318, so a fresh user gets a degraded
# session), and makes every turn a verbose `invoke("Examine the `data`", data=data)` that repeats
# each input as both a backtick reference and a kwarg. The design principles above answer each.
#
# The console rides the same invoke surface the agent does: `task` became an ordinary input in
# #538, and omitting ReturnType means "no contract" per #568. The brace diagnostic is #547.

from __future__ import annotations

import argparse
import ast
import asyncio
import atexit
import base64
import builtins
import code
import difflib
import functools
import getpass
import importlib
import inspect
import io
import itertools
import json
import logging
import math
import os
import random
import re
import reprlib
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import traceback
import unicodedata
import warnings
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

import jaz
from jaz._paths import config_dir, ensure_config_dir
from jaz._string_utils import abbreviate_string

# ReturnType comes from jaz.hooks, its public home and the only spelling that resolves:
# `jaz.ReturnType` is absent from jaz.__all__ and no longer exists as an attribute.
from jaz.credentials import credentials_path, resolve_credential
from jaz.exceptions import (
    AuthenticationError,
    BadRequestError,
    LLMError,
    NotFoundError,
)
from jaz.hooks import Hook, ReturnType
from jaz.hooks.effects import AddMessages

from . import _console_context, _console_header, _console_sessions
from . import _console_theme as theme
from ._config import _authored_settings, _settings_for_block
from ._console_markdown import render as _render_markdown
from ._console_sessions import template_text as _template_text
from ._instantiate import build_config
from ._invoke import _thread_invoke
from ._templates import normalize_inputs
from ._thread import Thread
from ._user_settings import (
    SETTINGS_RECOVERY_HINT,
    load_user_settings,
    settings_path,
)
from ._value_rendering import _first_paragraph, render_value, renders_as_str
from .llm import LiteLLM, SGLangLLM
from .llm._copilot import GitHubCopilotLLM
from .llm._exceptions import CONSOLE_POINTER, REDIRECT_LOOP_HINT
from .protocol._code_only import CodeOnlyProtocol
from .repl._exec_guards import REPLTimeoutError
from .repl._python_repl import PythonREPL, PythonREPLState

if TYPE_CHECKING:
    from jaz.hooks.effects import Effect
    from jaz.hooks.events import (
        InvokeEnter,
        InvokeExit,
        LLMQueryEnter,
        LLMQueryExit,
        LLMQueryRetry,
        REPLExecEnter,
        REPLExecExit,
    )

    from ._console_fullscreen import FullscreenUI

# A ``target [: T] <- prompt`` capture line. ``target`` must be a bare identifier; an
# optional ``: T`` annotation becomes the return type (a leading ``ReturnType(T)`` hook). We
# intentionally require the ``<-`` arrow (not ``=``): the user asked for a token "clearly not
# Python so there's no
# collision/overloading". ``=`` would silently shadow real assignment and ``<=`` is a valid
# comparison, whereas ``name <- prompt`` only parses in Python as ``name < -prompt`` (a
# discarded boolean), which is never written as a bare statement.
_CAPTURE_HEAD = r"^\s*([A-Za-z_]\w*)\s*(?::\s*(.+?))?\s*<-"
_CAPTURE_RE = re.compile(_CAPTURE_HEAD + r"\s*(.+)$")


# ---------------------------------------------------------------------------
# `?expr` inspect primitive
# ---------------------------------------------------------------------------
def jprint(value: object) -> None:
    """Print what an agent would be shown for ``value``.

    Backs the ``?expr`` inspect sugar. Note that ``?expr`` *evaluates* the expression
    first — ``?f`` shows the function, while ``?f(1)`` calls it and shows whatever it
    returned. A saved console session's summary is Markdown, and on a styled terminal it is
    shown rendered, as an answer is.
    """
    # `?expr` mirrors the agent's view exactly, apart from a saved session's summary, which a
    # styled terminal shows rendered (below), by calling the same renderer the prompt builder
    # calls (closes #1368). It did not always: the renderer was private, so this
    # rebuilt an approximation from public `inspect` and carried a "fidelity trade-off"
    # paragraph admitting that `?x` showed something OTHER than what the agent sees, for
    # exactly the values a user is most likely to be checking.
    #
    # Guarded HERE rather than in the renderer. `render_value` raises whatever rendering raised,
    # so an invoke can name the failing input (`InputRenderError`). That is the right answer for
    # a program and the wrong shape for a console: `?expr` is someone poking at a value, often
    # one they are inspecting BECAUSE it is broken, and the error alone beats ~15 frames of jaz
    # internals. It is only a shape fix: the console runs `?` under `JazConsole._guarded`, which
    # catches `BaseException`, so the session survives either way.
    #
    # Any `Exception`, matching what an invoke wraps, so `?expr` reports exactly the failures
    # an invoke would; the type is printed because the cause could be the value's own code or
    # a renderer bug.
    #
    # The message is printed whole, as `pdb`'s `p expr` prints one (`*** RuntimeError: ...`,
    # every line, uncapped). Executive call (user, 2026-10-07): no first-line cut and no cap.
    # The user is inspecting this value on purpose, the message is usually their own code's,
    # and no standard tool shortens one -- the truncation conventions (`reprlib`, IPython's
    # pretty printer) are for values, not errors.
    #
    # Formatted with `traceback.format_exception_only`, as `pdb` does, so an exception whose own
    # `__str__` raises prints `<exception str() failed>` instead of escaping from here. All of
    # its lines are joined, so `add_note` notes show too, where `pdb` keeps only the last line.
    #
    # A saved session's summary is the one value whose text is known to be Markdown, written
    # so by `SavedSession.__str__`; any other string may be code, which rendering would
    # restyle. What is piped or unstyled is printed as written, as an answer is.
    try:
        text = render_value(value)
        if isinstance(value, _console_sessions.SavedSession) and _styled(sys.stdout):
            room = max(_output_columns(), _ANSWER_MIN_WIDTH)
            text = "\n".join(_render_markdown(text, room))
        print(text)
    except Exception as exc:
        error = "".join(traceback.format_exception_only(exc)).rstrip("\n")
        print(f"<{type(value).__name__}: rendering failed — {error}>")


# ---------------------------------------------------------------------------
# The session's thread: one REPL and one conversation for the agent and the user
# ---------------------------------------------------------------------------
# Executive calls (user, 2026-11-25), on a console whose every prompt was a fresh, stateless
# invoke: its agent saw the session's variables only where a prompt interpolated them, could
# hand back nothing but its return value, and never saw the Python the user ran.
#
# - "the entire main 'thread' is one repl session. in other words, both main agent steps and
#   user python inputs/outputs append to the main agent thread", and "the user can append
#   user messages mid agent turn if they need to 'steer' the agent. This should mean that
#   caching is not broken within the main thread since we are only appending."
# - The Python the user ran reaches the agent labelled as the user's ("Labelled"), chosen
#   over recording it as if the agent had written the code and read its output.
# - The user's lines stay unrestricted while the agent's keep the console's sandbox
#   ("accept"), and with that the agent can call a function the user defined, which runs
#   with the user's rights.
# - No variable is protected from the agent ("confirm clutter accepted"): it may rebind or
#   delete any of them, and every name its steps assign stays in the session.
# - A message sent mid-turn reaches the agent "at next step boundary", chosen over
#   cancelling the model call in flight.
# - The plain console, which reads no line while a turn runs, is steered by Ctrl-C and a
#   new prompt ("what you recommend"); the thread keeps what the interrupted turn did.
# - "Yes add clear", for `/clear`, which starts a new thread and keeps the variables. And
#   "modify main agent prompt instructions that if a task is likely to take more than 10
#   turns, hand it to sub invoke. this will reduce context rot" (`_CONSOLE_SESSION`, which
#   reads "turns" as the agent's steps: an interpretation, not the user's wording).
# - 2026-11-26: the agent is asked, in `_CONSOLE_SESSION`, not to assign a name the console
#   gives it ("yes go with option A"). A step that assigns `task` leaves a session variable
#   that hides the console's `task` in every later turn, where the request's message is
#   still right and the variable is stale. Chosen over refusing such an assignment for the
#   agent's code, which would guard a namespace the call above left unguarded, and over
#   leaving it a documented limitation. Nothing enforces the sentence.
# - 2026-11-29: the agent is given `list_sessions` and `load_session`, and asked in
#   `_SAVED_SESSIONS` to look through the saved sessions, "because they might contain relevant
#   context" ("you can modify agent user/system prompt to remind the agent to inspect all the
#   console histories"). Read as: look through the list before the first request and load the
#   sessions that bear on it, rather than load every one, which could be many and large (an
#   interpretation, not the user's wording). Only an interactive session is asked to, and
#   scripts and `-c` are told the functions are there ("Interactive only"): chosen over every
#   run, where each conversation of a script would spend a step on it and depend on what
#   happens to be saved on the machine. `jaz._console_sessions` has the rest of what was
#   decided about saved sessions.
#
# Implementation choices, not decided by the user:
#
# - Each prompt is still an invoke of its own, which continues a `jaz._thread.Thread`: the
#   thread's module comment has what that was chosen over.
# - The session has one namespace dict, the console's. Its `__builtins__` is the sandbox's
#   dict while a turn runs and what it was otherwise (`_Session.agent_builtins`), so each
#   side's code resolves builtins through its own; a function keeps the ones it was defined
#   under whoever calls it (observed: found by running a function defined under each dict
#   from code run under the other, CPython 3.13.5 and 3.14.7; pinned by
#   `test_a_function_keeps_the_builtins_of_the_side_that_defined_it`). Two dicts kept in
#   step at each boundary were the alternative: a function would then read the other
#   side's variables as they were at the last boundary.
# - What the console itself gives the agent (`_AGENT_ONLY`) is bound beside the agent's
#   builtins and not in the namespace, so the user's Python does not find a `task` or a
#   `jaz` it never bound, and a variable of the user's with one of those names is left
#   alone.
# - The user's Python is handed over at the next prompt, as one input, and not line by
#   line as it runs: nothing is sent to the model in between either way.
# - A message that comes after the agent's last step is the next prompt.

#: The names the console binds for the agent: its request, what the user did, and what the
#: console tells and lends it.
_AGENT_ONLY = frozenset(
    {
        "task",
        "user_activity",
        "console_session",
        "console_display",
        "console_capture",
        "console_instructions",
        "console_skills",
        "jaz",
        "set_model",
        "model_choices",
        "write_jaz_file",
        "list_sessions",
        "load_session",
    }
)

# Told once, with the first prompt of a thread. The REPL's own description, which the
# session shares with every other invoke, speaks of one request and of a `return` that ends
# the session, so this says how to read it here.
_CONSOLE_SESSION = (
    "You are the agent of a console session, and this conversation lasts the whole "
    "session. Each request of the user's arrives as a new `task`; where the REPL "
    "specification speaks of the first user message, read the latest `task`. `return` ends "
    "your turn, not the session: what you return is shown to the user as your answer, and "
    "the REPL and this conversation go on with their next request.\n\n"
    "Your REPL is the user's own Python session. Its variables are theirs as much as "
    "yours: use them by name, and what you assign stays, for them and for your later "
    "turns. `user_activity`, when it is given, is the Python they ran since your last "
    "step. If they send a message while you work, it reaches you before your next step. "
    "Do not assign a name you are given as an input (`task`, `user_activity`, `jaz`): a "
    "variable of that name would hide what the console gives you under it in every "
    "later turn.\n\n"
    "Every step you take stays in this conversation. When a request is likely to take you "
    "more than 10 steps, hand it to a sub-invoke with `invoke`, when you have it: pass the "
    "instructions and the variables it needs, since a sub-invoke sees none of this session "
    "otherwise, and work from what it returns."
)

# Told with `_CONSOLE_SESSION` in an interactive session, and then whether this session is
# saved, and as what.
_SAVED_SESSIONS = (
    "The user's console sessions are saved, and earlier ones may hold context for their "
    "requests: before you start on the first request, look through them with "
    "`list_sessions()` (the sessions run in this directory; "
    "`list_sessions(all_directories=True)` for every directory's), and read the ones that "
    "bear on a request with `load_session(id)`. A saved session's turns hold each prompt, "
    "the Python the user ran before it, the agent's steps and its answer. None of their "
    "variables are kept."
)

# What a script's or a one-shot's agent is told in its place.
_SAVED_SESSIONS_LISTED = (
    "The user's console sessions are saved: `list_sessions()` lists those run in this "
    "directory (`list_sessions(all_directories=True)` every directory's), and "
    "`load_session(id)` reads one, with each prompt, the Python the user ran, the agent's "
    "steps and its answer."
)

_SESSION_SAVED_AS = "This session is saved too, as `{id}`, so the list includes it."

_SESSION_NOT_SAVED = "This session is not saved."

# Given in place of `console_instructions` or `console_skills` on the turn after `/import`
# stopped using every one, since the ones given earlier are still in the conversation.
_CONTEXT_DROPPED = (
    "The user no longer uses any of the {what} given earlier in this conversation: "
    "disregard them."
)

# What opens a `console_instructions` or `console_skills` given again after `/import`
# changed it, since the one given earlier is still in the conversation.
_CONTEXT_REPLACED = (
    "This replaces the `{name}` given earlier in this conversation: where they differ, "
    "follow this one."
)

_CONSOLE_CAPTURE = (
    "The user is capturing this turn's result: what you return is bound to `{target}` in "
    "this REPL and is not shown, so return the value itself and not text about it."
)

_ACTIVITY_LEAD = (
    "What happened in this REPL since your last step, or since the session began. Lines "
    "after `>>>` are Python the user ran, with what it printed under them."
)

# What a message sent mid-turn is wrapped in: it follows the output of the agent's last
# step, another user message, and must not read as more of that output.
_STEER_MESSAGE = (
    "<user_message>\n{text}\n</user_message>\n"
    "The user sent this message while you were working. Take it into account from your "
    "next step on."
)

#: The most of one statement's output that is kept for the agent when the session's
#: protocol does not say (:func:`_output_cap`).
_OUTPUT_CAP = 50_000

#: The most that is kept, in characters, of what happened between two prompts.
_ACTIVITY_KEPT = 4 * _OUTPUT_CAP

_ACTIVITY_DROPPED = "[Earlier lines are left out.]"

_ABSENT = object()


def _output_cap() -> int:
    """How much of what one of the user's statements printed is kept for the agent: what
    the session's protocol keeps of a step's output."""
    try:
        cap = getattr(jaz.get_config().protocol, "max_repl_output_length", None)
    except Exception:  # noqa: BLE001 - a session with no model set up has no config yet
        cap = None
    return cap if isinstance(cap, int) and cap > 0 else _OUTPUT_CAP


class _Tee:
    """A stream that also copies what is written to it into ``copy``, until
    :meth:`stop_copying`; anything else asked of it is asked of the stream."""

    def __init__(self, stream: TextIO, copy: TextIO) -> None:
        self._stream = stream
        self._copy: TextIO | None = copy

    def stop_copying(self) -> None:
        """Only pass on what is written from now on."""
        # For whatever kept a reference past the statement this stood in for (a logging
        # handler made in it): its writes still reach the stream, and no copy grows.
        self._copy = None

    def write(self, text: str) -> int:
        if self._copy is not None:
            self._copy.write(text)
        return self._stream.write(text)

    def writelines(self, lines: Iterable[str]) -> None:
        # Its own method: left to `__getattr__` it would be the stream's, which writes
        # past the copy.
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class _Session:
    """What the prompt turns of one console share: the agent's thread, the namespace it
    runs in, what happened since its last step, and what the user says while it works.

    Args:
        namespace: The console's namespace, which is the agent's REPL namespace too.
        log: Where the session is saved, or ``None`` for a session that is not.
        interactive: Whether it is an interactive session, not a script or a one-shot.
    """

    def __init__(
        self,
        namespace: dict[str, Any],
        log: _console_sessions.SessionLog | None = None,
        *,
        interactive: bool = False,
    ) -> None:
        self.namespace = namespace
        #: Whether the session is an interactive one, not a script or a one-shot.
        self.interactive = interactive
        self.thread = Thread()
        #: Where the session is saved, or ``None``.
        self.log = log
        self._recorder = None if log is None else _console_sessions.SessionRecorder(log)
        #: How many prompts the session has run, which numbers them in the log.
        self.turns = 0
        #: Which conversation the session is in: one more after each ``/clear``.
        self.conversation = 0
        self._activity: list[str] = []
        self._activity_dropped = False
        # Said mid-turn and not yet read by the agent, and said too late for the turn. The
        # view's thread writes the first while the session's reads it.
        self._said: list[str] = []
        self._unheard: list[str] = []
        self._lock = threading.Lock()
        self._turn_running = False
        # What the user's instructions, skills and commands give the agent, read when a
        # thread opens and again after `/import` changes what is used.
        self._context: _console_context.Context | None = None
        self.context_changed = False
        # Each of `console_instructions` and `console_skills` this thread has been given,
        # with its text, and the problems last said about the files.
        self.given_context: dict[str, str] = {}
        self._problems_said: set[str] = set()

    def clear(self) -> None:
        """Start a new thread. The namespace and its variables are kept."""
        self.thread = Thread()
        self._activity.clear()
        self._activity_dropped = False
        self.given_context = {}
        self.conversation += 1
        self.record("clear")

    # -- the saved session -------------------------------------------------------------
    def record(self, kind: str, **fields: Any) -> None:
        """Save a record of ``kind`` to the session's file, when it is saved."""
        if self.log is not None:
            self.log.write(kind, **fields)

    @contextmanager
    def recording(self, turn: int) -> Iterator[None]:
        """Save the steps of turn ``turn``, its sub-invokes' included, for the block."""
        if self._recorder is None:
            yield
            return
        self._recorder.turn = turn
        try:
            # With `with`, not passed to the invoke, which would leave its sub-invokes out.
            with self._recorder:
                yield
        finally:
            assert self.log is not None
            self.log.sync()

    # -- the user's instructions, skills and commands ---------------------------------
    @property
    def context(self) -> _console_context.Context:
        """The instructions, skills and commands in use, read on first use and kept until
        :meth:`reload_context`."""
        if self._context is None:
            self.reload_context()
        assert self._context is not None
        return self._context

    @property
    def loaded_context(self) -> _console_context.Context | None:
        """The instructions, skills and commands last read, or ``None`` before the first
        read. Reading this reads no file."""
        return self._context

    def reload_context(self) -> _console_context.Context:
        """Read the instructions, skills and commands in use again, and return them. What
        cannot be read is said on stderr, once while it stays the same."""
        context = self._context = _console_context.load()
        for problem in context.problems:
            if problem not in self._problems_said:
                print(f"jaz: {problem}", file=sys.stderr)
        self._problems_said = set(context.problems)
        return context

    # -- what happened since the agent's last step ------------------------------------
    def note(self, text: str) -> None:
        """Have the agent told ``text`` with the next prompt. Of more than
        ``_ACTIVITY_KEPT`` characters noted between two prompts, the oldest notes are
        dropped, and the agent is told that some were."""
        # A session may run Python for hours and never ask the agent anything, and the
        # agent is shown no more of an input than its protocol keeps anyway.
        self._activity.append(text)
        while (
            len(self._activity) > 1 and sum(map(len, self._activity)) > _ACTIVITY_KEPT
        ):
            del self._activity[0]
            self._activity_dropped = True

    def note_python(self, source: str, output: str) -> None:
        """Have the agent shown, with the next prompt, a statement the user ran and what
        it printed."""
        first, *rest = source.strip("\n").split("\n")
        shown = "\n".join([f">>> {first}", *(f"... {line}" for line in rest)])
        printed, _ = abbreviate_string(output.rstrip("\n"), _output_cap())
        self.note(f"{shown}\n{printed}" if printed else shown)

    def take_activity(self) -> str | None:
        """What was noted since it was last taken, as the text the agent is given, or
        ``None`` for nothing."""
        if not self._activity:
            return None
        dropped = [_ACTIVITY_DROPPED] if self._activity_dropped else []
        text = "\n".join([_ACTIVITY_LEAD, "", *dropped, *self._activity])
        self._activity.clear()
        self._activity_dropped = False
        return text

    def put_back(self, activity: str | None) -> None:
        """Note again what :meth:`take_activity` gave and no turn delivered."""
        if activity is not None:
            self._activity.insert(0, activity.removeprefix(f"{_ACTIVITY_LEAD}\n\n"))

    # -- what the user says while a turn runs -----------------------------------------
    @property
    def is_turn_running(self) -> bool:
        """Whether a prompt turn is running, so that :meth:`steer` would take a message."""
        return self._turn_running

    def begin_turn(self) -> None:
        with self._lock:
            self._turn_running = True

    def end_turn(self) -> list[str]:
        """End the turn, and return what was said during it that the agent never read."""
        with self._lock:
            self._turn_running = False
            said, self._said = self._said, []
        return said

    def steer(self, text: str) -> bool:
        """Say ``text`` to the agent of the running turn, which reads it before its next
        step. Returns ``False``, and says nothing, when no turn is running. Safe from any
        thread."""
        with self._lock:
            if not self._turn_running:
                return False
            self._said.append(text)
            return True

    def take_said(self) -> list[str]:
        """What was said and not yet read, for the agent to read now."""
        with self._lock:
            said, self._said = self._said, []
        return said

    def leave_unheard(self, said: list[str]) -> None:
        """Keep ``said``, which came after the agent's last step, to be the next prompt."""
        self._unheard.extend(said)

    def take_unheard(self) -> list[str]:
        """What :meth:`leave_unheard` kept, taken."""
        unheard, self._unheard = self._unheard, []
        return unheard

    # -- whose builtins the namespace resolves ----------------------------------------
    @contextmanager
    def agent_builtins(self) -> Iterator[None]:
        """Have the namespace resolve builtins through the thread's sandbox for the block,
        as the agent's code must, and through what it resolved them with before
        afterwards."""
        namespace = self.namespace
        before = namespace.get("__builtins__", _ABSENT)
        state = self.thread.state
        # A thread no invoke has opened has no state yet: `_SessionREPL.initialize` puts
        # the sandbox in place when the turn builds one.
        if isinstance(state, PythonREPLState):
            namespace["__builtins__"] = state.sandbox_builtins
        try:
            yield
        finally:
            if before is _ABSENT:
                namespace.pop("__builtins__", None)
            else:
                namespace["__builtins__"] = before


class _SessionREPL(PythonREPL):
    """The REPL of a session's thread: the agent's code runs in the session's own
    namespace, and may assign and delete any variable there.

    Args:
        namespace: The session's namespace, which becomes the REPL state's globals.
        **settings: :class:`~jaz.repl.PythonREPL`'s own.
    """

    # The only REPL that keeps something of one session, where `PythonREPL` is a template
    # any number of invokes share. So it is given to the session's own invoke alone, as a
    # local `ConfigOverride` (`_bind_chat`), and is never the session's configured REPL,
    # which sub-invokes read.

    def __init__(self, namespace: dict[str, Any], **settings: Any) -> None:
        super().__init__(**settings)
        self._namespace = namespace

    @classmethod
    def over(cls, repl: PythonREPL, namespace: dict[str, Any]) -> _SessionREPL:
        """One with ``repl``'s settings, for ``namespace``."""
        settings = {
            name: getattr(repl, name)
            for name in inspect.signature(PythonREPL.__init__).parameters
            if name != "self"
        }
        return cls(namespace, **settings)

    def initialize(
        self,
        inputs: dict[str, object],
        subinvoke: Callable[..., object] | None,
        session_id: str = "",
        repl_history_withheld: bool = False,
        *,
        is_async: bool = False,
    ) -> PythonREPLState:
        # Built with no inputs, so that none is guarded against the agent's code, and
        # then re-seated on the session's namespace.
        built = super().initialize(
            {}, subinvoke, session_id, repl_history_withheld, is_async=is_async
        )
        state = PythonREPLState(
            exec_globals=self._namespace,
            session_id=built.session_id,
            sandbox_builtins=built.sandbox_builtins,
            repl_history=built.repl_history,
        )
        self._namespace["__builtins__"] = state.sandbox_builtins
        self.add_to_namespace(state, inputs)
        return state

    def add_to_namespace(
        self, state: PythonREPLState, entries: dict[str, object]
    ) -> None:
        if "__builtins__" in entries:
            super().add_to_namespace(state, entries)  # refuses it
        for name, value in entries.items():
            if name in _AGENT_ONLY:
                state.sandbox_builtins[name] = value
            else:
                # Over whatever holds the name: the session's variables are nobody's to
                # guard, and a prompt that binds `{expr:name}` asked for the name.
                state.exec_globals[name] = value

    def drop_from_namespace(
        self,
        state: PythonREPLState,
        names: Iterable[str],
        allow_missing: Iterable[str] = (),
    ) -> None:
        # A variable with one of the console's names is the user's or the agent's own,
        # and is not what the console bound: it stays, shadowing the console's.
        super().drop_from_namespace(
            state, [name for name in names if name not in _AGENT_ONLY], allow_missing
        )


class _Steering(Hook):
    """Hands the agent of a prompt turn what the user says while it works, as a message
    before its next query."""

    def __init__(self, session: _Session) -> None:
        self._session = session

    def on_llm_query_enter(self, event: LLMQueryEnter) -> list[Effect]:
        said = self._session.take_said()
        if not said:
            return []
        for text in said:
            self._session.record("said", turn=self._session.turns, text=text)
        # Persistent and appended, so that later queries start with this one's messages.
        return [
            AddMessages(
                messages=[
                    {"role": "user", "content": _STEER_MESSAGE.format(text=text)}
                    for text in said
                ],
                persistent=True,
            )
        ]


class _PromptInputError(ValueError):
    """A prompt whose ``{...}`` interpolations cannot be bound as the agent's inputs; the
    message says which one and what to write instead."""


# Executive call (user, 2026-11-25): "You have to add some instructions for this (but not
# too many). the agent is very confused about how to render text in different styles and
# defaults to not add style to text outputs", after an agent asked for coloured text printed
# terminal escape codes from a step, which the console showed as the escapes they are, and
# then answered in plain text. Implementation choices, not decided by the user: it is
# passed as an input, which is how the console says anything to its agent, and only on a
# turn whose answer is shown rendered (`_bind_chat`). What it says of each display is the
# console's own behaviour (`_show_answer`, `_answer_text`, `_displayable`).
_CONSOLE_DISPLAY = (
    "How this console shows your work to the user. The text you return is rendered as "
    "Markdown: **bold**, *italic*, `code`, fenced code blocks, headings, lists, block "
    "quotes, links and tables are drawn as such, so use Markdown to style an answer. "
    "Terminal escape codes are not interpreted: in the text you return they are shown as "
    "the escapes they are, and what a step prints is plain text the user sees only by "
    "opening the turn's steps."
)


def _bind_chat(session: _Session) -> Any:
    """Build the function that runs one prompt turn in ``session``'s thread.

    The returned callable runs an invoke that continues the thread, with the prompt as its
    ``task`` input. The first turn of a thread also gives the agent what the console tells
    and lends it for the session: ``console_session``, ``console_display`` where answers
    are shown with their Markdown rendered, the ``jaz`` module, the settings functions
    (:func:`_settings_tools`), ``list_sessions`` and ``load_session``, and
    ``console_instructions`` and ``console_skills`` when the
    user keeps instructions or skills (:mod:`jaz._console_context`); those two come again
    on the turn after ``/import`` changes what is used. A turn that follows Python the user
    ran, or a turn that did not return, gives ``user_activity``, and a capture gives
    ``console_capture``. The
    agent runs in the console's sandbox (:func:`_agent_sandbox`), in the session's
    namespace.
    """

    def chat(*hooks: Any, task: Any, _target: str | None = None) -> Any:
        thread = session.thread
        # Saved before anything here can fail, so a prompt that fails on its way to the agent
        # is in the file too, with why. One whose text could not be evaluated never gets here
        # (`JazConsole._prompt_turn`), and is not saved.
        session.turns += 1
        turn = session.turns
        session.record(
            "prompt",
            turn=turn,
            conversation=session.conversation,
            text=_template_text(task),
            target=_target,
        )
        _begin_progress_turns()
        try:
            # Worded here because the check below would describe this in terms of an
            # `invoke()` call and its explicit inputs, neither of which the user wrote.
            for interp in getattr(task, "interpolations", ()):
                name = interp.format_spec or interp.expression.strip()
                if name in _AGENT_ONLY:
                    raise _PromptInputError(
                        f"The console already gives the agent an input named `{name}`, so "
                        f"a prompt cannot bind another. Pass yours under a different name "
                        f"with the `:` slot, e.g. {{{interp.expression}:my_{name}}}."
                    )
            # The check `jaz.invoke` makes of its inputs, made here first so that its
            # `ValueError` can be told from one the agent raised: `_guarded` prints this one
            # as its message alone. Implementation choice, not decided by the user:
            # a second call to a pure function, chosen over reading the raising frame out of
            # the traceback, which would break silently when the check moves.
            try:
                normalize_inputs({"task": task})
            except ValueError as exc:
                # TODO(#1920): the message is the one written for a caller of
                # `jaz.invoke`, in terms a console user did not type.
                raise _PromptInputError(str(exc)) from exc
            # In the order the agent reads them: what holds for the session, what happened
            # since its last step, the request, and what holds for this turn.
            before: dict[str, Any] = {}
            if not thread.is_open:
                saved = (
                    _SESSION_NOT_SAVED
                    if session.log is None
                    else _SESSION_SAVED_AS.format(id=session.log.id)
                )
                sessions = (
                    _SAVED_SESSIONS if session.interactive else _SAVED_SESSIONS_LISTED
                )
                before["console_session"] = f"{_CONSOLE_SESSION}\n\n{sessions} {saved}"
                # Said only where it is so: on a terminal that takes styles, which is where
                # an answer's Markdown is rendered (`_show_answer`). What is piped or
                # printed without styles is read as it was written, where Markdown's marks
                # would be noise.
                if _styled(sys.stdout):
                    before["console_display"] = _CONSOLE_DISPLAY
            # Read again for each thread, so an edit to one of the files reaches the next
            # conversation, and given again on the turn after `/import` changed what is
            # used: added to the thread like any other input, so no earlier message changes.
            redelivered = thread.is_open and session.context_changed
            given_before = session.given_context if thread.is_open else {}
            if not thread.is_open or session.context_changed:
                context = session.reload_context()
                session.context_changed = False
                given = dict(given_before)
                for name, text, what in (
                    ("console_instructions", context.instructions_text, "instructions"),
                    ("console_skills", context.skills_text, "skills"),
                ):
                    earlier = given_before.get(name)
                    if text == earlier:
                        continue
                    if text is None:
                        before[name] = _CONTEXT_DROPPED.format(what=what)
                        given.pop(name, None)
                        continue
                    given[name] = text
                    before[name] = (
                        text
                        if earlier is None
                        else f"{_CONTEXT_REPLACED.format(name=name)}\n\n{text}"
                    )
                session.given_context = given
            if not thread.is_open:
                before |= {
                    "jaz": jaz,
                    **_settings_tools(sys.stdout, sys.stderr),
                    "list_sessions": _console_sessions.list_sessions,
                    "load_session": _console_sessions.load_session,
                }
            activity = session.take_activity()
            if activity is not None:
                before["user_activity"] = activity
            # A captured result is a value for the user's own code, and is not shown.
            after = (
                {}
                if _target is None
                else {"console_capture": _CONSOLE_CAPTURE.format(target=_target)}
            )
            sandbox = _agent_sandbox(_authored_settings()["repl"])
            opened = len(thread.messages or ())
            session.begin_turn()
            try:
                # The sandbox is the session's REPL for the turn, which is what the turn's
                # sub-invokes run in; the turn itself runs in the same sandbox over the
                # session's namespace, given to this invoke alone.
                with (
                    _settings_for_block(
                        repl=sandbox,
                        protocol=_widened_protocol(_authored_settings()["protocol"]),
                    ),
                    session.agent_builtins(),
                    session.recording(turn),
                ):
                    result = _thread_invoke(
                        thread,
                        jaz.ConfigOverride(
                            repl=_SessionREPL.over(sandbox, session.namespace)
                        ),
                        _Steering(session),
                        *hooks,
                        **before,
                        task=task,
                        **after,
                    )
            except BaseException as exc:
                if len(thread.messages or ()) == opened:
                    # A turn that never reached the thread delivered nothing: what happened
                    # before it is still to be told, and the agent has no turn to be told
                    # the end of.
                    session.put_back(activity)
                    session.context_changed |= redelivered
                    session.given_context = given_before
                    late = "[The user said: {text}]"
                else:
                    # Ctrl-C included. The thread may end on a step whose output never
                    # came, and the next message must not read as that output.
                    session.note(
                        "[Your last turn ended without returning: "
                        f"{_exception_line(exc)}. Its last step may not have finished.]"
                    )
                    late = "[The user said, too late for that turn to read it: {text}]"
                for text in session.end_turn():
                    session.note(late.format(text=text))
                raise
            finally:
                # However the turn ended, and before anything else can raise: a message
                # taken after this would wait for a turn that is not running. What a turn
                # that returned left unread is the next prompt.
                session.leave_unheard(session.end_turn())
        except BaseException as exc:
            # The message alone for a prompt the input checks refused, as `_guarded` shows it.
            error = (
                str(exc)
                if isinstance(exc, _PromptInputError)
                else _console_sessions.error_text(exc)
            )
            session.record("turn_failed", turn=turn, error=error)
            raise
        finally:
            # Here, before the answer or the error is printed, so either lands below the
            # summary line and nothing of the turn's own is cleared with the steps.
            _contract_progress_turns()
        return result

    return chat


def _exception_line(exc: BaseException) -> str:
    """``exc`` as one line: its type, and the first line of its message when it has one."""
    try:
        message = str(exc).strip().split("\n", 1)[0]
    except Exception:  # noqa: BLE001 - an exception's own `str` can raise
        message = ""
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


# ---------------------------------------------------------------------------
# The agent: `jaz` as an input, an open sandbox, and settings it can only ask to change
# ---------------------------------------------------------------------------
# Executive calls (user):
# - 2026-10-28: one agent. `%` is the prompt sigil, there is no separate settings helper, and
#   the agent gets `jaz` (the module) as an input and an open sandbox.
# - 2026-11-08: an ordinary step is never confirmed; only a change to settings asks for
#   approval. Chosen over confirming every step, which asked about a step that only listed a
#   directory.
# - 2026-11-19: the agent cannot change settings itself, as Claude Code and Codex keep an agent
#   away from the configuration its harness loads (cited in `jaz._config.configure`). Three
#   parts: the sandbox is open except for the console's own files (`_agent_sandbox`);
#   `jaz.configure` refuses agent code (in core); and the agent's route is a request the user
#   grants (`_settings_tools`). A declined request raises in the agent's step and the turn
#   goes on, chosen over stopping the turn. None of it is a boundary against code written to
#   get around it (see the module docstring's limitations): an agent that imports
#   `jaz._console` can call `_model` itself.
# - 2026-11-19: the sandbox is set as the session's `repl` for the turn and put back afterwards
#   (`_settings_for_block`), chosen over a `with ConfigOverride(repl=...)` around the turn and
#   over changing the config stack in core. Under an override, a model switch made during the
#   turn stayed invisible to `get_config()` and to sub-invokes until the turn ended.
# - 2026-11-19: agents keep the session's `exec_timeout`, chosen over lifting the limit while a
#   question may be open and over pausing the deadline (the open #1885). `set_model` asks while
#   the agent's step runs, so an answer later than the limit fails the step, nothing changed.
#   That holds where the deadline can interrupt the blocked read, which the test for it needs:
#   the main thread of a POSIX system. Inferred from `jaz.repl._exec_guards` and not run: on
#   Windows, or when agent code calls `set_model` from a thread it started, the read is not
#   interrupted, so a late yes still switches the model before the step reports its timeout.
# - 2026-11-27: agent code writes nothing in ~/.jaz without the user's yes ("if the agent tries
#   to modify anything sensitive, it needs to ask user permission first, which should include
#   agents.md and skills"). Everything there asks, `settings.json` and `sources.json` included
#   ("Ask like the rest"), through `write_jaz_file`, and `credentials.json` can be neither read
#   nor written. The rule is the directory's, with exceptions listed in code, chosen over
#   `~/.jaz/protected/` and `~/.jaz/restricted/` subfolders: a file added there later is
#   protected without anyone classifying it, and no existing file moves. This replaces the
#   2026-11-19 refusal of `settings.json` writes outright; `set_model` stays the route that
#   checks a model id. The cause was a review point on the console's imports: JAZ's own
#   AGENTS.md and skills are used in every session without asking, so an instruction injected
#   through any file the agent reads could otherwise make itself permanent there.

#: Files in ~/.jaz that agent code may write without asking (the "free" tier of the rule
#: above), each relative to that directory; a directory here would not cover what is in it.
#: None yet.
_AGENT_WRITES_FREELY: tuple[str, ...] = ()


def _agent_sandbox(repl: object) -> PythonREPL:
    """``repl`` rebuilt with the console's sandbox, every other setting kept.

    The sandbox allows any import, any attribute and any file except the console's own: its
    ``open`` refuses to write anything in the console's directory (``~/.jaz``), which agent
    code changes through ``write_jaz_file`` once the user approves, and to read
    ``credentials.json``. A
    REPL that cannot be rebuilt this way (one that is not a :class:`PythonREPL`, or whose
    constructor takes something it does not keep as an attribute) is replaced by a default
    :class:`PythonREPL` with that sandbox, and a notice on stderr says so.
    """
    from jaz.credentials import credentials_path

    home = _jaz_home_patterns()
    credentials = _deny_pattern(credentials_path())
    # What agent code may write there itself, though the rest asks: nothing yet.
    writable = [_deny_pattern(config_dir() / name)[1:] for name in _AGENT_WRITES_FREELY]
    # TODO(#1919): the path rules bind the sandbox's `open` builtin alone, so agent code
    # reads the credentials file through `pathlib` or `io.open`, and writes in ~/.jaz that
    # way or by `os.replace` into it.
    sandbox: dict[str, Any] = {
        "allowed_imports": ["*"],
        "allowed_attributes": ["*"],
        "allowed_read_paths": ["//**", credentials],
        "allowed_write_paths": ["//**", *home, *writable],
    }
    # Rebuilt rather than replaced, so the session's other `repl` settings (settings.json,
    # `jaz.configure`) still apply. Read off the constructor's own signature, so a parameter
    # added later is carried too.
    if isinstance(repl, PythonREPL):
        try:
            kept = {
                name: getattr(repl, name)
                for name in inspect.signature(type(repl).__init__).parameters
                if name != "self" and name not in sandbox
            }
            return type(repl)(**kept, **sandbox)
        except (AttributeError, TypeError):
            pass
    print(
        f"jaz: this session's REPL ({type(repl).__name__}) cannot be rebuilt with the "
        "console's sandbox, so agent turns use a default PythonREPL.",
        file=sys.stderr,
    )
    return PythonREPL(**sandbox)


#: The most of one input a console turn shows its agent, where the session's protocol keeps
#: less.
_TURN_INPUT_CAP = _ACTIVITY_KEPT

# Executive call (user, 2026-11-27): a console turn keeps more of each input than the protocol's
# default 50,000 characters, "for console turns", chosen over a per-input limit in the protocol
# (a public API addition) and over giving each instructions file an input of its own. The cause:
# the instructions of other agents are one input, and on the machine it was measured on (58.6k
# characters, a repository CLAUDE.md alone 51.7k) the cut took the middle of the most specific
# file. Accepted with it: every input of a console turn, a `{variable}` interpolated into a
# prompt included, is kept up to the higher cap, and so are those of the turn's sub-invokes.
# The cap is the most of the user's Python the console already keeps (implementation choice,
# not decided by the user). Then (the same day, "Respect an explicit cap"): only the default is
# raised, and a cap the user set, lower or higher, is kept. A cap set to the default's own value
# cannot be told from the default, and is raised.


def _widened_protocol[P](protocol: P) -> P:
    """``protocol`` rebuilt to keep up to :data:`_TURN_INPUT_CAP` characters of an input,
    every other setting kept, when it keeps its class's default; ``protocol`` itself when its
    cap was set to another value, or when it cannot be rebuilt that way."""
    cap = getattr(protocol, "max_invoke_input_length", None)
    # Rebuilt from the constructor's own signature, as `_agent_sandbox` rebuilds the REPL.
    try:
        parameters = inspect.signature(type(protocol).__init__).parameters
        default = parameters["max_invoke_input_length"].default
    except (KeyError, TypeError, ValueError):
        return protocol
    if not isinstance(cap, int) or cap != default or cap >= _TURN_INPUT_CAP:
        return protocol
    try:
        kept = {
            name: getattr(protocol, name)
            for name in parameters
            if name not in ("self", "max_invoke_input_length")
        }
        factory: Any = type(protocol)
        return factory(**kept, max_invoke_input_length=_TURN_INPUT_CAP)
    except (AttributeError, TypeError, ValueError):
        return protocol


def _jaz_home_patterns() -> list[str]:
    """The sandbox patterns that deny every write in the console's directory: what is in it,
    and what each symbolic link in it points at."""
    # The sandbox matches the resolved path of what is opened, so a link's target must be
    # denied itself, or a symlinked ~/.jaz/AGENTS.md would be written without a question.
    # `os.walk` does not follow a link to a directory, so each one's target is walked too, for
    # the links in it; a tree reached twice, a loop included, is walked once.
    root = config_dir()
    patterns = [_deny_pattern(root) + "/**"]
    tops, walked = [str(root)], set()
    while tops:
        top = tops.pop()
        if os.path.realpath(top) in walked:
            continue
        walked.add(os.path.realpath(top))
        for directory, dirs, files in os.walk(top):
            for name in (*dirs, *files):
                path = os.path.join(directory, name)
                if os.path.islink(path):
                    target = _deny_pattern(Path(path))
                    patterns += [target, target + "/**"]
                    if os.path.isdir(path):
                        tops.append(path)
    return patterns


def _deny_pattern(path: Any) -> str:
    """The sandbox pattern that denies exactly ``path``."""
    # `!//<path>` denies one absolute path. The REPL matches the resolved path of what is
    # opened, so the pattern is resolved too, and the characters a pattern gives meaning to are
    # escaped: a config directory named `cfg[1]` would otherwise match nothing.
    literal = re.sub(r"([\\*?\[\]])", r"\\\1", path.resolve().as_posix())
    return "!//" + literal.lstrip("/")


def _settings_tools(out: TextIO, err: TextIO) -> dict[str, Callable[..., Any]]:
    """The inputs through which a prompt turn's agent changes what it cannot change itself:
    the model, and the files in ``~/.jaz``. ``out`` and ``err`` are the terminal's streams,
    where an approval is asked."""
    # The streams are bound here, outside any agent step: inside one, `sys.stdout` is that
    # step's capture proxy, so a prompt printed there lands in the agent's observation instead
    # of on the user's screen.

    def set_model(model: str) -> str:
        """Ask the user to switch this console session's model, and switch it if they approve.

        Change the model this way: ``jaz.configure`` refuses agent code and the console's
        settings file is write-protected. ``model`` is an id on the session's backend,
        or prefixed to switch backend: ``litellm:<route>``, ``copilot:<id>`` or
        ``sglang:<model>``. Nothing checks that the id names a real model, so do not guess
        one: an id that does not exist is saved and fails the user's next turn. Take it from
        ``model_choices()``, or, when the user names a model that is not there, find its
        exact id first. That list is short and kept by hand, and models newer than your
        training data exist, so neither it nor your memory shows that a model does not
        exist. Look in the provider's own model documentation online, or, for a LiteLLM
        route, among the keys of ``litellm.model_cost``, and tell the user where the id came
        from. On approval the model is switched and saved as the user's default; this turn
        still finishes on the previous model. The question is asked within your step's time
        limit, which ends the step if the user has not answered by then; give a step that
        asks more time with a ``# timeout: T`` pragma.

        Raises:
            PermissionError: The user declined, or no terminal is attached to ask on. Nothing
                was changed.
            LookupError: No API key was found for the model's provider, so the user was not
                asked. The message names two console commands, either of which the user can
                type (they are not Python): tell them.
            ValueError: ``model`` cannot be a model id on that backend, or contains a
                character that does not print.
        """
        llm, backend, model_id = _resolve_model(model)
        provider = _keyless_menu_provider(backend, model_id)
        if provider is not None:
            raise LookupError(
                f"Not switched: {_no_key_found(provider)}. The user can add one with the "
                f"console command /login {provider}, or make this switch themselves with "
                f"/model {model.strip()}."
            )
        _ask_approval(
            f"Switch the model to {model.strip()} and save it as your default? [y/N] ",
            out,
            err,
        )
        return _apply_model(llm, backend, model_id, model.strip())

    def model_choices() -> list[str]:
        """The model ids the user's ``/model`` menu offers in this session, as ``set_model``
        takes them: a short hand-kept list for the providers the user has a key for, not
        everything those providers serve."""
        return _model_options()

    def write_jaz_file(path: str, text: str) -> str:
        """Ask the user to write ``text`` to ``path`` in the console's directory, ``~/.jaz``,
        and write it if they approve.

        Your code cannot write there itself. It holds your own instructions
        (``~/.jaz/AGENTS.md``) and skills (``~/.jaz/skills/<name>/SKILL.md``), which are
        given to you in every later session, and the console's settings, so each change is
        the user's to approve. ``path`` is relative to ``~/.jaz`` or absolute inside it. The
        file is replaced by ``text`` whole, and the user is shown the change first. A change
        to ``settings.json`` takes effect when the next session starts. The question is asked
        within your step's time limit, which ends the step if the user has not answered by
        then; give a step that asks more time with a ``# timeout: T`` pragma. Returns the path
        written.

        Raises:
            PermissionError: The user declined, no terminal is attached to ask on, or
                ``path`` is ``credentials.json``. Nothing was written.
            ValueError: ``path`` is not inside ``~/.jaz``.
        """
        # Contained by the path as written, not as resolved: a file in ~/.jaz that is a
        # symbolic link to elsewhere (a dotfiles repository, say) is still the console's.
        home = Path(os.path.abspath(config_dir()))
        target = Path(path).expanduser()
        target = Path(
            os.path.abspath(target if target.is_absolute() else home / target)
        )
        if not target.is_relative_to(home) or target == home:
            raise ValueError(f"{path} is not a file in {home}.")
        if target.resolve() == credentials_path().resolve():
            raise PermissionError(
                "credentials.json cannot be written by agent code; the user stores a key "
                "with the console command /login."
            )
        try:
            before = target.read_text(encoding="utf-8").splitlines(keepends=True)
        except FileNotFoundError:
            before = []
        diff = list(
            difflib.unified_diff(
                before,
                text.splitlines(keepends=True),
                fromfile=str(target) if before else "/dev/null",
                tofile=str(target),
            )
        )
        if not diff:
            return str(target)
        # The change is part of the question, so it is shown wherever the question is asked
        # (the ordinary screen, for the full-screen view; stderr or the terminal, for a
        # redirected stdout), whole, and with no escape sequence of the agent's acted on.
        where = _displayable(_shown_to_user(target))
        change = "".join(_displayable(line.rstrip("\n")) + "\n" for line in diff)
        _ask_approval(
            f"\nThe agent asks to write {where}:\n{change}Write {where}? [y/N] ",
            out,
            err,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return str(target)

    return {
        "set_model": set_model,
        "model_choices": model_choices,
        "write_jaz_file": write_jaz_file,
    }


#: Held while a question is shown and answered: agent code may call from several threads, and
#: without it their questions interleave and each answer goes to whichever reads first.
_APPROVAL_LOCK = threading.Lock()


# Executive call (user, 2026-11-27), for `write_jaz_file`: "if time limit is up, close the ask,
# tell agent user is busy and to either cycle back to this later or finish up", over keeping
# the limit with no word to either and over pausing the limit while a question is open (#1885).
# It is made in `_ask_terminal` and `_ask_approval`, so `set_model`'s question closes the same
# way (implementation choice, not decided by the user). The 2026-11-19 call stands: the limit
# is kept, and a late yes changes nothing where the deadline can interrupt the read, which is
# the main thread; a question asked from a thread the agent started is still answered and
# acted on. Not done: a "y" typed after the question closed stays in the terminal's input,
# and the plain console reads it as the user's next line.
_NO_ANSWER_IN_TIME = (
    "The user did not answer in time and may be away, so nothing was changed. If it is "
    "still needed, ask again later in this turn, or finish the turn and tell them what you "
    "wanted to do."
)

#: What closes a question the step's time limit cut off.
_QUESTION_CLOSED = (
    "\n(No answer in time: the question is closed, and nothing changed.)\n"
)


def _ask_approval(question: str, out: TextIO, err: TextIO) -> None:
    """Ask the user ``question`` on the terminal; raise ``PermissionError`` unless they say yes."""
    # A builtin the agent's code meets like any refusal (see `jaz.exceptions`' header).
    try:
        with _APPROVAL_LOCK:
            approved = _ask_terminal(question, out, err)
    except _NoTerminalError:
        raise PermissionError(
            "Not approved: no terminal is attached to ask the user on."
        ) from None
    except REPLTimeoutError as exc:
        # The step's own deadline, which ends the step as before. `_ask_terminal` has told the
        # user; the agent would otherwise read a step that merely ran out of time.
        exc.add_note(_NO_ANSWER_IN_TIME)
        raise
    if not approved:
        raise PermissionError("The user declined.")


def _is_terminal(stream: TextIO) -> bool:
    isatty = getattr(stream, "isatty", None)
    return isatty is not None and bool(isatty())


class _NoTerminalError(Exception):
    """Neither stdin nor ``/dev/tty`` is a terminal to ask on."""


def _ask_terminal(prompt: str, stream: TextIO, err: TextIO) -> bool:
    """Ask ``prompt`` on the user's terminal; ``True`` only for ``y``/``yes``.

    Reads stdin when it is a terminal, else ``/dev/tty``, which is how a piped script (whose
    stdin was the script) still reaches the user; raises :class:`_NoTerminalError` when there
    is neither. The prompt goes to the terminal: ``stream`` when it is one, else ``err`` when it
    is one, else ``/dev/tty`` (both redirected to a file, say). End of input counts as No.
    """
    # stderr before `/dev/tty` for a redirected stdout: the answer is read from stdin here,
    # and stderr is where an interactive tool's prompts go when stdout is data
    # (implementation choice, not decided by the user).
    # A step's deadline that cuts the question off is said where the question was, after it
    # leaves the screen as an answer would, and told to the step display as an answer is.
    timed_out: REPLTimeoutError | None = None
    if sys.stdin.isatty():
        out = next((s for s in (stream, err) if _is_terminal(s)), None)

        def say(text: str) -> None:
            if out is not None:
                out.write(text)
                out.flush()
                return
            try:
                with open("/dev/tty", "w", encoding="utf-8") as tty:
                    tty.write(text)
            except OSError:
                # A terminal on stdin but no controlling terminal to write to: ask anyway,
                # on stderr, rather than refuse a question the user can still answer.
                err.write(text)
                err.flush()

        say(prompt)
        # Told to the step display in two parts, so a Ctrl-C at the question leaves it
        # counting the question and not an answer that never came.
        with _question_on_screen(prompt):
            try:
                answer = sys.stdin.readline()
            except REPLTimeoutError as exc:
                timed_out, answer = exc, _QUESTION_CLOSED
        if timed_out is not None:
            say(answer)
    else:
        try:
            tty = open("/dev/tty", "r+", encoding="utf-8")  # noqa: SIM115 - closed below
        except OSError as exc:
            raise _NoTerminalError from exc
        with tty:
            tty.write(prompt)
            tty.flush()
            with _question_on_screen(prompt):
                try:
                    answer = tty.readline()
                except REPLTimeoutError as exc:
                    timed_out, answer = exc, _QUESTION_CLOSED
            if timed_out is not None:
                tty.write(answer)
                tty.flush()
    _note_terminal_output(answer)
    if timed_out is not None:
        raise timed_out
    return answer.strip().lower() in {"y", "yes"}


#: The console's own backend registry: the tag a user may write in a settings block, mapped to
#: the class it names. Core has no registry — a tag -> class mapping serves whoever reads config
#: *data*, and the console is one such consumer (an eval harness is another, and keeps its own
#: REPL map for the same reason). Only the LLM group needs one here: a settings block can name a
#: backend, while `repl` and `protocol` have exactly one class each, which core supplies as the
#: group default.
_CONSOLE_LLM_BACKENDS: dict[str, type] = {
    "litellm": LiteLLM,
    "copilot": GitHubCopilotLLM,
    "sglang": SGLangLLM,
}


def _resolve_console_llm(tag: str) -> type | None:
    """The backend class ``tag`` names, or ``None``. The console's ``build_config`` resolver."""
    return _CONSOLE_LLM_BACKENDS.get(tag)


def _console_llm_tag(llm: object) -> str:
    """The tag to persist for a configured backend, by inverting the console's own map.

    Object -> name is the *reverse* direction of a tag map, and it belongs to the same owner as
    the forward one. Reading it off the class (a ``backend_tag`` attribute) would put a name in
    core purely so this consumer could serialize it — which is the registry's reverse half wearing
    a different hat. Falls back to the default's tag, which is what a component built from a
    settings file that named no backend actually is — and what ``None`` (nothing configured)
    maps to, so a fresh install persists the default backend's tag.
    """
    for tag, cls in _CONSOLE_LLM_BACKENDS.items():
        if type(llm) is cls:
            return tag
    return _DEFAULT_CONSOLE_LLM_TAG


#: The one name the console writes when it cannot place a component in its own map.
_DEFAULT_CONSOLE_LLM_TAG = "litellm"


#: Passed to every console ``build_config`` call. ``repl`` is here because a settings file may set
#: ``repl: "python"`` (a documented, warned-but-allowed key) and core resolves a *named* component
#: only for the default REPL; ``protocol`` because the same file may name one. Both are one entry:
#: core ships one of each, and naming it is this consumer's business, not core's.
_CONSOLE_RESOLVERS = {
    "llm": _resolve_console_llm,
    "repl": lambda tag: PythonREPL if tag == "python" else None,
    "protocol": lambda tag: CodeOnlyProtocol if tag == "code_only" else None,
}


# ---------------------------------------------------------------------------
# The header's taglines (the header itself is `jaz._console_header`)
# ---------------------------------------------------------------------------
FLAVOR_TEXTS = [
    "As seen on TV!",
    "The new coding experience",
    "Now with 50% more recursion",
    "Agents all the way down",
    "We put an LLM in your REPL",
    "Traces included, batteries not included",
    "It's not a bug, it's a feature request",
    "Making Python do the thinking",
    "Because copy-paste from ChatGPT was too slow",
    "It's actually Just Alex Zhang (JAZ)!",
]


# ---------------------------------------------------------------------------
# Live progress display: spinner while the LLM thinks, typewriter code reveal
# ---------------------------------------------------------------------------
_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

# Spinner labels, chosen so the animated line names what the process is *actually* doing
# rather than always claiming "thinking…" (which was misleading while an LLM call was being
# retried). The label is swapped by the relevant handler between the two LLM-in-flight
# phases: waiting on the response, or backing off before a retry. The spinner runs only
# during the LLM call — not during code exec (see on_repl_exec_enter for why). Kept free of
# a trailing "…" — `_spin` appends it.
_LABEL_WAITING = "waiting for response"
_LABEL_RETRYING = "retrying"

# How a step is told from what it printed. The REPL prints an action's captured stdout to the
# same tty, plainly, *between* the code line and the ✓/✗ line — so with no marking a command
# and its output are the same default-coloured text and blur together. The fix is a left
# **rail**: every command line carries a `│ ` gutter, so the code reads as one bordered
# block; the plain (un-guttered) output beneath it is then unmistakably "the output", and the
# ✓/✗ closes the block in the same column as the rail.
# (Chose a rail over colouring the code itself: a flat accent over arbitrary Python is
# noisy and low-contrast on light terminals, whereas a one-glyph gutter distinguishes
# without touching the code's own legibility.)
_SGR_RESET = "\033[0m"
_SGR_BOLD = "\033[1m"
# Whose line it is. Implementation choices, not decided by the user, who asked (2026-11-21)
# that commands, outputs and other messages be told apart "like in claude code", after the
# way other agent CLIs do it:
#
# - The user's line has what they typed in bold, and no fill behind it. Codex marks the
#   user's message with a bold `› ` on a fill it blends from the terminal's background, and
#   leaves the fill out when it knows neither that background nor of more colours than the
#   terminal's own 16
#   (https://github.com/openai/codex/blob/ccf9be8cc458bd6b8336fe84d68d8893f2691a5e/codex-rs/tui/src/history_cell/messages.rs#L285-L328,
#   .../codex-rs/tui/src/style.rs#L102-L127 at the same commit).
# - The agent's text answer is under a mark, its other lines indented to the mark's text and
#   its Markdown rendered (`_answer_block`), as Codex puts an answer under `• `
#   (.../codex-rs/tui/src/history_cell/messages.rs#L717-L738), with a blank line after it.
#
# The colours themselves are the website's (`jaz._console_theme`, which says which kind of
# text takes which), and each is read from the theme when the text is written, since the
# theme is chosen when a session starts and not when this module is imported.
_ANSWER_MARK = "● "
_ANSWER_HANG = "  "
#: The narrowest an answer is wrapped to, however narrow the terminal.
_ANSWER_MIN_WIDTH = 20


# TODO(#1896): the step display's rail, marks and dimmed text (`_muted`, `_cmd_rail` and
# `_mark`) are written in their colours whatever `NO_COLOR` says.
def _muted(text: str) -> str:
    """``text`` as what is beside the point: a step's number and time, a hint."""
    return theme.paint("muted", text) if text else ""


def _cmd_rail() -> str:
    """The bar and space that mark an agent's command lines."""
    return f"{theme.paint('mark', '│')} "


def _mark(ok: bool) -> str:
    """The ✓ or ✗ that closes a step, or says what the user asked for was done."""
    return theme.paint("mark", "✓") if ok else theme.paint("error", "✗")


_SGR_SEQUENCE = re.compile(r"\x1b\[[0-9;]*m")

#: How much of one step's output ``/steps`` shows; the rest is replaced by an omission marker.
_STEP_OUTPUT_CAP = 2000

#: The rows a prompt turn's display leaves free under a step's code when it makes room for
#: the step: its closing mark, the row the cursor is on, and two for a question it may ask.
_ROWS_KEPT_FREE = 4


@dataclass
class _Step:
    """One code action of a turn, kept for ``/steps``."""

    depth: int
    iteration: int
    code: str
    #: ``None`` until the step ends; it stays ``None`` when the turn was cut off inside it.
    ok: bool | None = None
    seconds: float | None = None
    #: What the step showed the agent.
    output: str = ""
    #: The invoke the step is one of, and the step whose code started that invoke (its
    #: invoke and its iteration): ``None`` for a step of the turn's own invoke. The
    #: full-screen view folds a sub-agent's steps under that step by them.
    invoke_id: str = ""
    started_by: tuple[str, int] | None = None


def _displayable(line: str) -> str:
    """``line`` with a tab as four spaces and every other character that does not print as its
    escape (``\\x1b``)."""
    # Text an agent wrote goes to the user's terminal, where a raw escape sequence could move
    # the cursor or redraw a line, which the row count behind the contraction (`_rows_above`)
    # could not follow either.
    return "".join(
        ch
        if ch.isprintable()
        else "    "
        if ch == "\t"
        else ch.encode("unicode_escape").decode("ascii")
        for ch in line
    )


def _char_columns(ch: str) -> int:
    """The terminal columns ``ch`` takes, erring low where terminals differ: none when it can
    be drawn onto the character before it, two when it is wide, else one."""
    # Low, because the count this feeds (`_rows_above`) clears a line above the turn when it
    # comes out a row too high. Zero for every mark (category M*), for the Hangul vowels and
    # finals that join the syllable before them (U+1160-U+11FF, U+D7B0-U+D7FF) and for the
    # emoji skin-tone modifiers (U+1F3FB-U+1F3FF). Not low for a wide character the terminal's
    # own tables do not know yet, which it may draw in one column (see `ConsoleProgress`).
    code = ord(ch)
    if (
        unicodedata.category(ch).startswith("M")
        or 0x1160 <= code <= 0x11FF
        or 0xD7B0 <= code <= 0xD7FF
        or 0x1F3FB <= code <= 0x1F3FF
    ):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def _rows_above(pieces: Iterable[tuple[str, int]]) -> int:
    """How many rows lie above the cursor after each ``(text, columns)`` piece is written in
    turn, from the start of a row, on a terminal ``columns`` wide at that moment."""
    # A character that does not fit starts the next row, so a line exactly as wide as the
    # terminal stays on one row until something follows it. Assumed of the user's terminal,
    # not checked against one: a terminal that wraps on filling the last column instead would
    # keep one row of the display on screen per such line.
    rows = col = 0
    for text, columns in pieces:
        for ch in text:
            if ch == "\n":
                rows += 1
                col = 0
            elif ch == "\r":
                col = 0
            else:
                width = _char_columns(ch)
                if col + width > columns:
                    rows += 1
                    col = 0
                col += width
    return rows


def _step_rails(depth: int, iteration: int) -> tuple[str, str]:
    """What precedes a step's first code line and each later one."""
    # Rail + muted iteration tag, then the code in the terminal's default foreground:
    # the command is what the user reads, so the rail — not faintness — is what sets it apart.
    # Continuation lines repeat the rail and hang under the first code column, not under the
    # `[n] ` tag, so the whole multi-line command reads as one bordered block.
    rail = f"{'  ' * (depth - 1)}{_cmd_rail()}"
    tag = f"[{iteration}] "
    return f"{rail}{_muted(tag)}", f"{rail}{' ' * len(tag)}"


def _step_mark(step: _Step) -> str:
    """The line that closes a step's block: ✓ or ✗ and how long it ran."""
    indent = "  " * (step.depth - 1)
    if step.ok is None:
        return f"{indent}{_muted('(did not finish)')}"
    # Mark sits in the same column as the command rail above it, closing the block.
    elapsed = "" if step.seconds is None else f" ({step.seconds:.1f}s)"
    return f"{indent}{_mark(step.ok)}{_muted(elapsed)}"


def _render_steps(steps: Sequence[_Step]) -> str:
    """``steps`` as ``/steps`` prints them: each one's code, what it showed the agent
    (up to ``_STEP_OUTPUT_CAP`` characters) and its closing mark."""
    lines: list[str] = []
    for step in steps:
        first, hang = _step_rails(step.depth, step.iteration)
        code = [_displayable(line) for line in step.code.splitlines()] or [""]
        lines.append(first + f"\n{hang}".join(code))
        if step.output.strip():
            shown, _ = abbreviate_string(step.output.strip("\n"), _STEP_OUTPUT_CAP)
            indent = "  " * step.depth
            lines.extend(
                f"{indent}{theme.paint('muted', _displayable(line))}"
                for line in shown.split("\n")
            )
        lines.append(_step_mark(step))
    return "\n".join(lines)


def _steps_code(steps: Sequence[_Step]) -> str:
    """The code of ``steps`` as one block: each step's in the order they ran, a blank line
    between one step's and the next's."""
    return "\n\n".join(step.code.strip("\n") for step in steps)


#: What marks a line of a step's output in :func:`_steps_record`.
_OUTPUT_PREFIX = "#>"


def _steps_record(steps: Sequence[_Step]) -> str:
    """The code of ``steps`` and what each showed the agent, as one block that reads as
    Python: each step under a comment that numbers it, and its output under its code as
    ``#>`` comments, a character that does not print shown as its escape. The code is as
    the agent wrote it, so the step a turn answers with has its ``return`` at the top
    level."""
    # Implementation choice, not decided by the user, who asked (2026-11-25) for "both code
    # and stdout for the all steps combined (in some neat format)": output as comments keeps
    # what a step printed from being read as code, and `#>` tells it from a comment the
    # code has itself. Each line of output goes through `_displayable`, as `/steps` shows
    # it: a carriage return is a line break to Python, and would end the comment.
    blocks = []
    for number, step in enumerate(steps, 1):
        notes = [f"depth {step.depth}"] if step.depth > 1 else []
        if step.ok is not True:
            notes.append("raised" if step.ok is False else "did not finish")
        note = f" ({', '.join(notes)})" if notes else ""
        lines = [f"# --- step {number}{note} ---", step.code.strip("\n")]
        if step.output.strip():
            lines += [
                f"{_OUTPUT_PREFIX} {_displayable(line)}".rstrip()
                for line in step.output.strip("\n").split("\n")
            ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _steps_label(steps: Sequence[_Step], took: str) -> str:
    """What a finished turn's steps contract to: how many there were, then ``took``
    (:meth:`ConsoleProgress._elapsed`)."""
    return f"● {len(steps)} step{'' if len(steps) == 1 else 's'}{took}"


# ConsoleProgress instances whose activation scope (`with hook:` in main's ExitStack) is
# currently live — maintained by setup()/teardown(). Exists for exactly one caller:
# `_finish_progress_turns()`, the console's end-of-line cleanup. The hook's scope is the
# whole *session*, but a spinner belongs to one *turn* — and while the span CMs now fire
# LLMQueryExit/InvokeExit on every path including exceptional unwinds (#892), the exit
# *emission itself* is not unconditional in the ways that matter here: a Ctrl-C can land
# during the exit-emit, and a hook exception on the guarded close is swallowed by the
# dispatcher rather than retried. Before the console grew this end-of-turn signal of its
# own, a mid-LLM-call abort orphaned a live spinner thread, which kept overdrawing
# "⠹ thinking…" on the idle prompt — making an already interrupted invoke look
# un-killable (each further Ctrl-C just printed another KeyboardInterrupt while the
# orphan kept animating).
_ACTIVE_PROGRESS: list[ConsoleProgress] = []


def _finish_progress_turns() -> None:
    """Stop every active :class:`ConsoleProgress` spinner — the end-of-line backstop.

    Called (in a ``finally``) by :meth:`JazConsole._guarded`, which every console line and
    every step of a sigil runs through, so it runs however a turn ends — normally *or* by
    exception. In almost every case the
    spinner is already stopped (the ``*Exit`` events fire on every path, the
    abnormal arms included), so this is a cheap no-op; it remains the one stop that does
    not depend on the exit-emit itself surviving (a Ctrl-C landing during the emit, a
    swallowed hook error — see ``_ACTIVE_PROGRESS``).
    """
    for progress in list(_ACTIVE_PROGRESS):
        progress.finish_turn()


def _begin_progress_turns() -> None:
    """Tell the live step display a prompt turn starts (see
    :meth:`ConsoleProgress.begin_turn`)."""
    for progress in list(_ACTIVE_PROGRESS):
        progress.begin_turn()


def _contract_progress_turns() -> None:
    """Contract what a prompt turn displayed (see :meth:`ConsoleProgress.contract_turn`)."""
    for progress in list(_ACTIVE_PROGRESS):
        progress.contract_turn()


def _note_terminal_output(text: str) -> None:
    """Tell the live step display that ``text`` reached its terminal from outside it (the
    answer the user typed to a question)."""
    for progress in list(_ACTIVE_PROGRESS):
        progress.note_output(text)


@contextmanager
def _question_on_screen(prompt: str) -> Iterator[None]:
    """Tell the live step display that the question ``prompt`` is on its terminal and, for
    the length of the block, waiting for its answer."""
    displays = list(_ACTIVE_PROGRESS)
    for progress in displays:
        progress.note_output(prompt, questions=1)
    try:
        yield
    finally:
        for progress in displays:
            progress.note_output("", questions=-1)


class ConsoleProgress(Hook):
    """Console UI hook: live progress while an ``invoke`` runs.

    Fixes the console's "silent while working" problem (settled with the user, who chose
    this UX over static status lines): before this hook, ``% some prompt`` printed nothing
    until the final result, so a multi-iteration invoke looked hung.

    What the user sees, per agent turn:

    - a braille **spinner** shown while an LLM query is in flight, labelled ``waiting for
      response…`` — or ``retrying (attempt N)…`` (N is the attempt now being made) if that
      call is being retried;
    - each code action the agent produces, revealed with a fast **typewriter** animation,
      prefixed by its iteration number and indented by ``depth - 1`` (nested invokes nest
      visually);
    - a compact ``✓``/``✗`` + elapsed-seconds line after each execution;
    - with ``contract``, one summary line in place of all of the above once a ``%`` or ``<-``
      turn ends (``● 3 steps · 9.8s · /steps shows them``). Steps run by a Python line that
      calls ``jaz.invoke`` stay on screen, since the line's own output follows them.

    The steps of the last console line that had any are kept in ``last_steps``, and ``/steps``
    prints them again (:func:`_render_steps`).

    The contraction moves the cursor up by the rows the turn's display took and clears from
    there to the end of the screen. The rows are counted from what this hook wrote or was told
    about (:meth:`note_output`). Output that reaches the terminal some other way during the
    turn — a subprocess the agent started, a warning on stderr — is not counted: that many
    rows from the top of the turn's display stay on screen, and everything below them is
    cleared, the uncounted output included. The count errs low wherever terminals differ, with
    one known exception: a wide character newer than the terminal's own width tables may be
    drawn in one column and is counted as two, and a line of them that wraps in the count
    but not on screen costs the row above the turn.

    Rows that have scrolled off the top of the screen cannot be cleared, so a prompt turn's
    display is kept within the screen. When the next step would not fit under what the turn
    has shown, the steps so far are replaced by ``● 6 steps so far · 30.2s`` first; a step
    taller than the screen shows its first lines and ``… 37 more lines``. ``/steps`` has all
    of it. The room is judged when a step starts, so rows that come later than that can
    still push the display off the top and stay behind in the scrollback: steps typed at the
    same time by invokes on several threads, a window made shorter while the turn runs, a
    question that takes more than two rows. So can a step that starts while a question waits
    for its answer, since nothing is cleared from under the question.

    The final result still arrives via the console's normal ``single``-mode displayhook —
    this hook is a pure observer (every handler returns ``[]``) and needs no coordination
    with it: the last turn's spinner is already stopped and its line cleared before the
    displayhook prints.

    Output-safety design (two independent reasons this never corrupts an agent's
    observation buffer, even though REPL exec captures stdout):

    1. **Bound-at-construction stream.** ``self._out`` is captured here in ``__init__``,
       exactly like ``PrintLogger`` (see the long rationale in
       ``jaz/hooks/_builtin/loggers.py``): it is a saved reference to the host sink, distinct
       from the per-exec capture proxy that ``repl.exec`` routes ``sys.stdout`` through.
    2. **The spinner thread never inherits the capture ContextVar.** The stdout proxy
       routes by a ContextVar (``jaz/repl/_stdout_proxy.py``); a raw ``threading.Thread``
       started by this hook does not carry the exec's context, so even a write through the
       proxy from that thread would fall through to the host sink.

    Spinner lifecycle (the one subtle bit): ``LLMQueryExit`` fires on every path once the
    query span opened — an ``Abort`` at ``LLMQueryEnter`` closes it ``Aborted``, and an
    exception from the LLM call (Ctrl-C included) closes it with a ``Failed`` outcome
    (the abnormal arm) — but the exit handlers are hook
    code the dispatcher may be unwinding past (their errors are swallowed on the guarded
    close), so stopping the spinner keeps *backstops*:
    ``REPLExecEnter``, ``InvokeExit``, and ``teardown()`` all stop it — plus the decisive
    one, :func:`_finish_progress_turns`, which the console runs in a ``finally`` after
    every line, and which remains the guarantee the others only approximate.
    ``_stop_spinner`` joins the thread *before* clearing the
    line so a late frame can never interleave with subsequent output. Hook exceptions are
    swallowed by the dispatcher, so a UI bug here degrades to a logged error rather than
    killing the invoke.

    The hook is inert (no writes, no thread) when the bound stream is not a tty, so
    entering it unconditionally in ``main`` is safe for piped/redirected runs.

    Args:
        stream: Output stream; defaults to ``sys.stdout`` bound at construction (see above).
        char_delay: Per-character typewriter delay in seconds. ``0`` disables the animation
            (each code block is written in one pass) — used by tests.
        max_typing_time: Cap on the total reveal time of one code block, so a long block
            speeds up instead of dragging (per-char delay is
            ``min(char_delay, max_typing_time / len(code))``).
        contract: Replace a finished prompt turn's steps with one summary line (see above).
    """

    # Executive call (user, 2026-11-20): the steps contract once the turn finishes, with a way
    # to expand them, "how claude code cli does it"; live they are shown in full, the last one
    # included. Chosen over shortening only the final `return "..."` step and over leaving
    # every step on screen, where a long answer appeared twice (as the last step's code, then
    # as the result).
    # Implementation choices, not decided by the user: the way to expand is the `/steps`
    # command; it also shows each step's output, which the live display never did; only the
    # interactive session contracts (a `-c` or script run has no prompt to type `/steps` at);
    # a failed or interrupted turn contracts like any other; and only a prompt turn contracts,
    # because the clear takes everything below the display's first row, which for
    # `print(jaz.invoke(...))` is the line's own output.
    #
    # The count is biased low, since a row too many clears a line above the turn. Characters
    # count at the least width terminals give them (`_char_columns`, which names the
    # exception). The rows are the fewer of two counts: each piece wrapped at the terminal's
    # width when it was written, which is what a terminal that keeps its lines on a resize
    # shows, and all of it wrapped at the width now, which is what one that re-wraps them
    # shows. And every write to the terminal, a spinner frame included, is recorded under the
    # lock it is written under, so the record is the sequence the terminal received even when
    # agent code runs invokes on several threads: a frame returns the cursor to the start of
    # its row in the middle of another thread's line, and a record without it wrapped that
    # line where the screen had not (found in review, with a thread pool of sub-invokes).
    #
    # Keeping the display within the screen (`_make_room`) is an implementation choice, not
    # decided by the user: a seven-step turn in a window it outgrew left its first step and a
    # half above the summary line (observed live, 2026-11-20). Chosen over leaving the
    # contraction off for a tall turn, where the steps the user asked to have contracted stay,
    # and over one line per finished step, which outgrows the screen as well. Whether a step
    # fits is judged with the higher of the two row counts and `_ROWS_KEPT_FREE` to spare,
    # where the clear uses the lower: too early a summary costs nothing.

    # The abnormal arm exists because #892 made the exit events fire while an exception is
    # unwinding, not only on the clean path.

    def __init__(
        self,
        *,
        stream: TextIO | None = None,
        char_delay: float = 0.0015,
        max_typing_time: float = 0.25,
        contract: bool = False,
    ) -> None:
        # Bound at construction for capture immunity — see the class docstring, point 1.
        self._out: TextIO = stream if stream is not None else sys.stdout
        isatty = getattr(self._out, "isatty", None)
        self._enabled = bool(isatty()) if callable(isatty) else False
        self._char_delay = char_delay
        self._max_typing_time = max_typing_time
        # Stop signal for the *current* spinner thread, replaced with a fresh Event on
        # every _start_spinner. Per-thread rather than one shared Event: a timed-out join
        # in _stop_spinner_locked can return with the thread still alive, and a shared flag
        # would then be revived by the next _start_spinner (un-signalling the orphan, which
        # never sees the stop it was told about and keeps overdrawing the prompt — the exact
        # double-spinner the "defensive: never two spinner threads" guard exists to prevent).
        # Each thread only ever watches the Event it was born with, so it can't be revived.
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # The spinner's current label, read live by `_spin` each frame. Stored on the
        # instance (not passed to the thread) so a phase change — e.g. a retry landing
        # mid-LLM-call — can relabel the *running* spinner without tearing down its thread.
        # Plain str assignment is atomic enough for a display string; the lock still guards
        # the thread's start/stop, which is where the real races are.
        self._label = _LABEL_WAITING
        # Guards _thread/_stop transitions: handlers run on the invoke's thread, but a
        # nested invoke's events and the backstops can interleave start/stop calls.
        self._lock = threading.Lock()
        # (invoke_id, iteration) -> the running step and its monotonic start time. Keyed per
        # invoke so nested invokes' iterations can't collide.
        self._exec_started: dict[tuple[str, int], tuple[float, _Step]] = {}
        # invoke_id -> the step whose code started that invoke (`_Step.started_by`).
        self._started_by: dict[str, tuple[str, int]] = {}
        self._contract = contract
        #: The steps of the last console line that had any, for ``/steps``.
        self.last_steps: list[_Step] = []
        self._turn: list[_Step] = []
        self._turn_started: float | None = None
        # What this line's display has put on the terminal so far: each piece without its
        # colour codes, with the terminal's width when it was written. The lock is held
        # across each write and its record (see the comment under the class docstring).
        self._shown: list[tuple[str, int]] = []
        self._display_lock = threading.Lock()
        # Whether the line is a prompt turn, whose display `contract_turn` will clear.
        self._prompt_turn = False
        # Questions on the terminal that wait for an answer (see `_question_on_screen`).
        self._open_questions = 0

    # -- what is on screen ---------------------------------------------------
    def _emit(self, text: str, shows: str | None = None) -> None:
        """Write ``text`` and record what it shows: ``shows``, or ``text`` without its colour
        codes."""
        with self._display_lock:
            self._out.write(text)
            self._record(_SGR_SEQUENCE.sub("", text) if shows is None else shows)

    def _record(self, visible: str) -> None:
        columns = shutil.get_terminal_size().columns
        # A spinner frame drawn over the one before it leaves the count where that one did,
        # so only the last is kept: with every frame on record, a step after twenty minutes
        # of waiting took 0.3 s to start (measured in review).
        if visible.startswith("\r") and self._shown:
            last = self._shown[-1]
            if (
                last[0].startswith("\r")
                and last[1] == columns
                and not _rows_above([last])
            ):
                self._shown.pop()
        self._shown.append((visible, columns))

    def note_output(self, text: str, *, questions: int = 0) -> None:
        """Record ``text``, written to this display's terminal by something else.
        ``questions`` is the change in how many questions on it wait for an answer."""
        if self._enabled:
            with self._display_lock:
                self._open_questions += questions
                if text:
                    self._record(text)

    def _replace(self, shown: Sequence[tuple[str, int]], summary: str) -> None:
        """Clear what ``shown`` put on the terminal and write ``summary`` in its place."""
        width_now = shutil.get_terminal_size().columns
        rows = min(
            _rows_above(shown), _rows_above((text, width_now) for text, _ in shown)
        )
        # Back to the row the display began on, clear from there down, and summarise.
        up = f"\x1b[{rows}A" if rows else ""
        self._out.write(f"\r{up}\x1b[J{_muted(summary)}\n")
        self._out.flush()

    def _elapsed(self) -> str:
        started = self._turn_started
        return "" if started is None else f" · {time.monotonic() - started:.1f}s"

    def _make_room(
        self, first: str, hang: str, lines: list[str]
    ) -> tuple[list[str], int]:
        """Make a step's code fit on screen under what the turn has shown: summarise the
        steps so far when it would not, and return the lines to show with how many are left
        out because the step alone is taller than the screen."""
        size = shutil.get_terminal_size()
        rails = (_SGR_SEQUENCE.sub("", first), _SGR_SEQUENCE.sub("", hang))
        heights = [
            _rows_above([(rails[bool(i)] + line, size.columns)]) + 1
            for i, line in enumerate(lines)
        ]
        # The steps still running (this one's parents, when it is a sub-invoke's) each close
        # with a mark row below it.
        room = max(size.lines - _ROWS_KEPT_FREE, 2) - len(self._exec_started)
        with self._display_lock:
            if self._open_questions:
                # Nothing is cleared from under a question the user has yet to answer.
                return lines, 0
            used = max(
                _rows_above(self._shown),
                _rows_above((text, size.columns) for text, _ in self._shown),
            )
            if self._turn and used + sum(heights) > room:
                count = f"{len(self._turn)} step{'' if len(self._turn) == 1 else 's'}"
                summary = f"● {count} so far{self._elapsed()}"
                self._replace(self._shown, summary)
                self._shown = []
                self._record(f"{summary}\n")
                used = 1
        if used + sum(heights) <= room:
            return lines, 0
        # The step alone is too tall: its first lines, with a row kept for the note that
        # says how many are left out.
        room -= used + 1
        kept = 0
        while kept < len(lines) and sum(heights[: kept + 1]) <= room:
            kept += 1
        if kept:
            return lines[:kept], len(lines) - kept
        # Not even the first line fits. Half the columns' worth of characters does, whatever
        # their widths.
        fits = max(room * size.columns // 2 - len(rails[0]) - 1, 1)
        return [lines[0][:fits] + "…"], len(lines) - 1

    # -- spinner -----------------------------------------------------------
    def _spin(self, indent: str, stop: threading.Event) -> None:
        # Watches the Event passed at construction, not self._stop, so a later restart that
        # rebinds self._stop can never reach into a still-running (orphaned) spinner.
        i = 0
        while True:
            frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
            # Erase the line before each redraw: labels vary in length across phases, so a
            # shorter one (e.g. "running") must not leave the tail of a longer one behind.
            drawn = f"{indent}{frame} {self._label}…"
            self._emit(f"\r\x1b[2K{drawn}", shows=f"\r{drawn}")
            self._out.flush()
            i += 1
            if stop.wait(0.08):
                return

    def _start_spinner(self, depth: int, label: str = _LABEL_WAITING) -> None:
        with self._lock:
            self._stop_spinner_locked()  # defensive: never two spinner threads
            self._label = label
            # Fresh per-thread stop signal (see __init__): a never-cleared Event, so an
            # orphan that survived a timed-out join stays stopped and dies on its own.
            stop = threading.Event()
            self._stop = stop
            self._thread = threading.Thread(
                target=self._spin,
                args=("  " * (depth - 1), stop),
                daemon=True,
                name="jaz-console-progress",
            )
            self._thread.start()

    def _stop_spinner(self) -> None:
        with self._lock:
            self._stop_spinner_locked()

    def _stop_spinner_locked(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._stop.set()  # this thread's own signal; a later restart won't un-set it
        # Join BEFORE clearing the line, so no late spinner frame lands after the clear.
        # A timed-out join leaves the thread alive, but it still holds the set() Event above
        # and exits at its next wait() — it cannot be revived, so at worst one stray frame
        # lands before the clear rather than an immortal orphan.
        thread.join(timeout=0.5)
        self._thread = None
        # carriage return + ANSI erase-line (tty-gated)
        self._emit("\r\x1b[2K", shows="\r")
        self._out.flush()

    # -- typewriter --------------------------------------------------------
    def _typewriter(self, text: str, delay: float | None = None) -> None:
        # A caller revealing one block across several calls (e.g. a multi-line command, one
        # call per line) passes a single precomputed delay so the reveal-time budget spans
        # the whole block, not each call. Omitted → the delay is the whole-text budget.
        if delay is None:
            delay = min(self._char_delay, self._max_typing_time / max(len(text), 1))
        if delay <= 0:
            self._emit(text)
        else:
            for char in text:
                self._emit(char)
                self._out.flush()
                time.sleep(delay)
        self._out.flush()

    # -- handlers (pure observer: every handler returns no effects) ---------
    def on_invoke_enter(self, event: InvokeEnter) -> list[Effect]:
        parent, iteration = event.parent_invoke_id, event.parent_repl_iteration
        if parent is not None and iteration is not None:
            self._started_by[event.invoke_id] = (parent, iteration)
        return []

    def on_llm_query_enter(self, event: LLMQueryEnter) -> list[Effect]:
        if self._enabled:
            if self._turn_started is None:
                self._turn_started = time.monotonic()
            self._start_spinner(event.depth, _LABEL_WAITING)
        return []

    def on_llm_query_retry(self, event: LLMQueryRetry) -> list[Effect]:
        # Relabel the *live* spinner rather than restarting it: the retry fires inside a
        # single in-flight LLMQuery span (tenacity retries beneath one Enter/Exit pair), so
        # the "waiting for response" spinner is already running when the call fails. Show
        # the attempt count so a stuck-in-a-retry-loop turn is visibly distinct from a slow
        # first response. If the spinner isn't running (unusual — a retry with no live
        # spinner), this is a harmless no-op label write.
        #
        # +1 because tenacity's before_sleep fires *after* an attempt fails, so
        # event.attempt_number is the attempt that just failed; the retry we're announcing
        # is the next one about to be made ("retrying (attempt 2)" after attempt 1 failed).
        if self._enabled:
            self._label = f"{_LABEL_RETRYING} (attempt {event.attempt_number + 1})"
        return []

    def on_llm_query_exit(self, event: LLMQueryExit) -> list[Effect]:
        if self._enabled:
            self._stop_spinner()
        return []

    def on_repl_exec_enter(self, event: REPLExecEnter) -> list[Effect]:
        if not self._enabled:
            return []
        # Defensive stop: LLMQueryExit fires on every path now (#892), but its handler can
        # be skipped if the exit-emit itself failed (guarded-close errors are swallowed).
        self._stop_spinner()
        now = time.monotonic()
        if self._turn_started is None:
            self._turn_started = now
        step = _Step(
            event.depth,
            event.iteration,
            event.code,
            invoke_id=event.invoke_id,
            started_by=self._started_by.get(event.invoke_id),
        )
        first, hang = _step_rails(event.depth, event.iteration)
        lines = [_displayable(line) for line in event.code.splitlines()] or [""]
        left_out = 0
        if self._prompt_turn and self._contract:
            lines, left_out = self._make_room(first, hang, lines)
        self._turn.append(step)
        self._exec_started[(event.invoke_id, event.iteration)] = (now, step)
        self._emit(first)
        # Typewrite only the visible code; write each continuation rail directly (like the
        # first-line rail above) rather than letting it ride through the typewriter. The rail
        # is ~9 invisible ANSI bytes per line; typing those would (1) make continuation rails
        # fade in a beat behind the instant first-line rail, and (2) count toward the delay
        # budget, diluting the per-visible-char pacing. One delay over the visible-char total
        # keeps the block's reveal time bounded by max_typing_time exactly as before.
        visible = sum(len(line) for line in lines)
        delay = min(self._char_delay, self._max_typing_time / max(visible, 1))
        for i, line in enumerate(lines):
            if i:
                self._emit(f"\n{hang}")
            self._typewriter(line, delay)
        if left_out:
            more = f"… {left_out} more line{'' if left_out == 1 else 's'}"
            self._emit(f"\n{hang}{_muted(more)}")
        self._emit("\n")
        self._out.flush()
        # No spinner while the code runs. The code is already on screen, so a slow command
        # (a long shell build, a nested invoke) reads as "the last thing printed" without
        # one. A spinner here would also redraw over uncaptured subprocess/fd-level output —
        # writes that bypass _stdout_proxy and reach the tty directly (see repl/_stdout_proxy
        # scope notes) — mangling exactly the long-build output it was meant to reassure on.
        return []

    def on_repl_exec_exit(self, event: REPLExecExit) -> list[Effect]:
        from jaz.hooks.events._base import Completed

        if not self._enabled:
            return []
        self._stop_spinner()  # defensive: exec runs no spinner of its own; clears a leak
        started = self._exec_started.pop((event.invoke_id, event.iteration), None)
        if started is None:
            # An exit with no enter seen (the hook was entered mid-turn): still marked.
            step = _Step(event.depth, event.iteration, "")
        else:
            step = started[1]
            step.seconds = time.monotonic() - started[0]
        # `exception` via getattr: ExecResult is a union and the `Return` member has no
        # `exception` field (a return IS a clean success). Continue-with-exception is a
        # recoverable error the agent will iterate on — still shown as ✗ so the user sees
        # that the action failed. A non-completed exit (#892: the span unwound before a
        # result existed) is likewise a ✗ — the timing pop and spinner stop above are
        # cleanup and run on every outcome.
        result = event.outcome.result if isinstance(event.outcome, Completed) else None
        step.ok = result is not None and getattr(result, "exception", None) is None
        step.output = getattr(result, "output", "") or ""
        self._emit(f"{_step_mark(step)}\n")
        self._out.flush()
        return []

    def on_invoke_exit(self, event: InvokeExit) -> list[Effect]:
        if self._enabled:
            # Defensive stop: normally a no-op (LLMQueryExit fires on every path, #892);
            # covers only a failed exit-emit, whose guarded-close errors are swallowed.
            self._stop_spinner()
        return []

    # -- turn/scope lifecycle ------------------------------------------------
    def finish_turn(self) -> None:
        """End-of-console-line cleanup: stop the spinner, drop per-line state, and keep the
        line's steps (if it had any) for ``/steps``. What it displayed stays on screen.

        Called via :func:`_finish_progress_turns` after every console line. This is the
        stop path that is *guaranteed* to run when an invoke dies exceptionally
        (Ctrl-C, LLM error) — the abnormal-arm exit events usually also fire and
        stop it, but this backstop does not depend on them; see the class docstring.
        """
        self._stop_spinner()
        self._close_turn()

    def begin_turn(self) -> None:
        """Start a prompt turn, which :meth:`contract_turn` ends: until then the display is
        kept within the screen, so that all of it can be cleared."""
        self._prompt_turn = True

    def contract_turn(self) -> None:
        """Replace what a finished prompt turn displayed with one summary line, when this
        hook contracts; the steps are kept for ``/steps`` either way."""
        self._stop_spinner()
        took = self._elapsed()
        steps, shown = self._close_turn()
        if not (steps and self._enabled and self._contract):
            return
        self._replace(shown, f"{_steps_label(steps, took)} · /steps shows them")

    def _close_turn(self) -> tuple[list[_Step], list[tuple[str, int]]]:
        """Reset the per-line state; return the line's steps and what it displayed."""
        self._exec_started.clear()
        self._started_by.clear()
        self._prompt_turn = False
        with self._display_lock:
            shown, self._shown = self._shown, []
        steps, self._turn = self._turn, []
        self._turn_started = None
        if steps:
            self.last_steps = steps
        return steps, shown

    def setup(self) -> None:
        _ACTIVE_PROGRESS.append(self)

    def teardown(self, exc: BaseException | None = None) -> None:
        # Last-resort backstop: whatever happened, never leave a live spinner thread (or a
        # half-drawn spinner line) behind when the hook's scope exits.
        self.finish_turn()
        try:
            _ACTIVE_PROGRESS.remove(self)
        except ValueError:
            pass  # never registered (constructed but not entered) — nothing to remove


# ---------------------------------------------------------------------------
# Sigil lines: classification and the prompt's t-string
# ---------------------------------------------------------------------------
def _as_tstring_literal(text: str) -> str:
    """Splice ``text`` into a well-formed single-quoted ``t"..."`` literal.

    The typed prompt text becomes the *body* of a t-string, so ``{var}`` interpolations and
    any ``:name`` binding names are preserved and handled downstream by
    :func:`jaz._templates.normalize_inputs` (the t-string is passed as the ``task`` input).
    We escape only what would break the literal:

    - ``\\`` -> ``\\\\`` so backslashes in prose stay literal (no accidental ``\\t`` tabs);
    - ``"`` -> ``\\"`` so an embedded quote can't terminate the literal;
    - real newlines -> the two-char ``\\n`` escape, so a multi-line prompt fits in a
      single-quoted literal.

    Escaping ``"`` also escapes quotes *inside* an interpolation expression, so the sugar
    does not support double quotes within ``{...}`` (use single quotes, or explicit
    ``jaz.invoke(task=t"...")``); see the module docstring's known limitations.
    """
    body = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f't"{body}"'


# Recovery guidance appended after the SyntaxError. Deliberately free of the t-string
# mechanism: evaluating the prompt as a t-string is an implementation detail an iJAZ user never
# sees, so the message names only what they typed (a brace) and how to fix it (#713 review).
_BRACE_RECOVERY = (
    "Double a literal brace as '{{' or '}}', or write '{expr}' to interpolate a value."
)


def _tstring_brace_error(text: str) -> tuple[str, int] | None:
    """Return ``(message, index)`` if ``text`` won't form a valid ``t"..."`` body, else ``None``.

    ``message`` is a concise ``SyntaxError`` description naming the fault (``"unpaired '{'"``,
    ``"unpaired '}'"``, or ``"empty '{}'"`` — whichever applies); ``index`` is the 0-based
    offset of the offending brace, for the caret.

    The console evaluates a prompt as ``t"<text>"`` (see :func:`_as_tstring_literal`), so
    braces are t-string interpolation syntax. A lone or empty brace — natural when talking
    *about* code, which is the console's whole purpose — makes that literal a
    ``SyntaxError``. Detect that here (empty ``{}``; an unmatched ``{`` or ``}``) so ``push``
    can raise a clean, mechanism-free ``SyntaxError`` instead of the raw one the t-string
    would raise.

    Conservative by design: it flags only the ``SyntaxError`` shapes and never a well-formed
    ``{expr}`` interpolation (that is a *semantic* surprise — binding an unintended input —
    not a syntax error; see the module docstring). ``{{``/``}}`` escapes and nested braces in
    an interpolation (``{x:>{w}}``, ``{d['k']}``) are handled, so a valid prompt is very
    unlikely to trip it.

    Two known gaps, both acceptable for a pre-compile *diagnostic* (the raw t-string error is
    the fallback, never a crash): the depth scan does not skip string literals inside an
    interpolation, so a literal brace inside a quoted string (``{d['}']}``, valid under PEP
    701 in 3.12+) can false-positive; and an empty expression *with* a format spec (``{:>10}``)
    is a real ``SyntaxError`` we let through, since the empty-brace check only fires on a
    genuinely empty ``{}``. Both are rare enough not to warrant a full interpolation tokenizer.
    """
    # The friendly brace diagnostic is #547.
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "}":
            # A `}` reached at the top level (interpolations are consumed by the `{` branch
            # below) is a lone closer unless it's the ``}}`` literal escape — SyntaxError.
            if i + 1 < n and text[i + 1] == "}":
                i += 2
                continue
            return "unpaired '}'", i
        if ch == "{":
            if i + 1 < n and text[i + 1] == "{":
                i += 2  # ``{{`` literal escape
                continue
            # A single ``{`` opens an interpolation; scan to its matching ``}``, depth-counted
            # so nested braces inside the expression / format spec don't confuse the match.
            depth, j = 1, i + 1
            while j < n and depth:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            if depth:
                return "unpaired '{'", i  # unmatched ``{``
            if text[i + 1 : j - 1].strip() == "":
                return "empty '{}'", i  # empty ``{}``
            i = j
            continue
        i += 1
    return None


# A parsed single-line sigil: (kind, target, return_type, text).
#   kind == "inspect" -> `?expr`; text is the expression, target/return_type are None.
#   kind == "command" -> `/name args`; text is everything after the `/`, target/return_type
#                        are None.
#   kind == "prompt"  -> `% ...` or `target [: T] <- ...`; text is the prompt body,
#                        target/return_type carry the optional capture name/annotation.
# `text` is stripped but keeps a trailing `\` intact so callers can detect continuation.
_ParsedSigil = tuple[str, str | None, str | None, str]


def _parse_sigil(line: str, mode: str | None = None) -> _ParsedSigil | None:
    """Classify one line as a sigil form, or ``None`` if it is plain Python.

    ``mode`` is the mode of an interactive session (:attr:`JazConsole.mode`), and ``None``
    for a script or a one-shot. In a session ``%`` is not a sigil, in its text mode any line
    that is not another form is a prompt, and what is entered may be several lines: a
    prompt's text then runs to the end of them.

    Single source of truth for the ``?``/``/``/``%``/``<-`` rules. It deliberately does
    **not** decide continuation/block behavior — that (a trailing ``\\`` or a bare ``%``
    block) is stateful and lives only in :meth:`JazConsole.push`, as does a leading ``!``,
    which changes the mode. Everything that needs to
    recognize a sigil (:func:`_run_oneshot`, :func:`_is_sugar`, and ``push`` itself) routes
    through here so the classification can never drift between
    the interactive and non-interactive paths — the previous duplication was a standing
    lockstep-edit hazard.
    """
    stripped = line.lstrip()
    # Several lines entered at once in text mode are a pasted block or a prompt written over
    # lines, and one prompt whatever its first line starts with: an inspection and a command
    # are one line. Read line by line, a pasted file that opens with `/*` was a failed
    # command and then a turn for each line after it.
    several = mode == "text" and "\n" in line
    if stripped.startswith("?") and not several:
        # Inspect: print what an agent is shown for the value. Leading
        # `?` (not IPython's trailing `expr?`) keeps the whole-line rule uniform with `%`/`<-`.
        return ("inspect", None, None, stripped[1:].strip())
    if (
        stripped.startswith("/")
        and not several
        and not (mode == "text" and _is_path_like_command(line))
    ):
        # In text mode a first word with another `/` in it is a path that opens a prompt
        # (`/etc/hosts: what is in this file?`), the rule `_run_oneshot` gives its reasons
        # for.
        #
        # Slash commands (`/login`, `/logout`, `/model`): the spelling coding agents use for
        # session commands — Claude Code's `/login`/`/logout`
        # (https://code.claude.com/docs/en/authentication) and `/model`
        # (https://code.claude.com/docs/en/settings#when-edits-take-effect), Cursor's `/model`
        # and `/logout` (https://cursor.com/docs/cli/reference/slash-commands). `/` is a binary
        # operator, so no Python statement can begin with it: collision-free, like `%` and `?`.
        return ("command", None, None, stripped[1:].strip())
    if mode is None and stripped.startswith("%"):
        # Executive call (user, 2026-10-28): the prompt sigil is the old `>` syntax with `%` in
        # its place — inline, bare-`%` block and `\` continuation alike. `%` is a binary
        # operator, so no Python statement can begin with it.
        return ("prompt", None, None, stripped[1:].strip())
    # A capture is read from the first line entered, and the lines after it are more of its
    # prompt. A script and a one-shot hand over what they always did, which is matched whole.
    first, newline, rest = line.partition("\n") if mode is not None else (line, "", "")
    m = _CAPTURE_RE.match(first)
    if m:
        target, rtype, text = m.group(1), m.group(2), m.group(3)
        text = f"{text}{newline}{rest}"
        return ("prompt", target, rtype.strip() if rtype else None, text.strip())
    if mode == "text":
        return ("prompt", None, None, line.strip())
    return None


def _is_sugar(line: str) -> bool:
    """Whether ``line`` is a recognized console sigil line (vs. plain Python / bare prompt)."""
    return _parse_sigil(line) is not None


# A line's kinds of text, in order: each the text with the key of
# `jaz._console_theme.TOKENS` it is shown as, or `None` for text with no colour of its own.
_Spans = list[tuple[str | None, str]]

_CAPTURE_START = re.compile(_CAPTURE_HEAD)


def _other_mode(mode: str) -> str:
    """The mode a leading ``!`` changes ``mode`` to."""
    return "python" if mode == "text" else "text"


def _line_kind(line: str, continues: str | None = None, mode: str | None = None) -> str:
    """Whose line ``line`` is: ``"agent"`` (a prompt), ``"command"`` (``/`` or ``?``) or
    ``"python"``. ``continues`` is what an earlier line left open, which settles it
    (:attr:`JazConsole.continues`). ``mode`` is the mode of an interactive session
    (:attr:`JazConsole.mode`), and ``None`` for a script's line."""
    # Read as `JazConsole.push` and `_parse_sigil` read a line, with one difference, since
    # this colours a line while it is being typed: `name <-` is a prompt before its first
    # word is there. `test_a_line_is_coloured_as_it_is_classified` holds them together for a
    # script's line, and `test_a_sessions_line_is_coloured_as_push_reads_it` for a session's.
    if continues is not None:
        return continues
    stripped = line.lstrip()
    if mode is not None and stripped.startswith("!"):
        # One `!` switches once: a second is the first character of what is read next.
        line, mode = stripped[1:].lstrip(), _other_mode(mode)
        stripped = line
    several = mode == "text" and "\n" in line
    if stripped.startswith("?") and not several:
        return "command"
    if (
        stripped.startswith("/")
        and not several
        and not (mode == "text" and _is_path_like_command(line))
    ):
        return "command"
    if _CAPTURE_START.match(line):
        return "agent"
    if mode is None:
        return "agent" if stripped.startswith("%") else "python"
    return "agent" if mode == "text" else "python"


def _prompt_spans(text: str) -> _Spans:
    """A prompt's text: the agent's, apart from each ``{interpolation}``, which is Python.
    An interpolation that is not closed runs to the end, as it does while it is typed."""
    spans: _Spans = []
    start = at = 0
    while at < len(text):
        if text[at] != "{":
            at += 1
        elif text.startswith("{{", at):
            at += 2
        else:
            # To the matching `}`, counted as `_tstring_brace_error` counts it.
            depth, end = 1, at + 1
            while end < len(text) and depth:
                depth += {"{": 1, "}": -1}.get(text[end], 0)
                end += 1
            spans += [("agent", text[start:at]), ("python", text[at:end])]
            start = at = end
    spans.append(("agent", text[start:]))
    return [span for span in spans if span[1]]


def _line_spans(
    line: str, continues: str | None = None, mode: str | None = None
) -> _Spans:
    """``line`` as the kinds of text it holds: a prompt's text is the agent's and its
    ``{interpolations}`` Python, the target and type before ``<-`` are Python, and a command's
    name (or the ``?`` before an expression) is a command. ``mode`` is as
    :func:`_line_kind` takes it; the ``!`` that changes it is a mark."""
    # Executive call (user, 2026-11-23): typing `%` shows that the line is the agent's ("consider
    # changing the color"), "text in {} should remain in the python color", and "any text after
    # <- should be of the 'agent' color". That `<-` itself is the agent's, as `%` is, and
    # that a command's argument has no colour, are implementation choices, not decided by the
    # user.
    stripped = line.lstrip()
    lead = line[: len(line) - len(stripped)]
    spans: _Spans
    if continues is None and mode is not None and stripped.startswith("!"):
        # What follows is read in the other mode, in which a second `!` switches nothing:
        # it is the first character of a line of Python, or of a prompt.
        rest, other = stripped[1:], _other_mode(mode)
        if not rest.lstrip().startswith("!"):
            spans = _line_spans(rest, None, other)
        elif other == "python":
            spans = [("python", rest)]
        else:
            spans = _prompt_spans(rest)
        return [span for span in [(None, lead), ("mark", "!"), *spans] if span[1]]
    kind = _line_kind(line, continues, mode)
    if kind == "python":
        spans = [("python", line)]
    elif kind == "command" and stripped.startswith("?"):
        spans = [(None, lead), ("command", "?"), ("python", stripped[1:])]
    elif kind == "command":
        name = stripped.split(maxsplit=1)[0]
        spans = [(None, lead), ("command", name), (None, stripped[len(name) :])]
    elif continues is None and (found := _CAPTURE_START.match(line)):
        arrow = found.end() - len("<-")
        spans = [("python", line[:arrow]), *_prompt_spans(line[arrow:])]
    else:
        spans = _prompt_spans(line)
    return [span for span in spans if span[1]]


def _painted(spans: _Spans, *, bold: bool = False) -> str:
    """``spans`` as terminal text in the theme's colours."""
    return "".join(
        theme.paint(kind, text, bold=bold)
        if kind
        else f"{_SGR_BOLD}{text}{_SGR_RESET}"
        if bold
        else text
        for kind, text in spans
    )


def _empty_body_hint(kind: str) -> str:
    """A short, friendly message for a lone ``?`` / ``/`` / ``%`` (empty body).

    A bare sigil with no body is almost always a fat-finger, and running it verbatim is
    user-hostile: ``?`` alone is a ``SyntaxError`` on an empty expression, and ``%`` alone on
    the one-shot path would send an empty prompt to the agent. Callers
    detect the empty body and print this hint as a no-op instead. Kept out of ``_parse_sigil``
    on purpose: classification stays a pure predicate, and the empty-body policy differs per
    caller (in a script's :meth:`JazConsole.push` a lone ``%`` is *not* empty — it opens a
    multi-line prompt block, an intended feature — so only ``push``'s inspect, command and
    capture branches and the one-shot path treat an empty body as an error).
    """
    if kind == "inspect":
        return "?: nothing to inspect — use `?<expr>`, e.g. `?doc`"
    if kind == "command":
        return f"/: name a command — {_COMMAND_LIST}"
    if kind == "capture":
        return "<-: nothing to ask — put the prompt after `<-`, e.g. `n: int <- how long is {doc}?`"
    return "%: empty prompt — put your request after `%`, e.g. `% summarize {doc}`"


#: What :meth:`JazConsole._guarded` returns for a step that failed (and was reported).
_FAILED = object()

#: What ends the session when it is the whole of a line in text mode, as it would in Python.
_EXIT_WORDS = frozenset({"exit", "quit", "exit()", "quit()"})

#: The prompt of each mode of an interactive session (:attr:`JazConsole.mode`).
_MODE_PROMPTS = {"text": "> ", "python": ">>> "}

#: Said under the ``SyntaxError`` of a line that reads as a question, in the Python mode.
_PYTHON_MODE_HINT = (
    "That line ran as Python, which is the mode this session is in. To ask the agent, "
    "start the line with ! (it switches back to text mode)."
)

# A word of a sentence: letters, with what a sentence puts after one.
_PROSE_WORD = re.compile(r"[^\W\d_]{2,}[?.!,;:]*")

# What opens a compound statement, when the line also ends as its header does, and the
# body that makes each a whole statement. A sentence can open and end the same way (`for
# example:`, `if you can:`), so the header counts only if it parses with its body. One
# that parses still counts (`if possible:`, `with care:`).
_COMPOUND_HEADER = re.compile(
    r"\s*(?:async\s+)?(?P<keyword>def|class|for|while|with|if|try|match)\b.*:\s*(?:#.*)?"
)
_COMPOUND_BODY = {
    "try": "\n    pass\nfinally:\n    pass",
    "match": "\n    case _:\n        pass",
}

#: The longest line the console reads to say whether it is Python.
_PYTHON_HINT_MAX = 500

# The statements that are not also a way to start a sentence: `continue`, `pass`, `break`,
# `global warming`, `return policy`, `raise taxes` and `note: todo` all parse.
_PYTHON_STATEMENTS = (
    ast.Assign,
    ast.AugAssign,
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.If,
    ast.With,
    ast.AsyncWith,
    ast.Try,
)


def _reads_as_prose(line: str) -> bool:
    """Whether ``line`` reads as words for the agent and not as an attempt at Python: the
    test for saying, under its ``SyntaxError``, which mode the session is in. Two words of
    letters make it one (``what is 2 + 2?``, ``what does jaz.invoke return?``), unless the
    line is Python as it stands."""
    words = [word for word in line.split() if _PROSE_WORD.fullmatch(word)]
    return len(words) >= 2 and not _reads_as_python(line)


def _one_statement(source: str) -> ast.stmt | None:
    """``source`` parsed, when it is one statement; else ``None``."""
    try:
        # Parsing warns as compiling does (of `"\d"` in a string that is not raw, say), and
        # this is asked of a line as it is typed, so each warning would be written into the
        # session once per key. The filters are the process's and not this thread's
        # ("This is not safe if used within a concurrent program", unless
        # `sys.flags.context_aware_warnings` is set, which outside a free-threaded build it
        # is not:
        # https://docs.python.org/3.14/library/warnings.html#concurrent-safety-of-context-managers),
        # which is why the full-screen view asks only while the session's thread waits for a
        # line.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            (statement,) = ast.parse(source).body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    return statement


# Kept for the last few lines asked of, since the full-screen view asks on every draw.
@functools.lru_cache(maxsize=8)
def _reads_as_python(line: str) -> bool:
    """Whether ``line`` is Python that is unlikely to be meant as words: an assignment, an
    import, a compound statement, a call, an attribute or an item. A name or a literal alone
    (``yes``, ``42``) is not, since it is as likely a reply to the agent, and nor is a
    statement that is also how a sentence starts (``continue``, ``global warming``). Only one
    line of at most ``_PYTHON_HINT_MAX`` characters is read."""
    line = line.strip()
    if "\n" in line or len(line) > _PYTHON_HINT_MAX:
        return False
    header = _COMPOUND_HEADER.fullmatch(line)
    if header and _one_statement(
        line + _COMPOUND_BODY.get(header["keyword"], "\n    pass")
    ):
        return True
    # Read as written where it is not a header after all: a whole statement whose comment
    # ends in a colon (`if x: pass  # note:`) matches as one.
    statement = _one_statement(line)
    if statement is None:
        return False
    if isinstance(statement, ast.AnnAssign):
        return statement.value is not None
    if isinstance(statement, ast.Expr):
        return isinstance(statement.value, (ast.Call, ast.Attribute, ast.Subscript))
    return isinstance(statement, _PYTHON_STATEMENTS)


def _show_answer(value: object) -> None:
    """Echo a prompt turn's result and bind it to ``_``.

    A ``str`` is printed as text, with its line breaks. Anything else, a ``str`` subclass
    included, is shown as a bare expression would be: its ``repr``, and nothing for ``None``.

    On a styled terminal a text answer is shown under a mark with its Markdown rendered
    (:func:`_answer_block`). ``_`` holds the answer as the agent returned it, so
    ``print(_)`` shows it unrendered.
    """
    # Executive call (user, 2026-11-20): a text answer prints as text, chosen over the
    # `repr` a bare expression gets, which put a prose answer in quotes with `\n` for its line
    # breaks. Implementation choices, not decided by the user: control characters (C0 and C1,
    # line feed and tab aside) are shown as escapes, which `repr` used to do for them, so an
    # answer cannot carry a terminal escape sequence to the screen; and a character the
    # terminal's encoding lacks is shown as an escape too, as `sys.displayhook` does.
    if type(value) is not str:
        sys.displayhook(value)
        if value is not None:
            _ANSWERS.append(repr(value))
        return
    text = _answer_text(value)
    if _styled(sys.stdout):
        text = _answer_block(text)
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(encoding, "backslashreplace").decode(encoding))
    builtins.__dict__["_"] = value
    _ANSWERS.append(value)


def _answer_text(value: str) -> str:
    """A text answer as it may be shown: its control characters as escapes."""
    return _CONTROL_CHARACTER.sub(
        lambda found: found.group().encode("unicode_escape").decode("ascii"),
        value.replace("\r\n", "\n"),
    )


#: C0 and C1 control characters, except line feed and tab.
_CONTROL_CHARACTER = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

#: The answers shown last, newest last, as ``/copy`` copies them: a text answer as the agent
#: returned it, any other by its ``repr``.
_ANSWERS: deque[str] = deque(maxlen=50)


def _styled(stream: TextIO) -> bool:
    """Whether text written to ``stream`` may be styled: it is a terminal other than a dumb
    one, and ``NO_COLOR`` is unset or empty."""
    return (
        _is_terminal(stream) and not os.environ.get("NO_COLOR") and not _dumb_terminal()
    )


def _dumb_terminal() -> bool:
    """Whether the terminal says, by ``TERM=dumb``, that it has neither cursor movement nor
    styles."""
    # Observed: `infocmp dumb` (ncurses 6, macOS) lists `am, cols#80, bel, cr, cud1, ind` and
    # nothing else: no `cup` to place the cursor, no `bold`, no colours.
    # TODO(#1904): the step display does not ask this, and still clears lines and moves up
    # to contract a turn on such a terminal.
    return os.environ.get("TERM") == "dumb"


def _answer_block(text: str, columns: int | None = None) -> str:
    """An agent's text answer as the console shows it on a terminal: under a mark, its
    Markdown rendered (:mod:`jaz._console_markdown`), its other lines indented to the mark's
    text and wrapped to ``columns`` (the terminal's, by default), and a blank line after
    it."""
    if columns is None:
        columns = shutil.get_terminal_size().columns
    room = columns - len(_ANSWER_HANG) - 1
    # An answer may render to no lines at all (one that is only an empty code fence).
    lines = _render_markdown(text.rstrip("\n"), max(room, _ANSWER_MIN_WIDTH)) or [""]
    shown = [f"{_ANSWER_HANG if line else ''}{line}" for line in lines]
    shown[0] = f"{theme.paint('agent', _ANSWER_MARK.rstrip())} {lines[0]}"
    return "\n".join(shown) + "\n"


def _prompt_kind(kind: str) -> str:
    """The kind of text the prompt before a line of ``kind`` is: the agent's before a line
    for the agent, Python's before a line of Python, and beside the point before a
    command."""
    # Executive call (user, 2026-11-25): the prompt of the Python mode is "in teal to match
    # python mode color (along with footer)". That the agent's prompt is the agent's colour
    # was already so; a command's stays the grey of the website's replay of the console
    # (https://github.com/jaz-lang/jaz-website/blob/433b3c011ca5f9d0fb9a50f700e886304322bc02/src/components/ConsoleDemo.astro#L310-L317).
    return kind if kind in ("agent", "python") else "muted"


def _report(message: object) -> None:
    """Print an error the console reports itself (not a traceback) to stderr: in red on a
    styled terminal."""
    text = str(message)
    if _styled(sys.stderr):
        text = theme.paint("error", text)
    print(text, file=sys.stderr)


def _confirm(message: str) -> None:
    """Print that something the user asked the console for was done, after a ``✓``: a
    coloured one on a styled terminal."""
    print(f"{_mark(True) if _styled(sys.stdout) else '✓'} {message}")


def _typed_ahead() -> bool:
    """Whether a line is waiting on the terminal that was entered before it was asked for,
    as the lines of a pasted block after its first are."""
    if not sys.stdin.isatty():
        return False
    try:
        import select

        return bool(select.select([sys.stdin], [], [], _PASTE_WAIT)[0])
    except (ImportError, OSError, ValueError):
        # No `select` on this descriptor ("File objects on Windows are not acceptable, but
        # sockets are", https://docs.python.org/3.14/library/select.html#select.select), or
        # a stdin with no descriptor: a paste is then entered line by line.
        return False


#: How long the plain console waits for the next line of a paste before it takes the line it
#: has for the whole prompt, in seconds.
_PASTE_WAIT = 0.02


def _readline_marks_prompts() -> bool:
    """Whether ``input()`` reads with readline, which takes a styled prompt."""
    return "readline" in sys.modules


class JazConsole(code.InteractiveConsole):
    """A Python console that also runs the conversational sigils.

    Subclasses :class:`code.InteractiveConsole` and overrides :meth:`push` to classify each
    input line. In a script and in a session's Python mode, non-sigil lines are forwarded
    untouched, so there this is a strict superset of the stdlib console; a sigil line runs
    directly, with the same error reporting as Python. Two
    pieces of console-only state implement multi-line prompts:

    - ``_cont``: a ``%``/``<-`` line ending in ``\\`` continues the prompt onto the next
      line;
    - ``_block``: a bare ``%`` on its own line opens a prompt block terminated by a blank
      line.

    Both mirror how the stdlib console already handles continuations, and both buffer the
    typed text first, so a multi-line prompt becomes one turn.

    ``session`` is what the console's prompt turns share: the agent's thread, in which
    each turn continues the one before, and what the agent is to be told of the Python
    that ran in between. A Python statement that runs is noted there with what it printed.

    ``mode`` is the mode of an interactive session: ``"text"``, where a line is a prompt for
    the agent, or ``"python"``, where it is Python. A ``!`` at the start of a line changes
    it, and the rest of the line is read in the mode it changed to. It is ``None`` for a
    script or a one-shot, which have no modes: ``%`` is the prompt's sigil there, and a
    script's line is Python unless it is a sigil line (a one-shot's is a prompt).

    ``save`` saves the session to ``~/.jaz/sessions`` (:mod:`jaz._console_sessions`): its
    prompts, the Python that ran, the agent's steps and its answers. The ``jaz`` command
    saves every session it runs unless ``--no-save`` is given; a console built directly
    saves nothing unless asked.

    ``errored`` tracks whether any line raised (set via the ``showtraceback`` /
    ``showsyntaxerror`` overrides). It exists so the *script* runner can fail fast like
    ``python file.py``; the interactive loop ignores it and stays shell-forgiving.
    """

    # Executive calls (user, 2026-11-25), after beta testers typed a question at `>>>` and
    # got a `SyntaxError`: "let's make text mode the default and use `!` to enter python mode
    # and remove `%`"; the Python mode is sticky ("yes sticky is fine"); and the prompt is `>`
    # in text mode and `>>>` in Python mode ("go with your suggestion"). This reverses the
    # principle the console started from, that there is no mode in which bare text is a
    # prompt.
    #
    # Implementation choices, not decided by the user:
    #
    # - A script and a one-shot keep the grammar they had, `%` included. A script has no
    #   mode to be in, most of its lines are Python, and every `.jaz` file written so far
    #   marks its prompts with `%`.
    # - `!` changes the mode in both directions, and what follows it on the line is read in
    #   the new mode, so that the plain console and the full-screen view, which changes the
    #   mode as `!` is typed on an empty line, read the same line the same way. Claude
    #   Code's `!` mode is left with "Escape, Backspace, or Ctrl+U on an empty prompt"
    #   (https://code.claude.com/docs/en/interactive-mode#shell-mode-with-prefix), which
    #   the full-screen view takes too, all three; the plain console reads whole lines and
    #   has only `!`.
    # - `?expr`, `/command` and `name <- prompt` are read in both modes.

    def __init__(
        self,
        locals: dict[str, Any] | None = None,
        filename: str = "<stdin>",
        *,
        mode: str | None = None,
        save: bool = False,
    ) -> None:
        # filename defaults to "<stdin>", overriding InteractiveConsole's own "<console>", so
        # every error this console prints — genuine SyntaxError, runtime traceback, and the
        # synthesized brace diagnostic below — names the source exactly as the real `python`
        # REPL does (which uses "<stdin>" for both interactive and piped input). The banner
        # sells this as "a real Python REPL", so anything a plain REPL shows should show up
        # identically; "<console>" was a `code` module divergence, not the REPL convention.
        # (#713 review.) A `.jaz` *file* passes its path instead, so its tracebacks name the
        # file the way `python file.py` does rather than "<stdin>" (see _run_file).
        #
        # Known limitation: line numbers stay *statement*-relative (each pushed statement
        # compiles as line 1), so a file traceback names the right file but not the right line
        # — the line-by-line preprocessor collapses a multi-line prompt/block into one
        # compiled expression, so a file-absolute offset isn't recoverable here. Pre-existing
        # (the "<stdin>" path already showed line 1); the filename is the recoverable half.
        super().__init__(locals=locals, filename=filename)
        log = None
        if save:
            # A session's mode is set for an interactive one only, and `-c` names its source
            # "<string>" (`_run_oneshot`).
            if mode is not None:
                log = _console_sessions.SessionLog("interactive")
            elif filename == "<string>":
                log = _console_sessions.SessionLog("command")
            else:
                log = _console_sessions.SessionLog("script", filename)
        self.session = _Session(self.locals, log, interactive=mode is not None)
        self.mode = mode
        # The Python statement being run, as it was typed (`runsource`).
        self._source: str | None = None
        # The line being run as Python, while it is one a hint may be due for
        # (`showsyntaxerror`).
        self._python_line: str | None = None
        self._chat = _bind_chat(self.session)
        # (target, return_type, accumulated_text) while continuing a `\`-terminated prompt.
        self._cont: tuple[str | None, str | None, str] | None = None
        # Accumulated lines while inside a bare-`%` prompt block (None = not in a block).
        self._block: list[str] | None = None
        # Set True by showtraceback/showsyntaxerror when a line errors. Read ONLY by the
        # script runner (:func:`_run_script_source`) to fail fast + exit nonzero like
        # `python file.py`. The interactive loop (`.interact()`) never reads it, so a bad
        # line there just prints and the session continues — matching the stdlib `>>>` shell.
        self.errored = False

    # ``code.InteractiveInterpreter`` funnels *both* error kinds through these two hooks:
    # syntax errors via ``showsyntaxerror``, runtime exceptions via ``showtraceback`` (a
    # sigil line's failure is routed through the same two). Recording the error in one
    # place — rather than trying to read a status out of ``push`` (which returns "need more
    # input", not "errored") — is what lets the script runner detect a failed line.
    def showtraceback(self, *args: Any, **kwargs: Any) -> None:
        self.errored = True
        super().showtraceback(*args, **kwargs)

    def showsyntaxerror(self, *args: Any, **kwargs: Any) -> None:
        self.errored = True
        super().showsyntaxerror(*args, **kwargs)
        # A question typed in the Python mode: say what the line was taken for.
        line, self._python_line = self._python_line, None
        if self.mode == "python" and line is not None and _reads_as_prose(line):
            self.write(f"{_PYTHON_MODE_HINT}\n")

    def runsource(self, source: str, *args: Any, **kwargs: Any) -> bool:
        # Kept for `runcode`, which is handed the compiled statement and not its text.
        self._source = source
        try:
            return super().runsource(source, *args, **kwargs)
        finally:
            self._source = None

    def runcode(self, code: Any) -> None:
        source = self._source
        if source is None:
            self._guarded(exec, code, self.locals)
            return
        # The statement and what it wrote are noted for the agent's next turn: its
        # output, the value it echoed and its traceback, which all go through these two
        # streams (observed: found by running each in this console on CPython 3.14.7;
        # pinned by
        # `test_the_python_the_user_ran_reaches_the_agent_labelled_with_what_it_printed`).
        # What a child process writes does not, and is not noted. So for the length of the
        # statement `sys.stdout` and `sys.stderr` are stand-ins that pass everything on to
        # the session's own.
        printed = io.StringIO()
        out, err = sys.stdout, sys.stderr
        tee_out, tee_err = _Tee(out, printed), _Tee(err, printed)
        sys.stdout, sys.stderr = cast("TextIO", tee_out), cast("TextIO", tee_err)
        try:
            self._guarded(exec, code, self.locals)
        finally:
            # Put back only where this still stands: the statement may have set a stream
            # of its own, which is then the session's.
            if sys.stdout is tee_out:
                sys.stdout = out
            if sys.stderr is tee_err:
                sys.stderr = err
            tee_out.stop_copying()
            tee_err.stop_copying()
            self.session.note_python(source, printed.getvalue())
            self.session.record("python", source=source, output=printed.getvalue())

    @property
    def continues(self) -> str | None:
        """What the next line continues: ``"agent"`` for a prompt left open (a bare ``%``
        block, or a line that ended in ``\\``), ``"python"`` for a Python statement, and
        ``None`` when it starts a line of its own."""
        if self.buffer:
            return "python"
        if self._block is not None or self._cont is not None:
            return "agent"
        return None

    def prompt_for(self, prompt: str) -> str:
        """The prompt of the next line, given the one the read loop would show (``sys.ps1``
        or ``sys.ps2``): the mode's own, where the line starts one in an interactive
        session."""
        if self.mode is None or self.continues is not None:
            return prompt
        return _MODE_PROMPTS[self.mode]

    def raw_input(self, prompt: str = "") -> str:
        """Read a line at ``prompt``, or at the mode's prompt in an interactive session. On
        a styled terminal what is typed is bold, so that the user's lines stand out from
        what the session prints, and a line for the agent is in the agent's colour, as its
        prompt is."""
        fresh = self.continues is None
        line = self._read_line(self.prompt_for(prompt))
        # A block pasted where a line is a prompt is one prompt. Its other lines are already
        # typed, and without this each would be entered as a prompt of its own: a turn, and
        # an LLM call, per pasted line. A paste read as one line with its line breaks in it
        # is one prompt already (`_parse_sigil`). Observed on a pty with the `pyte` 0.8.3
        # terminal emulator on the other end (libedit, CPython 3.14.7 as uv installs it,
        # macOS 15.6): three pasted lines, the last with no line break, were read as one
        # prompt of two lines, and the third was left typed at the next prompt.
        #
        # Whatever the first line starts with, short of the `!` that makes the rest Python:
        # several lines in text mode are one prompt (`_parse_sigil`).
        if fresh and self.mode == "text" and not line.lstrip().startswith("!"):
            # `sys.ps2` is set by the read loop (`interact`), which is where a session
            # reads its lines from.
            more = getattr(sys, "ps2", "... ")
            while _typed_ahead():
                line = f"{line}\n{self._read_line(more, 'agent')}"
        return line

    def _read_line(self, prompt: str, continues: str | None = None) -> str:
        """Read one line at ``prompt``, styled on a terminal that takes styles."""
        if not (
            _styled(sys.stdout) and sys.stdin.isatty() and _readline_marks_prompts()
        ):
            return super().raw_input(prompt)
        # `\001`/`\002` enclose what takes no room on the line, so that readline counts the
        # prompt's width as the terminal shows it
        # (https://tiswww.case.edu/php/chet/readline/readline.html#index-rl_005fexpand_005fprompt).
        # The style of what is typed is left on at the end of the prompt, and put out when
        # the line is read. Observed on a pty with the `pyte` 0.8.2 terminal emulator on the
        # other end, macOS: with GNU readline (CPython 3.14.3) and with libedit (CPython
        # 3.14.7 as uv installs it), what is typed is bold through a wrap, a recalled line
        # and an edit at its start, and what is printed next is not. libedit writes both of
        # the prompt's styles before its text, so there the prompt is bold and not coloured.
        #
        # What is typed is not coloured part by part, as the full-screen view colours it:
        # only a line known to be the agent's before it is typed has a colour. Inferred:
        # Python's `readline` module documents no way to style the line it is editing
        # (https://docs.python.org/3.14/library/readline.html). Nor is the line written
        # again in its colours once entered, which was tried: that clears the row it is
        # on, and the row may hold output the console cannot know of (`print(x, end="")`,
        # a child process's), which was erased with it.
        #
        # In the text mode every line is taken for the agent's before it is typed, a command
        # and a line that starts with `!` included.
        kind = (
            continues
            or self.continues
            or {"text": "agent", "python": "python"}.get(self.mode or "")
        )
        typed = theme.sgr("agent", bold=True) if kind == "agent" else _SGR_BOLD
        try:
            return input(
                f"\001{theme.sgr(_prompt_kind(kind) if kind else 'muted')}\002"
                f"{prompt}\001{_SGR_RESET}{typed}\002"
            )
        finally:
            sys.stdout.write(_SGR_RESET)
            sys.stdout.flush()

    def _guarded(self, action: Any, *args: Any, **kwargs: Any) -> Any:
        """Return ``action(*args, **kwargs)``, or report its failure and return ``_FAILED``.

        Shared by Python lines (:meth:`runcode`) and each step of a sigil line. ``action`` is
        called directly, not through a wrapper, because ``showtraceback`` drops the first
        frame as the console's own: this method's. So a sigil's ``eval`` of the user's own
        expression is the action itself, and its traceback starts at what they typed.
        """
        # Reimplements the (tiny) stdlib runcode — exec + SystemExit passthrough +
        # showtraceback — instead of delegating, for two console-UX reasons:
        #
        # 1. The `finally` is the guaranteed end-of-turn signal for the live progress
        #    display: a Ctrl-C (or LLM error) aborts a running invoke with NO hook exit
        #    event, which would otherwise orphan a spinner thread that keeps overdrawing
        #    the prompt — the "I can't quit this" symptom. See _finish_progress_turns.
        # 2. KeyboardInterrupt gets its own branch: it is a *user action*, not a bug, but
        #    the stdlib path runs it through showtraceback — and an interrupted invoke's
        #    stack is ~50 frames of jaz/tenacity/httpx internals, so Ctrl-C printed a
        #    wall of traceback (observed live). We stop the spinner FIRST (so no frame
        #    interleaves with the message, and the ^C echo on the spinner line is wiped
        #    by its line-clear), then print one line. `errored` is still set so a `.jaz`
        #    script Ctrl-C'd mid-turn fails fast like any other error.
        try:
            return action(*args, **kwargs)
        except SystemExit:
            raise
        except KeyboardInterrupt:
            _finish_progress_turns()
            self.errored = True
            _report("\nKeyboardInterrupt — turn aborted.")
        except BaseException as exc:  # noqa: BLE001 - mirrors the stdlib's bare `except:`
            # An error that is the user's to act on and fully explained by its message is
            # printed without a traceback: a slash command that could not do what was asked,
            # a prompt whose interpolations cannot be bound (see `_PromptInputError`), and a
            # line (a turn, or Python that calls `jaz.invoke`) that failed on LLM setup. The
            # startup probe fails open (see _llm_setup_gap), so the last is the expected way
            # a bad key or model id is discovered, and its traceback is ~100 lines of
            # provider and retry internals (observed live).
            #
            # An exception the agent raised as its answer keeps its traceback: nothing on it
            # tells it from a failure inside jaz (#1906).
            if isinstance(exc, (_CommandError, _PromptInputError)):
                message = str(exc)
            elif (
                hint := _llm_setup_hint(exc, prompt_turn=action is self._chat)
            ) is not None:
                error = "".join(traceback.format_exception_only(exc)).rstrip("\n")
                message = f"{error}\n{hint}" if hint else error
                # Where the interpreter leaves an error it printed a traceback for
                # (https://docs.python.org/3.14/library/sys.html#sys.last_exc), so this one's
                # is a `traceback.print_last()` away.
                sys.last_exc = exc
            else:
                self.showtraceback()
                return _FAILED
            self.errored = True
            _report(message)
        finally:
            _finish_progress_turns()
        return _FAILED

    # Executive call (user, 2026-10-30): sigil lines run directly instead of being rewritten
    # into Python source that calls `__jaz_chat__`/`__jaz_command__`/`jprint`/`ReturnType`,
    # because the rewrite was the only reason those names had to be bound in the user's
    # namespace. A sigil line is always a whole top-level statement (`push` forwards a Python
    # continuation line untouched), so nothing needed the rewrite's composability with
    # Python. Only the user's own expressions are compiled: the prompt's t-string, a `: T`
    # annotation and a `?` expression, each evaluated in the namespace.

    def _compile(self, source: str) -> Any:
        """Compile one expression the user typed, or report its ``SyntaxError`` and return
        ``None``."""
        try:
            return compile(source, self.filename, "eval")
        except SyntaxError:
            self.showsyntaxerror(self.filename)
            return None

    def _run_prompt(self, text: str, target: str | None, rtype: str | None) -> bool:
        """Run one prompt turn, and then, as a prompt of its own, whatever the user said
        during it after the agent's last step. Returns ``False`` (no more input needed), as
        ``push`` does."""
        self._prompt_turn(text, target, rtype)
        # Said as a message and not typed as a prompt, so its braces are text.
        while said := self.session.take_unheard():
            literal = "\n".join(said).replace("{", "{{").replace("}", "}}")
            self._prompt_turn(literal, None, None)
        return False

    def _prompt_turn(self, text: str, target: str | None, rtype: str | None) -> bool:
        """Run one prompt turn — but if its braces would make the t-string a ``SyntaxError``,
        report that as a clean ``SyntaxError`` instead of the raw one. Centralized so every
        prompt path (bare-``%`` block, ``\\`` continuation, single line, ``flush``) gets the
        same diagnostic."""
        # Centralized so every prompt path gets #547's diagnostic rather than the raw error.
        fault = _tstring_brace_error(text)
        if fault is not None:
            self._report_brace_syntaxerror(*fault, text)
            return False
        task_code = self._compile(_as_tstring_literal(text))
        if task_code is None:
            return False
        type_code = None if rtype is None else self._compile(rtype)
        if rtype is not None and type_code is None:
            return False
        # No annotation sets no return type at all: `ReturnType(None)` would force a `None`
        # result, so `% what is 2+2` would print nothing. A `: T` is a leading ReturnType so
        # `jaz.invoke`'s typed overload infers `T` (#568).
        hooks: tuple[Any, ...] = ()
        if type_code is not None:
            return_type = self._guarded(eval, type_code, self.locals)
            if return_type is _FAILED:
                return False
            hook = self._guarded(ReturnType, return_type)
            if hook is _FAILED:
                return False
            hooks = (hook,)
        task = self._guarded(eval, task_code, self.locals)
        if task is _FAILED:
            return False
        result = self._guarded(self._chat, *hooks, task=task, _target=target)
        if result is _FAILED:
            return False
        if target is None:
            self._guarded(self._show_answer, result)
        else:
            self.locals[target] = result
        return False

    def _show_answer(self, value: object) -> None:
        """Show a prompt turn's result (:func:`_show_answer`)."""
        _show_answer(value)

    def _run_sigil(
        self, kind: str, target: str | None, rtype: str | None, text: str
    ) -> None:
        """Run one complete, non-empty sigil line (see :func:`_parse_sigil`)."""
        if kind == "inspect":
            expr = self._compile(text)
            if (
                expr is not None
                and (value := self._guarded(eval, expr, self.locals)) is not _FAILED
            ):
                self._guarded(jprint, value)
        elif kind == "command":
            prompt = self._command_prompt(text)
            if prompt is None:
                self._guarded(_run_command, text, self.session)
            else:
                # The skill's or command's text is the prompt, so its braces are text.
                self._run_prompt(
                    prompt.replace("{", "{{").replace("}", "}}"), None, None
                )
        else:
            self._run_prompt(text, target, rtype)

    def _command_prompt(self, text: str) -> str | None:
        """The prompt the command line ``text`` (the line after its ``/``) runs when it names
        a skill or command of the user's, or ``None`` when it does not, the console's own
        commands included."""
        name, _, arguments = text.partition(" ")
        lowered = name.lower()
        if not name or lowered in _COMMANDS or lowered in _SESSION_COMMANDS:
            return None
        return self.session.context.invocation(name, arguments)

    def _report_brace_syntaxerror(self, message: str, index: int, text: str) -> None:
        """Render a lone/empty brace as a normal REPL ``SyntaxError``, then the recovery
        guidance — a friendly diagnostic that is itself a
        SyntaxError rather than a bespoke ``jaz console:`` line.

        Routed through :meth:`showsyntaxerror` (not a hand-built string) so it renders exactly
        like any other REPL syntax error — a ``File "…"`` header naming ``self.filename``
        (``<stdin>`` for stdin/interactive, the script path for a ``.jaz`` file), source line,
        caret — under the same filename a genuine error would use, and so the override sets
        ``errored``, letting a ``.jaz`` script fail fast like ``python file.py`` does on a real
        ``SyntaxError``. ``index`` is an offset into the whole (possibly multi-line) prompt, so
        resolve it to a 1-based line/column for the caret."""
        # #547 added the friendly diagnostic; the #713 review reshaped it to *be* the guidance rather
        # than to annotate a traceback.
        line_start = text.rfind("\n", 0, index) + 1
        line_end = text.find("\n", index)
        line_end = len(text) if line_end == -1 else line_end
        lineno = text.count("\n", 0, index) + 1
        col = index - line_start + 1
        # showsyntaxerror reads sys.exc_info(), so raise-then-catch to give it a live
        # exception; pass self.filename so it matches every other error this console prints.
        try:
            raise SyntaxError(
                message, (self.filename, lineno, col, text[line_start:line_end])
            )
        except SyntaxError:
            self.showsyntaxerror(self.filename)
        self.write(_BRACE_RECOVERY + "\n")

    def push(self, line: str, *args: Any, **kwargs: Any) -> bool:  # type: ignore[override]
        # If the stdlib console is mid multi-line *Python* statement (e.g. inside a `def`),
        # never re-interpret its continuation lines as sugar — forward them untouched.
        if self.buffer:
            return super().push(line, *args, **kwargs)

        # Inside a bare-`%` block: a blank line closes it and runs the assembled prompt.
        if self._block is not None:
            if line.strip() == "":
                text = "\n".join(self._block)
                self._block = None
                return self._run_prompt(text, None, None)
            self._block.append(line)
            return True

        # Continuing a `\`-terminated prompt line.
        if self._cont is not None:
            target, rtype, text = self._cont
            if line.endswith("\\"):
                self._cont = (target, rtype, text + "\n" + line[:-1])
                return True
            self._cont = None
            full = text + "\n" + line
            return self._run_prompt(full, target, rtype)

        # A `!` at the start of a session's line changes the mode, and the rest of the line
        # is read in the new one.
        if self.mode is not None and (rest := line.lstrip()).startswith("!"):
            self.mode = _other_mode(self.mode)
            line = rest[1:].lstrip()
            if not line:
                return False

        # What ends a Python session, typed where it would be a prompt for the agent.
        if self.mode == "text" and line.strip() in _EXIT_WORDS:
            raise SystemExit(0)

        # A capture entered before its prompt is typed asks nothing. In text mode it would
        # otherwise be a prompt of its own, and a turn.
        if self.mode is not None and _CAPTURE_START.fullmatch(line.rstrip()):
            print(_empty_body_hint("capture"), file=sys.stderr)
            return False

        # Classify the line with the shared single-line rules; `push` only adds the
        # continuation/block state on top (the classification itself lives in `_parse_sigil`).
        parsed = _parse_sigil(line, self.mode)
        if parsed is None:
            # plain Python
            self._python_line = line
            try:
                return super().push(line, *args, **kwargs)
            finally:
                self._python_line = None

        kind, target, rtype, text = parsed

        # `?expr` — no continuation, no t-string.
        if kind == "inspect":
            # A lone `?` (empty body) would be a SyntaxError on an empty expression; print a
            # hint and treat it as a no-op. (Unlike `%`, `?` has no
            # multi-line-block form, so an empty inspect is unambiguously a typo.)
            if not text:
                print(_empty_body_hint(kind), file=sys.stderr)
                return False
            self._run_sigil(kind, target, rtype, text)
            return False

        # `/command` — like `?`, no continuation/block form, and a lone `/` is a typo.
        if kind == "command":
            if not text:
                print(_empty_body_hint(kind), file=sys.stderr)
                return False
            self._run_sigil(kind, target, rtype, text)
            return False

        # Bare `%` alone (no capture target, empty body) opens a multi-line prompt block. In a
        # session's text mode it is an empty line, which asks nothing.
        if target is None and text == "":
            if self.mode is not None:
                return False
            self._block = []
            return True

        # A trailing `\` starts a continuation (applies to both `%` and `<-` capture forms).
        if text.endswith("\\"):
            self._cont = (target, rtype, text[:-1])
            return True

        return self._run_prompt(text, target, rtype)

    def flush(self) -> bool:
        """Finalize a prompt left buffered at end-of-input; return ``False`` if none.

        Called for finite *script* input — a ``.jaz`` file and piped stdin, both via
        :func:`_run_script_source` — *not* the interactive loop (which gets its closing
        newline from the user) nor ``-c``/one-shot (:func:`_run_oneshot` runs one complete line,
        so it has nothing to flush). A file can end mid ``\\``-continuation or inside an
        unclosed bare-``%`` block with no trailing blank line to close it — interactively the user supplies that
        closing newline, but a file does not, so without an explicit flush the last prompt
        would be silently dropped (no output, no error).

        Limitation: ``flush()`` only finalizes the *sigil* buffers (``_block``/``_cont``). A
        script that ends mid plain-*Python* statement (an open ``def``/paren) still drops
        that trailing statement — that buffer belongs to the stdlib console, and leaving it
        mirrors :meth:`code.InteractiveConsole.interact`, which discards it the same way.
        """
        if self._block is not None:
            text = "\n".join(self._block)
            self._block = None
            return self._run_prompt(text, None, None)
        if self._cont is not None:
            target, rtype, text = self._cont
            self._cont = None
            return self._run_prompt(text, target, rtype)
        return False


# ---------------------------------------------------------------------------
# CLI / entry point
# ---------------------------------------------------------------------------
#: Console history lives beside the settings and credentials files, in ``~/.jaz/``.
_HISTORY_FILENAME = "history"

# The pre-``~/.jaz/`` location ``~/.jaz_repl_history`` is intentionally NOT migrated:
# on first run after upgrading, history simply starts empty and the old dotfile is left
# untouched next to the new directory. We deliberately don't rename-on-first-use (a silent
# write to $HOME, and it would need a rule for when both files exist) or read the old path
# as a permanent fallback (dead code that lives forever). The one-time loss of shell
# history is cheap enough to accept; this comment stands in for a banner/release note so
# the loss is documented rather than silent.


def _history_file() -> str:
    """Path of the readline history file, creating ``~/.jaz`` if needed."""
    # Resolved per call, not as a module constant, because `config_dir()` reads
    # JAZ_CONFIG_DIR at call time — a constant computed at import would freeze whatever the
    # environment looked like when `jaz._console` was first imported, which in the test suite
    # is before any fixture has redirected it.
    return str(ensure_config_dir() / _HISTORY_FILENAME)


#: Where to send a user whose provider tag matched nothing close enough to suggest. Naming the
#: canonical list beats printing an arbitrary slice of ~150 tags into a terminal.
_PROVIDER_LIST_URL = "https://docs.litellm.ai/docs/providers"


def _known_providers(litellm: Any) -> set[str]:
    """The provider tags a credential may be stored under: exactly LiteLLM's provider set.

    Read by :func:`_check_provider`, which rejects a typo'd tag before ``/login`` prompts
    for a key.
    """
    # No `getattr` defaults on either lookup. A default here would not be defensive, it would be
    # a silent re-run of the bug this guard was just fixed for: if LiteLLM renames `provider_list`
    # or stops using an enum, falling back to `()` would reject every real provider with nothing
    # to say why. Better to fail loudly at the one call site.
    #
    # `models_by_provider` is unioned in because it is not a subset: it carries five legacy tags
    # (`aleph_alpha`, `anyscale`, `azure_anthropic`, `llamagate`, `palm`) that `provider_list`
    # dropped. The set is meant to be everything LiteLLM will route, so a superset is the safe
    # direction — a tag we accept but LiteLLM never asks for is an unread file entry, whereas one
    # we reject is a user blocked from storing a key that would have worked.
    #
    # Elements are unwrapped with an explicit `isinstance` rather than `getattr(p, "value", p)`
    # because LiteLLM's own type for `provider_list` is `list[str] | list[LlmProviders]` — both
    # shapes are declared, so this handles a real union instead of papering over a surprise. A
    # `getattr` default would additionally turn any *third* shape into its repr, seeding the set
    # with garbage tags that then reject the real ones.
    return {p.value if isinstance(p, Enum) else p for p in litellm.provider_list} | set(
        litellm.models_by_provider
    )


# ---------------------------------------------------------------------------
# LLM setup: readiness probe, menus, the first-run setup
# ---------------------------------------------------------------------------
# The console's whole surface — `%`, `<-` — is LLM calls, and jaz ships with NO model and NO
# key configured (config.py's "no silent default"). So a fresh user's first turn used to be a
# raw AuthenticationError/ValueError traceback. Everything in this section is therefore
# DETERMINISTIC code, not an agent: it must work precisely when no agent can run.

# The /login and /model menus: the most common providers, and per provider the current
# flagship models, best-first (the user asked for multiple choice over free text — a fresh
# user should not need to know LiteLLM's exact route spellings). Every menu also offers
# "other" plus direct typing, so nothing is *only* reachable via the curated lists. LiteLLM
# ids are provider-prefixed routes; Copilot is a separate backend with bare model ids.
#
# KNOWN LIMITATION — the LiteLLM model list is static and drifts as providers ship new models
# (deferred by user decision, 2026-08-19). It is a menu, not a gate: a model newer than
# this list is reachable via "other"/direct typing with no jaz change, and a retired
# entry fails on the first turn that uses it. #1245 tracks the fix — build the menu from
# the provider's live GET /models once a key is stored, curated list as fallback.
#: The provider-menu entry that selects the Copilot *backend* rather than a LiteLLM route.
#: Two words, so it can never collide with a LiteLLM provider tag typed at the "other" prompt.
_COPILOT_CHOICE = "github copilot"
_PROVIDER_MENU: tuple[str, ...] = ("openai", "anthropic", "gemini", _COPILOT_CHOICE)
_MODEL_MENU: dict[str, tuple[str, ...]] = {
    # Updated at the user's request, 2026-11-20, to each provider's current models. The ids
    # and what each is for are as the providers' own model pages gave them that day (none
    # of the pages is versioned):
    # - https://developers.openai.com/api/docs/models: `gpt-6.2-sol` is "our go-to model for
    #   everyday work", `gpt-6.2-astra` "our most capable model", `gpt-6-luna` "our most
    #   efficient model".
    # - https://platform.claude.com/docs/en/about-claude/models/overview: "start with Claude
    #   Opus 5.5 for most workloads"; Fable 5.2 is "for demanding reasoning and long-horizon
    #   agentic work".
    # - https://aistudio.google.com/docs/models: "For any new projects, use our latest models:
    #   Gemini 4 Hydrogen or 3.5 Flash-Lite"; `gemini-4-carbon` is "our strongest reasoning
    #   model", and the 2.5 models this menu had are rerouted from 2026-12-01.
    # Implementation choice, not decided by the user: the model its provider says to start
    # with comes first, since the head of the list is what Enter picks on a first run; then
    # the most capable, then the cheaper ones. It was `gpt-5-mini` first for OpenAI, as the
    # repo's cheap default for eval configs (CLAUDE.md), which is left as it is.
    "openai": (
        "openai/gpt-6.2-sol",
        "openai/gpt-6.2-astra",
        "openai/gpt-6.1-terra",
        "openai/gpt-6-luna",
    ),
    "anthropic": (
        "anthropic/claude-opus-5-5",
        "anthropic/claude-fable-5-2",
        "anthropic/claude-sonnet-5-5",
        "anthropic/claude-haiku-5-5",
    ),
    "gemini": (
        "gemini/gemini-4-hydrogen",
        "gemini/gemini-4-carbon",
        "gemini/gemini-3.8-flash",
        "gemini/gemini-3.5-flash-lite",
    ),
}

# Copilot is on the /login menu because it is the one backend a user can already be
# authenticated for without holding any API key: the SDK reuses a signed-in `gh`/`copilot`
# CLI and bills GitHub AI credits. Without an entry a user with no API key would meet a key
# prompt for a key they do not have. It is deliberately NOT an API-key provider: there is no
# key to store and its model ids are bare rather than LiteLLM routes, which is why /login
# only checks the sign-in for it and /model lists its ids as `copilot:<id>`.

#: Copilot ids jaz leads the model menu with when the account has them — cheap-and-capable
#: first, mirroring `_MODEL_MENU` — and the fallback menu for listing failures other than
#: missing authentication or SDK. Kept to two ids so it stays a lead-in, not a second curated
#: menu to maintain.
_COPILOT_PREFERRED_MODELS: tuple[str, ...] = ("gpt-5-mini", "claude-sonnet-5")

#: How many live ids the Copilot model menu shows before "other" (the account list runs to
#: ~25 and a menu that long stops being a menu; anything omitted is still typeable).
_COPILOT_MENU_LIMIT = 8


def _stored_key(provider: str) -> str | None:
    """`resolve_credential`, but a malformed store reads as "no key" instead of raising.

    Probe-only softening: the probes and menus run at startup, where a ValueError would be a
    traceback before the banner. The malformed file still fails loudly — with its full
    path-naming message — on the first real completion (see LiteLLM._stored_api_key).
    """
    try:
        return resolve_credential(provider)
    except ValueError:
        return None


def _llm_setup_gap() -> bool:
    """``True`` when the session has no LLM configured at all — the one gap worth a setup.

    Presence only, never a request: a configured backend is assumed ready, and the first real
    turn is the validation. If that turn fails on setup (a missing or revoked key, a wrong
    model id), the console appends a pointer at ``/login`` or ``/model`` to the provider's
    own error (see :func:`_llm_setup_hint`).
    """
    # EXECUTIVE CALL (user, 2026-08-19, then 2026-09-17): import-free and fail-open. The
    # first version fell back to litellm's ~2 s import for the cases it could not classify;
    # the second parsed a provider off the model id and looked for that provider's key, which
    # was litellm-specific knowledge and duplicated what the first turn's error already says
    # better. "Is there an LLM at all" is the only question a setup should pre-empt: a fresh
    # install has none, and everything else is a validity question that only a live call
    # answers.
    # Asked of the authored settings, not of `jaz.get_config()`: this runs before anything is
    # configured, which is exactly when there is no config to get — a complete one cannot be
    # built without an LLM, so the ambient reader refuses instead of reporting the gap.
    return "llm" not in _authored_settings()


def _persist_default_model(model: str, backend: str) -> str | None:
    """Write ``llm.model``/``llm.backend`` into ``~/.jaz/settings.json``, preserving
    everything else.

    Returns ``None`` on success, else a short "not saved ..." note. Reports rather than
    raises: the session switch has already taken effect when this runs, and failing the
    whole operation over a read-only HOME would revoke a switch that worked.
    """
    # Persist the backend alongside its model: settings.json may name a different backend, and
    # writing only the id would pair the model with the wrong backend next session.
    #
    # KNOWN LIMITATION — query params already in the group (temperature, base_url, ...)
    # survive this partial write but were dropped from the session's component (wholesale
    # replacement — see `_model`), so a stale one (e.g. a temperature a reasoning model
    # rejects) works this session yet fails the next session's first turn. Left as-is by
    # decision: dropping them would make /model silently erase unrelated llm settings,
    # and there is no principled rule for which are the model's vs the backend's. The backend
    # tag is reconciled because it is unambiguous and the dangerous case; the defaults are
    # documented rather than half-solved.
    path = settings_path()
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw) if raw.strip() else {}
    except FileNotFoundError:
        data = {}
    except (OSError, json.JSONDecodeError) as exc:
        # Not touched when unreadable/malformed: overwriting a file the user hand-edited
        # (and that main() would have failed fast on) with a minimal one would silently
        # discard their other settings.
        return f"not saved to {path}: {exc}"
    if not isinstance(data, dict):
        return f"not saved to {path}: the file does not hold a JSON object"
    group = data.get("llm")
    group = dict(group) if isinstance(group, Mapping) else {}
    group["model"] = model
    group["backend"] = backend
    data["llm"] = group
    try:
        ensure_config_dir()
        path.write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except OSError as exc:
        return f"not saved to {path}: {exc}"
    return None


# What LiteLLM says of a model id it can match to no provider (`/model gpt5`, with no
# `<provider>/`). Read in the source of litellm 1.99.0 and 1.110.2,
# `litellm_core_utils/get_llm_provider_logic.py`; `LiteLLM` raises it as a `BadRequestError`
# (observed live on 1.110.2). A LiteLLM that words it differently loses the hint, not the
# error.
_NO_PROVIDER_FOR_MODEL = "LLM Provider NOT provided"


def _llm_setup_hint(exc: BaseException, *, prompt_turn: bool = False) -> str | None:
    """What to print under a line's error in place of its traceback when the LLM is what
    failed: a one-line pointer at the fix for an unconfigured or unauthenticated LLM or a
    wrong model id, an empty string for an error with no pointer to add, or ``None`` for an
    error that keeps its traceback. A ``prompt_turn`` (a ``%`` or ``<-`` line) keeps it for no
    LLM error."""
    # This is the other half of the fail-open startup probe (see _llm_setup_gap): the
    # console skips validation at launch, so the first real turn IS the validation, and a
    # turn that fails on setup must end with a pointer at the fix rather than a bare
    # provider traceback. /login and /model check nothing live (see the executive calls above
    # `_COMMAND_LIST`), so a wrong key or model id is first discovered here. The chain is
    # walked because the console rarely sees these errors naked — an invoke wraps and
    # re-raises, so the AuthenticationError is usually a __cause__/__context__ ancestor of what
    # the console catches. Matching the
    # "No LLM is configured" ValueError by message is deliberate: building a `Config` without
    # an LLM raises a plain ValueError, and matching any broader shape would stamp this hint
    # onto unrelated user errors.
    seen: set[int] = set()
    node: BaseException | None = exc
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        if isinstance(node, AuthenticationError):
            # `LiteLLM` ends its own message with the pointer (which provider to /login to,
            # or which exported or configured key was the one rejected), and a second,
            # vaguer one beside it read as two contradictory instructions (observed live).
            if CONSOLE_POINTER in str(node):
                return ""
            return (
                "Hint: the provider rejected this session's credentials — run /login to "
                "store a working key."
            )
        if isinstance(node, NotFoundError) and not _is_wrong_address(node):
            return "Hint: the model was not found — run /model to pick another."
        if isinstance(node, BadRequestError) and _NO_PROVIDER_FOR_MODEL in str(node):
            return (
                "Hint: LiteLLM could not tell which provider the model id belongs to (a "
                "route is <provider>/<model>) — run /model to pick another."
            )
        if isinstance(node, ValueError) and "No LLM is configured" in str(node):
            return "Hint: no model is configured — run /login, then /model."
        node = node.__cause__ or node.__context__
    # Any other error the LLM call raised (a rate limit, an outage, a rejected request), when
    # it is a prompt turn's own: the message is the provider's account of it, and every frame
    # under it is jaz's, the retry loop's or the provider SDK's. A Python line keeps the
    # traceback, which is where its own functions' frames are, and in a script the only place
    # that says which call failed (found in review).
    return "" if prompt_turn and isinstance(exc, LLMError) else None


def _is_wrong_address(error: NotFoundError) -> bool:
    """Whether a 404-class error says the address is wrong rather than the model id.

    A redirect the backend did not follow (or one that never ended) is the address being
    wrong, as the error's own text says; and SGLang's ``/generate`` takes no model id, so its
    404 can only be a wrong path. Either way a "pick another model" hint would mislead.
    """
    # A loop has no status, so it is known by the text `LiteLLM` puts on it.
    status = error.status_code
    redirected = status is not None and 300 <= status <= 399
    if redirected or REDIRECT_LOOP_HINT in str(error):
        return True
    return isinstance(_authored_settings().get("llm"), SGLangLLM)


def _menu_capable() -> bool:
    """Whether the terminal can host the arrow-key selector (else: numbered fallback).

    Requires real ttys on both ends (the selector draws with ANSI rewinds and reads raw
    keys) plus a working ``termios`` — absent on Windows, and ``tcgetattr`` also rejects
    the pseudo-stdin of a test runner whose ``isatty`` has been monkeypatched true. Any
    failure means "use the numbered menu", never an error: the selector is progressive
    enhancement, not a requirement.
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        import termios

        termios.tcgetattr(sys.stdin.fileno())
        return True
    except Exception:
        return False


def _read_key() -> str:
    """One keypress from the raw tty: ``"up"``/``"down"``/``"enter"``/``"esc"``/``"eof"``,
    or the literal character typed. POSIX-only; callers gate on :func:`_menu_capable`."""
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        # cbreak, not raw: keeps ISIG, so Ctrl-C still raises KeyboardInterrupt out of
        # os.read — which is exactly the menus' "cancel" path — and the finally
        # restores the terminal on that unwind.
        tty.setcbreak(fd)
        first = os.read(fd, 1)
        if not first or first == b"\x04":  # closed stdin / Ctrl-D
            return "eof"
        if first == b"\x1b":
            # Arrow keys arrive as ESC [ A/B with all three bytes already buffered; a
            # bare Esc press has nothing pending. The 50 ms select is what tells them
            # apart without blocking on the lone-Esc case.
            if select.select([fd], [], [], 0.05)[0]:
                sequence = os.read(fd, 2)
                if sequence == b"[A":
                    return "up"
                if sequence == b"[B":
                    return "down"
                return ""  # some other escape sequence — ignore
            return "esc"
        if first in (b"\r", b"\n"):
            return "enter"
        return first.decode(errors="ignore")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def _arrow_menu(heading: str, options: Sequence[str]) -> int:
    """Draw an arrow-key selector and return the chosen index.

    ↑/↓ (or k/j) move, Enter selects, a digit selects that entry directly, Esc (like
    Ctrl-C at any prompt) raises ``KeyboardInterrupt`` to cancel. Callers must check
    :func:`_menu_capable` first.
    """
    # Drawn by hand, in ~30 lines of ANSI. That was chosen to keep prompt_toolkit out of the
    # core install, which the full-screen view has since brought into it; what keeps it now
    # is that the plain console, which a broken prompt_toolkit falls back to, needs its
    # menus. Drawing them inside the view is #1900.
    selected = 0
    print(f"{heading}  (↑/↓ and Enter, or a number)")

    def draw(rewind: bool) -> None:
        out = sys.stdout
        if rewind:
            out.write(f"\x1b[{len(options)}A")
        # Each entry is cut to one line, since the rewind above moves up one line per entry:
        # an entry the terminal wrapped would leave the menu's top line behind at every redraw.
        room = max(_output_columns() - 4, 1)
        for index, option in enumerate(options):
            option = _fitted(option, room)
            if index == selected:
                out.write(f"\r\x1b[2K  {theme.paint('mark', f'❯ {option}')}\n")
            else:
                out.write(f"\r\x1b[2K    {option}\n")
        out.flush()

    draw(rewind=False)
    while True:
        key = _read_key()
        if key in ("up", "k"):
            selected = (selected - 1) % len(options)
        elif key in ("down", "j"):
            selected = (selected + 1) % len(options)
        elif key == "enter":
            return selected
        elif key in ("esc", "eof"):
            # Same meaning as Ctrl-C at any prompt; the slash commands catch it as cancel.
            raise KeyboardInterrupt
        elif key.isdigit() and 1 <= int(key) <= len(options):
            selected = int(key) - 1
            draw(rewind=True)  # show the choice land before returning
            return selected
        draw(rewind=True)


def _choose(heading: str, options: Sequence[str], other_prompt: str) -> str:
    """Menu under ``heading``; returns the selection.

    On a capable terminal this is an arrow-key selector (:func:`_arrow_menu`); everywhere
    else — piped stdin, Windows, dumb terminals, tests — a numbered prompt with identical
    choices. Both end in an "other" entry that asks ``other_prompt`` for a free-text
    value, and the numbered form additionally returns any non-numeric text verbatim —
    typing the value beats navigating to "other" for a user who already knows it. The
    caller validates whatever comes back, so the menu never constrains, it only removes
    the need to know exact spellings.
    """
    menu = [*options, "other"]
    if _menu_capable():
        index = _arrow_menu(heading, menu)
        if index < len(options):
            return options[index]
        while True:
            custom = input(other_prompt).strip()
            if custom:
                return custom
    print(heading)
    for number, option in enumerate(menu, 1):
        print(f"  {number}. {option}")
    other = len(menu)
    while True:
        raw = input("Choice [1]: ").strip()
        if not raw:
            return options[0]
        if raw.isdigit():
            number = int(raw)
            if 1 <= number < other:
                return options[number - 1]
            if number == other:
                custom = input(other_prompt).strip()
                if custom:
                    return custom
                continue
            print(f"Pick a number between 1 and {other}.", file=sys.stderr)
            continue
        return raw


def _pick(heading: str, options: Sequence[str]) -> int:
    """Menu under ``heading``; returns the index chosen. The arrow-key selector on a
    capable terminal (:func:`_arrow_menu`), and elsewhere a numbered prompt at which Enter
    takes the first."""
    if _menu_capable():
        return _arrow_menu(heading, options)
    print(heading)
    for number, option in enumerate(options, 1):
        print(f"  {number}. {option}")
    while True:
        raw = input("Choice [1]: ").strip()
        if not raw:
            return 0
        if raw.isascii() and raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw) - 1
        print(f"Pick a number between 1 and {len(options)}.", file=sys.stderr)


def _list_copilot_models() -> list[str]:
    """The model ids the signed-in GitHub account can use, straight from the Copilot SDK.

    Raises ``ImportError`` when the ``jaz-lang[copilot]`` extra is missing and
    ``AuthenticationError`` when no account is signed in; anything else propagates as-is.
    """

    async def models(client: Any) -> list[str]:
        return [m.id for m in await client.list_models()]

    return _with_copilot_client(models)


def _check_copilot_sign_in() -> None:
    """Raise unless a GitHub account is signed in for Copilot (``ImportError`` without the
    ``jaz-lang[copilot]`` extra, ``AuthenticationError`` when no account is signed in)."""

    async def nothing(client: Any) -> None:
        return None

    _with_copilot_client(nothing)


def _with_copilot_client(action: Any) -> Any:
    """Start a Copilot client, check it is signed in, and return ``await action(client)``."""
    # The console's own SDK call, not a backend method: which models an account may use is
    # setup knowledge (the live analogue of `_MODEL_MENU`), not something a backend is. The
    # ten lines of "start a client, check it is signed in" are also in `GitHubCopilotLLM`
    # for completions; sharing them would make the console a client of that module's
    # internals again. One-shot, on its own loop: each use is a single call.
    try:
        copilot = importlib.import_module("copilot")
    except ImportError as exc:  # pragma: no cover - the extra being absent
        raise ImportError(
            "GitHub Copilot needs its SDK. Install it with "
            "`pip install jaz-lang[copilot]` (or `pip install github-copilot-sdk`)."
        ) from exc
    # The SDK logs a failed request at WARNING with its traceback (observed:
    # github-copilot-sdk 1.0.11, `copilot/_jsonrpc.py`), and with no logging configured Python's
    # last-resort handler prints that above the menu, although each failure is already reported
    # or handled here. A handler on the SDK's logger keeps the last resort out; a user who
    # configures logging still gets the records, as they propagate.
    logging.getLogger("copilot").addHandler(_COPILOT_LOG_SINK)

    async def run() -> Any:
        base = ensure_config_dir() / "copilot"
        base.mkdir(parents=True, exist_ok=True)
        client = copilot.CopilotClient(
            mode="empty",
            base_directory=str(base),
            working_directory=str(base),
            log_level="error",
        )
        await client.start()
        try:
            status = await client.get_auth_status()
            if not status.isAuthenticated:
                raise AuthenticationError(
                    "Not signed in to GitHub Copilot. Run `gh auth login` (or `copilot` and "
                    "`/login`), or set COPILOT_GITHUB_TOKEN / GH_TOKEN. "
                    f"Runtime reported: {status.statusMessage!r}."
                )
            return await action(client)
        finally:
            await client.stop()

    return asyncio.run(run())


#: One instance, so adding it on every Copilot call leaves one handler on the logger.
_COPILOT_LOG_SINK = logging.NullHandler()


def _copilot_model_menu() -> tuple[str, ...]:
    """The Copilot model ids to offer, live from the account when that call succeeds.

    Missing authentication or SDK propagates as ``AuthenticationError`` or ``ImportError``.
    Other listing failures fall back to the session's own Copilot model, which is known to
    work, followed by :data:`_COPILOT_PREFERRED_MODELS`.
    """
    # The catalogue is per-account and moves too often to curate.
    try:
        models = [m for m in _list_copilot_models() if m != "auto"]
    except (ImportError, AuthenticationError):
        # Neither problem can be fixed by choosing a model.
        raise
    except Exception:
        # An account can run completions and still be refused the listing (observed: a 403
        # "not authorized to use this Copilot feature" on `models.list`), and the preferred ids
        # are then a guess that account may not have.
        session = _authored_settings().get("llm")
        current = (
            session.model_info.name if isinstance(session, GitHubCopilotLLM) else None
        )
        return tuple(
            dict.fromkeys([*([current] if current else []), *_COPILOT_PREFERRED_MODELS])
        )
    # Reordered so the cheap default leads, for the reason `_MODEL_MENU` has an order at
    # all: the head of the list is what Enter picks on a first run, and
    # Copilot returns its catalogue frontier-first — which would make a brand new user's
    # default the priciest model on their account, silently spending their AI credits.
    preferred = [m for m in _COPILOT_PREFERRED_MODELS if m in models]
    ordered = preferred + [m for m in models if m not in preferred]
    return tuple(ordered[:_COPILOT_MENU_LIMIT]) or _COPILOT_PREFERRED_MODELS


# ---------------------------------------------------------------------------
# Slash commands: /login, /logout, /model
# ---------------------------------------------------------------------------
# Executive calls (user), each settled on its own:
# - 2026-10-28: model and key management are slash commands, as in Claude Code and Cursor (see
#   `_parse_sigil` for the citations), and the console functions they replace —
#   `set_credential`, `switch_model`, `setup_llm` — are no longer bound in the namespace: "No
#   need for extra methods that are just deviations from the norm." Their logic lives on here
#   and in the first-run setup. A script configures through the provider's environment
#   variable and `jaz.configure(llm=...)`, the way Claude Code's `-p` reads ANTHROPIC_API_KEY
#   and Cursor's scripts read CURSOR_API_KEY
#   (https://code.claude.com/docs/en/authentication#authentication-precedence,
#   https://cursor.com/docs/cli/reference/authentication).
# - 2026-10-28: neither /login nor /model sends a validation request, reversing the 2026-08-19
#   call for live validation in setup_llm/switch_model. Observed on this repo's dev machine
#   (2026-10-28): a one-token ping took 1.0-3.6 s with a good key and 0.27 s with a bad one —
#   "Too slow. Not worth it." A bad key or model id fails on the next turn instead, which ends
#   with a hint naming the command that fixes it (see `_llm_setup_hint`).
# - 2026-10-29: the command is called `login` although it stores an API key rather than
#   signing in to an account. The user's rule was to drop /login if the name would mislead;
#   Claude judged that it does not, because opencode's `auth login` stores provider API keys
#   the same way (https://opencode.ai/docs/cli/), and the user went on from there.
# - 2026-10-29: GitHub Copilot is under /login, which checks the gh sign-in, rather than only
#   in /model (taking Claude's recommendation): log in, then pick a model, for every backend.
# - 2026-10-29: /logout exists because it is standard: Claude Code's `/logout`, Cursor's
#   `agent logout` and opencode's `auth logout` all remove a stored credential (citations
#   above).
# - 2026-10-29: a turn that fails on a bad key or model only prints the hint; nothing offers to
#   run /login on the spot. Claude Code prints "Please run /login" and stops
#   (https://code.claude.com/docs/en/errors); aider offers sign-in only at startup with no key
#   at all (https://github.com/Aider-AI/aider/blob/v0.86.0/aider/onboarding.py#L79), which is
#   what the first-run setup here does.
#
# - 2026-11-08: /login offers the model menu afterwards, in a session as in the first-run
#   setup. Stopping after "Stored ..." left the session on its old backend and model with
#   nothing saying so, which read as "login did nothing" (observed live).
#
# Implementation choices, not decided by the user:
# - A model id names its backend with a `<backend>:` prefix (`copilot:gpt-5-mini`); an
#   unprefixed id keeps the session's backend (see _split_model_choice). The menu prefixes every
#   entry that would otherwise land on the wrong backend (LiteLLM entries off LiteLLM; Copilot
#   entries always), so what a user sees is what they can type. A prefix cannot shadow a LiteLLM
#   route (inferred: routes take the form `<provider>/<model>`,
#   https://docs.litellm.ai/docs/providers, and no provider is named `litellm`, `copilot` or
#   `sglang`).
# - The menu lists Copilot's models only on a Copilot session or straight after `/login
#   copilot`, because listing them starts the Copilot runtime. Any other session reaches them by
#   typing `copilot:<id>` or by logging in to Copilot.

_COMMAND_LIST = (
    "/login, /logout, /model, /import, /vars, /steps, /copy, /clear, /load or /exit"
)

#: What a user may type for Copilot at /login or /logout.
_COPILOT_ALIASES = frozenset({_COPILOT_CHOICE, "copilot"})


class _CommandError(Exception):
    """A slash command could not do what was asked; the message says why and what to do."""


def _require_terminal(command: str, instead: str) -> None:
    """Raise :class:`_CommandError` unless stdin is a terminal ``command`` can prompt on."""
    # A piped stdin is rejected rather than read from: in `cat setup.jaz | jaz`, input() and
    # getpass's stdin fallback would take the script's NEXT LINE as the answer — as a key, store
    # it.
    if not sys.stdin.isatty():
        raise _CommandError(f"{command} prompts, so it needs a terminal — {instead}.")


def _api_key_env_var(provider: str) -> str:
    """The environment variable a provider's key is conventionally exported as."""
    return f"{provider.upper()}_API_KEY"


def _api_key_provider(env_var: str) -> str:
    """The provider whose key ``env_var`` is: the inverse of :func:`_api_key_env_var`."""
    return env_var.removesuffix("_API_KEY").lower()


def _check_provider(provider: str) -> str:
    """``provider`` as a known tag (``github copilot`` for any Copilot spelling), or raise."""
    provider = provider.strip().lower()
    if provider in _COPILOT_ALIASES:
        return _COPILOT_CHOICE
    # Menu picks are known-valid; only a typed tag pays litellm's ~2 s import for the
    # authoritative provider set, keeping the menu path — the one a fresh user takes — snappy.
    if provider in _PROVIDER_MENU:
        return provider
    from jaz.llm._litellm import _litellm

    # EXECUTIVE CALL (user, 2026-08-15) — the valid set is EXACTLY the upstream API providers,
    # taken from LiteLLM, and deliberately NOT unioned with `_CONSOLE_LLM_BACKENDS`. A credential
    # is keyed by the vendor a request is authenticated against, which is never a JAZ backend
    # tag: `resolve_credential` is only ever called with a provider — the one LiteLLM routed to
    # (`LiteLLM._stored_api_key`) or the one the console looks up (`_stored_key`). Accepting
    # `litellm`/`sglang` would store a key nothing ever reads and report success. The cost,
    # accepted knowingly: a custom backend that resolves a credential under its OWN tag cannot
    # have that key stored from the console; the file has to be edited by hand.
    known = _known_providers(_litellm())
    if provider in known:
        return provider
    # A near-miss is the whole point of the message: an alphabetical slice of ~150 providers can
    # never contain `"openai"` for a `"opeani"` typo. Suggested rather than silently accepted:
    # the tag is the storage key, so normalising it behind the user's back would store under a
    # name they did not choose.
    suggestions = difflib.get_close_matches(provider, sorted(known), n=3)
    hint = (
        f" Did you mean {' or '.join(repr(s) for s in suggestions)}?"
        if suggestions
        else f" See {_PROVIDER_LIST_URL} for the {len(known)} known providers."
    )
    raise _CommandError(f"Unknown provider {provider!r}.{hint}")


#: The environment variables ``/login`` set for a key that is this session's only. They
#: are the console's own to replace and remove, where one the user exported is not.
_SESSION_KEYS: set[str] = set()


def _drop_session_key(env_var: str) -> bool:
    """Forget the key ``/login`` put in ``env_var`` for this session; whether there was one."""
    if env_var not in _SESSION_KEYS:
        return False
    _SESSION_KEYS.discard(env_var)
    os.environ.pop(env_var, None)
    return True


_STORE_SESSION = "No, use it for this session only"
_STORE_CANCEL = "Cancel"
#: What may be done with a key just entered at ``/login``.
_STORE_CHOICES = ("Yes, store it", _STORE_SESSION, _STORE_CANCEL)


def _login(provider: str | None) -> str | None:
    """Store an API key for ``provider``, or check the Copilot sign-in.

    Without ``provider`` it offers a menu. The key is read with hidden input; with a key
    already stored, Enter keeps it. Before a key is stored the user is told where and asked:
    they may store it, use it for this session only (it is set in this process's
    environment, and nothing is written), or cancel. A key exported in the environment
    outranks the store, so this says so and stores nothing. Returns the provider once it is
    ready to use, or ``None`` when the user cancelled.
    """
    # Asked before storing at a beta tester's request (2026-11-25): the key is a third
    # party's, "right now it informs after storing creds, we should ask permission before
    # storing coz someone would want to just keep in in env var". That a refusal may still
    # use the key for the session is an implementation choice, not decided by the user: a
    # first run that ends at "no" would otherwise have no model to talk to.
    # Hidden input rather than an argument: the console saves every typed line to
    # ~/.jaz/history, so a key typed on the command line would land in a plaintext file the user
    # will never think to clean. `getpass` reads from the terminal, not through readline.
    #
    # The store is written through the underscore-private `_set_credential` deliberately: the
    # store's published surface is read-only, and the console is its one sanctioned writer (see
    # the rule beside `"credentials"` in `jaz/__init__.py:__all__`).
    from jaz.credentials import _set_credential

    # A terminal is required only where something is read from it, so `/login copilot` and a
    # provider whose key is exported work in a script.
    try:
        if provider is None:
            _require_terminal("/login", "name the provider, e.g. /login openai")
            provider = _choose(
                "Log in to:",
                _PROVIDER_MENU,
                f"Provider tag (see {_PROVIDER_LIST_URL}): ",
            )
        provider = _check_provider(provider)
        if provider == _COPILOT_CHOICE:
            try:
                _check_copilot_sign_in()
            except (ImportError, AuthenticationError) as exc:
                raise _CommandError(f"/login: {exc}") from exc
            # There is nothing to store: the Copilot SDK authenticates as a signed-in
            # `gh`/`copilot` CLI (or COPILOT_GITHUB_TOKEN/GH_TOKEN/GITHUB_TOKEN).
            _confirm("Signed in to GitHub Copilot.")
            return provider
        # The env var is checked BEFORE the stored file because that is the runtime precedence
        # (explicit > env > file — see jaz/credentials.py): a key stored here would never be
        # used while the export stands.
        env_var = _api_key_env_var(provider)
        # A variable `/login` set itself is this session's key, which it may replace.
        if os.environ.get(env_var) and env_var not in _SESSION_KEYS:
            print(
                f"Using the key exported as {env_var} (it outranks any stored key; "
                "change or unset that variable to use a different one)."
            )
            return provider
        _require_terminal(
            "/login", f"export the provider's API key instead ({env_var})"
        )
        store = credentials_path()
        print(
            f"jaz can keep the key in {store}, where later sessions find it. It asks "
            f"before it stores anything; to supply the key yourself instead, cancel with "
            f"Ctrl-C and export {env_var}."
        )
        if env_var in _SESSION_KEYS:
            api_key = getpass.getpass(
                f"API key for {provider} [Enter keeps this session's key]: "
            ).strip()
            if not api_key:
                print(f"Kept the {provider} key this session is using.")
                return provider
        elif _stored_key(provider):
            api_key = getpass.getpass(
                f"API key for {provider} [Enter keeps the stored key]: "
            ).strip()
            if not api_key:
                print(f"Kept the stored {provider} key.")
                return provider
        else:
            while not (
                api_key := getpass.getpass(
                    f"API key for {provider} (Ctrl-C to cancel): "
                ).strip()
            ):
                pass
        choice = _pick(f"Store this key in {store}?", _STORE_CHOICES)
    except (KeyboardInterrupt, EOFError):
        print("\n/login cancelled — nothing was changed.", file=sys.stderr)
        return None
    if choice == _STORE_CHOICES.index(_STORE_CANCEL):
        print("/login cancelled — nothing was changed.", file=sys.stderr)
        return None
    if choice == _STORE_CHOICES.index(_STORE_SESSION):
        # Where every backend looks before the stored file (see the precedence above).
        os.environ[env_var] = api_key
        _SESSION_KEYS.add(env_var)
        print(
            f"Using the {provider} key for this session only (as {env_var}); nothing "
            "was stored."
        )
        return provider
    try:
        location = _set_credential(provider, api_key)
    except ValueError as exc:  # a malformed credentials file
        raise _CommandError(f"/login: {exc}") from exc
    # A key kept for the session until now would outrank the one just stored.
    _drop_session_key(env_var)
    # Confirmed with the location, never the value: echoing a key someone just took care not to
    # display would defeat the hidden prompt.
    print(f"Stored {provider} api_key in {location}")
    return provider


def _login_command(provider: str | None) -> None:
    """``/login [provider]``: log in (see :func:`_login`), then offer the model menu, with that
    provider's models first.

    The menu is skipped when stdin is not a terminal, where a script names its model with
    ``/model <id>``.
    """
    logged_in = _login(provider)
    if logged_in is not None and sys.stdin.isatty():
        _model(None, lead=logged_in)


def _stored_providers() -> list[str]:
    """The providers with an API key in the credentials store, sorted."""
    from jaz.credentials import API_KEY_FIELD, load_credentials

    try:
        stored = load_credentials()
    except ValueError as exc:
        raise _CommandError(str(exc)) from exc
    return sorted(p for p, entry in stored.items() if entry.get(API_KEY_FIELD))


def _logout(provider: str | None) -> None:
    """``/logout [provider]``: remove ``provider``'s stored API key, and the one ``/login``
    kept for this session only.

    Without ``provider`` it offers a menu of the providers with a stored key or one kept
    for this session. Copilot has no stored credential, so ``/logout copilot`` says how to
    sign out of GitHub instead.
    """
    from jaz.credentials import _delete_credential, credentials_path

    if provider is None:
        _require_terminal("/logout", "name the provider, e.g. /logout openai")
        # A key kept for this session only is in no file, and is offered beside the stored
        # ones: it is as much what `/logout` removes.
        kept = {_api_key_provider(env_var) for env_var in _SESSION_KEYS}
        offered = sorted({*_stored_providers(), *kept})
        if not offered:
            print(f"No API keys are stored in {credentials_path()}.")
            return
        try:
            provider = _choose("Log out of:", offered, "Provider tag: ")
        except (KeyboardInterrupt, EOFError):
            print("\n/logout cancelled — nothing was changed.", file=sys.stderr)
            return
    provider = provider.strip().lower()
    if provider in _COPILOT_ALIASES:
        print(
            "jaz stores no GitHub Copilot credential — it uses your gh sign-in. "
            "Run `gh auth logout` to sign out."
        )
        return
    try:
        location = _delete_credential(provider)
    except ValueError as exc:
        raise _CommandError(str(exc)) from exc
    env_var = _api_key_env_var(provider)
    if _drop_session_key(env_var):
        print(f"Dropped the {provider} key this session was using.")
    elif location is None:
        print(f"No {provider} key is stored.")
    if location is not None:
        print(f"Removed the stored {provider} key from {location}")
    if os.environ.get(env_var):
        print(f"Note: {env_var} is still exported, so {provider} keeps working.")


def _keyless_menu_provider(tag: str, model: str) -> str | None:
    """The provider of ``model`` when it is one the console's menu knows and the console
    finds no API key for it; else ``None``.

    That is a LiteLLM route (``tag`` is ``"litellm"``) whose ``<provider>/`` prefix is on the
    menu, with no key stored and none exported as ``<PROVIDER>_API_KEY`` — the test that
    decides whether the menu offers that provider's models. Any other route or backend is not
    judged.
    """
    # Executive call (user, 2026-11-20): when no key is found, the agent's `set_model` is
    # refused before the user is asked, and the user's own `/model <id>` switches and says what
    # was not found (see `_model`). Chosen over refusing both, the user's first answer the
    # same day, and over no check. An approved `set_model("litellm:openai/...")` on a session
    # with no OpenAI key had been saved as the default, and every later turn failed (observed
    # live); but "none found" is not "cannot run", so a refusal of the user's own command
    # could block a model that works. Read in litellm 1.110.2's source:
    # `llms/gemini/common_utils.py` reads GOOGLE_API_KEY before GEMINI_API_KEY, and
    # `llms/anthropic/common_utils.py` falls back to ANTHROPIC_AUTH_TOKEN.
    # This is not the validation request the 2026-10-28 call above removed: nothing is sent,
    # and LiteLLM is not asked.
    #
    # Implementation choice, not decided by the user: only the menu's providers are judged, by
    # the console's own test. LiteLLM's `validate_environment` was tried for every provider and
    # dropped. Observed in review with litellm 1.99.0: it reported a missing key for routes
    # that then completed against a local stub (`together_ai/` with TOGETHER_API_KEY,
    # `huggingface/` with HF_TOKEN), and it started a device-code login for a
    # `github_copilot/` route.
    #
    if tag != "litellm":
        return None
    provider = model.partition("/")[0]
    if provider in _MODEL_MENU and not _has_api_key(provider):
        return provider
    return None


def _no_key_found(provider: str) -> str:
    return f"no {provider} key is stored, or exported as {_api_key_env_var(provider)}"


def _has_api_key(provider: str) -> bool:
    """Whether a key for ``provider`` is exported or stored."""
    return bool(os.environ.get(_api_key_env_var(provider)) or _stored_key(provider))


def _model_options(lead: str | None = None) -> list[str]:
    """The model ids the ``/model`` menu offers, spelled as ``/model`` takes them.

    ``lead`` is the provider just logged in to; its models come first when the menu has any
    for it, then the session's backend's, then the rest.
    """
    session = _console_llm_tag(_authored_settings().get("llm"))
    groups: dict[str, list[str]] = {
        provider: [m if session == "litellm" else f"litellm:{m}" for m in models]
        for provider, models in _MODEL_MENU.items()
        if _has_api_key(provider)
    }
    if session == "copilot" or lead == _COPILOT_CHOICE:
        try:
            groups[_COPILOT_CHOICE] = [f"copilot:{m}" for m in _copilot_model_menu()]
        except (ImportError, AuthenticationError):
            pass
    on_session_backend = {
        provider: (provider == _COPILOT_CHOICE) == (session == "copilot")
        for provider in groups
    }
    order = sorted(groups, key=lambda g: (g != lead, not on_session_backend[g]))
    return [entry for provider in order for entry in groups[provider]]


def _split_model_choice(choice: str) -> tuple[str, str]:
    """``(backend tag, model id)`` for a ``/model`` choice: a ``<backend>:`` prefix
    (``copilot:``, ``litellm:``) names its backend, and an unprefixed id keeps the session's."""
    # Executive call (user, 2026-10-30): an unprefixed id keeps the session's backend, as the
    # `--model` flag does (see _apply_config), chosen over always meaning LiteLLM, under which
    # `/model gpt-5` on a Copilot session silently became a LiteLLM route and was saved.
    tag, sep, model = choice.strip().partition(":")
    if sep and tag in _CONSOLE_LLM_BACKENDS:
        return tag, model.strip()
    return _console_llm_tag(_authored_settings().get("llm")), choice.strip()


def _resolve_model(choice: str) -> tuple[Any, str, str]:
    """``(backend, backend tag, model id)`` for a ``/model`` choice.

    Raises:
        ValueError: The backend cannot be built with that id (an empty one, say), or the id
            contains a character that does not print.
    """
    # An id is shown to the user for approval when an agent asks for it (`set_model`), and a
    # carriage return or an escape sequence in it could redraw that line to name another model.
    if not choice.isprintable():
        raise ValueError("a model id cannot contain control characters")
    tag, model = _split_model_choice(choice)
    try:
        llm = build_config(
            {"llm": {"backend": tag, "model": model}}, resolvers=_CONSOLE_RESOLVERS
        )["llm"]
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    return llm, tag, model


def _apply_model(llm: Any, tag: str, model: str, choice: str) -> str:
    """Make ``llm`` the session's backend and save it as the default; return the line that
    says so. Like the ``--model`` flag this replaces the ``llm`` component wholesale, so other
    backend settings (``temperature``, retry knobs, ...) return to their defaults."""
    jaz.configure(llm=llm)
    note = _persist_default_model(model, tag)
    scope = f"for this session ({note})" if note else "and saved as your default"
    return f"Switched to {choice} {scope}."


def _model(choice: str | None, *, lead: str | None = None) -> None:
    """``/model [id]``: switch the session's model and save it as the default.

    Without ``id`` it offers a menu of the models the logged-in providers have (see
    :func:`_model_options`; ``lead`` is passed on to it). An id runs on the session's backend;
    prefix it to switch backend (``copilot:gpt-5-mini``, ``litellm:openai/gpt-5-mini``,
    ``sglang:<model>``). Nothing is sent to check the model: a wrong id fails the next turn,
    with a hint to run ``/model`` again. When the console finds no API key for the model's
    provider (see :func:`_keyless_menu_provider`) the switch still happens, with a note
    pointing at ``/login``. What is typed at the menu or at the prompt for an id is refused
    when it starts with ``/``, as a command typed in the wrong place; with no menu to offer,
    Enter at the prompt cancels.
    """
    if choice is None:
        _require_terminal(
            "/model", f"name the model, e.g. /model {_MODEL_MENU['openai'][0]}"
        )
        options = _model_options(lead)
        prompt = (
            "Model id (on this backend, or prefixed: litellm:<route>, copilot:<id>): "
        )
        cancelled = "/model cancelled — the model was not changed."
        try:
            if options:
                choice = _choose("Choose a model:", options, prompt)
            else:
                print(
                    "No logged-in provider has a model list here (the menu knows "
                    f"{', '.join(_PROVIDER_MENU)}). Type a model id, or press Enter to "
                    "cancel."
                )
                choice = input(prompt).strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{cancelled}", file=sys.stderr)
            return
        if not choice:
            print(cancelled, file=sys.stderr)
            return
        # A command typed where the id was asked for (observed live: `/login`, which the line
        # above then named, became the saved default and failed the next turn). Only here:
        # `/model /models/llama` on the command line names an id that starts with `/`.
        if choice.startswith("/"):
            raise _CommandError(
                f"/model: {choice} looks like a console command typed at the model prompt "
                "— the model was not changed. Run a command at the console's prompt; for a model "
                f"id that starts with /, run /model {choice}."
            )
    try:
        llm, tag, model = _resolve_model(choice)
    except ValueError as exc:
        raise _CommandError(f"/model: {exc}") from exc
    _confirm(_apply_model(llm, tag, model, choice.strip()))
    provider = _keyless_menu_provider(tag, model)
    if provider is not None:
        print(
            f"Note: {_no_key_found(provider)}. If the next turn fails, run /login {provider}."
        )


def _session_model() -> str:
    """The id of the session's model as jaz's own backends keep it, or ``""`` when no
    model is configured or the backend is one that keeps it elsewhere."""
    # Read off the backend's `_model` and not its `model_info.name`, which for `LiteLLM`
    # reads LiteLLM's model map and so imports litellm, at a prompt that is otherwise drawn
    # without it.
    return str(getattr(_authored_settings().get("llm"), "_model", "") or "")


def _steps(argument: str | None) -> None:
    """``/steps``: print the steps of the last line that had any — each one's code, what it
    showed the agent (up to ``_STEP_OUTPUT_CAP`` characters) and how it ended."""
    if argument is not None:
        raise _CommandError(
            "/steps takes no argument — it shows the last turn's steps."
        )
    if not _ACTIVE_PROGRESS:
        raise _CommandError(
            "/steps: steps are kept only while the live step display is on (a terminal, "
            "without --no-progress)."
        )
    steps = _ACTIVE_PROGRESS[-1].last_steps
    print(_render_steps(steps) if steps else "No agent steps yet in this session.")


def _clipboard_command(*, paste: bool = False) -> list[str] | None:
    """The command on this machine that copies its standard input to the clipboard, or with
    ``paste`` prints the clipboard; ``None`` when there is none."""
    # - `pbcopy` "takes the standard input and places it in the specified pasteboard", the
    #   general one by default, and `pbpaste` "writes it to the standard output" (observed:
    #   `man pbcopy`, macOS 15.6).
    # - `wl-copy` copies its standard input, by the README's examples (`ls ~/Downloads |
    #   wl-copy`, https://github.com/bugaevc/wl-clipboard/blob/v2.3.0/README.md). That
    #   `wl-paste` prints the clipboard is inferred from the same page.
    # - `xclip -selection clipboard` uses XA_CLIPBOARD and not the default XA_PRIMARY; it
    #   reads "from standard in if no files are specified", and `-o` is "print the selection
    #   to standard out" (https://github.com/astrand/xclip/blob/0.13/xclip.1).
    tools: list[tuple[list[str], list[str]]] = []
    if sys.platform == "darwin":
        tools.append((["pbcopy"], ["pbpaste"]))
    if os.environ.get("WAYLAND_DISPLAY"):
        tools.append((["wl-copy"], ["wl-paste"]))
    if os.environ.get("DISPLAY"):
        selection = ["xclip", "-selection", "clipboard"]
        tools.append((selection, [*selection, "-o"]))
    for copy, read in tools:
        if shutil.which(copy[0]):
            return read if paste else copy
    return None


# `pbcopy` and `pbpaste` "use locale environment variables to determine the encoding to be
# used for input and output", and `LANG=en_US.UTF-8` "will cause pbcopy and pbpaste to use
# UTF-8" (observed: `man pbcopy`, macOS 15.6). `LC_ALL` is set so that no other locale
# variable of the session's outranks it.
_CLIPBOARD_LOCALE = {"LC_ALL": "en_US.UTF-8"}

#: How long a clipboard command may take.
_CLIPBOARD_TIMEOUT = 5


def _over_ssh() -> bool:
    """Whether the session runs on another machine than the terminal, whose clipboard a
    command here would not reach."""
    return bool(os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"))


def _copy_to_clipboard(text: str, terminal: TextIO | None = None) -> str | None:
    """Copy ``text`` to the user's clipboard. Returns how it went: ``"clipboard"`` when a
    command on this machine took it, ``"terminal"`` when it was sent to ``terminal`` to copy
    (which a terminal does not confirm), and ``None`` when there was neither."""
    # The ladder Claude Code documents for its own copy: "On a local session it runs a
    # native clipboard tool ... Over SSH it falls back to OSC 52 escape sequences"
    # (https://code.claude.com/docs/en/fullscreen#use-the-mouse). OSC 52 sets the selection
    # named by its first parameter (`c`, the clipboard) to its second, "a string encoded in
    # base64", and "XTerm accepts either BEL or ST for terminating OSC sequences"
    # (https://invisible-island.net/xterm/ctlseqs/ctlseqs.html#h3-Operating-System-Commands).
    #
    # tmux, of its `set-clipboard` option, whose default is `external`: "`external` only
    # makes tmux set the clipboard and forbids applications inside from doing so", and "`on`
    # both makes tmux set the clipboard for the outside terminal, and allows applications
    # inside tmux to set tmux's clipboard"
    # (https://github.com/tmux/tmux/wiki/Clipboard#changing-set-clipboard). That the
    # sequence written here is what the page means by an application setting the clipboard
    # is inferred: the sentence does not name OSC 52.
    command = None if _over_ssh() else _clipboard_command()
    if command is not None:
        try:
            subprocess.run(
                command,
                input=text.encode(),
                env={**os.environ, **_CLIPBOARD_LOCALE},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_CLIPBOARD_TIMEOUT,
                check=True,
            )
            return "clipboard"
        except (OSError, subprocess.SubprocessError):
            pass
    if terminal is None:
        # The view's stream stands in for the terminal it draws on (`_Stream.terminal`).
        terminal = getattr(sys.stdout, "terminal", sys.stdout)
    if terminal is None or not _is_terminal(terminal):
        return None
    terminal.write(f"\x1b]52;c;{base64.b64encode(text.encode()).decode('ascii')}\x07")
    terminal.flush()
    return "terminal"


def _clipboard_text() -> str | None:
    """The text on the clipboard of this machine, or ``None`` when no command here reads
    it."""
    command = None if _over_ssh() else _clipboard_command(paste=True)
    if command is None:
        return None
    try:
        done = subprocess.run(
            command,
            env={**os.environ, **_CLIPBOARD_LOCALE},
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=_CLIPBOARD_TIMEOUT,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.decode(errors="replace")


def _copied(how: str, what: str) -> str:
    """What to say of a copy that went ``how`` (:func:`_copy_to_clipboard`)."""
    if how == "clipboard":
        return f"Copied {what}."
    return f"Sent {what} to the terminal to copy."


_NO_CLIPBOARD = (
    "found no way to the clipboard: no pbcopy, wl-copy or xclip, and no terminal to send "
    "it through"
)


#: What ``/copy`` takes in place of a number: the last turn's steps, as their code alone or
#: with what each showed, with the words for it.
_COPIED_STEPS: dict[str, tuple[Callable[[Sequence[_Step]], str], str]] = {
    "code": (_steps_code, "the steps' code"),
    "steps": (_steps_record, "the steps' code and output"),
}


def _copy(argument: str | None) -> None:
    """``/copy [N]``: copy the last answer shown to the clipboard, or the ``N``\\ th last.
    ``/copy code`` copies the code of the last turn's steps as one block, and ``/copy
    steps`` their code with what each showed under it."""
    if argument is not None and argument.lower() in _COPIED_STEPS:
        render, what = _COPIED_STEPS[argument.lower()]
        steps = _ACTIVE_PROGRESS[-1].last_steps if _ACTIVE_PROGRESS else []
        if not steps:
            raise _CommandError(
                f"/copy {argument.lower()}: no turn of this session has steps to copy "
                "(they are kept while the live step display is on)."
            )
        how = _copy_to_clipboard(render(steps))
        if how is None:
            raise _CommandError(f"/copy: {_NO_CLIPBOARD}.")
        _confirm(_copied(how, what))
        return
    # The command Claude Code has for the same: "Copy the last assistant response to
    # clipboard. Pass a number `N` to copy the Nth-latest response"
    # (https://code.claude.com/docs/en/commands, the `/copy` row).
    back = 1
    if argument is not None:
        # `isdigit` alone takes "²", which `int` does not.
        if not (argument.isascii() and argument.isdigit()) or int(argument) < 1:
            raise _CommandError(
                "/copy takes a number, code or steps: /copy 2 copies the answer before "
                "the last, /copy code the last turn's code, /copy steps its code and "
                "output."
            )
        back = int(argument)
    if not _ANSWERS:
        raise _CommandError("/copy: no answer has been shown in this session yet.")
    if back > len(_ANSWERS):
        shown = len(_ANSWERS)
        raise _CommandError(
            f"/copy: there is no answer {back} back. {shown} "
            f"{'has' if shown == 1 else 'have'} been shown that can be copied (the last "
            f"{_ANSWERS.maxlen} are kept)."
        )
    text = _ANSWERS[-back]
    how = _copy_to_clipboard(text)
    if how is None:
        raise _CommandError(f"/copy: {_NO_CLIPBOARD}.")
    _confirm(_copied(how, f"the answer ({len(text):,} characters)"))


def _exit(argument: str | None) -> None:
    """``/exit``: end the session, as ``exit()`` does in Python."""
    raise SystemExit(0)


def _clear(session: _Session | None, argument: str | None) -> None:
    """``/clear``: start a new conversation with the agent. The session's variables stay."""
    if argument is not None:
        raise _CommandError(
            "/clear takes no argument — it starts a new conversation and keeps the "
            "variables."
        )
    if session is None:
        raise _CommandError("/clear: there is no session here to clear.")
    session.clear()
    _confirm("Started a new conversation. The session's variables are kept.")


class _CappedRepr(reprlib.Repr):
    """The repr ``/vars`` shows data by: :class:`reprlib.Repr`, which reads only the first
    items of a built-in container or string, made to read them in their own order, and to
    do the same for ``bytes``, a dict view, a ``Counter``, ``OrderedDict``, ``defaultdict``
    or ``deque``, and a subclass of any of them whose repr is the one it inherits."""

    # reprlib caps a value only when its exact type has a `repr_<type name>`, and builds any
    # other value's whole `repr()` before cutting it to `maxother`
    # (https://github.com/python/cpython/blob/v3.14.7/Lib/reprlib.py#L73-L91,
    # https://github.com/python/cpython/blob/v3.14.7/Lib/reprlib.py#L206-L217); and it sorts
    # a whole dict or set before reading its first items
    # (https://github.com/python/cpython/blob/v3.14.7/Lib/reprlib.py#L140-L172). So a
    # `defaultdict` of ten million items took 0.76 s and a set of five million floats 1.29 s
    # (observed: `_variable_summary` on each, CPython 3.14.7), and `{'b': 1, 'a': 2}` showed
    # as `{'a': 2, 'b': 1}`.
    #
    # Capped in the shape the value's own repr has, chosen by the class that defines it
    # (`_REPR_SHAPES`). A repr written anywhere else, a namedtuple's included, is the
    # value's author's, and is built whole as reprlib builds it, so a value with one that
    # holds a long container costs that container's whole repr.

    def repr1(self, x: Any, level: int) -> str:
        if isinstance(x, _DICT_VIEWS):
            return (
                f"{type(x).__name__}([{self._joined(x, len(x), self.maxlist, level)}])"
            )
        definer = next(c for c in type(x).__mro__ if "__repr__" in vars(c))
        if definer in (str, bytes, bytearray):
            if type(x) is not str and len(x) > self.maxstring:
                # A slice of a subclass is of the base, so a `bytearray`'s is named here.
                head = x[: self.maxstring]
                if definer is bytearray:
                    shown = builtins.repr(bytes(head))
                    return f"{type(x).__name__}({shown}{self.fillvalue})"
                return f"{builtins.repr(head)}{self.fillvalue}"
        elif type(x) not in _REPRLIB_TYPES:
            shape = _REPR_SHAPES.get(definer)
            if shape is not None:
                # An empty one's own repr is short, and says it is empty as that type does.
                if not len(x):
                    return builtins.repr(x)
                bare = getattr(self, f"repr_{shape}")(x, level)
                if definer in (list, tuple, dict):
                    return bare
                if definer is defaultdict:
                    factory = self.repr1(x.default_factory, level - 1)
                    return f"{type(x).__name__}({factory}, {bare})"
                if definer is deque and x.maxlen is not None:
                    return f"{type(x).__name__}({bare}, maxlen={x.maxlen})"
                return f"{type(x).__name__}({bare})"
        return super().repr1(x, level)

    def repr_dict(self, x: Any, level: int) -> str:
        if not x:
            return "{}"
        items: Iterable[Any] = x.items()
        if isinstance(x, Counter):
            # As a Counter's own repr does when its counts cannot be ordered
            # (https://github.com/python/cpython/blob/v3.14.7/Lib/collections/__init__.py#L756-L764).
            try:
                items = x.most_common(self.maxdict)
            except TypeError:
                pass
        joined = self._joined(items, len(x), self.maxdict, level, self._pair)
        return f"{{{joined}}}"

    def repr_set(self, x: Any, level: int) -> str:
        if not x:
            return "set()"
        return f"{{{self._joined(x, len(x), self.maxset, level)}}}"

    def repr_frozenset(self, x: Any, level: int) -> str:
        if not x:
            return "frozenset()"
        return f"frozenset({self.repr_set(x, level)})"

    def _joined(
        self,
        items: Iterable[Any],
        count: int,
        limit: int,
        level: int,
        show: Callable[[Any, int], str] | None = None,
    ) -> str:
        """The first ``limit`` of ``items``, in the order they come, each shown by
        ``show`` (``repr1`` by default), then ``fillvalue`` when ``count`` is more."""
        if level <= 0:
            return self.fillvalue
        show = show or self.repr1
        pieces = [show(item, level - 1) for item in itertools.islice(items, limit)]
        return ", ".join(pieces + [self.fillvalue] * (count > limit))

    def _pair(self, item: tuple[Any, Any], level: int) -> str:
        key, value = item
        return f"{self.repr1(key, level)}: {self.repr1(value, level)}"


#: The types reprlib shows through a method named for them, which with ``_CappedRepr``'s
#: own for a dict and a set gives the shape their repr has.
_REPRLIB_TYPES = (list, tuple, dict, set, frozenset)

#: How a value is capped whose repr is defined by one of these classes: by the method
#: that shows the items in its brackets. Each but ``list``, ``tuple`` and ``dict`` puts the
#: value's type's name before them, as its repr does; ``defaultdict`` adds its factory, and
#: ``deque`` its ``maxlen`` when it has one.
_REPR_SHAPES: dict[type, str] = {
    list: "list",
    tuple: "tuple",
    dict: "dict",
    set: "set",
    frozenset: "set",
    deque: "list",
    Counter: "dict",
    OrderedDict: "dict",
    defaultdict: "dict",
}
_DICT_VIEWS = (type({}.keys()), type({}.values()), type({}.items()))

#: How much of a value ``/vars`` reads before cutting its row to the terminal's width.
_VARS_REPR = _CappedRepr(maxlevel=2, maxlist=10, maxtuple=10, maxdict=6, maxset=6)
_VARS_REPR.maxstring = _VARS_REPR.maxother = _VARS_REPR.maxlong = 400

#: The widest the columns of names and of types in ``/vars`` grow.
_VARS_COLUMN = 24


def _variable_summary(value: object, name: str) -> str:
    """What ``/vars`` says of ``value`` on one line: data as its repr, anything else as
    the first paragraph of what ``?name`` shows."""
    # Data is not rendered as `?` renders it, by its whole `str()`, because a row keeps one
    # line of it and the whole can be enormous: a list of ten million ints renders as 88 MB
    # in 1.6 s (observed: `render_value(list(range(10**7)))`, CPython 3.14.7), and `/vars`
    # would do that for every such variable each time it is typed. A repr is also the
    # clearer line, since it quotes a string and spells its line breaks.
    try:
        if renders_as_str(value):
            text = _VARS_REPR.repr(value)
        else:
            text = _first_paragraph(render_value(value, name))
    except Exception as exc:
        error = traceback.format_exception_only(exc)[-1].strip()
        text = f"<rendering failed — {error}>"
    # Only line breaks, with the indent around them: a run of spaces inside a value is
    # part of it.
    return re.sub(r"[ \t]*[\r\n\f\v]+[ \t]*", " ", text.strip()).replace("\t", " ")


def _text_columns(text: str) -> int:
    """The terminal columns ``text`` takes."""
    return sum(map(_char_columns, text))


def _padded(text: str, columns: int) -> str:
    """``text`` with spaces after it to take ``columns`` terminal columns."""
    return text + " " * (columns - _text_columns(text))


def _fitted(text: str, columns: int) -> str:
    """``text`` cut to ``columns`` terminal columns, with a ``…`` where it was cut."""
    # A character followed by U+FE0F, which asks for it drawn as an emoji, is counted as two
    # columns, unlike in `_char_columns`, since a cut line that comes out wider than the
    # terminal wraps: wcwidth 0.6.0's `wcswidth` gives `⚠️` and `❤️` two, where `_char_columns`
    # gives one (observed). A flag cut in half still comes out a column wide. Executive call (user, 2026-11-30): counted as
    # two, over turning off the terminal's wrapping while a menu is drawn and over only
    # documenting the limit.
    widths = [
        1
        if ch == "\ufe0f" and at and _char_columns(text[at - 1]) == 1
        else _char_columns(ch)
        for at, ch in enumerate(text)
    ]
    if sum(widths) <= columns:
        return text
    kept, used = [], 0
    for ch, width in zip(text, widths, strict=True):
        used += width
        if used > columns - 1:
            break
        kept.append(ch)
    return "".join(kept) + "…"


def _output_columns() -> int:
    """The columns a printed line has before it wraps: the full-screen view's room after its
    gutter, or the terminal's width but its last column."""
    room = getattr(sys.stdout, "columns", None)
    return room if isinstance(room, int) else shutil.get_terminal_size().columns - 1


def _vars(session: _Session | None, argument: str | None) -> None:
    """``/vars``: list the session's variables, the user's and the agent's, each with its
    type and what it is on one line. A name that starts with ``_`` is not listed."""
    if argument is not None:
        raise _CommandError(
            "/vars takes no argument — ?name shows one variable in full."
        )
    if session is None:
        raise _CommandError("/vars: there is no session here to list.")
    # Implementation choices, not decided by the user: rows sorted by name, as `dir()` sorts
    # them ("The resulting list is sorted alphabetically",
    # https://docs.python.org/3/library/functions.html#dir); the columns of names and types
    # no wider than `_VARS_COLUMN`, past which a row goes out of line rather than every row
    # losing the room; and a summary cut to the terminal however little room it has left, so
    # that no row wraps unless its name and type alone are wider than the terminal. A name
    # that is not an identifier, which only `globals()[...]` can bind, is left out, as
    # `?name` cannot reach it either.
    names = sorted(
        name
        for name in session.namespace
        if isinstance(name, str) and name.isidentifier() and not name.startswith("_")
    )
    if not names:
        print("No variables in this session yet.")
        return
    kinds = {name: type(session.namespace[name]).__name__ for name in names}
    name_width = min(max(map(_text_columns, names)), _VARS_COLUMN)
    type_width = min(max(map(_text_columns, kinds.values())), _VARS_COLUMN)
    columns = _output_columns()
    styled = _styled(sys.stdout)
    for name in names:
        name_cell = _padded(name, name_width)
        kind_cell = _padded(kinds[name], type_width)
        lead = _text_columns(name_cell) + _text_columns(kind_cell) + 4
        summary = _fitted(
            _variable_summary(session.namespace[name], name), max(columns - lead, 1)
        )
        print(f"{name_cell}  {_muted(kind_cell) if styled else kind_cell}  {summary}")


# How many saved sessions the `/load` menu offers; one not on it is loaded by its id.
_LOAD_MENU_SIZE = 15

# What `/load` binds a session to: the first of `prev`, `prev2`, `prev3`, ... not taken.
_LOAD_NAME = "prev"


def _load(session: _Session | None, argument: str | None) -> None:
    """``/load [id]``: load a saved session into a variable (:mod:`jaz._console_sessions`),
    ``prev``, or ``prev2`` and on when that is taken. Without ``id`` it offers a menu of the
    latest sessions, those run in this directory first."""
    # Executive call (user, 2026-11-29): a loaded session is a variable, read by the user and
    # the agent as any other, and loading one never resumes it; "there should be load picker".
    # Implementation choices, not decided by the user: the `prev` names, chosen over asking
    # for one each time, since the user can rebind it in Python; and telling the agent what was
    # bound, as it is told of the Python the user ran, with no summary of what it holds.
    if session is None:
        raise _CommandError("/load: there is no session here to load into.")
    current = session.log.id if session.log is not None else None
    if argument is None:
        _require_terminal(
            "/load",
            "name the session, e.g. /load 20261129-1402 (each file in "
            f"{_shown_to_user(_console_sessions.sessions_dir())} is named by its id)",
        )
        found = [
            info
            for info in _console_sessions.list_sessions(all_directories=True)
            if info.id != current
        ]
        if not found:
            raise _CommandError("/load: there are no saved sessions yet.")
        cwd = os.getcwd()
        here = [info for info in found if info.cwd == cwd]
        offered = [*here, *(info for info in found if info.cwd != cwd)][
            :_LOAD_MENU_SIZE
        ]
        if len(found) > len(offered):
            print(
                f"The latest {len(offered)} of {len(found)} saved sessions, this "
                "directory's first; type an id at 'other' for another."
            )
        rows = [str(info) for info in offered]
        try:
            chosen = _choose("Load which session?", rows, "Session id: ")
        except (KeyboardInterrupt, EOFError):
            print("\n/load cancelled — nothing was loaded.", file=sys.stderr)
            return
        argument = offered[rows.index(chosen)].id if chosen in rows else chosen
    try:
        saved = _console_sessions.load_session(argument)
    except (LookupError, ValueError, OSError) as exc:
        raise _CommandError(f"/load: {exc}") from exc
    name, number = _LOAD_NAME, 1
    while name in session.namespace:
        number += 1
        name = f"{_LOAD_NAME}{number}"
    session.namespace[name] = saved
    session.record("load", session=saved.id, name=name)
    session.note(
        f"[The user ran /load, which bound `{name}` to the saved console session {saved.id}.]"
    )
    _confirm(
        f"Loaded session {saved.id} ({_console_sessions.turn_count(len(saved.turns))}) "
        f"as `{name}`. "
        f"?{name} shows what the agent sees of it."
    )


def _shown_to_user(path: Any) -> str:
    """``path`` as the console shows it: relative to the working directory, or under ``~``."""
    for base, prefix in ((Path.cwd(), ""), (_console_context._home(), "~/")):
        try:
            return prefix + path.relative_to(base).as_posix()
        except ValueError:
            continue
    return path.as_posix()


def _source_row(item: _console_context.Found, state: str = "", width: int = 15) -> str:
    """One location as a menu lists it: whose it is, in a column ``width`` wide, what it
    holds, and where."""
    row = (
        f"{item.location.tool:<{width}} {item.what:<14} "
        f"{_shown_to_user(item.location.path)}"
    )
    return f"{row}  ({state})" if state else row


def _ask_about_sources(
    items: Sequence[_console_context.Found],
    answers: dict[str, bool],
    heading: str,
    states: Sequence[str] = (),
) -> None:
    """Ask whether to use each of ``items``, and keep the answers with those in ``answers``.

    Each answer given is kept even when a later question is interrupted.
    """
    width = max(len(item.location.tool) for item in items)
    rows = [
        _source_row(item, state, width)
        for item, state in zip(items, states or [""] * len(items), strict=True)
    ]
    print(heading)
    for row in rows:
        print(f"  {row}")
    note = (
        "JAZ reads what you choose where it is, each time a conversation starts, so an "
        "edit you make for another agent reaches JAZ too. /import asks again."
    )
    columns = min(shutil.get_terminal_size().columns - 1, 88)
    print(f"\n{textwrap.fill(note, columns)}\n")
    # Executive call (user, 2026-11-27): "Use all of them" stays first, so Enter takes it, over
    # "Choose one by one" or "Use none of them" first, and over putting another first only
    # when a project's location is listed. It is the fastest way through for a user bringing
    # over their own setup; a user who presses Enter in a fresh clone approves its files too.
    choice = _pick(
        "Use them in JAZ?",
        ["Use all of them", "Choose one by one", "Use none of them"],
    )
    decided: dict[str, bool] = {}
    try:
        for item, row in zip(items, rows, strict=True):
            use = choice == 0
            if choice == 1:
                use = _pick(row, ["Use it", "Don't use it"]) == 0
            decided[_console_context.key(item.location)] = use
    finally:
        if decided:
            answers.update(decided)
            _console_context.write_answers(answers)


def _offer_sources() -> None:
    """At the start of an interactive session, ask about the instructions, skills and
    commands found for other coding agents that the user has not been asked about."""
    try:
        answers = _console_context.read_answers()
        new = _console_context.unanswered(_console_context.find(), answers)
        if not new:
            return
        _ask_about_sources(
            new,
            answers,
            "Found instructions, skills and commands you keep for other coding agents:",
        )
        used = sum(answers[_console_context.key(item.location)] for item in new)
        _confirm(f"Using {used} of the {len(new)} found. /import changes this.")
    except (KeyboardInterrupt, EOFError):
        print("\nSkipped: JAZ asks about them again next session, or run /import.")
    except OSError as exc:
        _report(f"jaz: could not keep your answers: {exc}")
    print()


def _import(session: _Session | None, argument: str | None) -> None:
    """``/import``: ask again which instructions, skills and commands of other coding agents
    to use, every location found included."""
    if argument is not None:
        raise _CommandError(
            "/import takes no argument — it asks which of the instructions, skills and "
            "commands you keep for other coding agents to use."
        )
    found = [item for item in _console_context.find() if not item.location.native]
    if not found:
        _confirm(
            "Found no instructions, skills or commands of other coding agents here or "
            "under ~. JAZ's own are ~/.jaz/AGENTS.md and ~/.jaz/skills, used without asking."
        )
        return
    _require_terminal(
        "/import", f"say what to use in {_console_context.sources_path()}"
    )
    answers = _console_context.read_answers()

    def state(item: _console_context.Found) -> str:
        answer = answers.get(_console_context.key(item.location))
        return "new" if answer is None else "in use" if answer else "not used"

    states = [state(item) for item in found]
    try:
        _ask_about_sources(
            found,
            answers,
            "The instructions, skills and commands you keep for other coding agents:",
            states,
        )
    except OSError as exc:
        raise _CommandError(f"/import: could not keep your answers: {exc}") from exc
    finally:
        if session is not None:
            # Read now, so a skill said yes to is a slash command at once, and given to the
            # agent with the next prompt.
            session.reload_context()
            session.context_changed = True
    used = sum(
        answers.get(_console_context.key(item.location), False) for item in found
    )
    _confirm(
        f"Using {used} of the {len(found)} found. The agent is given them with your next "
        "prompt."
    )


_COMMANDS: dict[str, Any] = {
    "login": _login_command,
    "logout": _logout,
    "model": _model,
    "steps": _steps,
    "copy": _copy,
    "exit": _exit,
}

#: The commands that act on the console's session, which they are handed first.
_SESSION_COMMANDS: dict[str, Any] = {
    "clear": _clear,
    "import": _import,
    "vars": _vars,
    "load": _load,
}

#: What each slash command does, in the few words a suggestion has room for.
_COMMAND_HELP: dict[str, str] = {
    "login": "store an API key for a provider",
    "logout": "remove a provider's stored key",
    "model": "switch the session's model",
    "import": "use instructions and skills of other coding agents",
    "vars": "list the session's variables",
    "steps": "show the last turn's steps again",
    "copy": "copy the last answer, or the last turn's steps",
    "clear": "start a new conversation, keeping the variables",
    "load": "load a saved session as a variable",
    "exit": "end the session",
}


def _command_suggestions(
    text: str, extra: Mapping[str, str] | None = None
) -> list[tuple[str, str]]:
    """What may follow in the command line ``text`` (the line after its ``/``): each a word
    with what it is, for the command's name while that is being typed and then for its one
    argument. ``extra`` adds names to the console's own, each with what it is: the user's
    skills and commands."""
    name, space, argument = text.partition(" ")
    if not space:
        # The console's own first, and a name of the user's that is one of them is its.
        names = _COMMAND_HELP | {
            k: v for k, v in (extra or {}).items() if k not in _COMMAND_HELP
        }
        return [
            (command, about)
            for command, about in names.items()
            if command.startswith(name.lower())
        ]
    words: Iterable[tuple[str, str]]
    if name.lower() in ("login", "logout"):
        words = (
            ("copilot" if provider == _COPILOT_CHOICE else provider, "provider")
            for provider in _PROVIDER_MENU
        )
    elif name.lower() == "model":
        # Spelled as `_model_options` spells them, since an id with no prefix is one on
        # the session's backend (`_split_model_choice`). Every provider's, with or
        # without a key: `/model` says what to do about a missing one.
        session = _console_llm_tag(_authored_settings().get("llm"))
        words = (
            (model if session == "litellm" else f"litellm:{model}", provider)
            for provider, models in _MODEL_MENU.items()
            for model in models
        )
    elif name.lower() == "copy":
        words = (
            ("code", "the last turn's code"),
            ("steps", "its code and output"),
        )
    else:
        words = ()
    typed = argument.strip().lower()
    return [(word, about) for word, about in words if typed in word]


def _run_command(text: str, session: _Session | None = None) -> None:
    """Run one ``/command args`` line — ``/login [provider]``, ``/logout [provider]``,
    ``/model [id]``, ``/import``, ``/vars``, ``/steps``, ``/copy [N]``, ``/clear``,
    ``/load [id]`` or ``/exit``. Backs the ``/`` sigil. ``session`` is the console's, which
    the commands in ``_SESSION_COMMANDS`` act on.

    Raises:
        _CommandError: the command is unknown or could not do what was asked; the console
            prints its message instead of a traceback.
    """
    name, *rest = text.split(maxsplit=1) or [""]
    argument = rest[0].strip() if rest else None
    if (acts := _SESSION_COMMANDS.get(name.lower())) is not None:
        acts(session, argument)
        return
    handler = _COMMANDS.get(name.lower())
    if handler is None:
        raise _CommandError(
            f"/{name}: unknown command — the console has {_COMMAND_LIST}, and a skill "
            f"or command of yours runs as /name once /import uses it."
        )
    handler(argument)


def _first_run_setup() -> None:
    """The first-run setup: ``/login``, then the model menu."""
    try:
        _login_command(None)
    except _CommandError as exc:
        _report(exc)


def build_namespace() -> dict[str, Any]:
    """The console namespace: a fresh module-like namespace with nothing pre-imported.

    ``__name__`` is ``"__console__"``. That is what a class defined at the prompt reads its
    ``__module__`` from; without it the class claims ``"builtins"``, and a class claiming
    ``builtins`` is never bound by :class:`~jaz.hooks.ReturnType`, so
    ``a: Apology <- ...`` fails with a ``NameError`` the agent cannot act on. A consumer
    adding its own bindings writes ``build_namespace() | {...}`` to keep it.
    """
    return {
        # The namespace `exec` runs console lines in, so this is what a class defined at the
        # prompt reads its `__module__` from. Without it `__module__` falls back to
        # "builtins", which is not merely cosmetic: `ReturnType` never binds classes claiming
        # the `builtins` module (they are already reachable in the REPL and
        # rebinding `str`/`list` would shadow the real one), so a session-local class was
        # silently left out and `a: Apology <- ...` still NameError'd — #1311's own repro.
        # "__console__" is the value `code.InteractiveConsole` uses when it builds its own
        # namespace; we pass `locals=` explicitly, which is what bypassed it.
        "__name__": "__console__",
        # Executive call (user, 2026-10-30): nothing else. `jaz`, `invoke`, `jprint` and
        # `ReturnType` were pre-imported; `%`, `<-` and `?` cover what they were for, and a
        # user who wants one writes `import jaz`, as in any Python session.
    }


def _apply_user_settings() -> str | None:
    """Apply ``~/.jaz/settings.json`` to the session config; return an error message if it is
    malformed, else ``None``.

    The persistent settings file is **console-scoped**: it is an ambient baseline for the ``jaz``
    console, NOT for library ``import jaz`` (which stays fully determined by its call site, so code
    written on top of jaz is portable and cannot be broken by a file in someone's home directory).
    So the file is read here, at console startup, rather than in ``Config.__init__``.

    Applied before :func:`_apply_config` so a ``--model`` flag overrides the file, and before any
    invoke so the whole session sees it. On a malformed file the console fails fast: `main` prints
    the returned message (which names the file and the fix) and exits non-zero — you repair the
    file in a text editor.
    """
    # TODO(#1070): on an interactive start, offer to fix the file with the agent, exit, or start on
    # defaults, so the user is not sent to a text editor.
    # `load_user_settings` raises (path + recovery hint) on unreadable/invalid-JSON/non-object and
    # on a blocked key (llm.base_url/api_key); `build_config`/`configure` raise on a value the
    # schema rejects. Both become a returned message rather than a traceback — a broken settings
    # file is a user error, not a jaz bug.
    #
    # A sandbox-loosening key is NOT fatal: `load_user_settings` emits it as a UserWarning (allowed
    # but flagged, per #1047). Capture it here and print to stderr as a non-fatal notice rather than
    # letting Python's default warning filter decide whether the user ever sees it — the whole point
    # is that loosening the sandbox is never silent, and this is the interactive session where the
    # agent's output lands.
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            partials = load_user_settings()
    except ValueError as exc:
        return str(exc)
    for entry in caught:
        print(f"jaz: warning: {entry.message}", file=sys.stderr)
    if not partials:
        return None
    try:
        jaz.configure(**build_config(partials, resolvers=_CONSOLE_RESOLVERS))
    except (TypeError, ValueError) as exc:
        return f"{settings_path()}: {exc}\n{SETTINGS_RECOVERY_HINT}"
    return None


def _apply_config(args: argparse.Namespace) -> None:
    """Translate startup flags into ``jaz.configure(...)`` calls.

    NOTE (doc-vs-reality): the design doc / old example wrote
    ``jaz.configure(model=..., max_cost_budget=...)``, but ``Config`` has no top-level
    ``model`` — it is a constructor parameter of the backend. ``--model`` is a string the user
    typed, so it is compiled through :func:`~jaz._instantiate.build_config` and ``configure``
    receives the built backend. A combined ``"provider/model"`` spelling is carried into the
    request as written; it does NOT select the backend — ``--backend`` does. The other three
    knobs are not ``configure`` fields at all
    and are applied as scoped hooks in :func:`_build_hooks` instead: a USD cost budget
    is ``jaz.hooks.BudgetPool`` and a nesting ceiling is ``jaz.hooks.RecursionLimit``. In
    particular there is no ``max_repl_recursion`` config field — current jaz imposes no
    recursion ceiling except via that opt-in hook (an earlier draft of this console targeted a
    since-removed ``max_repl_recursion`` field; passing it to ``configure`` now raises).
    """
    if args.model is None and args.backend is None:
        return
    # Through the boundary: both flags are authored data (strings a user typed), and config
    # takes only built components.
    #
    # The two flags are applied in ONE build because the llm group is replaced wholesale: a
    # `--backend copilot --model gpt-5-mini` that built the backend and the model separately
    # would leave the second build overwriting the first. `--model` alone
    # keeps the configured backend: a bare Copilot id must not silently become a LiteLLM route.
    # `main` rejects `--backend` without `--model` before this point.
    spec: dict[str, Any] = {
        "backend": (
            args.backend
            if args.backend is not None
            else _console_llm_tag(_authored_settings().get("llm"))
        )
    }
    if args.model is not None:
        spec["model"] = args.model
    llm = build_config({"llm": spec}, resolvers=_CONSOLE_RESOLVERS)["llm"]
    # Whether the id NAMES a real model is the provider's question, answered by the first
    # request; an empty id was already rejected when the backend was built.
    jaz.configure(llm=llm)


def _build_hooks(args: argparse.Namespace) -> list[object]:
    """Build the opt-in hooks from flags. Bare ``jaz`` returns ``[]`` (no hooks).

    ``--max-cost``/``--max-calls`` and ``--max-recursion`` surface as scoped hooks (not
    ``configure`` fields) because on current jaz the underlying knobs *are* hooks: a budget
    is ``jaz.hooks.BudgetPool`` and a nesting ceiling is ``jaz.hooks.RecursionLimit``. Both are
    entered for the whole session / one-shot run by :func:`main` via its ``ExitStack``, so a
    ``--max-recursion 1`` run makes the top agent a leaf (no nested ``jaz.invoke``).
    """
    hooks: list[object] = []
    # One BudgetPool carries both budgets — they are two ceilings on the same pool, not two
    # hooks. --max-calls is the pricing-free ceiling: BudgetPool fails a cost budget closed on
    # a model the backend can't price (ModelPricingUnavailableError), so a calls budget is
    # the way to bound a model too new for the table without disabling enforcement.
    if args.max_cost is not None or args.max_calls is not None:
        from jaz.hooks import BudgetPool

        hooks.append(BudgetPool(cost_budget=args.max_cost, calls_budget=args.max_calls))
    if args.max_recursion is not None:
        from jaz.hooks import RecursionLimit

        hooks.append(RecursionLimit(max_depth=args.max_recursion))
    if args.log is not None:
        from jaz.hooks import FileLogger

        hooks.append(FileLogger(args.log))
    if args.trace:
        # Imported lazily so the `tracing` extra is only needed when --trace is used.
        try:
            from jaz.hooks import JaegerTracing
        except ImportError as exc:  # pragma: no cover - exercised manually
            raise SystemExit(
                "--trace requires the tracing extra. Install it with "
                "`pip install jaz-lang[tracing]` and start a Jaeger collector "
                "(see examples/interactive_repl.py)."
            ) from exc
        hooks.append(JaegerTracing())
    return hooks


def _build_progress(
    args: argparse.Namespace, fullscreen: FullscreenUI | None = None
) -> ConsoleProgress | None:
    """The live progress hook for this run, or ``None`` when it should be off: the one
    ``fullscreen`` draws in its own view, when the session is full-screen.

    Off when ``--no-progress`` is passed or stdout is not a tty (piped/redirected runs get
    clean output with no ANSI/thread overhead). A separate factory (rather than inline in
    ``main``) so the flag→hook mapping is unit-testable like :func:`_build_hooks`; kept
    *out* of ``_build_hooks`` because it is default-ON UI, not an opt-in governance hook.
    """
    # Guard the isatty probe exactly as ConsoleProgress.__init__ does: a replaced/wrapped
    # sys.stdout without an isatty attribute should disable progress, not crash main().
    isatty = getattr(sys.stdout, "isatty", None)
    stdout_is_tty = bool(isatty()) if callable(isatty) else False
    if args.no_progress or not stdout_is_tty:
        return None
    if fullscreen is not None:
        return fullscreen.progress()
    # Only the interactive session contracts a finished turn's steps: it is where `/steps` can
    # be typed to get them back (the same routing as the end of `main`).
    interactive = args.command is None and args.file is None and sys.stdin.isatty()
    return ConsoleProgress(contract=interactive)


def _wants_fullscreen(args: argparse.Namespace) -> bool:
    """Whether this run is an interactive session in the full-screen view
    (:mod:`jaz._console_fullscreen`): one at a terminal, without ``--plain`` or
    ``--no-progress``."""
    # The default at the user's request (2026-11-21: "we should probably make fullscreen the
    # default"), where it had been behind a flag while its gaps are open (#1898, #1899,
    # #1900). Implementation choices, not decided by the user: `--plain` is the way out
    # (TODO(#1903): one that is saved);
    # `--no-progress` means the plain console too, because the view's step display is also
    # what takes an agent's question out of the view to where it can be answered
    # (`_TranscriptProgress.note_output`), and without it the question waited on a keyboard
    # the view was reading; and so do Windows, where the view has not been run, and a
    # terminal that says it cannot place the cursor (`_dumb_terminal`).
    return (
        args.command is None
        and args.file is None
        and not args.plain
        and not args.no_progress
        and sys.stdin.isatty()
        and _is_terminal(sys.stdout)
        and sys.platform != "win32"
        and not _dumb_terminal()
    )


def _is_path_like_command(text: str) -> bool:
    """Whether a ``/`` line's first word contains another ``/`` (``/etc/hosts``)."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return False
    words = stripped[1:].split(maxsplit=1)
    return bool(words) and "/" in words[0]


def _run_oneshot(text: str, namespace: dict[str, Any], *, save: bool = False) -> int:
    """Run a single turn (``-c PROMPT``) and exit.

    A sigil line runs like an interactive line; any other text is treated as a
    bare prompt (implicit ``%``), since the whole point of one-shot mode is to ask one
    thing. ``{...}`` has no live session to bind from, so it resolves against the fresh
    namespace -> undefined-name error (interpolation is effectively disabled here).

    Only ``-c`` uses this path. Piped stdin is *script* input and goes through
    :func:`_run_script_source` (line-by-line, non-sigil lines run as Python), so a bare
    piped line is not treated as a prompt — see that function and :func:`main`.

    A ``/`` line whose first word contains another ``/`` is a path, not a command, so
    ``jaz -c "/etc/hosts: what is in this file?"`` is a prompt.
    """
    # Executive call (user, 2026-10-30): a first word containing `/` makes the line a prompt,
    # the rule Codex uses (`name.contains('/')`,
    # https://github.com/openai/codex/blob/rust-v0.99.0/codex-rs/tui/src/bottom_pane/chat_composer.rs#L2028)
    # and Claude Code applies through its command-name pattern (observed: the name regex
    # `^[a-zA-Z0-9_][a-zA-Z0-9:_-]*$` in the strings of the installed 2.1.309 binary). Any other
    # `/word` stays a command, chosen over treating only known commands as commands (Claude Code's
    # `-p` sends an unknown one to the model, observed in the same binary), so a typo like
    # `/modle x` errors rather than spending an LLM call. A session's text mode reads a line
    # by the same rule (`_parse_sigil`); in its Python mode and in a script a bare line is
    # Python, so a path is never a prompt there.
    # filename="<string>" to match `python -c`, so a traceback from a one-shot turn names its
    # source the way a plain `python -c` would (#713 review).
    console = JazConsole(locals=namespace, filename="<string>", save=save)
    parsed = None if _is_path_like_command(text) else _parse_sigil(text)
    if parsed is None:
        console._run_prompt(text.strip(), None, None)
    else:
        kind, target, rtype, body = parsed
        # A lone `?`/`/`/`%` has an empty body, and there is no block form in one-shot mode,
        # so print a hint and no-op instead. Nonzero exit signals "no turn ran".
        if not body:
            print(_empty_body_hint(kind), file=sys.stderr)
            return 1
        console._run_sigil(kind, target, rtype, body)
    return 1 if console.errored else 0


def _run_script_source(
    contents: str,
    namespace: dict[str, Any],
    filename: str = "<stdin>",
    *,
    save: bool = False,
) -> int:
    """Feed multi-line *script* text through the console preprocessor line-by-line, then flush.

    ``filename`` names the source in tracebacks: the default ``"<stdin>"`` suits piped stdin
    (matching ``cat x | python``), while :func:`_run_file` passes the script's path so a
    ``.jaz`` file reports like ``python file.py`` (line numbers stay statement-relative — see
    :class:`JazConsole`).

    Shared by :func:`_run_file` (a ``.jaz`` path) and the piped-stdin branch of :func:`main`
    so the two are identical: ``cat script.jaz | jaz`` behaves exactly like ``jaz script.jaz``
    — each line is classified for sigils, plain-Python lines run as usual, and a dangling
    trailing prompt is flushed at EOF. Previously piped stdin went through :func:`_run_oneshot`
    and collapsed the whole input into one bare ``invoke(t"...")``, so the same bytes ran with
    very different semantics depending on file-vs-pipe; routing both here removes that surprise
    (the reviewer's "someone piping a ``.jaz`` script would be surprised").

    This is deliberately **not** one-shot semantics: a non-sigil line runs as plain Python
    (it is a *script*, not a single prompt), so ``echo "capital of France" | jaz`` is a Python
    ``SyntaxError``, not an agent turn. Sending one ad-hoc line to the agent is what ``-c`` is
    for (``jaz -c "capital of France"``). Keeping bare-text-as-Python also honors the module's
    "no chat mode where bare text becomes a prompt" principle uniformly across file and pipe.

    Errors are **fatal (settled with the user):** a ``.jaz`` script should mirror
    ``python file.py`` — the first line that raises stops the run and returns a nonzero exit,
    and later lines do **not** execute. This is a deliberate departure from the forgiving
    interactive ``>>>`` loop (which prints the error and keeps going): a script/CI consumer
    must be able to tell a run failed, and it also matches the ``-c``/one-shot path, which
    already returns 1 on error. The alternative — run every line and only exit nonzero at the
    end — was considered and rejected: running lines *after* a failed one is exactly the
    surprise (acting on a half-broken state) that ``python file.py`` avoids by stopping.
    """
    console = JazConsole(locals=namespace, filename=filename, save=save)
    for line in contents.splitlines():
        console.push(line)
        if console.errored:
            return (
                1  # fail fast, like `python file.py`: stop here, don't run later lines
            )
    # A script with no trailing blank line can leave a `\`-continuation or bare-`%` block
    # buffered; flush it so the final turn runs instead of being silently dropped at EOF.
    # flush() runs one last turn, which can itself error — hence the final `errored` check.
    console.flush()
    return 1 if console.errored else 0


def _run_file(path: str, namespace: dict[str, Any], *, save: bool = False) -> int:
    """Execute a script file line-by-line through the console preprocessor, then exit.

    Lets a ``.jaz`` script use the sigil sugar; plain-Python lines run as usual. Multi-line
    Python constructs are supported because :class:`JazConsole` defers to the stdlib
    console's own buffering for non-sigil lines.
    """
    try:
        with open(path) as f:
            contents = f.read()
    except OSError as exc:
        print(f"jaz: cannot open {path!r}: {exc}", file=sys.stderr)
        return 1
    # Pass `path` as the traceback filename (as typed on the command line, like `python
    # file.py`) so a file error names the file, not the piped-stdin default "<stdin>".
    return _run_script_source(contents, namespace, filename=path, save=save)


def _interactive(
    namespace: dict[str, Any],
    fullscreen: FullscreenUI | None = None,
    *,
    save: bool = False,
) -> int:
    """Print the banner, wire up readline history/completion, and enter the console:
    ``fullscreen``'s, when the session is full-screen."""
    # The header is for a person at a terminal, so it is skipped when stdout is not one. The
    # plain-text `banner` below still prints via `interact`. The full-screen session draws
    # the header inside its own view, which would cover one written here.
    #
    # Executive call (user, 2026-11-26): the plain console shows the header at rest ("skip
    # the animation in plain mode"), over turning the terminal's echo off while it plays,
    # letting any key skip it, and animating it anyway. Drawn in place, frame over frame, the
    # header is shifted by any key the terminal echoes meanwhile: Enter moves the cursor down
    # a row, and every later frame lands a row low (observed in pyte 0.8.2 on a pty).
    if sys.stdout.isatty() and fullscreen is None:
        # Every landing ends on the same header, so the one named here makes no difference.
        # One column is left free, as `_banner` leaves one.
        header = _console_header.frame(
            _console_header.LANDINGS[0],
            random.choice(FLAVOR_TEXTS),
            math.inf,
            columns=shutil.get_terminal_size().columns - 1,
            styled=_styled(sys.stdout),
        )
        print(header)

    # First-run setup: an interactive session with no usable LLM runs /login then /model before
    # the banner — every sigil the banner advertises is an LLM call, so advertising them
    # over a session that can only raise AuthenticationError would be a lie. Placed after
    # the art (setup is part of the branded first-run screen, not a pre-flight error) and
    # gated on stdin being a tty: main() only routes tty stdin here, but tests (and embedders)
    # call _interactive directly under a non-tty stdin, where nothing could prompt. A
    # cancelled setup continues into the console — a user who wants a Python-only session may
    # have one.
    if sys.stdin.isatty() and _llm_setup_gap():
        print(
            "No LLM is set up yet — let's fix that first with /login, then /model. "
            "Ctrl-C skips.\n"
        )
        _first_run_setup()
        print()

    # Asked here, with the setup and before the view, so the menu is drawn on the ordinary
    # screen as /login's is. Only at a terminal: a script or a one-shot uses what was said
    # yes to before, and nothing new.
    if sys.stdin.isatty():
        _offer_sources()

    # readline may be unavailable (e.g. on some Windows setups); the console still works.
    # OSError joins it now that the history file lives in a directory we have to create:
    # a read-only or full HOME must cost the user their history, not their console. The old
    # path wrote straight into an existing HOME and so had nothing to fail at this point.
    try:
        import readline

        history_file = _history_file()
        try:
            readline.read_history_file(history_file)
        except FileNotFoundError:
            pass
        readline.set_history_length(1000)
        atexit.register(readline.write_history_file, history_file)
        readline.parse_and_bind("tab: complete")
    except ImportError:  # pragma: no cover - platform dependent
        pass
    # OSError is exercised by test_an_unwritable_home_costs_history_not_the_console,
    # so it stays un-pragma'd; only the platform-dependent ImportError is uncovered.
    except OSError:
        pass

    if fullscreen is not None:
        return fullscreen.run(namespace, save=save)
    banner = _banner(shutil.get_terminal_size().columns, styled=_styled(sys.stdout))
    JazConsole(locals=namespace, mode="text", save=save).interact(
        banner=banner, exitmsg="Goodbye!"
    )
    return 0


# What the banner lists: what to type, and what it does. `None` is a blank line.
# Model setup is ONE row (executive call, user, 2026-08-19: several spellings of "manage my
# LLM" make a harder first screen than one).
#
# Every prompt row after the first has a `{...}`, and the second says what one does: it
# shows the agent the variable in the prompt. The agent has the session's variables with
# or without it, so the row no longer says a variable needs one (implementation choice, not
# decided by the user). Each row is a line a user could type: a placeholder in angle
# brackets could be typed with the brackets.
#
# Executive call (user, 2026-11-23): no row for /steps, or for the full-screen view's click,
# scrolling and text selection, which users usually know already and which cluttered the
# block.
#
# Executive call (user, 2026-11-29): `/vars` has a row ("vars should be part of help panel at
# start"), and the block is drawn in a box ("box/highlight or some kind of UI element around
# it to make it clearer"); how the box is drawn is in `_banner`. Executive call (user,
# 2026-11-30): `/load` has one too ("help panel should mention load").
#
# Executive call (user, 2026-11-26): the rows that use `{doc}` stay with no row that
# defines it ("Leave as is"), over a row that assigns `doc` and over a hint under the
# `NameError` a fresh session gives for them.
#
# The first row is a question as a user would type it, with no variable, since what beta
# testers typed first was one ("why jaz invoke works?", 2026-11-25) and asked that the
# opening "show a longer example for the chat usecase". The rows are kept short enough to
# stand beside what they do inside the box on a terminal 80 columns wide
# (`test_the_banner_puts_each_command_beside_what_it_does_where_they_fit`), which is why the
# `!` row says "a line is Python" rather than "a line runs as Python" (implementation choice,
# not decided by the user).
_BANNER_ROWS: tuple[tuple[str, str] | None, ...] = (
    ("what does jaz.invoke return?", "a line is a prompt for the agent"),
    ("summarize {doc} in two lines", "{braces} show the agent a variable"),
    ("n: int <- how long is {doc}?", "capture a typed result"),
    ("?doc", "show what the agent sees for `doc`"),
    ("!", "Python mode: a line is Python (! returns)"),
    None,
    ("/vars", "list the session's variables"),
    ("/load", "load a saved session as a variable"),
    ("/login  /logout  /model", "manage API keys and the model"),
)


def _banner(columns: int, *, styled: bool) -> str:
    """What an interactive session opens with, laid out for a terminal ``columns`` wide:
    what to type beside what it does, or above it where they do not fit side by side."""
    # Implementation choices, not decided by the user, who asked (2026-11-21) that the block
    # be styled because it was hard to read: wrapped by the terminal at 50 columns, each
    # description broke mid-word under its command. So above `_ANSWER_MIN_WIDTH` columns
    # nothing here is left to the terminal to wrap, and what is typed is coloured as it is
    # when typed, apart from what is said about it.
    #
    # The box is rounded and in the colour of the console's other marks, and hugs the text
    # rather than spanning the terminal (implementation choices, not decided by the user).
    # Where the terminal is too narrow for the box and the narrowest text inside it, the
    # block is drawn without one, since text left to the terminal to wrap would break the
    # box's right edge on every line.
    pairs = [row for row in _BANNER_ROWS if row is not None]
    key_width = max(len(key) for key, _ in pairs)
    boxed = columns - 1 - _BANNER_FRAME >= _ANSWER_MIN_WIDTH
    room = max(columns - 1 - (_BANNER_FRAME if boxed else 0), _ANSWER_MIN_WIDTH)
    beside = room >= 2 + key_width + 2 + max(len(text) for _, text in pairs)

    def typed(key: str, continues: str | None = None) -> str:
        # Coloured as the line would be once typed. A row of several commands is several
        # lines, two spaces apart.
        if not styled:
            return key
        return "  ".join(
            _painted(_line_spans(part, continues, "text")) for part in key.split("  ")
        )

    def stacked(key: str) -> list[str]:
        # A key broken over rows: each row after the first continues what the key is.
        first, *rest = textwrap.wrap(key, room - 2)
        kind = _line_kind(key, None, "text")
        return [typed(first), *(typed(part, kind) for part in rest)]

    title = "Interactive jaz console — ask the agent, with a Python session behind it."
    lines = [
        f"{_SGR_BOLD}{line}{_SGR_RESET}" if styled else line
        for line in textwrap.wrap(title, room)
    ]
    lines.append("")
    for row in _BANNER_ROWS:
        if row is None:
            lines.append("")
        elif beside:
            key, text = row
            lines.append(f"  {typed(key)}{' ' * (key_width - len(key))}  {text}")
        else:
            key, text = row
            lines.extend(f"  {part}" for part in stacked(key))
            lines.extend(
                textwrap.wrap(
                    text, room, initial_indent="      ", subsequent_indent="      "
                )
            )
    lines.extend(["", *textwrap.wrap("Type /exit or Ctrl-D to quit.", room)])
    if not boxed:
        return "\n".join(lines)

    def edge(glyphs: str) -> str:
        return theme.paint("mark", glyphs) if styled else glyphs

    shown = [_text_columns(_SGR_SEQUENCE.sub("", line)) for line in lines]
    inner = max(shown)
    return "\n".join(
        [
            edge(f"╭{'─' * (inner + 2)}╮"),
            *(
                f"{edge('│')} {line}{' ' * (inner - used)} {edge('│')}"
                for line, used in zip(lines, shown, strict=True)
            ),
            edge(f"╰{'─' * (inner + 2)}╯"),
        ]
    )


#: The columns the banner's box adds to each line: an edge and a space on either side.
_BANNER_FRAME = 4


def _positive_float(value: str) -> float:
    """Parse ``value`` as a strictly-positive float, for argparse ``type=``.

    Raises ``argparse.ArgumentTypeError`` for zero, negatives, or non-numbers.
    """
    # Reject <= 0 at parse time: a budget of 0 would abort before the first LLM call
    # (BudgetPool tests `>= budget`, and `0 >= 0`), which reads as "unlimited" to some
    # users but means "abort immediately" — a footgun, not a valid ceiling.
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive number, got {value!r}")
    return parsed


def _positive_int(value: str) -> int:
    """Parse ``value`` as a strictly-positive int, for argparse ``type=``.

    Raises ``argparse.ArgumentTypeError`` for zero, negatives, or non-integers.
    """
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jaz", description="Interactive jaz console.")
    parser.add_argument(
        "--model",
        help=(
            "Model id, as the backend spells it: a provider-prefixed LiteLLM route for the "
            f"default backend (e.g. {_MODEL_MENU['openai'][0]}), or a bare id for the backend named "
            "by --backend (e.g. --backend copilot --model gpt-5-mini). "
            "Without --backend, keeps the configured backend."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=sorted(_CONSOLE_LLM_BACKENDS),
        help=(
            "LLM backend for the session. Defaults to whatever ~/.jaz/settings.json names, "
            "else litellm. 'copilot' needs the jaz-lang[copilot] extra and a signed-in "
            "gh/copilot CLI; it takes no API key."
        ),
    )
    parser.add_argument(
        "--max-cost",
        type=_positive_float,
        help="LLM cost budget in USD for the session (jaz.hooks.BudgetPool).",
    )
    parser.add_argument(
        "--max-calls",
        type=_positive_int,
        help="LLM call-count budget for the session (jaz.hooks.BudgetPool). Needs no "
        "pricing data, so use it to bound a model the backend can't price.",
    )
    parser.add_argument(
        "--max-recursion",
        type=int,
        help="Max nested jaz.invoke recursion depth (jaz.hooks.RecursionLimit).",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Enable Jaeger tracing (requires the `tracing` extra + a Jaeger collector).",
    )
    parser.add_argument("--log", metavar="FILE", help="Write a FileLogger log to FILE.")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the live progress display (spinner + code reveal) during invokes.",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help=(
            "Run the interactive session line by line in the terminal's own scrollback, "
            "instead of in the full-screen view (which --no-progress, Windows and "
            "TERM=dumb turn off too)."
        ),
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save this session to ~/.jaz/sessions (every session is saved otherwise).",
    )
    parser.add_argument(
        "-c",
        dest="command",
        metavar="PROMPT",
        help="Run a single prompt and exit (one-shot mode).",
    )
    parser.add_argument(
        "file", nargs="?", help="Run a script file through the console, then exit."
    )
    return parser


_MIN_PYTHON = (3, 14)


def _python_version_error() -> str | None:
    """Return an error message if the interpreter is too old for the console, else ``None``."""
    # Every *sugar* line — the `% prompt`/`<-`/`?` forms, plus `-c`, which is always a
    # prompt — evaluates its text as a `t"..."` literal (see the module docstring). (Bare lines
    # in a script file or piped stdin run *unchanged* as Python and never become a t-string;
    # but a console whose defining sugar can't compile isn't the product, so the whole console
    # is gated regardless.) t-strings (PEP 750) are a Python 3.14 language feature, so on 3.13
    # and below every prompt raises a SyntaxError pointing at code the user never typed. Gating up
    # front turns that opaque failure into one clear message.
    # requires-python stays >=3.12 on purpose: the jaz *library* still supports 3.12; only
    # this interactive console needs 3.14, so the floor lives here rather than in the metadata.
    if sys.version_info >= _MIN_PYTHON:
        return None
    need = ".".join(str(v) for v in _MIN_PYTHON)
    have = ".".join(str(v) for v in sys.version_info[:3])
    return (
        f"The interactive jaz console requires Python {need}+, but is running under "
        f"Python {have}.\n"
        f"Its conversational shorthand evaluates prompts as t-strings (PEP 750), a Python "
        f"{need} language feature, so on older interpreters every line fails with a cryptic "
        f"SyntaxError.\n"
        f"Relaunch under Python {need}+, e.g. `python{need} -m jaz`."
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``jaz`` console script and ``python -m jaz``.

    Returns an integer exit status (``console_scripts`` calls this with no arguments and
    uses the return value as the process exit code).
    """
    parser = _build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.backend is not None and args.model is None:
        # Rejected here rather than letting the group build with no model, because the two
        # flags set ONE component: naming a backend without an id would start a session whose
        # every turn fails, and no model id is portable across backends (a `openai/gpt-5-mini`
        # route means nothing to copilot), so carrying over the settings.json model would be a
        # worse guess than asking.
        parser.error("--backend needs --model (they configure one backend together)")

    # Gate *after* parse_args: argparse handles `--help`/`--version`/usage errors during
    # parse_args and exits before returning here, so `--help` — exactly what someone reaches
    # for when a command won't start — keeps working on 3.13. Nothing in the parser needs
    # 3.14, and the guard still sits ahead of every path that actually runs input below.
    version_error = _python_version_error()
    if version_error is not None:
        print(version_error, file=sys.stderr)
        return 1

    # Ambient baseline before flags: settings.json first, then `--model` etc. override it. A
    # malformed file fails the console fast (mirrors the version guard) rather than starting on a
    # config the user did not write. Library `import jaz` never reaches here — the file is
    # console-scoped, so a broken ~/.jaz cannot break an `import jaz`.
    settings_error = _apply_user_settings()
    if settings_error is not None:
        print(settings_error, file=sys.stderr)
        return 1

    _apply_config(args)
    # Only an interactive session asks the terminal for its colours: asking reads the
    # terminal, and what was typed ahead of a one-shot or a script is the shell's.
    if _styled(sys.stdout) and args.command is None and args.file is None:
        theme.use(theme.detect(sys.stdin, sys.stdout))
    namespace = build_namespace()
    fullscreen = None
    if _wants_fullscreen(args):
        try:
            from ._console_fullscreen import FullscreenUI
        except ImportError as exc:
            # prompt_toolkit is a dependency, so this is a broken install: said, and the
            # session goes on in the console that needs nothing.
            print(
                f"jaz: the full-screen view cannot start ({exc}); using --plain.",
                file=sys.stderr,
            )
        else:
            fullscreen = FullscreenUI()

    # Enter opt-in hooks (none by default) for the whole session/one-shot run.
    with ExitStack() as stack:
        for hook in _build_hooks(args):
            stack.enter_context(hook)  # type: ignore[arg-type]
        # Live progress display — default-on UI, entered for every path (interactive, -c,
        # file, piped): the tty gate inside _build_progress is what actually decides.
        if (progress := _build_progress(args, fullscreen)) is not None:
            stack.enter_context(progress)

        save = not args.no_save
        if args.command is not None:
            return _run_oneshot(args.command, namespace, save=save)
        if args.file is not None:
            return _run_file(args.file, namespace, save=save)
        # Piped/redirected stdin (non-TTY) with no -c: run it as a script, mirroring
        # `jaz <file>` — so `cat x.jaz | jaz` == `jaz x.jaz` (per-line sigils + EOF flush)
        # rather than collapsing to a single prompt. An ad-hoc one-liner prompt is `-c`.
        if not sys.stdin.isatty():
            return _run_script_source(sys.stdin.read(), namespace, save=save)
        return _interactive(namespace, fullscreen, save=save)


if __name__ == "__main__":
    raise SystemExit(main())
