"""Saved console sessions: what each ``jaz`` session did, written to ``~/.jaz/sessions`` as it
runs and read back as a value.

Every session the ``jaz`` command runs (interactive, a script, piped input or ``-c``) is saved
unless ``--no-save`` is given: one file per session, ``~/.jaz/sessions/<id>.jsonl``, with one
JSON record per line. :func:`load_session` reads one back as a :class:`SavedSession`, whose
turns hold each prompt, the Python the user ran before it, the agent's steps (with the steps of
their sub-invokes under them) and the answer. :func:`list_sessions` lists them.

A saved session is never resumed: a session always starts a new conversation in an empty
namespace, and a loaded session is a variable like any other, for the user and the agent to
read.

Limitations:

- **Values are saved as text.** A step's output is what it printed, an exception is its
  type and message, and an answer that is not a ``str`` is its ``repr``. No variable of
  the session is saved.
- **A step that had not finished when the session ended is not saved**, and neither is a turn's
  answer when the session ended during the turn.
- **A prompt whose text cannot be evaluated is not saved**: one with an undefined ``{name}`` or
  an unpaired brace, or a ``target: T <-`` whose ``T`` fails. A prompt that fails after that,
  before reaching the agent, is saved with its error.
- **Nothing is truncated and nothing is deleted.** A step that printed 100 MB adds 100 MB to the
  file, and loading the session reads it all.
- **A file is written by its own session only.** Each session has a new id, and a session whose
  file already exists when it first writes goes on unsaved. A file deleted while its session
  runs is started again, holding only what comes after.
- **The files are private on POSIX only** (mode 0600, in a 0700 directory). On Windows the
  modes set nothing but the read-only flag.
"""

# On Windows `os.chmod` "can only set the file's read-only flag"
# (https://docs.python.org/3.14/library/os.html#os.chmod); that `os.open`'s mode does no more
# there is inferred from it, not run on Windows.

# Executive calls (user, 2026-11-29), on how sessions are kept, after a comparison with
# Claude Code, Codex, Copilot CLI and OpenCode:
#
# - Saving is on by default, and sessions are kept forever ("saving should be on by default",
#   "keep sessions forever").
# - A session is never resumed and its variables are not restored. Loaded sessions are values
#   in a new session, which always starts a new conversation; there is no `--continue` or
#   `--resume` ("continue and resume are misleading in our new setup where histories are just
#   loaded as vars"). Restoring the namespace lost on two counts, both observed by pickling a
#   sample namespace on CPython 3.14.7 with pickle, cloudpickle 3.1.3 and dill 0.4.1: no library
#   restored every kind of value (a generator and a `sqlite3.Connection` failed under all three),
#   and a function the agent defined came back resolving the real `open` instead of its
#   sandbox's.
# - The agent may read saved sessions and load them without asking ("agent can load without
#   asking"), and the console's session note asks it to look through them.
# - Sub-invokes are saved ("save sub invokes"), and nothing is capped ("let's deal with it if
#   disk ever becomes an issue").
# - A loaded session reaches the agent as any variable does, with no summary pushed to it
#   ("we should keep behavior consistent across variables").
#
# Implementation choices, not decided by the user:
#
# - The format is this module's own JSONL, not ATIF. An ATIF trajectory is one JSON document,
#   a "Root object containing sequential steps array" (the comparison table in
#   https://github.com/harbor-framework/harbor/blob/74cc6312018c349c6bd2400c89a0ac4983ac1085/rfcs/0001-trajectory-format.md#L384),
#   and the RFC defines no append or JSONL form (observed: none found in it at that commit),
#   so a session written as ATIF would be rewritten whole after every record, and a process
#   killed mid-turn would leave nothing of the turn.
#   It also has no place for the console's own records (the user's Python, `/clear`).
#   Appending one line per record is what Claude Code and Codex do (observed: the files under
#   ~/.claude/projects and ~/.codex/sessions on the author's machine, Claude Code 2.1.332 and
#   Codex rust-v0.172.0), and a torn last line costs that line only (`_records` skips it, as
#   Codex skips a line that does not parse:
#   https://github.com/openai/codex/blob/rust-v0.172.0/codex-rs/rollout/src/recorder.rs#L1178).
# - A step's fields are named as `jaz.repl.REPLHistoryEntry`'s are, so code written against
#   `__history__` reads a saved step the same way; `repl_exception` is text here, since an
#   exception object cannot be saved.
# - The file is opened, appended to and closed for each record, so no handle outlives a write
#   and a crash loses at most the record being written. It is fsynced at the end of each turn.
# - The raw message list is not saved, since nothing resumes a session from it.

from __future__ import annotations

import json
import os
import platform
import secrets
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._console_markdown import _INLINE
from ._paths import config_dir, ensure_config_dir
from ._string_utils import safe_repr, summarize_exception
from .hooks import Hook
from .hooks.events._base import Completed
from .repl._types import Continue, Raise, Return

if TYPE_CHECKING:
    from .hooks.effects import Effect
    from .hooks.events import InvokeEnter, InvokeExit, LLMQueryExit, REPLExecExit

#: What a session file's first record says it is, so a reader can refuse a later format.
FORMAT = "jaz-console-session/1"

# How many turns a session's summary shows at each end when it has too many to show all.
_SUMMARY_ENDS = 5
# A summary shows every turn of a session with at most this many.
_SUMMARY_ALL = 2 * _SUMMARY_ENDS + 2
# How much of a prompt or an answer a summary's row shows.
_SUMMARY_TEXT = 72


def sessions_dir() -> Path:
    """Where saved sessions are kept: ``sessions`` in the console's directory (``~/.jaz``)."""
    return config_dir() / "sessions"


def template_text(task: Any) -> str:
    """The prompt text a ``task`` t-string was typed as, ``{expr}`` markers intact; a plain
    string as it is."""
    # Duck-typed on the Template shape (strings/interpolations) rather than importing
    # string.templatelib, which does not exist below 3.14 — this module must stay
    # importable there. A plain string comes from a direct call or a sub-invoke's task, and
    # anything else (a sub-invoke may be given any task) is shown by its repr, as a saved
    # value is. `{{` escapes come back as the literal brace they mean (a display-only
    # divergence from the typed line).
    strings = getattr(task, "strings", None)
    interpolations = getattr(task, "interpolations", None)
    if strings is None or interpolations is None:
        return task if isinstance(task, str) else safe_repr(task)
    parts: list[str] = [strings[0]]
    # strict=True: a Template guarantees len(strings) == len(interpolations) + 1, so a
    # mismatch means a malformed stand-in and should fail loudly, not truncate silently.
    for interp, following in zip(interpolations, strings[1:], strict=True):
        conversion = f"!{interp.conversion}" if interp.conversion else ""
        spec = f":{interp.format_spec}" if interp.format_spec else ""
        parts.append("{" + interp.expression + conversion + spec + "}")
        parts.append(following)
    return "".join(parts)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def error_text(exc: BaseException) -> str:
    """An exception as a saved record holds it: ``Type: message``, or the type alone when the
    message is empty, with an exception group's members on the lines after, each the same."""
    # Decided per exception, since `summarize_exception` keeps the separator of an empty
    # message ("KeyboardInterrupt: ") and a message may itself end in ": ". Laid out as it
    # lays a group out.
    if isinstance(exc, BaseExceptionGroup):
        members = "\n".join(
            f"  {line}"
            for member in exc.exceptions
            for line in error_text(member).splitlines()
        )
        head = type(exc).__name__ + (f": {exc.message}" if exc.message else "")
        return f"{head}\n{members}"
    name, text = type(exc).__name__, summarize_exception(exc)
    return name if text == f"{name}: " else text


class SessionLog:
    """Appends the records of one session to its file, ``<sessions_dir>/<id>.jsonl``.

    The file is created with the first record, so a session that records nothing leaves no
    file. When a write fails, the reason is said once on stderr and the session goes on
    unsaved.

    Args:
        run: How the session runs: ``"interactive"``, ``"script"`` or ``"command"`` (``-c``).
        source: The script's file name for a script, else ``None``.
    """

    def __init__(self, run: str, source: str | None = None) -> None:
        started = datetime.now(UTC)
        #: The session's id, which names its file: when it started, in local time, and six
        #: random hex digits.
        self.id = f"{started.astimezone():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        self.path = sessions_dir() / f"{self.id}.jsonl"
        self._header = {
            "type": "session",
            "format": FORMAT,
            "id": self.id,
            "started": started.isoformat(),
            "cwd": os.getcwd(),
            "run": run,
            "source": source,
            "jaz": _jaz_version(),
            "python": platform.python_version(),
        }
        self._created = False
        self._failed = False
        # Records arrive from the session's thread and from any thread its agent starts.
        self._lock = threading.Lock()

    def write(self, kind: str, **fields: Any) -> None:
        """Append one record of ``kind`` with ``fields`` and the time. Never raises."""
        # `type` first: `list_sessions` tells a prompt's record by how its line starts.
        record = {"type": kind, "time": _now(), **fields}
        with self._lock:
            if self._failed:
                return
            try:
                line = json.dumps(record, default=safe_repr) + "\n"
                if self._created:
                    try:
                        with self._open(create=False) as file:
                            file.write(line)
                        return
                    except FileNotFoundError:
                        # Deleted while the session runs: started again with its header, so
                        # that it is still a session `list_sessions` and `load_session` read.
                        self._created = False
                header = json.dumps(self._header) + "\n"
                with self._open(create=True) as file:
                    file.write(header + line)
                self._created = True
            except (OSError, ValueError) as exc:
                self._fail(exc)

    def sync(self) -> None:
        """Have what was written reach the disk. Never raises."""
        with self._lock:
            if not self._created or self._failed:
                return
            try:
                with self._open(create=False) as file:
                    file.flush()
                    os.fsync(file.fileno())
            except FileNotFoundError:
                pass  # deleted since its last write, which starts it again
            except OSError as exc:
                self._fail(exc)

    def _open(self, *, create: bool) -> Any:
        """The file, open for appending; ``create`` creates it, and fails when it is there."""
        if create:
            ensure_config_dir()
            directory = self.path.parent
            try:
                directory.mkdir()
                # The session files are as private as the credentials beside them: they hold
                # whatever was typed. chmod, since mkdir's mode is masked by the umask.
                directory.chmod(0o700)
            except FileExistsError:
                pass
        # O_EXCL when created: a file of that name already there is another session's. Once
        # created, never O_CREAT, so a file deleted since is not brought back without its header.
        # `newline` keeps a line's end `\n` ("If newline is '' or '\n', no translation takes
        # place", https://docs.python.org/3.14/library/functions.html#open), and O_BINARY
        # keeps the descriptor from adding a `\r` on Windows (inferred from the C runtime's
        # text mode, not run on Windows).
        flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0)
        if create:
            flags |= os.O_CREAT | os.O_EXCL
        descriptor = os.open(self.path, flags, 0o600)
        return open(descriptor, "a", encoding="utf-8", newline="\n")

    def _fail(self, exc: BaseException) -> None:
        self._failed = True
        print(
            f"jaz: this session cannot be saved to {self.path} ({exc}), and goes on unsaved.",
            file=sys.stderr,
        )


def _jaz_version() -> str:
    import jaz

    return jaz.__version__


def _value_text(value: object) -> str:
    """A value as a saved record holds it: a ``str`` as it is, anything else as its repr."""
    return value if isinstance(value, str) else safe_repr(value)


class SessionRecorder(Hook):
    """Writes the steps of a session's turns to its :class:`SessionLog`: each invoke the turn
    runs, sub-invokes included, each step, and how each invoke ended.

    Activated with ``with`` for each turn, so that it reaches the turn's sub-invokes, with
    :attr:`turn` set to the turn's number first. A pure observer: it returns no effects.
    """

    def __init__(self, log: SessionLog) -> None:
        self._log = log
        #: The number of the turn being recorded.
        self.turn = 0
        # Each invoke's last response, until the step it produced has run.
        self._responses: dict[str, dict[str, Any]] = {}

    def on_invoke_enter(self, event: InvokeEnter) -> list[Effect]:
        task = event.inputs.get("task")
        self._log.write(
            "invoke",
            turn=self.turn,
            invoke=event.invoke_id,
            parent=event.parent_invoke_id,
            parent_step=event.parent_repl_iteration,
            task=None if task is None else template_text(task),
        )
        return []

    def on_llm_query_exit(self, event: LLMQueryExit) -> list[Effect]:
        outcome = event.outcome
        if not isinstance(outcome, Completed):
            # No step follows: the invoke ends with the reason, which `on_invoke_exit` keeps.
            self._responses.pop(event.invoke_id, None)
            return []
        response = outcome.result
        try:
            model = event.config.llm.model_info.name
        except Exception:  # noqa: BLE001 - a backend's own code; the record goes on without it
            model = None
        self._responses[event.invoke_id] = {
            "llm_response": response.content or "",
            "model": model,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "cost_usd": response.cost_usd,
        }
        return []

    def on_repl_exec_exit(self, event: REPLExecExit) -> list[Effect]:
        response = self._responses.pop(event.invoke_id, {"llm_response": ""})
        outcome = event.outcome
        output, exception = "", None
        if isinstance(outcome, Completed):
            match outcome.result:
                case Continue(output=printed, exception=error):
                    output = printed
                    exception = None if error is None else error_text(error)
                case Return() | Raise():
                    # As `__history__` records a terminal step: its value or exception is how
                    # the invoke ended, which `on_invoke_exit` writes.
                    pass
        else:
            exception = error_text(outcome.exception)
        self._log.write(
            "step",
            turn=self.turn,
            invoke=event.invoke_id,
            iteration=event.iteration,
            **response,
            repl_output=output,
            repl_exception=exception,
        )
        return []

    def on_invoke_exit(self, event: InvokeExit) -> list[Effect]:
        outcome = event.outcome
        value: str | None = None
        error: str | None = None
        if isinstance(outcome, Completed):
            match outcome.result:
                case Return(return_value=returned):
                    value = _value_text(returned)
                case Raise(exception=raised):
                    error = error_text(raised)
        else:
            error = error_text(outcome.exception)
        self._log.write(
            "invoke_end",
            turn=self.turn,
            invoke=event.invoke_id,
            value=value,
            error=error,
        )
        return []


# -- reading saved sessions ------------------------------------------------------------------


@dataclass(frozen=True)
class PythonRun:
    """A statement the user ran in the session, and what it printed."""

    source: str
    output: str


@dataclass(frozen=True)
class Step:
    """One step of an agent: the model's response, what running it printed, and the
    sub-invokes it started.

    The first three fields are named as ``__history__``'s entries name them.

    Attributes:
        llm_response: The model's full output for the step.
        repl_output: What the step's code printed, with the traceback of an error it raised
            and went on from. ``""`` for the step that ended the invoke.
        repl_exception: That error as text (:func:`error_text`), or ``None``.
        subinvokes: The sub-invokes the step started, in order.
        model: The model that answered, when the backend says.
        cost_usd: What the query cost, when the backend says.
    """

    llm_response: str
    repl_output: str
    repl_exception: str | None
    subinvokes: tuple[Invoke, ...] = ()
    model: str | None = None
    cost_usd: float | None = None


@dataclass(frozen=True)
class Invoke:
    """A sub-invoke a step started: its task, its steps, and how it ended.

    Attributes:
        task: The ``task`` it was given, as text, or ``None`` when it was given none.
        steps: Its steps, in order.
        result: What it returned, as text (a value that is not a ``str`` as its repr), or
            ``None`` when it raised or did not finish.
        error: What it raised or failed with, as text (:func:`error_text`), or ``None``.
    """

    task: str | None
    steps: tuple[Step, ...]
    result: str | None
    error: str | None


@dataclass(frozen=True)
class Turn:
    """One prompt of a saved session and what came of it.

    Attributes:
        prompt: The prompt as it was typed, ``{expr}`` markers intact.
        python: The Python the user ran since the turn before, in order, and each ``/load``,
            as a run whose ``source`` is ``/load <id>``.
        said: What the user said to the agent while the turn ran.
        steps: The agent's steps, in order.
        answer: What the agent returned, as text (a value that is not a ``str`` as its repr),
            or ``None`` when it raised or the turn did not finish.
        error: Why the turn ended without an answer, or ``None``.
        target: The variable the answer was bound to (``target <- prompt``), or ``None``.
        conversation: Which conversation of the session the turn belongs to: ``0`` until the
            first ``/clear``, one more after each.
        time: When the prompt was entered.
    """

    prompt: str
    python: tuple[PythonRun, ...]
    said: tuple[str, ...]
    steps: tuple[Step, ...]
    answer: str | None
    error: str | None
    target: str | None
    conversation: int
    time: datetime


def turn_count(count: int) -> str:
    """``count`` turns, as "1 turn" or "2 turns"."""
    return f"{count} turn{'' if count == 1 else 's'}"


@dataclass(frozen=True, repr=False)
class SavedSession:
    """A saved console session, as :func:`load_session` reads it back.

    Its ``str`` is a summary in Markdown: when and where it ran, and each turn's prompt with
    its answer on the line under it, each cut to one line (the middle turns of a long session
    left out). Read the rest through its attributes.

    Attributes:
        id: The session's id.
        started: When it started.
        cwd: The directory it ran in.
        run: ``"interactive"``, ``"script"`` or ``"command"`` (``jaz -c``).
        turns: Its prompts, in order.
        python_after_last_turn: The Python the user ran after the last prompt, and each
            ``/load``, as :attr:`Turn.python` holds them.
        path: The file it was read from.
    """

    id: str
    started: datetime
    cwd: str
    run: str
    turns: tuple[Turn, ...]
    python_after_last_turn: tuple[PythonRun, ...]
    path: Path = field(compare=False)

    def __str__(self) -> str:
        # Executive call (user, 2026-11-30): the summary is Markdown, so that `?` shows it
        # rendered ("have ?session output in markdown so that it is in a more readable for
        # the user"). Implementation choices, not decided by the user: each answer on a line
        # of its own under its prompt, and the prompt not in bold, since a prompt that opens
        # with a path (`/etc/hosts: ...`) cannot open `**` and would show its markers.
        count = len(self.turns)
        lines = [
            f"**Saved console session `{self.id}`**: {self.run}, started "
            f"{_local(self.started)} in `{_home_relative(self.cwd)}`, "
            f"{turn_count(count)}.",
            "",
        ]
        width = len(str(count))
        hang = " " * (width + 2)
        for index, turn in enumerate(self.turns):
            if count > _SUMMARY_ALL and _SUMMARY_ENDS <= index < count - _SUMMARY_ENDS:
                if index == _SUMMARY_ENDS:
                    left = count - 2 * _SUMMARY_ENDS
                    lines.append(
                        f"{hang}… {left} more turns, "
                        f"`turns[{_SUMMARY_ENDS}:{count - _SUMMARY_ENDS}]` …"
                    )
                continue
            outcome = turn.answer if turn.error is None else f"error: {turn.error}"
            lines.append(f"{index:>{width}}. {_one_markdown_line(turn.prompt)}")
            lines.append(f"{hang}→ {_one_markdown_line(outcome or '(no answer)')}")
        lines += [
            "",
            "Each of `.turns` has `.prompt`, `.python` (what the user ran before it), "
            "`.said`, `.steps` and `.answer` or `.error`; each step has `.llm_response`, "
            "`.repl_output`, `.repl_exception` and `.subinvokes`.",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<SavedSession {self.id}: {turn_count(len(self.turns))}>"


@dataclass(frozen=True)
class SessionInfo:
    """One saved session as :func:`list_sessions` lists it.

    Attributes:
        id: The session's id, which :func:`load_session` takes.
        started: When it started.
        cwd: The directory it ran in.
        run: ``"interactive"``, ``"script"`` or ``"command"``.
        turns: How many prompts it has.
        first_prompt: Its first prompt, or ``None`` when it has none.
        path: Its file.
    """

    id: str
    started: datetime
    cwd: str
    run: str
    turns: int
    first_prompt: str | None
    path: Path = field(compare=False)

    def __str__(self) -> str:
        first = "" if self.first_prompt is None else f"  {_one_line(self.first_prompt)}"
        return (
            f"{self.id}  {_local(self.started)}  {self.turns:>3} "
            f"{'turn' if self.turns == 1 else 'turns':<5}  "
            f"{_home_relative(self.cwd)}{first}"
        )

    __repr__ = __str__


class SessionList(tuple[SessionInfo, ...]):
    """The saved sessions :func:`list_sessions` found, newest first; its ``str`` is one line
    each."""

    __slots__ = ()

    def __str__(self) -> str:
        if not self:
            return "No saved console sessions."
        return "\n".join(map(str, self))


def list_sessions(all_directories: bool = False) -> SessionList:
    """List the saved console sessions, newest first: each one's id, when it started, how many
    turns it has, the directory it ran in and its first prompt.

    Args:
        all_directories: List the sessions of every directory, not only those that ran in the
            current one.

    Returns:
        A tuple of :class:`SessionInfo`; ``load_session(info.id)`` (or ``load_session(info)``)
        reads one.
    """
    here = os.getcwd()
    found: list[SessionInfo] = []
    for path in _session_files():
        info = _read_info(path)
        if info is not None and (all_directories or info.cwd == here):
            found.append(info)
    found.sort(key=lambda info: info.started, reverse=True)
    return SessionList(found)


def load_session(session: str | SessionInfo) -> SavedSession:
    """Read a saved console session back: its prompts, the Python the user ran, the agent's
    steps (sub-invokes under the step that started them) and its answers.

    Args:
        session: The session's id, a prefix of it that only one id starts with, or a
            :class:`SessionInfo` from :func:`list_sessions`.

    Raises:
        LookupError: No saved session has that id, or more than one starts with it.
        ValueError: The file is not a session this version of jaz can read.
    """
    if isinstance(session, SessionInfo):
        return _read_session(session.path)
    wanted = str(session).strip()
    exact = sessions_dir() / f"{wanted}.jsonl"
    if wanted and "/" not in wanted and exact.is_file():
        return _read_session(exact)
    matches = [
        path for path in _session_files() if wanted and path.stem.startswith(wanted)
    ]
    if len(matches) == 1:
        return _read_session(matches[0])
    if not matches:
        raise LookupError(
            f"No saved console session has the id {wanted!r}: list_sessions() lists them "
            "(list_sessions(all_directories=True) for every directory's)."
        )
    names = ", ".join(sorted(path.stem for path in matches))
    raise LookupError(f"More than one saved session starts with {wanted!r}: {names}.")


def _session_files() -> list[Path]:
    try:
        return [path for path in sessions_dir().glob("*.jsonl") if path.is_file()]
    except OSError:
        return []


def _records(path: Path) -> Iterator[dict[str, Any]]:
    """The records of a session file, in order; a line that does not parse is skipped, as a
    session that ended while writing one leaves its last line cut short."""
    with open(path, encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def _header(path: Path, first: dict[str, Any] | None) -> dict[str, Any]:
    if first is None or first.get("type") != "session":
        raise ValueError(f"{path} is not a saved console session.")
    if first.get("format") != FORMAT:
        raise ValueError(
            f"{path} is a saved session in the format {first.get('format')!r}, which this "
            f"version of jaz cannot read ({FORMAT!r})."
        )
    return first


def _read_info(path: Path) -> SessionInfo | None:
    """What :func:`list_sessions` shows of the session in ``path``, or ``None`` when it is not
    one this version can read."""
    try:
        with open(path, encoding="utf-8") as file:
            header = _header(path, json.loads(file.readline() or "null"))
            turns, first_prompt = 0, None
            for line in file:
                # Only a prompt's record is parsed: a session's steps can be most of its file.
                if not line.startswith('{"type": "prompt"'):
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                turns += 1
                if first_prompt is None:
                    first_prompt = record.get("text")
    except (OSError, ValueError):
        return None
    return SessionInfo(
        id=header["id"],
        started=_parse_time(header["started"]),
        cwd=header.get("cwd", ""),
        run=header.get("run", ""),
        turns=turns,
        first_prompt=first_prompt,
        path=path,
    )


@dataclass
class _InvokeRecords:
    task: str | None
    parent: str | None
    parent_step: int | None
    steps: list[dict[str, Any]] = field(default_factory=list)
    children: list[str] = field(default_factory=list)
    end: dict[str, Any] | None = None


@dataclass
class _TurnRecords:
    prompt: dict[str, Any]
    python: list[PythonRun]
    conversation: int
    said: list[str] = field(default_factory=list)
    root: str | None = None
    failed: str | None = None


def _read_session(path: Path) -> SavedSession:
    records = _records(path)
    header = _header(path, next(records, None))
    turns: list[_TurnRecords] = []
    by_number: dict[int, _TurnRecords] = {}
    invokes: dict[str, _InvokeRecords] = {}
    python: list[PythonRun] = []
    conversation = 0
    for record in records:
        kind = record.get("type")
        number = record.get("turn")
        turn = by_number.get(number) if isinstance(number, int) else None
        if kind == "python":
            python.append(PythonRun(record.get("source", ""), record.get("output", "")))
        elif kind == "load":
            loaded, name = record.get("session"), record.get("name")
            python.append(PythonRun(f"/load {loaded}", f"bound `{name}` to it\n"))
        elif kind == "clear":
            conversation += 1
        elif kind == "prompt" and isinstance(number, int):
            turn = by_number[number] = _TurnRecords(record, python, conversation)
            turns.append(turn)
            python = []
        elif kind == "said" and turn is not None:
            turn.said.append(record.get("text", ""))
        elif kind == "turn_failed" and turn is not None:
            turn.failed = record.get("error")
        elif kind == "invoke":
            identity = record.get("invoke")
            if not isinstance(identity, str):
                continue
            parent = record.get("parent")
            invokes[identity] = _InvokeRecords(
                record.get("task"), parent, record.get("parent_step")
            )
            if parent is None:
                if turn is not None and turn.root is None:
                    turn.root = identity
            elif parent in invokes:
                invokes[parent].children.append(identity)
        elif kind in ("step", "invoke_end"):
            target = invokes.get(record.get("invoke"))  # type: ignore[arg-type]
            if target is None:
                continue
            if kind == "step":
                target.steps.append(record)
            else:
                target.end = record

    def steps_of(identity: str) -> tuple[Step, ...]:
        node = invokes[identity]
        built = []
        for step in node.steps:
            children = tuple(
                invoke_of(child)
                for child in node.children
                if invokes[child].parent_step == step.get("iteration")
            )
            built.append(
                Step(
                    llm_response=step.get("llm_response") or "",
                    repl_output=step.get("repl_output") or "",
                    repl_exception=step.get("repl_exception"),
                    subinvokes=children,
                    model=step.get("model"),
                    cost_usd=step.get("cost_usd"),
                )
            )
        return tuple(built)

    def invoke_of(identity: str) -> Invoke:
        node = invokes[identity]
        result, error = _ending(node.end, None)
        return Invoke(node.task, steps_of(identity), result, error)

    built_turns = []
    for turn in turns:
        root = turn.root
        steps = steps_of(root) if root is not None else ()
        answer, error = _ending(
            invokes[root].end if root is not None else None, turn.failed
        )
        built_turns.append(
            Turn(
                prompt=turn.prompt.get("text", ""),
                python=tuple(turn.python),
                said=tuple(turn.said),
                steps=steps,
                answer=answer,
                error=error,
                target=turn.prompt.get("target"),
                conversation=turn.conversation,
                time=_parse_time(turn.prompt.get("time")),
            )
        )
    return SavedSession(
        id=header["id"],
        started=_parse_time(header["started"]),
        cwd=header.get("cwd", ""),
        run=header.get("run", ""),
        turns=tuple(built_turns),
        python_after_last_turn=tuple(python),
        path=path,
    )


def _ending(
    end: dict[str, Any] | None, failed: str | None
) -> tuple[str | None, str | None]:
    """An invoke's answer and error from its end record, or from what its turn's record
    says when it has none."""
    if end is not None:
        return end.get("value"), end.get("error")
    return None, failed or "It did not finish."


def _parse_time(text: object) -> datetime:
    try:
        return datetime.fromisoformat(str(text))
    except ValueError:
        return datetime.fromtimestamp(0, UTC)


def _local(moment: datetime) -> str:
    return f"{moment.astimezone():%Y-%m-%d %H:%M}"


def _home_relative(path: str) -> str:
    home = str(Path.home())
    if path == home:
        return "~"
    return "~" + path[len(home) :] if path.startswith(home + os.sep) else path


def _one_line(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= _SUMMARY_TEXT else flat[: _SUMMARY_TEXT - 1] + "…"


#: What closes each kind of inline Markdown the summary's renderer reads; a code span is closed
#: by the run of backticks that opened it.
_CLOSERS = {"code": "", "bold": "**", "italic": "*", "strike": "~~"}


def _one_markdown_line(text: str) -> str:
    """``text`` on one line, as :func:`_one_line` cuts it, with the code span or emphasis the
    cut falls inside closed after the ``…``, so that it renders rather than showing its mark."""
    flat = " ".join(text.split())
    keep = _SUMMARY_TEXT - 1
    if len(flat) <= _SUMMARY_TEXT:
        return flat
    # The renderer's own pattern decides what is open at the cut: a mark it would not read as
    # one, such as the `**` of `f(**kwargs)` with no closing `**`, is left as it is.
    for found in _INLINE.finditer(flat):
        if found.start() >= keep:
            break
        if found.end() <= keep:
            continue
        kind = next((kind for kind in _CLOSERS if found.group(kind) is not None), None)
        if kind is None:
            break  # a link, which no mark closes
        start, end = found.span(kind)
        if keep <= start:
            # The cut falls in the opening mark: the text stops before it.
            return flat[: found.start()] + "…"
        closer = _CLOSERS[kind] or found.group("ticks")
        return flat[: min(keep, end)] + "…" + closer
    return flat[:keep] + "…"
