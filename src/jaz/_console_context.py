"""What the console's agent is given from the files a user keeps for coding agents.

Claude Code, Codex, GitHub Copilot, Cursor and Gemini CLI each read instructions, skills and
commands from files of their own. The ``jaz`` console finds those files and, once the user
says so, uses them too, along with its own: ``~/.jaz/AGENTS.md`` and the skills in
``~/.jaz/skills``.

A *location* is one file of instructions, or one directory of rules, skills or commands. JAZ's
own locations are always used. Every other is used only once the user has said yes to it: an
interactive session asks about each location it finds that it has not asked about before, and
``/import`` asks about all of them again. The answers are kept in ``~/.jaz/sources.json``,
by the location's path, so a project's files are asked about once per project. A location
is read where it is each time a conversation starts, so an edit made for another agent
reaches the next conversation in JAZ.

What the agent is given, on the first turn of a conversation:

- ``console_instructions``: the text of each instructions file in use, the user's own first
  and then the project's from its root down to the working directory, each followed by the
  files its ``@path`` imports name. Rules that apply to some files only are listed by path,
  with what they apply to, for the agent to read when it works on such a file.
- ``console_skills``: each skill's name, description and the path of its ``SKILL.md``, which
  the agent reads when a request matches the description.

A command, and a skill, is also a slash command: ``/name args`` runs a turn on the command's
text, or on the skill's ``SKILL.md``, with ``args`` filled in as the tool it was written for
fills them in.

Limitations:

- The instructions are one input, which a console turn keeps up to 200,000 characters, or
  to the cap set for the session's protocol where one was set, and what is over it is cut
  from the middle. The agent is given each file's path, to read what was cut. A protocol the
  console cannot rebuild with another cap (one whose ``__init__`` takes ``**kwargs``, say)
  keeps its own.
- A rule for some files only is listed, not matched: the agent is asked to read it before
  working on a file it names, and nothing checks that it does.
- Instructions files below the working directory are not read, where Claude Code and Gemini
  CLI read one when a file in its directory is first touched.
- A ``@path`` import in a project's file is followed only to a file inside the project.
- Claude Code's plugin skills, MCP servers, subagents, hooks and permission settings are not
  read.
- A command's shell and file injections (Claude Code's ``!`cmd```, Gemini CLI's ``!{cmd}`` and
  ``@{path}``) reach the agent as written, and are not run first.
- Frontmatter is read by a parser of the part of YAML these files use: ``key: value`` lines,
  quoted values, ``|`` and ``>`` blocks, and lists. A value it cannot read is skipped.
"""

# Executive calls (user, 2026-11-27), from the plan put to them:
# - Files are read where they live, every conversation, and JAZ remembers only which locations
#   the user said yes to. Chosen over copying them into ~/.jaz once, which would drift from the
#   copy the other tool keeps reading.
# - Instructions, skills and commands come over in one change, over instructions and skills
#   alone with commands later.
# - JAZ has a home of its own, ~/.jaz/AGENTS.md and ~/.jaz/skills, used without asking. A
#   project's are the shared AGENTS.md and .agents/skills, which other tools read too, so JAZ
#   adds no file name to a repository. Chosen over no home of its own.
# - Every location but JAZ's own is asked about, the user's own files under ~ as much as a
#   project's, over loading what is under ~ without asking. The console's agent runs with an
#   open sandbox and no approval of its steps, so a cloned repository's AGENTS.md or skills
#   would steer code that runs unasked; the Agent Skills client guide recommends the same gate
#   (https://agentskills.io/client-implementation/adding-skills-support#trust-considerations).
#
# Where each tool keeps what, from its docs (fetched 2026-11-26):
# - Claude Code: CLAUDE.md, .claude/CLAUDE.md, CLAUDE.local.md in the working directory and
#   each ancestor, ~/.claude/CLAUDE.md, `@path` imports to four hops, skipped in code
#   (https://code.claude.com/docs/en/memory#choose-where-to-put-claude-md-files,
#   #import-additional-files); .claude/rules/**/*.md with `paths`
#   (https://code.claude.com/docs/en/memory#path-specific-rules); skills in ~/.claude/skills
#   and .claude/skills up to the repository root, `disable-model-invocation`,
#   `user-invocable`, `arguments`, and the substitutions `$ARGUMENTS`, `$ARGUMENTS[N]`, `$N`
#   (0-based), `$name`, `${CLAUDE_SKILL_DIR}`, with `ARGUMENTS: <value>` appended when no
#   placeholder takes the arguments
#   (https://code.claude.com/docs/en/skills#choose-where-skills-load,
#   #frontmatter-reference, #available-string-substitutions); .claude/commands/**/*.md, a
#   subdirectory a `:` prefix, and a skill beats a command of the same name
#   (https://code.claude.com/docs/en/skills#how-a-skill-gets-its-command-name,
#   #resolve-skills-that-share-a-name). ~/.claude/commands is inferred, not documented: the
#   pages name only the project's .claude/commands.
# - Codex: $CODEX_HOME (~/.codex) AGENTS.override.md else AGENTS.md; in each directory from
#   the git root down to the working directory, AGENTS.override.md else AGENTS.md, root first
#   (https://learn.chatgpt.com/docs/agent-configuration/agents-md#how-codex-discovers-guidance);
#   skills in .agents/skills from the working directory up to the root and in ~/.agents/skills
#   (https://learn.chatgpt.com/docs/build-skills#where-codex-loads-local-skills); prompts in
#   ~/.codex/prompts/*.md, top level only, `$1`-`$9` (1-based), `$ARGUMENTS`, `$NAME` from
#   `NAME=value`, `$$` for `$` (https://learn.chatgpt.com/docs/custom-prompts).
#   ~/.codex/skills is read because Cursor reads it for compatibility
#   (https://cursor.com/docs/skills#skill-directories); Codex's own page lists no such place.
# - GitHub Copilot: .github/copilot-instructions.md, .github/instructions/**/*.instructions.md
#   with `applyTo` (https://docs.github.com/en/copilot/how-tos/configure-custom-instructions/add-repository-instructions);
#   $COPILOT_HOME (~/.copilot) copilot-instructions.md and instructions/
#   (https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-custom-instructions#types-of-custom-instructions);
#   skills in .github/skills and ~/.copilot/skills
#   (https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-skills).
#   Prompt files (.github/prompts) are not read: they run only in VS Code's Local harness,
#   which VS Code deprecates in favour of skills
#   (https://code.visualstudio.com/docs/agent-customization/prompt-files).
# - Cursor: .cursor/rules/**/*.mdc with `alwaysApply`, `globs`, `description`
#   (https://cursor.com/docs/rules#rule-anatomy); skills in .cursor/skills and ~/.cursor/skills
#   (https://cursor.com/docs/skills#skill-directories); commands in .cursor/commands
#   (https://cursor.com/changelog/1-6) and ~/.cursor/commands
#   (https://cursor.com/docs/customize-cursor). How a Cursor command takes arguments is not in
#   the docs fetched, so the arguments are appended (inferred).
# - Gemini CLI: ~/.gemini/GEMINI.md and GEMINI.md in the working directory and its parents,
#   `@file` imports (https://geminicli.com/docs/cli/gemini-md/,
#   https://geminicli.com/docs/reference/memport/); skills in .gemini/skills and
#   ~/.gemini/skills (https://geminicli.com/docs/cli/skills/#discovery-tiers); commands in
#   .gemini/commands/**/*.toml and ~/.gemini/commands, `prompt` and `description`, a
#   subdirectory a `:` prefix, `{{args}}`, and the typed command appended after a blank line
#   when the prompt has no `{{args}}` (https://geminicli.com/docs/cli/custom-commands/).
# - .cursorrules and .windsurfrules are the legacy single-file rules Claude Code's `/init`
#   still imports (https://code.claude.com/docs/en/memory#migrate-instructions-from-other-tools).
#
# Implementation choices, not decided by the user:
# - Where two skills, or two commands, share a name, the more specific location wins: a
#   project's over the user's, a deeper directory's over the root's, and JAZ's own over another
#   tool's under ~. The tools disagree: Claude Code prefers the user's
#   (https://code.claude.com/docs/en/skills#resolve-skills-that-share-a-name), Gemini CLI the
#   project's (https://geminicli.com/docs/cli/skills/#precedence-and-aliases), and Codex lists
#   both (https://learn.chatgpt.com/docs/build-skills#where-codex-loads-local-skills). This is the order
#   instructions are read in, where the later file wins.
# - The agent is given absolute paths, or paths relative to the working directory, and never
#   `~/...`, which `open` does not expand.
# - A malformed sources.json is reported and read as no answers, where a malformed
#   settings.json stops the console (`jaz._user_settings`): with no answers nothing but JAZ's
#   own files is used, so the failure is the safe one.

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ._paths import config_dir, ensure_config_dir

Kind = Literal["instructions", "rules", "skills", "commands"]

#: Filename of the answers, within the per-user jaz directory.
_SOURCES_FILENAME = "sources.json"

#: The largest file read. Claude Code skips a CLAUDE.md over 4 MiB
#: (https://code.claude.com/docs/en/memory#how-claude-md-files-load).
_MAX_FILE_BYTES = 4 * 1024 * 1024

#: How many hops of `@path` imports are followed
#: (https://code.claude.com/docs/en/memory#import-additional-files).
_MAX_IMPORT_HOPS = 4

#: How deep below a skills directory a SKILL.md is looked for, and how many directories at
#: most: the bounds the Agent Skills client guide suggests
#: (https://agentskills.io/client-implementation/adding-skills-support#where-to-scan).
_MAX_SKILL_DEPTH = 4
_MAX_SKILL_DIRS = 2000

#: The longest description shown to the agent: the Agent Skills limit
#: (https://agentskills.io/specification#frontmatter).
_MAX_DESCRIPTION = 1024


@dataclass(frozen=True)
class Location:
    """One file of instructions, or one directory of rules, skills or commands."""

    path: Path
    kind: Kind
    tool: str
    scope: Literal["user", "project"]
    #: Whose rules its files follow: "claude", "codex", "copilot", "cursor", "gemini", or
    #: "plain" for a file no tool's rules apply to.
    flavor: str
    #: JAZ's own location, used without asking.
    native: bool = False


@dataclass(frozen=True)
class Skill:
    """A skill: a ``SKILL.md`` and the directory it is in."""

    name: str
    description: str
    path: Path
    location: Location
    #: Listed for the agent to use on its own (Claude Code's ``disable-model-invocation``).
    listed: bool = True
    #: Startable as ``/name`` (Claude Code's ``user-invocable``).
    invocable: bool = True
    arguments: tuple[str, ...] = ()


@dataclass(frozen=True)
class Command:
    """A custom command: a prompt the user starts as ``/name args``."""

    name: str
    description: str
    path: Path
    location: Location
    body: str
    arguments: tuple[str, ...] = ()


@dataclass(frozen=True)
class Rule:
    """A rule for some files only: its path, and the globs or description it applies by."""

    path: Path
    applies_to: str


@dataclass(frozen=True)
class _Section:
    path: Path
    text: str
    imported_by: Path | None = None


@dataclass
class Context:
    """What the locations in use give the agent, read for one conversation."""

    cwd: Path
    project_root: Path
    sections: list[_Section] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    skills: dict[str, Skill] = field(default_factory=dict)
    commands: dict[str, Command] = field(default_factory=dict)
    #: What could not be read, one line each.
    problems: list[str] = field(default_factory=list)

    @property
    def instructions_text(self) -> str | None:
        """The ``console_instructions`` input, or ``None`` when there is nothing to give."""
        if not self.sections and not self.rules:
            return None
        parts = [_INSTRUCTIONS_LEAD]
        for section in self.sections:
            by = (
                ""
                if section.imported_by is None
                else f' imported_by="{self.shown(section.imported_by)}"'
            )
            parts.append(
                f'<file path="{self.shown(section.path)}"{by}>\n'
                f"{section.text.strip()}\n</file>"
            )
        if self.rules:
            listing = (
                f"- `{self.shown(rule.path)}`: {rule.applies_to}" for rule in self.rules
            )
            parts.append("\n".join([_RULES_LEAD, *listing]))
        return "\n\n".join(parts)

    @property
    def skills_text(self) -> str | None:
        """The ``console_skills`` input, or ``None`` when no skill is listed."""
        listed = [skill for skill in self.skills.values() if skill.listed]
        if not listed:
            return None
        lines = [_SKILLS_LEAD, ""]
        for skill in sorted(listed, key=lambda s: s.name):
            description = " ".join(skill.description.split())
            if len(description) > _MAX_DESCRIPTION:
                description = description[: _MAX_DESCRIPTION - 1] + "…"
            lines.append(f"- `{skill.name}` ({self.shown(skill.path)}): {description}")
        return "\n".join(lines)

    @property
    def slash_names(self) -> dict[str, str]:
        """Each name startable as ``/name``, with what it is in a few words."""
        names = {
            name: _short(command.description) or "command"
            for name, command in self.commands.items()
        }
        names |= {
            name: _short(skill.description) or "skill"
            for name, skill in self.skills.items()
            if skill.invocable
        }
        return dict(sorted(names.items()))

    def invocation(self, name: str, arguments: str) -> str | None:
        """The prompt that ``/name arguments`` runs, or ``None`` when ``name`` is neither a
        skill nor a command in use."""
        key = name.lower()
        skill = self.skills.get(key)
        if skill is not None and skill.invocable:
            return self._skill_prompt(skill, arguments)
        command = self.commands.get(key)
        if command is not None:
            return _fill(
                command.location.flavor,
                command.body,
                arguments,
                command.name,
                command.arguments,
                skill_dir=None,
                project_dir=self.project_root,
            )
        return None

    def _skill_prompt(self, skill: Skill, arguments: str) -> str:
        text = _read(skill.path) or ""
        _, body = split_frontmatter(text)
        body = _fill(
            "claude" if skill.location.flavor == "claude" else "plain",
            body.strip(),
            arguments,
            skill.name,
            skill.arguments,
            skill_dir=skill.path.parent,
            project_dir=self.project_root,
        )
        return _SKILL_PROMPT.format(
            name=skill.name,
            path=self.shown(skill.path),
            directory=self.shown(skill.path.parent),
            body=body.strip(),
        )

    def shown(self, path: Path) -> str:
        """``path`` as the agent is given it: relative to the working directory when it is
        under it, otherwise absolute."""
        try:
            return path.relative_to(self.cwd).as_posix()
        except ValueError:
            return path.as_posix()


_INSTRUCTIONS_LEAD = (
    "The instructions the user keeps for coding agents, from the files below, which are "
    "the user's own and the project's. Follow them as you would the user's words, where "
    "they apply to your work here: where one names another agent's tool (Bash, Read, Edit, "
    "...), do the same in Python. A later file is more specific than an earlier one and "
    "wins where they disagree. Each file is at its path, so a part left out of this input "
    "can be read there."
)

_RULES_LEAD = (
    "These rules apply to some files only. Before you work on a file one of them applies "
    "to, read the rule's file and follow it."
)

_SKILLS_LEAD = (
    "The skills the user keeps for coding agents: instructions for a kind of task, each in "
    "a SKILL.md. When a request matches a skill's description, read its SKILL.md before you "
    "start and follow it. A path in a skill is relative to its directory, and where a skill "
    "names another agent's tool (Bash, Read, Edit, ...), do the same in Python. The user "
    "can also start a skill as `/name`, which gives you its SKILL.md in the request."
)

_SKILL_PROMPT = (
    "The user started the skill `{name}`. Follow it. Its SKILL.md, at {path}, is below; a "
    "path in it is relative to {directory}.\n\n<skill>\n{body}\n</skill>"
)


def _short(description: str) -> str:
    """The first sentence of ``description``, cut to fit a suggestion."""
    first = " ".join(description.split())
    first = re.split(r"(?<=[.!?])\s", first, maxsplit=1)[0]
    return first if len(first) <= 60 else first[:59] + "…"


# ---------------------------------------------------------------------------
# Where the files are
# ---------------------------------------------------------------------------


def _home() -> Path:
    return Path.home()


def _tool_home(variable: str, default: str) -> Path:
    # An empty variable means "not set", as `JAZ_CONFIG_DIR` does (`jaz._paths`).
    return Path(os.environ.get(variable) or default).expanduser()


def project_root(cwd: Path) -> Path:
    """The git root above ``cwd``, or ``cwd`` itself when it is in no repository."""
    for directory in (cwd, *cwd.parents):
        if (directory / ".git").exists():
            return directory
    return cwd


def _project_dirs(cwd: Path) -> list[Path]:
    """The directories from the project's root down to ``cwd``, root first."""
    root = project_root(cwd)
    dirs = [cwd]
    while dirs[-1] != root and dirs[-1].parent != dirs[-1]:
        dirs.append(dirs[-1].parent)
    return dirs[::-1]


def _candidates(cwd: Path, home: Path) -> Iterator[Location]:
    """Every location JAZ looks at, in the order they are read: the user's first, JAZ's own
    last among them, then the project's from its root down."""
    codex = _tool_home("CODEX_HOME", str(home / ".codex"))
    copilot = _tool_home("COPILOT_HOME", str(home / ".copilot"))
    jaz_home = config_dir()

    def user(path: Path, kind: Kind, tool: str, flavor: str) -> Location:
        return Location(path, kind, tool, "user", flavor)

    yield user(home / ".claude" / "CLAUDE.md", "instructions", "Claude Code", "claude")
    yield user(
        _first(codex / "AGENTS.override.md", codex / "AGENTS.md"),
        "instructions",
        "Codex",
        "codex",
    )
    yield user(home / ".gemini" / "GEMINI.md", "instructions", "Gemini CLI", "gemini")
    yield user(
        copilot / "copilot-instructions.md", "instructions", "GitHub Copilot", "copilot"
    )
    yield user(home / ".claude" / "rules", "rules", "Claude Code", "claude")
    yield user(copilot / "instructions", "rules", "GitHub Copilot", "copilot")
    yield user(home / ".claude" / "skills", "skills", "Claude Code", "claude")
    yield user(
        home / ".agents" / "skills",
        "skills",
        "Codex, Cursor, Gemini CLI, Copilot",
        "plain",
    )
    yield user(codex / "skills", "skills", "Codex", "plain")
    yield user(copilot / "skills", "skills", "GitHub Copilot", "plain")
    yield user(home / ".cursor" / "skills", "skills", "Cursor", "plain")
    yield user(home / ".gemini" / "skills", "skills", "Gemini CLI", "plain")
    yield user(home / ".claude" / "commands", "commands", "Claude Code", "claude")
    yield user(codex / "prompts", "commands", "Codex", "codex")
    yield user(home / ".cursor" / "commands", "commands", "Cursor", "cursor")
    yield user(home / ".gemini" / "commands", "commands", "Gemini CLI", "gemini")
    yield Location(
        jaz_home / "AGENTS.md", "instructions", "JAZ", "user", "plain", native=True
    )
    yield Location(jaz_home / "skills", "skills", "JAZ", "user", "plain", native=True)

    root = project_root(cwd)
    for directory in _project_dirs(cwd):

        def project(path: str, kind: Kind, tool: str, flavor: str) -> Location:
            return Location(directory / path, kind, tool, "project", flavor)  # noqa: B023 - used at once

        agents = _first(directory / "AGENTS.override.md", directory / "AGENTS.md")
        yield Location(agents, "instructions", "AGENTS.md", "project", "codex")
        yield project("CLAUDE.md", "instructions", "Claude Code", "claude")
        yield project(".claude/CLAUDE.md", "instructions", "Claude Code", "claude")
        yield project("CLAUDE.local.md", "instructions", "Claude Code", "claude")
        yield project("GEMINI.md", "instructions", "Gemini CLI", "gemini")
        if directory == root:
            yield project(
                ".github/copilot-instructions.md",
                "instructions",
                "GitHub Copilot",
                "copilot",
            )
            yield project(".cursorrules", "instructions", "Cursor", "plain")
            yield project(".windsurfrules", "instructions", "Windsurf", "plain")
            yield project(".github/instructions", "rules", "GitHub Copilot", "copilot")
            yield project(".cursor/rules", "rules", "Cursor", "cursor")
        yield project(".claude/rules", "rules", "Claude Code", "claude")
        yield project(".claude/skills", "skills", "Claude Code", "claude")
        yield project(
            ".agents/skills", "skills", "Codex, Cursor, Gemini CLI, Copilot", "plain"
        )
        yield project(".github/skills", "skills", "GitHub Copilot", "plain")
        yield project(".cursor/skills", "skills", "Cursor", "plain")
        yield project(".gemini/skills", "skills", "Gemini CLI", "plain")
        yield project(".claude/commands", "commands", "Claude Code", "claude")
        yield project(".cursor/commands", "commands", "Cursor", "cursor")
        yield project(".gemini/commands", "commands", "Gemini CLI", "gemini")


def _first(*paths: Path) -> Path:
    """The first of ``paths`` that is a non-empty file, else the last."""
    for path in paths:
        try:
            if path.is_file() and path.stat().st_size > 0:
                return path
        except OSError:
            continue
    return paths[-1]


@dataclass(frozen=True)
class Found:
    """A location that holds something, and how much: one for a file of instructions, the
    number of rules, skills or commands for a directory."""

    location: Location
    count: int

    @property
    def what(self) -> str:
        """What the location holds, as a menu says it: ``instructions``, ``8 skills``."""
        kind = self.location.kind
        if kind == "instructions":
            return "instructions"
        noun = kind[:-1] if self.count == 1 else kind
        return f"{self.count} {noun}"


def find(cwd: Path | None = None, home: Path | None = None) -> list[Found]:
    """Every location that holds instructions, rules, skills or commands, in reading order.

    A location reached by two paths (a symbolic link, or a working directory that is the home
    directory) is listed once.
    """
    cwd = Path.cwd() if cwd is None else cwd
    home = _home() if home is None else home
    seen: set[Path] = set()
    found: list[Found] = []
    for location in _candidates(cwd, home):
        try:
            resolved = location.path.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        count = _count(location)
        if count:
            seen.add(resolved)
            found.append(Found(location, count))
    return found


def _count(location: Location) -> int:
    try:
        if location.kind == "instructions":
            return int(location.path.is_file() and location.path.stat().st_size > 0)
        if not location.path.is_dir():
            return 0
        if location.kind == "rules":
            return sum(1 for _ in _rule_files(location))
        if location.kind == "skills":
            return sum(1 for _ in _skill_files(location.path))
        return sum(1 for _ in _command_files(location))
    except OSError:
        return 0


def _rule_files(location: Location) -> Iterator[Path]:
    pattern = {"claude": "*.md", "copilot": "*.instructions.md", "cursor": "*.mdc"}[
        location.flavor
    ]
    yield from sorted(p for p in location.path.rglob(pattern) if p.is_file())


def _skill_files(root: Path) -> Iterator[Path]:
    """Each ``SKILL.md`` under ``root``, a directory with one not looked into further."""
    budget = [_MAX_SKILL_DIRS]

    def walk(directory: Path, depth: int) -> Iterator[Path]:
        if budget[0] <= 0 or depth > _MAX_SKILL_DEPTH:
            return
        budget[0] -= 1
        skill = directory / "SKILL.md"
        if depth > 0 and skill.is_file():
            yield skill
            return
        try:
            children = sorted(directory.iterdir())
        except OSError:
            return
        for child in children:
            if child.is_dir() and not child.name.startswith("."):
                yield from walk(child, depth + 1)

    yield from walk(root, 0)


def _command_files(location: Location) -> Iterator[tuple[str, Path]]:
    """Each command under ``location`` with the name it is started by."""
    root = location.path
    if location.flavor == "gemini":
        files = root.rglob("*.toml")
    elif location.flavor == "claude":
        files = root.rglob("*.md")
    else:
        files = root.glob("*.md")
    for path in sorted(files):
        if not path.is_file():
            continue
        parts = path.relative_to(root).with_suffix("").parts
        yield ":".join(parts).lower(), path


# ---------------------------------------------------------------------------
# What the user said
# ---------------------------------------------------------------------------


def sources_path() -> Path:
    """The path of the file that keeps the user's answers (whether or not it exists)."""
    return config_dir() / _SOURCES_FILENAME


def read_answers() -> dict[str, bool]:
    """Each location the user has answered for, by path, with whether to use it."""
    path = sources_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8") or "{}")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        print(
            f"jaz: {path} cannot be read ({exc}), so only JAZ's own instructions and "
            "skills are used. /import asks again.",
            file=sys.stderr,
        )
        return {}
    locations = data.get("locations") if isinstance(data, dict) else None
    if not isinstance(locations, dict):
        return {}
    return {
        key: value == "use"
        for key, value in locations.items()
        if value in ("use", "skip")
    }


def write_answers(answers: Mapping[str, bool]) -> None:
    """Keep ``answers``, each location's path with whether to use it."""
    ensure_config_dir()
    path = sources_path()
    data = {
        "version": 1,
        "locations": {
            key: "use" if use else "skip" for key, use in sorted(answers.items())
        },
    }
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def key(location: Location) -> str:
    """The key a location's answer is kept under: its absolute path."""
    return str(location.path.absolute())


def unanswered(found: Iterable[Found], answers: Mapping[str, bool]) -> list[Found]:
    """The locations of ``found`` the user has not been asked about. JAZ's own never are."""
    return [
        item
        for item in found
        if not item.location.native and key(item.location) not in answers
    ]


def in_use(found: Iterable[Found], answers: Mapping[str, bool]) -> list[Location]:
    """The locations of ``found`` that are used: JAZ's own, and those the user said yes to."""
    return [
        item.location
        for item in found
        if item.location.native or answers.get(key(item.location), False)
    ]


# ---------------------------------------------------------------------------
# Reading what is in use
# ---------------------------------------------------------------------------


def load(cwd: Path | None = None, home: Path | None = None) -> Context:
    """Read every location in use for a conversation in ``cwd``."""
    cwd = Path.cwd() if cwd is None else cwd
    home = _home() if home is None else home
    root = project_root(cwd)
    context = Context(cwd=cwd, project_root=root)
    included: set[Path] = set()
    for location in in_use(find(cwd, home), read_answers()):
        try:
            if location.kind == "instructions":
                _add_instructions(context, location, home, included)
            elif location.kind == "rules":
                _add_rules(context, location, home, included)
            elif location.kind == "skills":
                _add_skills(context, location)
            else:
                _add_commands(context, location)
        except OSError as exc:
            context.problems.append(f"{location.path}: {exc}")
    return context


def _read(path: Path) -> str | None:
    try:
        if path.stat().st_size > _MAX_FILE_BYTES:
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _add_instructions(
    context: Context,
    location: Location,
    home: Path,
    included: set[Path],
    text: str | None = None,
) -> None:
    path = location.path
    resolved = path.resolve()
    if resolved in included:
        return
    if text is None:
        text = _read(path)
    if text is None or not text.strip():
        return
    _drop_copies(context, text)
    included.add(resolved)
    context.sections.append(_Section(path, text))
    # Copilot CLI follows a relative `@path` in AGENTS.md as in its own file
    # (https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-custom-instructions#referencing-other-files).
    # Codex documents no imports; an AGENTS.md is one file for every tool that reads it, so
    # its imports are followed here too (implementation choice).
    if location.flavor in ("claude", "codex", "gemini", "copilot"):
        inside = context.project_root if location.scope == "project" else None
        _follow_imports(context, path, text, home, inside, included, hops=1)


def _drop_copies(context: Context, text: str) -> None:
    """Take out of ``context`` each file whose text is ``text``, which is about to be added:
    a copy of one file put in each tool's place is given once, where its last copy is, so a
    more specific file still comes after a broader one."""
    context.sections[:] = [
        s for s in context.sections if s.text.strip() != text.strip()
    ]


# A `@` that starts a word, followed by something that reads as a path: one with a `/` or an
# extension in it, so `@user` mentions and `@decorator` stay text.
_IMPORT = re.compile(
    r"(?<![\w@`])@((?:~/|\.{1,2}/|/)?[\w.\-/]*[\w\-]\.[\w]+|(?:~/|\.{1,2}/|/)?[\w.\-]+/[\w.\-/]+)"
)
_FENCE = re.compile(r"^\s*(```|~~~)")
_CODE_SPAN = re.compile(r"`[^`\n]*`")


def _imports(text: str) -> Iterator[str]:
    """The paths ``text`` imports with ``@path``, outside code blocks and code spans."""
    fenced = False
    for line in text.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        for match in _IMPORT.finditer(_CODE_SPAN.sub(" ", line)):
            yield match.group(1).rstrip(".")


def _follow_imports(
    context: Context,
    path: Path,
    text: str,
    home: Path,
    inside: Path | None,
    included: set[Path],
    hops: int,
) -> None:
    if hops > _MAX_IMPORT_HOPS:
        return
    for name in _imports(text):
        target = (home / name[2:]) if name.startswith("~/") else (path.parent / name)
        try:
            resolved = target.resolve()
            if resolved in included or not resolved.is_file():
                continue
        except OSError:
            continue
        if inside is not None and not resolved.is_relative_to(inside.resolve()):
            continue
        imported = _read(resolved)
        if imported is None:
            continue
        _drop_copies(context, imported)
        included.add(resolved)
        context.sections.append(_Section(target, imported, imported_by=path))
        _follow_imports(context, target, imported, home, inside, included, hops + 1)


def _add_rules(
    context: Context, location: Location, home: Path, included: set[Path]
) -> None:
    for path in _rule_files(location):
        text = _read(path)
        if text is None:
            continue
        meta, body = split_frontmatter(text)
        applies_to = _rule_scope(location.flavor, meta)
        if applies_to is None:
            rule = Location(
                path, "instructions", location.tool, location.scope, "plain"
            )
            _add_instructions(context, rule, home, included, text=body)
        else:
            context.rules.append(Rule(path, applies_to))


def _rule_scope(flavor: str, meta: Mapping[str, Any]) -> str | None:
    """What a rule applies to, or ``None`` for a rule that always applies."""
    if flavor == "claude":
        globs = _globs(meta.get("paths"))
        return (
            None
            if not globs
            else "files matching " + ", ".join(f"`{g}`" for g in globs)
        )
    if flavor == "copilot":
        globs = _globs(meta.get("applyTo"))
        if globs and all(g in ("**", "**/*") for g in globs):
            return None
        if globs:
            return "files matching " + ", ".join(f"`{g}`" for g in globs)
        return _described(meta) or "work it is relevant to"
    # Cursor: always, by globs, by description, or only when mentioned.
    if meta.get("alwaysApply") is True:
        return None
    globs = _globs(meta.get("globs"))
    if globs:
        return "files matching " + ", ".join(f"`{g}`" for g in globs)
    return _described(meta) or "work the user names it for"


def _described(meta: Mapping[str, Any]) -> str | None:
    description = meta.get("description")
    return (
        f"when {description}"
        if isinstance(description, str) and description.strip()
        else None
    )


def _globs(value: Any) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, list):
        return [str(part).strip() for part in value if str(part).strip()]
    return []


def _add_skills(context: Context, location: Location) -> None:
    for path in _skill_files(location.path):
        text = _read(path)
        if text is None:
            continue
        meta, body = split_frontmatter(text)
        name = meta.get("name") if isinstance(meta.get("name"), str) else None
        name = (name or path.parent.name).strip().lower()
        description = meta.get("description")
        if not isinstance(description, str) or not description.strip():
            # Claude Code falls back to the body's first paragraph
            # (https://code.claude.com/docs/en/skills#frontmatter-reference).
            description = _first_paragraph(body)
        if not name or not description:
            context.problems.append(f"{path}: a skill needs a description; skipped")
            continue
        context.skills[name] = Skill(
            name=name,
            description=description,
            path=path,
            location=location,
            listed=meta.get("disable-model-invocation") is not True,
            invocable=meta.get("user-invocable") is not False,
            arguments=tuple(_globs(meta.get("arguments"))),
        )


def _first_paragraph(body: str) -> str:
    for paragraph in re.split(r"\n\s*\n", body):
        lines = [
            line for line in paragraph.strip().splitlines() if not line.startswith("#")
        ]
        if lines:
            return " ".join(lines)
    return ""


def _add_commands(context: Context, location: Location) -> None:
    for name, path in _command_files(location):
        text = _read(path)
        if text is None:
            continue
        if location.flavor == "gemini":
            try:
                data = tomllib.loads(text)
            except tomllib.TOMLDecodeError as exc:
                context.problems.append(f"{path}: {exc}")
                continue
            prompt, description = data.get("prompt"), data.get("description", "")
            if not isinstance(prompt, str):
                context.problems.append(f"{path}: a command needs a `prompt`; skipped")
                continue
            meta: Mapping[str, Any] = {"description": description}
            body = prompt
        else:
            meta, body = split_frontmatter(text)
        description = meta.get("description")
        context.commands[name] = Command(
            name=name,
            description=description if isinstance(description, str) else "",
            path=path,
            location=location,
            body=body.strip(),
            arguments=tuple(_globs(meta.get("arguments"))),
        )


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def _words(arguments: str) -> list[str]:
    try:
        return shlex.split(arguments)
    except ValueError:
        return arguments.split()


# A backslash escapes the `$` of a placeholder alone, and only a single one: a `\\$` keeps
# both backslashes and the placeholder expands
# (https://code.claude.com/docs/en/skills#available-string-substitutions).
_CLAUDE_PLACEHOLDER = re.compile(
    r"(?<!\\)\\\$(?P<escaped>ARGUMENTS\b|\d|[A-Za-z_][\w-]*)"
    r"|\$ARGUMENTS\[(\d+)\]|\$ARGUMENTS\b|\$(\d+)|\$([A-Za-z_][\w-]*)"
)
_CODEX_PLACEHOLDER = re.compile(r"\$\$|\$ARGUMENTS\b|\$([1-9])|\$([A-Z][A-Z0-9_]*)")


def _fill(
    flavor: str,
    body: str,
    arguments: str,
    name: str,
    named: Sequence[str],
    *,
    skill_dir: Path | None,
    project_dir: Path,
) -> str:
    """``body`` with ``arguments`` put in, by the rules of the tool it was written for."""
    arguments = arguments.strip()
    if flavor == "gemini":
        if "{{args}}" in body:
            return body.replace("{{args}}", arguments)
        return f"{body}\n\n/{name} {arguments}" if arguments else body
    if flavor == "codex":
        return _fill_codex(body, arguments)
    if flavor == "claude":
        if skill_dir is not None:
            body = body.replace("${CLAUDE_SKILL_DIR}", str(skill_dir))
        body = body.replace("${CLAUDE_PROJECT_DIR}", str(project_dir))
        return _fill_claude(body, arguments, named)
    return f"{body}\n\nARGUMENTS: {arguments}" if arguments else body


def _fill_claude(body: str, arguments: str, named: Sequence[str]) -> str:
    words = _words(arguments)
    taken = False

    def put(match: re.Match[str]) -> str:
        nonlocal taken
        text = match.group(0)
        escaped = match.group("escaped")
        if escaped is not None:
            is_placeholder = (
                escaped == "ARGUMENTS" or escaped.isdigit() or escaped in named
            )
            return text[1:] if is_placeholder else text
        index = match.group(2) or match.group(3)
        if index is not None:
            taken = True
            return words[int(index)] if int(index) < len(words) else ""
        if match.group(4) is not None:
            if match.group(4) not in named:
                return text
            taken = True
            position = list(named).index(match.group(4))
            return words[position] if position < len(words) else ""
        taken = True
        return arguments

    filled = _CLAUDE_PLACEHOLDER.sub(put, body)
    if arguments and not taken:
        filled += f"\n\nARGUMENTS: {arguments}"
    return filled


def _fill_codex(body: str, arguments: str) -> str:
    words = _words(arguments)
    values = dict(
        word.split("=", 1) for word in words if re.match(r"[A-Z][A-Z0-9_]*=", word)
    )
    positional = [word for word in words if not re.match(r"[A-Z][A-Z0-9_]*=", word)]
    taken = False

    def put(match: re.Match[str]) -> str:
        nonlocal taken
        text = match.group(0)
        if text == "$$":
            return "$"
        if text == "$ARGUMENTS":
            taken = True
            return " ".join(positional)
        if match.group(1) is not None:
            taken = True
            index = int(match.group(1)) - 1
            return positional[index] if index < len(positional) else ""
        if match.group(2) in values:
            taken = True
            return values[match.group(2)]
        return text

    filled = _CODEX_PLACEHOLDER.sub(put, body)
    # Codex's page does not say what happens to arguments no placeholder takes; they are
    # appended as Claude Code appends them (implementation choice).
    if arguments and not taken:
        filled += f"\n\nARGUMENTS: {arguments}"
    return filled


# ---------------------------------------------------------------------------
# Frontmatter
# ---------------------------------------------------------------------------


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """A file's YAML frontmatter, read leniently, and the text after it.

    A file that does not open with a ``---`` line has no frontmatter. A value the parser
    cannot read is left out rather than raising.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text
    for end in range(1, len(lines)):
        if lines[end].strip() in ("---", "..."):
            return _parse_yaml_subset(lines[1:end]), "".join(lines[end + 1 :])
    return {}, text


_KEY = re.compile(r"^([A-Za-z_][\w-]*)\s*:(?:\s+(.*))?$")


def _parse_yaml_subset(lines: Sequence[str]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    index = 0
    rows = [line.rstrip("\n").rstrip("\r") for line in lines]
    while index < len(rows):
        match = _KEY.match(rows[index])
        index += 1
        if match is None:
            continue
        name, raw = match.group(1), (match.group(2) or "").strip()
        # The lines indented below a key are its value's own, and so are the `- item`
        # lines of a list under a key with no value, which YAML allows at the key's own
        # indentation.
        block: list[str] = []
        while index < len(rows) and (
            not rows[index].strip()
            or rows[index][:1] in " \t"
            or (not raw and rows[index].startswith("- "))
        ):
            block.append(rows[index])
            index += 1
        while block and not block[-1].strip():
            block.pop()
        meta[name] = _value(raw, block)
    return meta


def _value(raw: str, block: list[str]) -> Any:
    first = next((line.strip() for line in block if line.strip()), "")
    if raw[:1] in ("|", ">"):
        texts = [line.strip() for line in block]
        if raw[0] == "|":
            return "\n".join(texts)
        return " ".join(text for text in texts if text)
    if not raw and first.startswith("- "):
        return [
            _scalar(line.lstrip()[2:].strip())
            for line in block
            if line.lstrip().startswith("- ")
        ]
    if not raw and _KEY.match(first):
        return None  # a nested mapping, which nothing here reads
    if not raw and first:
        # A plain value that starts on the line after its key.
        return _scalar(" ".join(line.strip() for line in block if line.strip()))
    if raw.startswith("[") and raw.endswith("]"):
        return [_scalar(part.strip()) for part in raw[1:-1].split(",") if part.strip()]
    if block and raw[:1] not in ("'", '"'):
        # A plain value folded over several lines.
        raw = " ".join([raw, *(line.strip() for line in block if line.strip())])
    return _scalar(raw)


def _scalar(raw: str) -> Any:
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        inner = raw[1:-1]
        return inner.replace("''", "'") if raw[0] == "'" else inner.replace('\\"', '"')
    raw = re.sub(r"\s+#.*$", "", raw)
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return raw
