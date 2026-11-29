"""Telling an agent's REPL code from the host's, for the functions agent code may not call."""

# Why some functions refuse agent code at all is argued where the first of them does it,
# `jaz._config.configure`. This module only holds the test, so that every such function applies
# the same one and `PythonREPL` is the single owner of the filename it rests on.
#
# The test is the CALLING FRAME, not the call stack (implementation choice, not decided by the
# user). A flag set around each exec, or a walk up the stack, would also refuse a host function
# that the agent calls, and handing the agent such a function is the sanctioned way to let it
# change something. The cost is that any Python function between the agent's code and the
# refused one counts as the host, including a library callback
# (`threading.Thread(target=jaz.configure, ...).run()`) and jaz's own private modules. So this
# stops the call an agent writes naturally, not one built to get around it.

from __future__ import annotations

import sys
from types import CodeType

#: What the filename of every exec :class:`~jaz.repl.PythonREPL` compiles starts with.
REPL_FILENAME_PREFIX = "<repl_"


def is_agent_code(code: CodeType) -> bool:
    """Whether ``code`` was compiled by :class:`~jaz.repl.PythonREPL` from an agent's REPL code."""
    return code.co_filename.startswith(REPL_FILENAME_PREFIX)


def refuse_agent_caller(what: str, why: str) -> None:
    """Raise ``PermissionError`` if the function calling this one was called from agent code.

    ``what`` names that function and ``why`` completes the message: the reason, and the route
    that is open to an agent instead.
    """
    # A builtin, per `jaz.exceptions`' header: a refusal agent code meets mimics the builtin
    # Python raises for the ordinary failure.
    if is_agent_code(sys._getframe(2).f_code):
        raise PermissionError(f"{what} cannot be called from agent code: {why}")
