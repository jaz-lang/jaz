"""A REPL session and conversation that successive invokes continue."""

# Executive call (user, 2026-11-25): private for now. The console (`jaz._console`) is the only
# caller, and whether jaz should offer a public multi-turn session is #1916. The alternatives
# it beat as the console's mechanism, none decided by the user:
#
# - A REPL and a protocol the console subclasses to hand the same state and message list back
#   on every `initialize` / `render_initial_message_list`. It needs no change here, but the
#   configured REPL reaches sub-invokes too, which would then share the session, and the loop
#   would stamp the whole conversation as a new seed each turn.
# - One invoke for the whole session, whose `return` yields to the user. Its span would never
#   close, so nothing a hook does per invoke (a budget, an iteration limit, the step display,
#   a `ReturnType`) would be per prompt any more.
# - A loop of the console's own, which would be a second copy of `Agent.invoke`.

from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from ._subinvoke import subinvoke_name

if TYPE_CHECKING:
    from ._messages import MessageDict
    from ._subinvoke import Subinvoke


@dataclass(eq=False)
class Thread:
    """One REPL session and its conversation, continued by every invoke it is passed to.

    The first invoke builds the REPL state and the opening messages as any invoke does, and
    leaves them here. Each later one runs in that state and appends to those messages: the
    inputs it was given are bound in the REPL and rendered as the user message that opens its
    turn, and the system prompt is not rendered again. So the messages of one query are the
    first messages of the next, unless a hook drops or inserts some.

    Each invoke is still an invoke of its own to hooks, with its own events and iterations
    that count from 0. Its sub-invokes get a REPL of their own.

    Limitations:

    - What the first invoke fixed stays fixed: the system prompt (the REPL's description,
      whether ``invoke`` and ``__history__`` are described, the scoped values) and whether
      the REPL binds ``invoke`` and ``__history__`` at all. A later invoke for which
      recursion is disabled finds ``invoke`` bound and raising, and one that may recurse
      where the first could not finds no ``invoke``: its opening message does not offer
      one.
    - A thread stays on the path its first invoke took: one opened by an async invoke is
      continued only by async ones, and a sync one only by sync ones. Continuing it on the
      other path raises ``ValueError``.
    - A later invoke's inputs are bound as variables: agent code may reassign them, which
      it may not do to the first invoke's. An input that a later invoke does not pass
      again stays bound, with the value it had.
    - A later invoke's scoped values are bound and are described nowhere, the system
      prompt being the first invoke's.
    - Each invoke's opening messages are stamped as seed
      (:class:`~jaz._provenance.MessageKind`), so the seed messages of a thread are not a
      prefix of it.
    - A later invoke's opening message is whatever the protocol's opener holds besides its
      system messages, so a protocol that seeds its opener with examples repeats them.
    - A message's provenance names the iteration of the invoke that added it, so two
      messages of one thread can carry the same kind and iteration.
    - One invoke at a time: nothing here is safe to share between concurrent invokes.
    - Between invokes ``invoke`` still calls the last one's primitive. Whatever agent code
      left holding it (a function it defined, a name it assigned), called outside any
      invoke once that one has returned, starts a sub-invoke as that invoke's child. The
      hooks and config overrides that were in force around that invoke, though not those
      passed to it, apply to the child along with any in force at the call, whose
      overrides come first.

    Attributes:
        state: The REPL state, once an invoke has built it.
        messages: The conversation, once an invoke has opened it.
        steps: How many times code has been run in ``state``, which numbers the next run.
    """

    state: object | None = None
    messages: list[MessageDict] | None = None
    steps: int = 0
    # The sub-invoke primitive of the invoke that is running, which `relay` forwards to.
    # It is not cleared when that invoke ends. Executive call (user, 2026-11-26): "Leave
    # it, document it", over a relay that refuses between invokes; #1921 has what a call
    # made then was observed to do, and the options.
    _subinvoke: Subinvoke | None = field(default=None, repr=False)

    # Whether the first invoke bound `invoke` in the state, which later ones cannot change.
    _binds_invoke: bool = field(default=False, repr=False)

    # Whether the first invoke ran on the async path. Its REPL bound the tool's relay and
    # `gather` (or not) for that path, and a turn on the other path would be offered a tool the
    # state does not have (observed in review of #1912: a sync thread continued by `_ainvoke`
    # rendered `ainvoke()` while the REPL held `invoke`).
    _is_async: bool = field(default=False, repr=False)

    @property
    def is_open(self) -> bool:
        """Whether an invoke has built the state and opened the conversation."""
        return self.messages is not None

    @property
    def binds_invoke(self) -> bool:
        """Whether ``invoke`` is bound in the state, as the first invoke left it."""
        return self._binds_invoke

    def relay(self, subinvoke: Subinvoke | None) -> Subinvoke | None:
        """What to bind as ``invoke`` in the REPL so that it stays right in later invokes:
        a function that calls the running invoke's own primitive, or ``None`` when the
        first invoke has none to bind."""
        # The primitive is built per invoke and closes over that invoke's prehook, scope and
        # config stack (`jaz._invoke._build_invoke_setup`). A sub-invoke made on the
        # invoke's own thread reads the live ones instead, but one made from a thread the
        # agent started has only what was closed over (`jaz._subinvoke.get_subinvoke`), so
        # the first invoke's primitive, left bound, would make that sub-invoke the first
        # invoke's child, under its config and hooks. Rebinding the name in the state each
        # time would need a method only `PythonREPL` could answer; forwarding needs nothing
        # of the REPL.
        self._subinvoke = subinvoke
        self._binds_invoke = subinvoke is not None
        if subinvoke is None:
            return None

        def current_or_raise() -> Subinvoke:
            current = self._subinvoke
            if current is None:
                raise RuntimeError(
                    f"{subinvoke_name(subinvoke)}() is not available in this turn: recursion "
                    "is disabled for it."
                )
            return current

        # A coroutine function for an async primitive, so that the relay is bound and described
        # as `ainvoke` (`subinvoke_name` reads the callable's kind) and agent code awaits it.
        async def relay_async(*args: object, **kwargs: object) -> object:
            return await cast(Awaitable[object], current_or_raise()(*args, **kwargs))

        def relay_sync(*args: object, **kwargs: object) -> object:
            return current_or_raise()(*args, **kwargs)

        invoke: Subinvoke = (
            relay_async if inspect.iscoroutinefunction(subinvoke) else relay_sync
        )

        # What agent code reads of `invoke` (its name, `help`, its signature) is the
        # primitive's. Without `__wrapped__`, which would keep the first invoke's primitive
        # one attribute away for the life of the thread.
        functools.update_wrapper(invoke, subinvoke)
        vars(invoke).pop("__wrapped__", None)
        try:
            vars(invoke)["__signature__"] = inspect.signature(subinvoke)
        except (TypeError, ValueError):
            pass  # a callable with no signature to read
        return invoke

    def follow(self, subinvoke: Subinvoke | None) -> None:
        """Have what :meth:`relay` bound call ``subinvoke``, the running invoke's own."""
        self._subinvoke = subinvoke
