"""The agent-facing recursive sub-invoke primitive, bound in the REPL as bare ``invoke``.

This module builds the single callable an agent uses to spawn a sub-agent. It is NOT the
public host-side :func:`jaz.invoke` — it is a per-invoke closure over that primitive which
re-bases the ancestor config / hook / prehook context across thread boundaries before
delegating. Under :func:`jaz.ainvoke` the primitive is a coroutine function bound as
``ainvoke`` instead, and :func:`gather`, for running awaitables concurrently, is bound on that
path whether or not the primitive is.
"""

# The agent used to reach this as ``jaz.invoke(...)``, through a one-member tool namespace
# whose prompt card advertised a "Library name", a "Description" and a "Top-level module" for
# what is really a single function. Once #635 stopped auto-binding the framework helpers under
# ``jaz.*`` and made them ordinary inputs, that namespace had exactly one member and bought
# nothing. It is gone — the primitive binds as the bare name ``invoke``.
#
# Consequences of dropping the namespace, both deliberate:
#   - The prompt block is ``<invoke type="function">`` rather than ``<jaz_library>``, and
#     renders one catalog entry instead of a library card. The library card's "Description"
#     line — a blurb about the JAZ framework — went with it, replaced by a one-line lead-in
#     naming what the function is for.
#   - The bare name is far more collidable than ``jaz`` was. An input literally named
#     ``invoke`` shadows the primitive in the REPL (inputs bind after it — see
#     ``PythonREPL.initialize``). That was already true of an input named ``jaz``; it is now
#     merely likelier. Left as shadowing rather than an error because an input name is the
#     host's call, and refusing one would be a new failure mode on a surface that has never
#     had one.

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from jaz._config import ConfigOverride, ConfigStack
    from jaz._invoke import Prehook
    from jaz.hooks import Hook


# The recursive sub-invoke primitive as the rest of the framework passes it around: an opaque
# callable, or ``None`` when this invoke may not recurse (a ``DisableRecursion`` effect at the
# RecursionLimit cap leaf). Spelled as an alias so the handful of internal signatures that forward it
# say what they carry; nothing introspects it beyond binding and rendering.
type Subinvoke = Callable[..., object]


def subinvoke_name(subinvoke: Subinvoke) -> str:
    """The name the agent reaches ``subinvoke`` by: ``ainvoke`` for the async primitive, else ``invoke``."""
    # Read off the callable rather than passed alongside it: the REPL binds it, the protocol
    # describes it and the templates name it, and a separate flag would let those three disagree.
    return "ainvoke" if inspect.iscoroutinefunction(subinvoke) else "invoke"


def check_path(subinvoke: Subinvoke | None, *, is_async: bool) -> None:
    """Refuse a ``subinvoke`` whose kind disagrees with ``is_async``."""
    # The tool's name comes from the callable alone (`subinvoke_name`), but whether the run is on
    # the async path also arrives as `is_async`, which is what decides `gather` when no tool is
    # bound. Checked where both are read (the REPL's bindings and the protocol's prompt), so the
    # two signals cannot disagree silently: an `ainvoke` bound without `gather`, or `gather`
    # described beside a sync `invoke`.
    # TODO(#1929): one list of framework tools, decided by the agent, replaces both signals.
    from jaz.exceptions import _JazInternalError

    if subinvoke is not None and (subinvoke_name(subinvoke) == "ainvoke") != is_async:
        raise _JazInternalError(
            f"sub-invoke tool {subinvoke_name(subinvoke)!r} passed with is_async={is_async}: "
            "the async path binds `ainvoke` and the sync path `invoke`"
        )


def subinvoke_bindings(
    subinvoke: Subinvoke | None, *, is_async: bool
) -> dict[str, object]:
    """The framework names a REPL binds: ``subinvoke`` under :func:`subinvoke_name`, when there
    is one, and :func:`gather` on the async path."""
    # `gather` follows the path, not the primitive (the user's call, review of #1912,
    # 2026-11-27): it runs any awaitables, so an agent with async tools needs it whether or not
    # recursion is enabled, and withholding it with `ainvoke` left such an agent no way to run
    # them concurrently. Withholding it together with `ainvoke` was the rejected alternative.
    check_path(subinvoke, is_async=is_async)
    bindings: dict[str, object] = {}
    if subinvoke is not None:
        bindings[subinvoke_name(subinvoke)] = subinvoke
    if is_async:
        bindings["gather"] = gather
    return bindings


async def gather[T](*awaitables: Awaitable[T]) -> list[T]:
    """Run awaitables concurrently and return their results as a list, in the order given.

    Pass it the calls to run, without awaiting them first, and await the result:
    ``a, b = await gather(fetch(x), fetch(y))``. Any awaitable works, such as calls to async
    tools.

    If one of them raises, the others are cancelled and its exception is raised. If several
    raise at once, they are raised together as an `ExceptionGroup`.
    """
    # PROMPT TEXT: rendered into the async system prompt as `gather`'s catalog entry (see
    # `CodeOnlyProtocol.render_initial_message_list`). A `FatalError` among several failures is
    # raised on its own (below), which the agent has no use for knowing.

    # Built on `asyncio.TaskGroup` rather than wrapping `asyncio.gather`, whose first exception
    # leaves the other awaitables running ("won't be cancelled and will continue to run":
    # https://docs.python.org/3/library/asyncio-task.html#asyncio.gather). A sub-invoke left
    # running after the call that started it keeps spending, unseen, until the root's event loop
    # shuts down. A TaskGroup cancels the rest and waits for them, so nothing outlives the call
    # (https://docs.python.org/3/library/asyncio-task.html#task-groups). The user chose this over
    # binding `create_task`, which would let a task outlive the exec that created it.
    #
    # A TaskGroup raises a group even for one failure. That one is unwrapped, so the agent's
    # traceback names the exception it would get from a lone `await`. A `FatalError` is unwrapped
    # from a group of any size, at any depth: the REPL's guard that keeps agent code from
    # swallowing one is `except FatalError: raise`, which does not match a group, so a group
    # holding one would reach the agent's own `except Exception`. `is_fatal` does look inside
    # groups, but only at the exec boundary, after the agent's handler has already caught it.
    # The other failures in that group are dropped, as the fatal error ends the invoke anyway.
    async def run(awaitable: Awaitable[T]) -> T:
        # `TaskGroup.create_task` takes a coroutine, not any awaitable.
        return await awaitable

    unwrapped: BaseException | None = None
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run(a)) for a in awaitables]
    except BaseExceptionGroup as eg:
        unwrapped = _first_fatal(eg)
        if unwrapped is None and len(eg.exceptions) == 1:
            unwrapped = eg.exceptions[0]
        if unwrapped is None:
            raise
    else:
        return [task.result() for task in tasks]
    # Raised here, outside the `except`, rather than with `raise ... from None` inside it:
    # `from None` overwrites the exception's own `__cause__`, and raising inside the handler
    # would chain the group on as its `__context__`
    # (https://docs.python.org/3/reference/simple_stmts.html#the-raise-statement).
    raise unwrapped


def _first_fatal(group: BaseExceptionGroup) -> BaseException | None:
    """The first :class:`~jaz.exceptions.FatalError` in ``group``, searching nested groups."""
    from jaz.exceptions import FatalError

    for exc in group.exceptions:
        if isinstance(exc, BaseExceptionGroup):
            found = _first_fatal(exc)
            if found is not None:
                return found
        elif isinstance(exc, FatalError):
            return exc
    return None


def get_subinvoke(
    invoke_function: Callable,
    prehook: Prehook,
    config_stack: ConfigStack,
    parent_scope: dict[str, object] | None = None,
) -> Subinvoke:
    """Build the sub-invoke callable to bind into one agent's REPL.

    ``ainvoke``, a coroutine function, when ``invoke_function`` is one (the async path);
    ``invoke`` otherwise.
    """
    # No ``include_invoke=False`` variant anymore. It existed to build a cap-leaf library that
    # kept the ``jaz.*`` helpers but dropped ``jaz.invoke`` (#635); once the helpers left the
    # namespace that variant had no members and always returned ``None``, and with the namespace
    # itself gone "the invoke tool without invoke" is just ``None``. The cap leaf is therefore
    # expressed where the decision is made — ``Agent.invoke`` passes ``None`` when
    # ``recursion_disabled`` — instead of by asking this factory for an empty surface.

    # Lazy import, hoisted out of the per-call `invoke` closure below: this module must not
    # import jaz._config at module top (config.py builds a default Config() at import time).
    # Safe here — get_subinvoke only runs at runtime, well past the circular-import-sensitive
    # window — and runs once per tool build rather than once per sub-invoke call.
    from jaz._config import (
        ConfigStack,
        _reset_config_stack,
        _set_config_stack,
        get_config_stack,
    )

    def split_positional(
        local_config_hooks: tuple[Hook | ConfigOverride, ...],
        name: str,
    ) -> tuple[ConfigOverride | None, list[Hook]]:
        # Split the positional args exactly like the public jaz.invoke: pull out the
        # (at most one) ConfigOverride, then resolve the return type from a positional
        # ReturnType(...) hook. There is no
        # return_type=/config_override= keyword on this surface anymore (#528) — a ReturnType
        # is a Hook so it stays in `hooks_only` for _resolve_invoke_hooks to extract, and
        # return/code validators reach here as ordinary positional ValidateReturn /
        # ValidateREPLCode hooks. Same helpers as the host `invoke`. Lazy import: jaz.invoke
        # is fully loaded by the time this closure runs, but a module-level import would
        # participate in the jaz.invoke -> jaz._subinvoke import cycle.
        #
        # Both closures call this BEFORE entering `ancestor_context`. Both helpers raise on
        # agent-controllable input (`TypeError` on >1 ConfigOverride / >1 ReturnType), while
        # each re-base there sets a token that is only reset in its `finally`. Between a
        # token set and that `try` there must therefore be no
        # raise path, or the token leaks — and these run on POOLED worker threads, so a
        # stranded `_current_prehook` would silently re-parent a later, unrelated top-level
        # invoke on the same thread (and, under a `RecursionLimit`, could refuse it against a
        # dead ancestor's depth). Neither helper reads a ContextVar, so hoisting them past
        # the re-bases is behavior-preserving. Measured before the hoist: a sub-invoke call
        # with two ConfigOverrides left the ancestor prehook stranded on the pool thread.
        from jaz._invoke import _extract_config_override, _resolve_invoke_hooks

        # `name` is the closure's own, so an error the agent reads names the function it called.
        config_override, hooks_only = _extract_config_override(
            local_config_hooks, name=name
        )
        return config_override, _resolve_invoke_hooks(hooks_only, name=name)

    @contextmanager
    def ancestor_context() -> Iterator[Prehook]:
        """Re-base the ancestor context for one sub-invoke call; yields the prehook to run it under."""
        from jaz._invoke import (
            _reset_current_prehook,
            _set_current_prehook,
            get_active_prehook,
        )

        # Re-base the propagating config override stack across a raw worker-thread
        # boundary (#727). The `_config_stack` ContextVar doesn't propagate into a
        # ThreadPoolExecutor worker, so a fresh worker sees the unestablished
        # module-default stack. Detect that via `not get_config_stack().established`
        # and re-base: compose the closure-threaded ancestor stack UNDER the layers the
        # worker already pushed locally (`ancestor.layers + live_stack.layers`, last-wins),
        # and mark it established. "Pushed locally" means the worker's own propagating
        # `with ConfigOverride()` pushes (which belong in the re-based stack) — NOT the
        # non-propagating per-invoke `config_override=` parameter, which stays off this
        # contextvar stack and is forwarded separately (twin of the `local_hooks` vs
        # `with Hook()` split in the hook re-base below). Because the fold is lazy, a benign
        # override the worker pushed *before* this call still composes onto the ancestor at
        # read time — the fix for the old either/or that dropped the ancestor's propagating
        # config (e.g. a compiler sandbox) whenever the worker had any local override. A
        # SAME-thread sub-invoke sees an established stack (the ContextVar propagated) and
        # is left untouched — re-basing it would double-apply the ancestor. Reset in
        # `finally`.
        #
        # This re-base is what the sub-invoke's config reads depend on: `_build_invoke_setup`
        # folds its EXECUTING config off this stack, read from the ContextVar rather
        # than threaded in. On a raw worker that read sees the composed ancestor stack only
        # because it happens inside the window this block opens; the caller frame passes
        # nothing config-shaped.
        _cfg_token = None
        live_stack = get_config_stack()
        if not live_stack.established:
            _cfg_token = _set_config_stack(
                ConfigStack(config_stack.layers + live_stack.layers, established=True)
            )

        # Re-base the ancestor hook context across a raw worker-thread boundary (#727,
        # mirroring the config re-base above). The _hook_context ContextVar doesn't
        # propagate into a ThreadPoolExecutor worker, so a fresh worker sees an
        # unestablished context. Detect that via `not get_current_hooks().established`
        # (a `with Hook()` only appends and carries the flag through, so the signal stays
        # reliable even after the worker activates its own hook — the old "is the ContextVar
        # None?" signal was corrupted by that `with`, which set the var and made the
        # sub-invoke SKIP restoring the ancestor → ancestor chain DROPPED). On a fresh
        # worker, compose `ancestor.hooks + local.hooks` (the worker's own `with`-hooks kept
        # ON TOP) and mark it established; a SAME-thread sub-invoke sees an established context
        # and is left untouched (re-basing would double-dispatch the ancestor). Lazy import:
        # hooks.effects imports this module's caller graph, so importing hooks at module top
        # would cycle.
        from jaz.hooks._context import (
            HookContext,
            _reset_hook_context,
            _set_hook_context,
            get_current_hooks,
        )

        # `parent_hooks` is always a HookContext (never None).
        parent_hooks = prehook.parent_hooks
        _hook_token = None
        live_hooks = get_current_hooks()
        if not live_hooks.established:
            # `live_hooks.hooks` holds ONLY the worker's own `with Hook()` activations —
            # which are *propagating* by design and so belong in the re-based ancestor set.
            # It is NOT the `local_hooks=` parameter: those never land on `.hooks` (they're
            # id-recorded in `local_active` and dispatched per-invoke only — see
            # invoke._activate_local_hooks), and this sub-invoke's own `local_hooks` are
            # forwarded separately below. So threading these through propagates exactly the
            # hooks that a same-thread sub-invoke would have inherited via the contextvar.
            #
            # Identity-dedup the one genuinely unchecked merge: the worker activated its
            # `with`-hooks while the ancestor chain was invisible (unestablished), so
            # Hook.__enter__'s collision check couldn't see the ancestor. Drop any worker
            # hook that IS the same instance as an ancestor propagating hook — otherwise it
            # would be dispatched twice. Distinct instances of the same class stay fine.
            kept_worker_hooks = tuple(
                h
                for h in live_hooks.hooks
                if not any(h is a for a in parent_hooks.hooks)
            )
            if len(kept_worker_hooks) != len(live_hooks.hooks):
                logger.warning(
                    "invoke worker re-base: dropped %d hook(s) already active in the "
                    "ancestor chain (same instance re-activated in a worker thread) to avoid "
                    "double dispatch.",
                    len(live_hooks.hooks) - len(kept_worker_hooks),
                )
            _hook_token = _set_hook_context(
                HookContext(
                    hooks=parent_hooks.hooks + kept_worker_hooks,
                    # Merge only the local-hook *id* markers (collision detection), not
                    # instances — this carries "these locals are still live" across the
                    # boundary without dispatching them to the sub-invoke.
                    local_active=parent_hooks.local_active | live_hooks.local_active,
                    established=True,
                )
            )
        # Re-base the ancestor prehook across a raw worker-thread boundary, mirroring the
        # config and hook re-bases above. `_current_prehook` is published by `_invoke` on the
        # thread running the agent, so a ThreadPoolExecutor worker sees it unset; without
        # this the sub-invoke's *own* nested calls (a public `jaz.invoke` reached from a
        # helper inside the worker) would mint a fresh depth-1 root. Establishing it from the
        # closure's captured ancestor makes all three ContextVars behave alike.
        _prehook_token = None
        if get_active_prehook() is None:
            _prehook_token = _set_current_prehook(prehook)

        # The parent to attribute this sub-invoke to. The LIVE value wins: this closure is
        # bound to one invoke, but nothing stops that invoke from wrapping it in a function
        # and handing the function to a sub-invoke, in which case the calling invoke — not
        # the binding one — is the real parent. Inside the binding invoke's own REPL the two
        # are the same object, so this only changes the cross-invoke case. On a raw worker
        # the block above has just established the captured value, so it resolves there too.
        effective_prehook = get_active_prehook() or prehook

        try:
            yield effective_prehook
        finally:
            if _prehook_token is not None:
                _reset_current_prehook(_prehook_token)
            if _hook_token is not None:
                _reset_hook_context(_hook_token)
            if _cfg_token is not None:
                _reset_config_stack(_cfg_token)

    def invoke(
        # Hooks — and, optionally, a single ConfigOverride — passed POSITIONALLY, exactly
        # like the public jaz.invoke (#528). There is no positional `prompt` (#538) and no
        # `return_type=`/`config_override=` keyword: the agent declares a return type with a
        # positional `ReturnType(T)` hook and a local override with a positional
        # `ConfigOverride(...)`, both extracted at runtime below. These hook classes are only
        # reachable when the host passes them in as inputs; referenced by the bare name the
        # host bound them under.
        *local_config_hooks: Hook | ConfigOverride,
        # Deliberately NO `label` typo-guard here: on this agent-facing
        # surface `label` is an *ordinary input variable* — the caller means "put
        # `label` in my sub-agent's input blocks and REPL namespace," so it
        # correctly flows into `**inputs`. The plumbing label is a separate concept
        # (the blackboard, seeded via MetaData); an agent that wants to *label* a
        # sub-invoke passes a `MetaData(label=...)` hook positionally, kept distinct
        # from the `label` input var. Guarding `label` here would wrongly reject a
        # legitimate input name. (Design decision, #546.)
        **inputs: object,
    ) -> object:
        # TODO: Remove `object` looseness once pyright gets better at this surface.
        """Invoke a REPL-based sub-agent on arbitrary inputs.

        The sub-agent writes code in a multi-turn REPL session, finishing by returning
        the final result.

        Your REPL was itself started by an `invoke` call, so an `invoke` call you make
        constitutes a recursive sub-invoke.

        Arguments:
            *local_config_hooks: Zero or more hooks — and, optionally, a single
                config-override object — passed as leading positional arguments.
            **inputs: The objects to pass to the sub-invoke, as arbitrary keyword
                arguments, e.g., ``invoke(task="...", data=data, tool=tool)``. Inputs
                may include instructions for the sub-agent, tools (regular Python callables)
                the sub-agent is allowed to call, and any other objects it needs access to.
                Each keyword argument input binds as a variable in the sub-agent's REPL
                under its keyword name and renders as its own description in the sub-agent's
                prompt. By default, an input's rendered description is its ``str()``
                representation, with the following exceptions: a class renders as its
                docstring and public members; any other callable (a function, a method,
                or an object with ``__call__``) as its signature and docstring; and an
                object with no ``str()`` of its own usually renders as its class
                docstring and public attributes.

        Returns:
            The return value from the sub-invoke's REPL session
        """
        # THE DOCSTRING ABOVE IS PROMPT TEXT. `BaseProtocol.get_subinvoke_description`
        # introspects this closure and renders its signature and docstring into the system prompt
        # verbatim, so an edit here is an edit to every agent's prompt -- including the
        # input-rendering paragraph, whose wording is pinned by
        # `test_invoke_docstring_body_reaches_the_prompt`.
        #
        # That paragraph deliberately understates what the renderer now does: #1481 taught
        # the renderer to render a value that has its own `__repr__`, a module is now walked
        # like a class, and this text still describes the older, simpler rule. The accurate statement lives on
        # `_value_rendering.render_value`, which is API documentation and reaches no prompt. The cost of
        # correcting it here is a prompt change for every published eval baseline, so the two are
        # kept apart on purpose rather than by oversight.

        config_override, resolved_hooks = split_positional(local_config_hooks, "invoke")
        with ancestor_context() as effective_prehook:
            return invoke_function(
                local_hooks=resolved_hooks,
                config_override=config_override,
                prehook=effective_prehook,
                # Propagate this REPL's scope (snapshotted by the parent and
                # bound here as data) to the sub-invoke, so `jaz.scope` reaches
                # nested invokes even across thread/task hops. See `jaz.scope`.
                parent_scope=parent_scope,
                inputs=inputs,
            )

    async def ainvoke(
        *local_config_hooks: Hook | ConfigOverride,
        **inputs: object,
    ) -> object:
        """Invoke a REPL-based sub-agent on arbitrary inputs, asynchronously.

        The sub-agent writes code in a multi-turn REPL session, finishing by returning
        the final result.

        Your REPL was itself started by an `ainvoke` call, so an `ainvoke` call you make
        constitutes a recursive sub-invoke.

        `ainvoke` is a coroutine function, and your REPL supports top-level `await`: write
        ``result = await ainvoke(task="...")``. Calling `ainvoke` without `await` does not
        run the sub-invoke.

        To run several sub-invokes concurrently, pass them to `gather`:
        ``results = await gather(ainvoke(task=a), ainvoke(task=b))``.

        Arguments:
            *local_config_hooks: Zero or more hooks — and, optionally, a single
                config-override object — passed as leading positional arguments.
            **inputs: The objects to pass to the sub-invoke, as arbitrary keyword
                arguments, e.g., ``ainvoke(task="...", data=data, tool=tool)``. Inputs
                may include instructions for the sub-agent, tools (regular Python callables)
                the sub-agent is allowed to call, and any other objects it needs access to.
                Each keyword argument input binds as a variable in the sub-agent's REPL
                under its keyword name and renders as its own description in the sub-agent's
                prompt. By default, an input's rendered description is its ``str()``
                representation, with the following exceptions: a class renders as its
                docstring and public members; any other callable (a function, a method,
                or an object with ``__call__``) as its signature and docstring; and an
                object with no ``str()`` of its own usually renders as its class
                docstring and public attributes.

        Returns:
            The return value from the sub-invoke's REPL session
        """
        # PROMPT TEXT, like `invoke`'s docstring above. The Arguments section repeats `invoke`'s
        # with the name changed; `test_ainvoke_docstring_arguments_match_invoke` holds the two
        # in step, since a fix to one alone would make the sync and async prompts disagree.
        config_override, resolved_hooks = split_positional(
            local_config_hooks, "ainvoke"
        )
        # The same re-base as `invoke`. The tokens it sets live in the context of the task
        # awaiting this coroutine, and `gather` runs each sub-invoke in its own task, which
        # starts with a copy of the current context
        # (https://docs.python.org/3/library/asyncio-task.html#asyncio.create_task), so
        # concurrent siblings cannot reset each other's.
        with ancestor_context() as effective_prehook:
            return await invoke_function(
                local_hooks=resolved_hooks,
                config_override=config_override,
                prehook=effective_prehook,
                parent_scope=parent_scope,
                inputs=inputs,
            )

    # Which closure follows the root: under `jaz.ainvoke` the agent's REPL runs on the async
    # path, so its sub-invoke is `ainvoke`, and every descendant's is too, since `_ainvoke`
    # builds its children the same way. `invoke` is not bound beside it. The user's call
    # (2026-11-24), taken over binding both: one primitive per path keeps the prompt to one
    # tool, at the cost that an agent under `jaz.ainvoke` must `await` every sub-invoke.
    # A forgotten `await` is not yet detected (#1911).
    #
    # The agent-facing sub-invoke is a single full signature: the `invoke` closure itself —
    # `(*local_config_hooks, **inputs)`, the same positional hooks + ConfigOverride surface as
    # the public `jaz.invoke`. The agent declares a return type / validators / metadata with the
    # ReturnType / ValidateReturn / ValidateREPLCode / MetaData hooks and a local override with
    # ConfigOverride — the hook classes must be reachable in the REPL (passed in as inputs by the
    # host). Binding inputs as REPL variables is a SEPARATE concern (not gated here): #568 removed
    # `expose_inputs_in_repl`, inputs always bind, and withholding them is a hook's
    # `DropFromNamespace` on the first turn (jaz-evals-internal's `CodeAct` is one).
    #
    # (There is no minimal `(**inputs)`-only variant: the `allow_config_hooks_in_subinvoke`
    # toggle that selected it was removed — the positional channel is always open. The former
    # `simplify_recursive_invoke` toggle and the string-based `restrict_invoke_args` "code
    # strings" lever were removed earlier for the same reason.)
    #
    # Expose the full closure directly — its signature/docstring IS the agent-facing tool
    # description.
    # TODO(#1223): under `restrict_invoke_args` the advertised positional-hook channel is one the
    # AST guard vetoes at runtime — make the rendered signature consistent with that guard.
    return ainvoke if inspect.iscoroutinefunction(invoke_function) else invoke
