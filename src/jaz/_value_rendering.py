"""Value rendering: the text an agent's prompt shows for each input.

:func:`render_value` turns an arbitrary object into that text. Most values render as their
``str()``; a class, a module, any other callable, and an object with no ``str()`` of its own
render as a description of how to use them. The prompt builder calls it for every input, and
the console's ``?expr`` calls it to show what an agent would see.
"""

from __future__ import annotations

import enum
import functools
import inspect
import logging
import os
import pkgutil
import reprlib
import sys
import types
import typing
from collections.abc import Callable, Iterable, Mapping

# PEP 649 (3.14+). Before that, annotations are a plain dict in the class namespace and
# this module does not exist. A `version_info` guard rather than try/except, so a type
# checker pinned to an older version sees the branch as unreachable instead of a missing
# import.
if sys.version_info >= (3, 14):
    import annotationlib
else:
    annotationlib = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# `render_value` is private; there is no "default" left for it to be the default OF. It used
# to be `default_desc`, the half of the experimental description system that nothing in-tree
# overrode: a type could supply prompt text separate from its `str()` through `__desc__`, and
# this rendered every value that did not. v1 does not include the description system, so the
# override went and this rule stayed, because the prompt builder cannot work without it.
#
# What went with it, accepted: a value can no longer read differently in a prompt than in a
# REPL, since `__str__` now serves both, and `__str__` takes no arguments, so rendered text
# cannot be phrased against the kwarg the value is bound under.
#
# The rule is public behaviour even though the name is not: the agent-facing `invoke`
# docstring states it to every sub-agent author (`_subinvoke.py` has the exact, deliberately
# understated wording).


def render_value(value: object, bound_name: str | None = None) -> str:
    """Render ``value`` as the text an agent's prompt shows for it.

    A ``str`` for most values, with three exceptions: a class or a module renders as its
    docstring and public members (for a module, ``__all__`` when it declares one, and for a
    package also the names of its submodules not yet imported, which it does not import);
    any other callable (a function, a method, or an object with ``__call__``) as its
    signature and docstring, which for an object with ``__call__`` is followed by ``__call__``'s own
    docstring when it has a different one, and then by its public members; and an object
    that renders itself *neither* through ``__str__`` nor through ``__repr__`` as its class
    docstring and public attributes.

    A member that belongs to the value itself -- defined or annotated on its own class, set on the
    instance, or for a module a function defined in the module's own package -- renders in
    full. Members inherited from a base class are listed by name, grouped under the base that
    defines them, and functions a module imports from another package by name, grouped under
    the module they come from; ``help()`` on one gives the rest. A class listed as a member
    renders as its signature and the first paragraph of its docstring. A classmethod,
    staticmethod or property is tagged as one, and a property without a setter as
    ``read-only`` unless its type overrides ``__set__``. A property wrapped in a classmethod
    is read on the class before Python 3.13 and renders untagged, with its getter's
    annotated return type; from 3.13, where reading it gives a method that cannot be called,
    it is tagged ``classmethod`` and shows no signature. A
    member marked deprecated with PEP 702's ``@deprecated`` is not listed. Members are
    classified from what the class defines, not by attribute lookup, so when a class's or an
    instance's type (for a class, its metaclass) defines ``__getattribute__`` in Python, a line
    above the members says a member may not be what the class defines; a class that defines
    one for its instances gets a line saying the same of an instance's members. A module gets
    no such line.

    A class or callable is described as above even when it defines ``__str__``. A value meant
    to be read through its ``__str__`` should therefore not define ``__call__``.

    "Renders itself" is the load-bearing test, and it asks about both dunders because
    ``str()`` falls back to ``__repr__``. Asking only about ``__str__`` sent every library
    type that defines ``__repr__`` — a ``DataFrame``, a ``Series`` — into the member walk;
    see :func:`_has_own_rendering`.

    A member whose value is a builtin scalar (``int``, ``float``, ``bool``, ``str``, ``bytes``,
    ``None``), or a builtin ``list``, ``tuple``, ``dict``, ``set`` or ``frozenset`` of at most
    1000 of them, shows that value. A long one is abbreviated (a string or ``bytes`` to about
    100 characters, an ``int`` to 40 digits, a list or tuple to 20 items, a dict to 10, a set
    to 6) and marked ``(abbreviated; <length>)``, giving the whole value's length: a
    container's item count, even when only an item was cut. Any other member value, including
    an ``int`` of more than 4300 digits, shows its type.

    Nothing else here is truncated. Bounding what reaches the prompt is the caller's job and the
    caller already has the knob — ``max_invoke_input_length`` on the protocol — so a second
    ceiling inside the renderer would be one this function picked, unconfigurable, silently
    overriding a caller who deliberately raised theirs.

    ``bound_name`` is the name the value renders under, normally the kwarg it is passed to
    :func:`jaz.invoke` as. Without one, a class or function renders under its own
    ``__name__`` and anything else renders unnamed — no placeholder is invented.

    Members of a nested namespace are **not** listed: a namespace renders its own top-level
    names, and a namespace among them renders as a single entry rather than being walked into.
    """
    # Not recursive, by executive call (user, 2026-09-09): walking nested namespaces is
    # unbounded in the one direction that costs the most — an input two levels deep can
    # dominate the prompt, and the agent pays for it on every turn. Top-level names only,
    # so the size of this rendering is a function of the value the author actually passed.
    #
    # Shape decides before `__str__` is consulted, by executive call (user, 2026-10-03): what
    # you can do with a value decides which channel describes it. A thing you call or
    # instantiate is described by how to use it (signature and docstring); a thing you read
    # by what it holds (`str()`). A callable's `__str__` is almost always a NAME — written to
    # sit inside other output (`ZZ` in `Poly(x, domain=ZZ)`, an op name in a graph dump,
    # `<function f at 0x…>` through a wrapper) — not a description for a reader starting cold.
    #
    # Measured before deciding, over module-level objects in 145 installed packages (#1585
    # has the scan): of 418 callables and classes with a Python-written `__str__`, deferring
    # to it rendered 238 worse than their docstring, 161 no better and 19 better; deferring
    # to a C-level one broke 1,281 of 1,289 (`np.sqrt` as `<ufunc 'sqrt'>`; the other 8
    # raise either way). Rejected with it: deferring only to a Python-written `__str__` (the
    # 238 above), only when `str() != repr()` (`np.all` passes, its two differ only in the
    # address), and only to a multi-line `str()` (fits the scan, but fitted to three
    # positives). The cost is data that happens to be callable — `mpmath.pi`,
    # `matplotlib.colormaps` — renders as a callable; its docstring still says what it holds,
    # or how to get it, in 15 of the 19 cases. A value that wants its `__str__` rendered
    # should not be callable: AppWorld's `apis` root prompted this, is never called itself,
    # and drops `__call__` in jaz-lang/jaz-evals-internal#332.
    if isinstance(value, type):
        return _format_class(bound_name, value)
    if callable(value):
        return _format_callable(bound_name, value)
    if isinstance(value, types.ModuleType):
        return _format_module(bound_name, value)
    if not renders_as_str(value):
        return _format_object(bound_name, value)
    return str(value)


def renders_as_str(value: object) -> bool:
    """Whether :func:`render_value` shows ``value`` as its ``str()``, as it does data, rather
    than describing it: true unless ``value`` is a class, a callable, a module, a
    ``SimpleNamespace``, or an object whose type renders itself through neither ``__str__``
    nor ``__repr__``."""
    # `render_value`'s last branch is gated by this, and the clauses before
    # `_has_own_rendering` repeat its earlier branches, so a branch added there belongs here
    # too (`test_renders_as_str_says_whether_a_value_renders_as_its_str`). The console's
    # `/vars` reads it to show data as a capped repr without rendering it whole.
    #
    # A bare namespace is walked even though it defines `__repr__`, for the same reason
    # `render_value` has a module branch: `SimpleNamespace` is the stdlib's ANONYMOUS
    # NAMESPACE type, with no domain meaning of its own beyond the names it carries, so the
    # names ARE the description. A `dataclass`, an `argparse.Namespace` or an attrs class is
    # not exempted and does not want to be — each is a domain type whose generated repr states
    # its own values, which is a better description than a walk of its fields.
    #
    # (Unbounded recursion is a consequence, not the reason. `SimpleNamespace.__repr__`
    # nests without limit and spells leaves as `<function f at 0x104e85940>` — but so does
    # every generated repr, and those are left alone.)
    # `type(...) is`, not isinstance: a SUBCLASS may define its own `__repr__`, and then it
    # does print itself and the argument above does not apply to it.
    return not (
        isinstance(value, type)
        or callable(value)
        or isinstance(value, types.ModuleType)
        or type(value) is types.SimpleNamespace
    ) and _has_own_rendering(value)


def _own_name(value: object) -> str | None:
    """The value's own ``__name__``, when it has a usable one.

    Only functions, classes and modules carry one. `getattr` rather than an `isinstance`
    chain because anything defining it means it as its name — and a non-`str` one (a `Mock`
    fabricates attributes) is not usable as a label.
    """
    own = getattr(value, "__name__", None)
    return own if isinstance(own, str) and own else None


def _has_own_rendering(value: object) -> bool:
    """Whether ``value``'s type renders itself, via its own ``__str__`` OR ``__repr__``.

    `str()` falls back to `__repr__`, so asking only about `__str__` — as this dispatch once
    did — misreads every library that follows the convention of defining `__repr__` and
    leaving `__str__` alone. pandas is the case that made it urgent: a `DataFrame` answered
    "no rendering of its own" and took the member walk, producing ~715,000 characters of
    pandas API docs that never once mentioned the frame's columns or its data, where
    `str(df)` is a few dozen characters that show both.

    Read out of each class's `vars()` rather than by comparing `type(value).__str__` to
    `object.__str__`: when the metaclass defines `__str__` as a property, the comparison form
    evaluates it, and this predicate runs on every described input. (A metaclass
    `__getattr__` is *not* a hazard here — `__str__` always resolves on `object`, so the
    fallback hook never fires for it.)
    """
    return any(
        attr in vars(base)
        for base in type(value).__mro__
        if base is not object
        for attr in ("__str__", "__repr__")
    )


def _first_paragraph(text: str) -> str:
    """The first paragraph of ``text`` — what a nested or bulk listing shows.

    A paragraph rather than a first line: numpydoc-style summaries wrap, so cutting at the
    newline truncates mid-sentence for a minority of members and does so silently.
    """
    return text.split("\n\n", 1)[0].strip()


def _format_module(name: str | None, mod: types.ModuleType) -> str:
    """Render a module as its docstring and a line per public member, as a class renders.

    The public members are ``__all__`` when the module declares one, since that is the
    author's own statement of its public surface, and otherwise every name it assigns or
    annotates without a leading underscore. A nested module renders as one line, not walked
    into. A package also names its submodules that are not yet imported, on one line,
    without importing them; one that shares its name with an ``__all__`` entry a module-level
    ``__getattr__`` serves is noted on that entry's line instead. On Python 3.14, reading the
    module's annotations evaluates them.
    """
    # Rendered like a class, by executive call (user, 2026-10-04): a module is a namespace of
    # things to call, which is what the class walk describes. It used to render only its
    # docstring's first paragraph and the bare names it exports, because a walk of `numpy`
    # with full docstrings reached ~1,056,000 characters; that bounded big libraries by
    # starving every module of signatures, a five-function `tools.py` included. Size is #1586's
    # question, for classes and modules alike, and is not answered here.
    label = name or _own_name(mod)
    # Unnamed, it says so in prose: the bare `[module]:` form is the one `_format_object`
    # argues against, and the two should not contradict each other.
    head = f"`{label}` [module]" if label else "A module"
    # vars(), not getattr: a lazy-import module defines a PEP 562 module-level `__getattr__`,
    # and those are exactly the modules someone hands an agent.
    own = vars(mod)
    # On 3.14 this evaluates the module's annotation expressions (`_own_annotations` says
    # why no format avoids it) -- user code the names-only rendering never ran. Read even
    # with `__all__`, since a declared name may be annotated and never assigned.
    annotations = _own_annotations(mod)
    exported = own.get("__all__")
    if isinstance(exported, (list, tuple)) and all(
        isinstance(n, str) for n in exported
    ):
        # `dict.fromkeys` because a hand-written `__all__` can repeat a name.
        names = sorted(dict.fromkeys(exported))
    else:
        # Annotated but unassigned names too (`count: int`), as the class walk lists them.
        names = sorted(n for n in {*own, *annotations} if not n.startswith("_"))
    # Every public one, `__all__` or not, as `help()` lists a package's contents: `__all__`
    # says what a star import binds, and `import pkg.sub` works for any submodule.
    submodules = [
        n for n in _unimported_submodules(own) if not n.startswith("_") or n in names
    ]
    lines = _head_block(head, _get_doc(mod), "  ", bool(names) or bool(submodules))
    # `vars()`, as for everything else here; a module may have deleted its `__name__` or set it
    # to `None`, and then nothing can be told apart from it, so every member is its own.
    mod_name = own.get("__name__")
    package = mod_name.split(".")[0] if isinstance(mod_name, str) else None
    imported: dict[str, list[str]] = {}
    shadowed: set[str] = set()
    for n in names:
        if n in own and _is_deprecated(own[n]):
            continue
        if n in own or n in annotations:
            # In full when defined in this module's package; NAMED, grouped by where it comes
            # from, when imported from another, as an inherited member is (`_walk_members` has
            # why named rather than dropped or described). The package, not the module: a
            # package re-exports its submodules' API from `__init__` (`requests.get` lives in
            # `requests.api`), and that is its own. Only a function says where it was defined; a
            # plain value is the module's own, whatever its type's origin. A function from
            # `__main__` -- a script or a notebook -- is the user's own code wherever it is
            # collected. Known limitation: "package" is the first dotted component, so separately
            # distributed namespace packages sharing one (`google.protobuf`, `google.cloud`) count
            # as one package, and a function one imports from another renders in full.
            origin = _defined_in(own[n]) if n in own else None
            if (
                package is None
                or origin is None
                or origin == "__main__"
                or origin.split(".")[0] == package
            ):
                lines.append(_member_line(mod, n, annotations))
            else:
                imported.setdefault(origin, []).append(n)
        elif "__getattr__" in own:
            # Declared in `__all__`, supplied by the module's PEP 562 `__getattr__` on first
            # access. Not fired: that is typically an import. (A module built with
            # `importlib.util.LazyLoader` is different: `vars()` above loads it, as it did
            # before.) A submodule of the same name is noted on this line rather than listed
            # as the name: `pkg.x` and `from pkg import x` give whatever `__getattr__` returns,
            # typically that submodule but not always, until `import pkg.x` runs, which never
            # consults `__getattr__` and binds the submodule over it (observed: a package whose
            # `__getattr__` returns `len`, CPython 3.12.12 and 3.14.3). Saying both is the user's
            # call (2026-11-04, #1876) over listing it as the submodule, wrong when
            # `__getattr__` supplies something else, and over dropping the submodule, which
            # hides it in the common case.
            if n in submodules:
                shadowed.add(n)
                lines.append(
                    f"  - `{n}` (loaded on first access; a submodule of that name exists)"
                )
            else:
                lines.append(f"  - `{n}` (loaded on first access)")
        elif n in submodules:
            # Declared in `__all__` and not yet imported: listed with the other submodules.
            continue
        else:
            # A stale `__all__` entry: nothing defines it. Not `(unreadable)`, which means
            # reading a value that exists raised.
            lines.append(f"  - `{n}` (not defined)")
    lines.extend(
        _named_group(f"imported from `{origin}`", group)
        for origin, group in imported.items()
    )
    if unlisted := [n for n in submodules if n not in shadowed]:
        lines.append(_named_group("submodules (not yet imported)", unlisted))
    return "\n".join(lines)


def _unimported_submodules(own: dict[str, object]) -> list[str]:
    """The names of a package's submodules that are not bound on it, without importing any."""
    # `pkgutil.iter_modules` over the package's `__path__`, as `help()` lists PACKAGE CONTENTS
    # (https://github.com/python/cpython/blob/v3.12.12/Lib/pydoc.py#L1310-L1321). It lists
    # the directories through the import system's finders and imports nothing (observed: no
    # `xml.*` module is in `sys.modules` after it on `xml`, CPython 3.12.12; a test pins it).
    # The filter drops every name already bound on the package, which is an imported
    # submodule (rendered as a member) or an attribute that shadows a submodule's name
    # (`a = 3` beside `a.py`), which then gets no submodule line. An unreadable `__path__`
    # costs the line, not the description.
    path = own.get("__path__")
    if path is None:
        return []
    try:
        found = {info.name for info in pkgutil.iter_modules(path)}  # type: ignore[arg-type]
        found |= _namespace_subpackages(path)  # type: ignore[arg-type]
    except Exception:  # noqa: BLE001 — a custom `__path__` or path hook is user code
        return []
    return sorted(n for n in found if n not in own)


def _namespace_subpackages(path: Iterable[object]) -> set[str]:
    """Directories on ``path`` without ``__init__`` that hold a module file."""
    # `iter_modules` skips a directory without `__init__`
    # (https://github.com/python/cpython/blob/v3.12.12/Lib/pkgutil.py#L151-L164), though
    # `import pkg.ns` imports it as a PEP 420 namespace subpackage (observed: CPython 3.12.12),
    # so `help()` has the same gap. Every such directory imports, so "holds a module file" is
    # what keeps resource directories (`botocore/data`, `huggingface_hub/templates`) off the
    # line while `litellm/types` is on it (observed in this repo's venv on 2026-10-25 with
    # botocore 1.43.111, huggingface_hub 1.4.1 and litellm 1.105.0; which directories hold
    # one can change between releases). A filesystem read only, and a non-`str` entry (a zip
    # importer's path) is skipped; a directory that cannot be listed is skipped, as
    # `iter_modules` skips one.
    found: set[str] = set()
    for entry in path:
        if not isinstance(entry, str):
            continue
        for name, child in _subdirectories(entry):
            if _holds_module_file(child):
                found.add(name)
    return found


# How many directories `_holds_module_file` lists per candidate before it answers no. A
# module file at any depth counts, so a namespace subpackage holding only subpackages
# (`outer/inner/x.py`) is listed, but a resource tree holds none and would be read whole on
# every render: `botocore/data` is 907 directories (observed, botocore 1.43.111). 16 covers a
# namespace chain 16 levels deep, or a few levels with a handful of code-free siblings,
# while keeping a resource directory to 16 listings and stopping a symlink loop. Known
# limitation: a module file reached only after 16 directories is not found.
_NAMESPACE_SCAN_BUDGET = 16


def _holds_module_file(directory: str) -> bool:
    """Whether ``directory`` or one below it holds a module file, within the scan budget."""
    # Breadth-first and sorted, so the answer does not depend on the filesystem's listing
    # order. Only identifier-named directories are descended into, since no other can be
    # on an import path; a module file is one whose module name is an identifier, which
    # keeps `__pycache__` out (`x.cpython-312.pyc` is named `x.cpython-312`).
    queue = [directory]
    for _ in range(_NAMESPACE_SCAN_BUDGET):
        if not queue:
            return False
        current = queue.pop(0)
        names = sorted(_listdir(current))
        if any((m := inspect.getmodulename(n)) and m.isidentifier() for n in names):
            return True
        queue.extend(child for _, child in _subdirectories(current, names))
    return False


def _subdirectories(
    directory: str, names: list[str] | None = None
) -> list[tuple[str, str]]:
    """The identifier-named subdirectories of ``directory``, as ``(name, path)`` pairs."""
    if names is None:
        names = sorted(_listdir(directory))
    pairs = [(n, os.path.join(directory, n)) for n in names if n.isidentifier()]
    return [(n, child) for n, child in pairs if os.path.isdir(child)]


def _listdir(path: str) -> list[str]:
    """``os.listdir``, empty for a path that is not a readable directory."""
    try:
        return os.listdir(path)
    except OSError:
        return []


def _defined_in(value: object) -> str | None:
    """The module a function says it was defined in; ``None`` for anything else."""
    # Functions only. A class in a walk is summarised to its first paragraph whatever its
    # origin, so it stays on its own line. A `partial` comes from where the function it
    # wraps does (`attrs.frozen` is a `partial` of `attr._next_gen.define`), not from
    # `functools` -- which from 3.14, where `isroutine` is true for one, it would otherwise
    # read as. By attribute, not `getattr_static`, which returns `function.__module__`'s
    # descriptor rather than its value; guarded, because `isroutine` answers through
    # `__class__`, which any object can claim, and then the read reaches its `__getattr__`.
    # The `partial` test is by `type()` for the same reason.
    while issubclass(type(value), functools.partial):
        value = typing.cast("functools.partial[object]", value).func
    if not inspect.isroutine(value):
        return None
    origin, _ = _safe_getattr(value, "__module__")
    return origin if isinstance(origin, str) else None


def _format_callable(name: str | None, value: Callable[..., object]) -> str:
    """Render a callable, falling back to its own ``__name__`` when unnamed.

    A callable with neither — a `functools.partial`, an instance with `__call__` — renders
    as ``A callable with signature `(...)`: ...``, with nothing standing in for the name it
    does not have.
    """
    # Through the same ladder and the same doc reader the member walk uses. This used to
    # call `inspect.signature`/`_get_doc` directly, which meant a proxy — a class defining
    # both `__getattr__` and `__call__` — was probed 8 times as a top-level INPUT and 0 times
    # as someone's attribute, and a `functools.partial` showed `functools.partial`'s own
    # class docstring instead of the wrapped function's. Same asymmetry, same direction, as
    # the constructor-in-the-header fix.
    label = name or _own_name(value)
    sig = _static_signature(value)
    doc = _indent_continuation(_callable_doc(value), "  ")
    # Unnamed only off the prompt path (the console's `?expr`, a direct call without a name).
    # In prose, as `_format_module` and `_format_object` say it for theirs: a bare `` `(y)` ``
    # reads as a tuple, and `A callable `(y)`` as a callable named `y`.
    head = (
        f"`{label}{sig}`: {doc}"
        if label
        else f"A callable with signature `{sig}`: {doc}"
    )
    # An object that is callable is still an object: its other public members are listed as
    # an object's are, by executive call (user, 2026-10-04). Without them a tool object's
    # `.reset()` or `.fetch()` was invisible -- of 613 public methods the scanned callable
    # objects' own classes define, the header named 24%. A function, a method and a `partial`
    # are not walked: their attributes are machinery, not interface. (A class never reaches
    # here; `render_value` renders it first.) (From 3.14
    # `isroutine` already covers a `partial`; before it, only the explicit check does.)
    if inspect.isroutine(value) or isinstance(value, functools.partial):
        return head
    members = _walk_members(value, type(value))
    if not members:
        return head
    return "\n".join([head, *([""] if "\n" in head else []), *members])


def _safe_getattr(obj: object, name: str) -> tuple[object, bool]:
    """``(value, ok)`` for ``obj.name``, never raising.

    Rendering a value walks its public attributes, and reading one runs arbitrary user
    code: a `@property` that raises, a descriptor that hits the network, a lazy attribute
    whose backing store is gone.

    This swallows where `render_value`'s final `str()` raises, and the asymmetry is the point: a member
    whose VALUE cannot be read costs one line, annotated `(unreadable)`, while the other
    members still render — whereas a failed `str()` leaves no description at all. Local
    degradation is worth hiding; total failure is not.

    The guard covers reading the value and nothing else. Other user code a member's line
    touches -- a raising `__doc__` property, an object lying about its `__class__` -- is
    contained by `_member_line`, at the same cost of one line. What the head line touches,
    such as a metaclass `__doc__` that raises, still propagates raw.
    """
    try:
        return getattr(obj, name), True
    except Exception:  # noqa: BLE001 — arbitrary user code; nothing here is recoverable
        return None, False


# HOW A MEMBER IS CLASSIFIED, and why not `callable(value)`.
#
# The walk used to ask `callable(getattr(obj, name))`. Two things are wrong with that. It is
# not a test for "method" — `self.handler = lambda a: 5` is an attribute whose value happens
# to be callable, and it rendered in method shape. And `getattr` RUNS the user's code to find
# out: a `@property` getter, a descriptor that opens a socket, pandas' `.sparse` accessor
# (which raises on an ordinary frame and took the whole invoke down with it in 0.2.0a4).
#
# So the member is classified from `inspect.getattr_static`, which resolves a name the way
# Python does — data descriptor, then instance dict, then non-data descriptor, then class
# variable — WITHOUT invoking any of them. Only kinds whose `__get__` is implemented in C or
# in the stdlib are then bound; everything else renders from the descriptor object itself.
#
# `_safe_getattr` survives, and two paths still reach it: reading the value behind a C
# slot/getset on an instance, and `str()` on the self-describing branch.
#
# Those are not quite the only places user code runs. Rendering a signature calls `repr()` on
# every default — unavoidable, since `a=0` cannot be shown without it — and formats every
# annotation, and a class whose `__signature__` is computed when read has it read once (see
# `_static_signature`). What the walk guarantees is narrower than "nothing of yours runs", and worth
# stating exactly: **nothing runs merely to decide what KIND a member is**, and nothing that
# does run can take the description down. Classification is entirely static; `_render_signature`
# contains the repr hazard by eliding the defaults it cannot read.
#
# WHY STATIC, and not `getattr` under a try/except. A try/except contains only a getter that
# raises. It does nothing for one that succeeds at a cost: a query or an API call, a
# `functools.cached_property` that computes and stores its result on the instance the user
# passed (https://github.com/python/cpython/blob/v3.12.12/Lib/functools.py#L998-L1000), a
# `Mock` that adds a child for each name read (observed: `getattr(Mock(), "x")` adds `x` to
# `_mock_children` on 3.12.12), a getter that blocks. Rendering runs because a value was
# passed, not because anyone asked for that work, and before the agent can react. A read
# value would not classify the member anyway: a property's type and docstring come from its
# getter without calling it.
#
# What static gives up: it reads what the class DEFINES, and a user hook can make a lookup
# return something else. On most hooks the walk shows less rather than guess -- an overridden
# `__get__` renders unbound or as `(...)`, a `__doc__` it cannot read as `(unreadable)`.
# `__getattr__` runs only when the normal lookup fails
# (https://docs.python.org/3.12/reference/datamodel.html#object.__getattr__), so a listed
# member is what a caller gets unless reading it raises `AttributeError`; the names it serves
# are just not listed. The hook that would make the walk lie is a Python-written
# `__getattribute__`, which runs for every name, defined or not
# (https://docs.python.org/3.12/reference/datamodel.html#object.__getattribute__);
# `_lookup_override_notes` says so in a class's or an instance's render, though not in a
# module's, which `_format_module` renders without `_walk_members`. Static still wins the
# trade: dynamic lookup fails on ordinary library code (the pandas accessor above), before the
# agent can act, while static fails only on a hook the user wrote, and the agent meets the
# difference when it uses the member.

# Kinds whose `__get__` is C or stdlib, so binding one cannot execute anything of the user's.
# Spelled as exact types on purpose: `inspect.ismethoddescriptor` is duck-typed ("has
# `__get__`, no `__set__`, is not a function or class") and matches pandas' `Accessor`, so
# using the predicate here would re-open the crash this rewrite exists to close.
# NOT `BuiltinFunctionType`: a builtin function is not a descriptor at all, so `x = len` in
# a class body stays exactly `len` on lookup. It falls through to the value branch, which
# renders it as the callable it is.
_BINDABLE_C_KINDS = (
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.ClassMethodDescriptorType,
)


def _is_type_alias(value: object) -> bool:
    """``list[int]``, ``Optional[str]``, a ``TypeVar`` — a type expression, not a value."""
    if isinstance(value, typing.TypeAliasType):
        # A 3.12 `type Row = list[int]`. Its `str()` is just "Row", so show what it aliases.
        return True
    return (
        isinstance(value, (types.GenericAlias, types.UnionType, typing.TypeVar))
        or type(value).__module__ == "typing"
    )


def _defines_call(cls: type) -> bool:
    """Whether instances of ``cls`` are callable in their own right.

    Scans each class's `vars()` rather than asking `getattr_static(cls, "__call__")`, which
    falls back to the METATYPE: `type.__call__` exists for every class, so the lookup form
    answers True for `5`, `"s"`, `[]` and everything else, and the branches below it would
    never be reached.
    """
    return any("__call__" in vars(base) for base in cls.__mro__ if base is not object)


class _Elided:
    """Stands in for a default whose own ``repr()`` cannot be trusted."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "..."


_ELIDED = _Elided()


def _render_signature(sig: inspect.Signature) -> str:
    """``str(sig)``, with any default that cannot be shown elided to ``...``.

    `Signature.__str__` calls `repr()` on every default, which runs user code: a default whose
    `__repr__` raises would take the whole description down. Each default is rendered on its
    own, so one that cannot be shown costs that parameter only; the call's shape (which
    parameters are optional) is kept either way.
    """
    try:
        params = [
            p
            if p.default is inspect.Parameter.empty
            else p.replace(default=_default_text(p.default))
            for p in sig.parameters.values()
        ]
        return str(sig.replace(parameters=params))
    except Exception:  # noqa: BLE001 — an annotation's own repr, or an exotic Signature
        return "(...)"


class _DefaultText:
    """A default's display text, given as its ``repr`` so ``Signature`` prints it verbatim."""

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


def _default_text(default: object) -> object:
    """What a signature shows for ``default``: its ``repr()``, or ``...`` when that raises."""
    # The repr is shown as written, memory addresses included (`<object object at 0x...>`).
    # Executive call (user, 2026-10-08): no address scrubbing in the renderer. The reasons that
    # were given for it do not hold up -- replay divergence also sees addresses in REPL output,
    # which the renderer cannot reach (tracked for the replay comparator in #1627); prompt caching
    # is unaffected within a run and the opener is the only prefix runs could share; and a diff
    # that differs only in an address is easy to read past. An identity-based scrubber with
    # per-prompt labels was built and dropped for that reason.
    try:
        return _DefaultText(repr(default))
    except Exception:  # noqa: BLE001 — an arbitrary `__repr__`
        return _ELIDED


def _bound_signature(sig: inspect.Signature) -> inspect.Signature | None:
    """``sig`` as seen through a bound receiver, or ``None`` if it cannot take one."""
    # The stdlib's rule, from `inspect._signature_bound_method` (private, so restated rather
    # than called): a leading positional parameter is the receiver and goes; a leading
    # `*args` absorbs the receiver and stays, so `__call__(*args)` is called with arguments,
    # not `()`; with no parameter at all, or a keyword-only or `**kwargs` one first, there is
    # nowhere for the receiver to go and calling it as a method raises.
    params = list(sig.parameters.values())
    if not params or params[0].kind in (
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.VAR_KEYWORD,
    ):
        return None
    if params[0].kind is inspect.Parameter.VAR_POSITIONAL:
        return sig
    return sig.replace(parameters=params[1:])


def _drop_first_param(sig: inspect.Signature | None) -> str:
    bound = None if sig is None else _bound_signature(sig)
    return _UNKNOWN_SIGNATURE if bound is None else _render_signature(bound)


def _class_tag(cls: type) -> str:
    """``[class]``, or ``[abstract class]`` when calling it would raise.

    The constructor is still shown for an abstract class: it is the signature every concrete
    subclass takes, and a reader handed the base usually wants exactly that. What the tag adds
    is the one thing the signature cannot say — that this particular call raises
    ``TypeError``. `inspect.isabstract` reads `__flags__`, so it runs no user code.
    """
    return "[abstract class]" if inspect.isabstract(cls) else "[class]"


def _metaclass_call(cls: type) -> types.FunctionType | None:
    """The metaclass's ``__call__``, when one is written in Python.

    Every class is callable through its metatype, but for a plain class that is ``type``'s
    C slot wrapper (and ``EnumMeta``'s is C as well), so this returns ``None`` for them and a
    real function only for a metaclass someone wrote.
    """
    # `enum` is carved out, and it is the reason this needs a carve-out at all: on 3.12
    # `EnumType.__call__` IS a Python function, but it is the FUNCTIONAL API — the thing that
    # builds a whole new enum class (`Color("Color", "RED GREEN")`) overloaded with value
    # lookup. Reporting it would advertise
    # `Color(value, names=..., *values, module=None, ...)` for a type whose members you reach
    # as `Color.RED`. No static signal separates a lookup protocol from a constructor, so the
    # exception is named rather than inferred.
    if isinstance(cls, enum.EnumMeta):
        return None
    call = inspect.getattr_static(type(cls), "__call__", None)
    return call if inspect.isfunction(call) else None


def _ctor_dunders(cls: type) -> tuple[types.FunctionType | None, ...] | None:
    """``__init__`` then ``__new__``, unwrapped, keeping only Python functions.

    ``None`` if either is a wrapper whose ``__get__`` is overridden, or is set to ``None``: the
    call runs that code, or raises, so the other dunder does not say what the constructor takes.
    """
    out: list[types.FunctionType | None] = []
    for dunder in ("__init__", "__new__"):
        # Never absent on a class: both are found through `object` at worst.
        fn = _unwrapped_method(inspect.getattr_static(cls, dunder, None))
        if fn is None:
            return None
        out.append(fn if inspect.isfunction(fn) else None)
    return tuple(out)


def _static_signature(value: object) -> str:
    """``value``'s call signature, obtained without running the user's code -- except a
    class's ``__signature__`` that is computed when read, which is read once.

    `inspect.signature` on anything that is not a routine reads a handful of dunders off the
    object (`__signature__`, `__wrapped__`, `__call__` and friends), so on a proxy or a mock
    — a class defining both `__getattr__` and `__call__` — merely describing it fires
    `__getattr__` once per probe. Hence the ladder: a declared
    `__signature__` first (what `functools.wraps`, click and typer set, and the one thing a
    naive `__call__` read destroys), then the stdlib wrappers, then the `__call__` slot.
    """
    if inspect.isroutine(value):
        # Functions, bound methods, builtins and C descriptors have no `__getattr__` to fire.
        return _get_signature(value)
    if isinstance(value, type):
        # A class's constructor, NOT `inspect.signature(cls)` — that one fires the metaclass
        # `__getattr__` for `__signature__` and `_partialmethod` (`__partialmethod__` on 3.14).
        #
        # A declared `__signature__` first, same as the non-class ladder below: a class that
        # states its own call signature is stating the constructor, and the `__init__` read
        # would silently overrule it.
        own_sig = inspect.getattr_static(value, "__signature__", None)
        if isinstance(own_sig, inspect.Signature):
            return _render_signature(own_sig)
        # A `__signature__` stored as something else, a descriptor that builds one, is read once
        # and used if the read returns a `Signature`. The one attribute read on a class that runs
        # its code: executive call (user, 2026-11-28, widened from `ReturnType`'s description to
        # all rendering on 2026-11-29). Pydantic stores `__signature__` as a `LazyClassAttribute`
        # (observed on pydantic 2.12.5), so the static read alone renders `(...)` and hides every
        # field. The only other kind observed is an enum's: a `classmethod` before Python 3.14,
        # whose read is no `Signature`, and on 3.14 a property on `EnumType` whose read is
        # `(*values)`, which the varargs rule below sends on to the constructor rung (observed:
        # the top-level classes of 300 installed packages on Python 3.12.9, 3,274 classes, 318
        # pydantic models and 85 enums; and `Color(value)` on 3.12, 3.13 and 3.14.3). Rejected:
        # `inspect.signature(cls)`, which also fires a metaclass `__getattr__` for
        # `_partialmethod` (`__partialmethod__` on 3.14); and listing annotated fields
        # statically, which shows no defaults, so an optional field reads as required. The read
        # still goes through a metaclass `__getattribute__`, and one that hangs is not contained.
        if own_sig is not None:
            try:
                computed = value.__signature__
            except Exception:  # noqa: BLE001 — the class's own code; the ladder below still works
                computed = None
            # A signature of only `*args`/`**kwargs` describes nothing, as the constructor rung
            # below rules: on Python 3.14 an enum's metaclass computes `(*values)` here, where
            # its constructor takes one `value` (observed on 3.14.3).
            if isinstance(computed, inspect.Signature):
                params = list(computed.parameters.values())
                if not (
                    params
                    and all(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params)
                ):
                    # `-> None` is `__init__`'s annotation, not the constructor's (as below).
                    return _render_signature(
                        computed.replace(return_annotation=inspect.Signature.empty)
                    )
        # `Cls(...)` runs `type(Cls).__call__`, so a metaclass that defines one IS the
        # constructor and `__init__` is only whatever it chooses to delegate to. Read it
        # first — otherwise the header advertises `Client()` for a class whose real call is
        # `Client(name, *, region='us')`, which is wrong rather than merely incomplete.
        #
        # `isfunction` is the whole discriminator: every class has a `__call__` through its
        # metatype, but on a plain class that is `type`'s C slot wrapper, and on `EnumMeta`
        # it is C too. Only a metaclass written in Python reaches this.
        dunders = _ctor_dunders(value)
        for source in (_metaclass_call(value), *(dunders or ())):
            if source is None:
                continue
            # `-> None` is `__init__`'s annotation, not the constructor's: calling the class
            # returns an instance. Showing it would tell the agent the call has no useful
            # result.
            read = _read_signature(source)
            if read is None:
                return _UNKNOWN_SIGNATURE
            sig = read.replace(return_annotation=inspect.Signature.empty)
            # Through `self`, or the metaclass's `cls`, as a method binds it. A source with
            # nowhere to put the receiver makes construction raise, so the class has no
            # constructor to show. Unknown, not the next source: that would advertise a call
            # this source breaks (`__init__()` beside `__new__(cls, x)` renders `C(x)`, and
            # `C(1)` raises).
            bound = _bound_signature(sig)
            if bound is None:
                return _UNKNOWN_SIGNATURE
            params = list(bound.parameters.values())
            # A constructor that reduces to `*args, **kwargs` describes nothing, and on a
            # class that never declared one it is actively misleading: an `enum.Enum`
            # inherits `Enum.__new__` and would advertise `Color(*args, **kwds)` for a type
            # you reach as `Color.RED`. Fall through to the next source rather than claiming
            # it — which is also what makes a FORWARDING metaclass (`__call__(cls, *args,
            # **kwargs)` delegating to `super()`) yield to the real `__init__` beneath it,
            # instead of erasing it. If nothing informative is left, it is unknown.
            if params and all(
                p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params
            ):
                continue
            return _render_signature(bound)
        # Neither dunder is a Python function. `()` would be a CLAIM — and a false one for
        # every class whose constructor is C-level: `class Config(dict)` accepts `Config(a=1)`
        # while inheriting `dict.__init__`, and so does every `Exception`, `list`, `str` and
        # `datetime` subclass. `inspect.signature` reports those as unknown by raising; saying
        # `()` converts "I cannot tell" into "takes no arguments". Only when both dunders are
        # literally `object`'s is the no-argument constructor real.
        inherits_object_ctor = all(
            inspect.getattr_static(value, d, None) is getattr(object, d)
            for d in ("__init__", "__new__")
        )
        return "()" if inherits_object_ctor else _UNKNOWN_SIGNATURE
    declared = inspect.getattr_static(value, "__signature__", None)
    if isinstance(declared, inspect.Signature):
        return _render_signature(declared)
    if isinstance(value, (functools.partial, functools.partialmethod)):
        # Stdlib types with no `__getattr__`, and `signature` is what computes the residual
        # signature from `.func`/`.args`/`.keywords`. The `__call__` slot would say only
        # `(*args, **kwargs)`.
        return _get_signature(value)  # type: ignore[arg-type]
    call = inspect.getattr_static(type(value), "__call__", None)
    # Read raw from the class, a `staticmethod` or `classmethod` is its wrapper, not a
    # function; unwrapped here as `_call_doc` unwraps it, or the header claimed `()` beside a
    # docstring describing the real parameters. A staticmethod receives no receiver, so it
    # keeps every parameter; a classmethod's `cls` is bound, so it drops one like `self`.
    wrapper = _c_method_wrapper(call)
    func = _unwrapped_method(call)
    if wrapper is staticmethod and inspect.isfunction(func):
        return _get_signature(func)
    if wrapper is classmethod and inspect.isfunction(func):
        return _drop_first_param(_read_signature(func))
    if issubclass(type(call), (staticmethod, classmethod)):
        # Around something other than a Python function (`staticmethod(len)`, a `partial`),
        # or with its own `__get__`: unknown. `()` would claim it takes no arguments -- the
        # class branch's reasoning.
        return _UNKNOWN_SIGNATURE
    if inspect.isfunction(call):
        return _drop_first_param(_read_signature(call))
    # A C-level `__call__` (`np.sqrt`, `operator.itemgetter(1)`): unknown, as for a class
    # above, not `()`, which would tell the agent it takes no arguments.
    return _UNKNOWN_SIGNATURE


def _static_doc(value: object) -> str:
    """``value``'s docstring, read without triggering attribute lookup on the object.

    `getdoc` semantics — the object's own `__doc__` if it has one, else its class's — which
    is what `help()` shows and what a `functools.update_wrapper` wrapper needs, since that is
    where `wraps` puts the wrapped function's docstring.

    A `partial` is the exception: it is callable and its class has a docstring, but that
    docstring describes `functools.partial` itself, so rendering it would tell the agent how
    partial application works instead of what this particular callable does.
    """
    if isinstance(value, (functools.partial, functools.partialmethod)):
        return _static_doc(value.func)
    if not isinstance(value, type) and not inspect.isroutine(value):
        own = inspect.getattr_static(value, "__doc__", None)
        if isinstance(own, str) and own.strip():
            # `cleandoc`, as `getdoc` does for the class path below: before 3.13 the compiler
            # leaves a docstring's source margin in `__doc__`, and `strip()` keeps it on every
            # line after the first.
            return inspect.cleandoc(own)
    return _get_doc(value)  # type: ignore[arg-type]


def _callable_doc(value: object) -> str:
    """A callable's docstring, followed by its ``__call__``'s when it differs.

    The signature a callable instance renders with is ``__call__``'s, but the docstring
    beside it is the object's — what the instance IS, not what calling it does.
    """
    # Measured over 6,299 module-level callable instances in 97 packages before adding this:
    # 594 had a documented `__call__`, and the rendering dropped 587 of them. About 400 said
    # what the call does that nothing else did — a matplotlib `Colormap` renders
    # `(X, alpha=None, bytes=False)` beside a docstring about lookup tables, while "X: the
    # data value(s) to convert to RGBA" sat on `__call__`; a scipy distribution's call
    # freezes it. About 180 add one generic line ("Alias for :meth:`main`." on every click
    # command, "Execute the call behavior." on numpy.ma's operations), accepted as cheaper
    # than a rule for telling them apart.
    #
    # A class-based decorator that copies the wrapped function's metadata onto itself
    # (`functools.update_wrapper(self, f)`) gets its `__call__` docstring too, after the wrapped
    # function's: "Call the wrapped function, retrying up to 3 times" is worth having, "Invoke
    # the decorated function." is not. Kept, by executive call (user, 2026-10-03), for
    # simplicity where the difference is one line either way. Rejected: skipping the
    # `__call__` docstring when the instance carries `__wrapped__`; none of the 587 above did.
    own = _static_doc(value)
    # Through a `partial` to what it wraps, as `_static_doc` already does for the docstring.
    target = value.func if isinstance(value, functools.partial) else value
    call = _call_doc(target)
    # Both sides are already dedented -- `own` by `_static_doc`, `call` by `_call_doc` -- so a
    # multi-line docstring repeated on `__call__` compares equal on every version, where
    # before 3.13 a source margin left in `__doc__` would make it render twice.
    if call is None or call == own:
        return own
    if own == _NO_DESCRIPTION:
        return call
    return f"{own}\n\n`__call__`: {call}"


def _call_doc(value: object) -> str | None:
    """The docstring of a callable instance's ``__call__``, when one is written in Python."""
    # Instances only. A class's `__call__` is its metaclass's — construction, and for an `Enum`
    # some 25 lines of `EnumType.__call__` — so a class is refused here: the class branch
    # renders a bare one, but `_callable_doc` follows a `partial` to its `.func`, which can be
    # a class. Python-written only: a function's, method's and `partial`'s `__call__` are C
    # slots whose docstring is "Call self as a function.".
    #
    # Looked up, and unwrapped from a `staticmethod` or `classmethod`, as `_static_signature`
    # and `_is_async_callable` do it, and each of the three follows a `partial` to what it
    # wraps, so the signature, the `async` prefix and this docstring describe the same
    # function. It runs no attribute lookup on the instance and no
    # descriptor `__get__`; a metaclass `__getattribute__` still sees `__mro__` and
    # `__dict__`, as it does for every static read.
    if isinstance(value, type):
        return None
    call = inspect.getattr_static(type(value), "__call__", None)
    # A `staticmethod` or `classmethod` around a Python function is still Python-written.
    # Any other object assigned as `__call__` (a callable instance, a non-`wraps` decorator's
    # result) is skipped: its `__doc__` describes that object, not the call.
    call = _unwrapped_method(call)
    if not inspect.isfunction(call):
        return None
    doc = inspect.cleandoc(call.__doc__ or "")
    return doc or None


def _is_async_callable(value: object) -> bool:
    """Whether calling ``value`` returns an awaitable, decided without attribute lookup.

    `inspect.iscoroutinefunction` does the same `getattr` sweep over dunders that
    `_static_signature` climbs a ladder to avoid, so it is safe only once the value is known
    to be a routine. For anything else the `__call__` slot answers it statically.
    """
    # Through a `partial` to what it wraps, as the signature and the docstring already go.
    # Before the routine check: from 3.14 `isroutine` is true for a `partial`, and
    # `iscoroutinefunction` then misses one wrapping an instance whose `__call__` is async.
    if isinstance(value, functools.partial):
        return _is_async_callable(value.func)
    if inspect.isroutine(value):
        return inspect.iscoroutinefunction(value)
    call = _unwrapped_method(inspect.getattr_static(type(value), "__call__", None))
    return inspect.isfunction(call) and inspect.iscoroutinefunction(call)


def _callable_member_line(attr_name: str, value: object, kind: str = "") -> str:
    prefix = "async " if _is_async_callable(value) else ""
    doc = _indent_continuation(_callable_doc(value), "    ")
    tag = f" [{kind}]" if kind else ""
    return f"  - `{prefix}{attr_name}{_static_signature(value)}`{tag}: {doc}"


def _method_kind(raw: object) -> str:
    """``classmethod`` or ``staticmethod`` for a raw class-dict object that is one, else ``""``."""
    # By `type()`, as the binding decision beside it is made: `isinstance` answers through
    # `__class__`. A C-level classmethod (`dict.fromkeys`, `datetime.now`) is a
    # `ClassMethodDescriptorType`, not a `classmethod`; a C staticmethod (`str.maketrans`) is a
    # real `staticmethod`.
    if issubclass(type(raw), (classmethod, types.ClassMethodDescriptorType)):
        return "classmethod"
    if issubclass(type(raw), staticmethod):
        return "staticmethod"
    return ""


def _value_member_line(attr_name: str, value: object) -> str:
    """Render a member from its VALUE, by the same branches `render_value` uses on an input.

    The same branches `render_value` applies to a top-level input, one level shallower: a
    nested class or object contributes its summary rather than a walk of its own, which is
    what keeps a two-deep input from dominating the prompt (and is the non-recursion rule
    recorded in `render_value`).
    """
    if _is_type_alias(value):
        # A `TypeAliasType` prints as its own name, which would render `Row = Row`.
        shown = value.__value__ if isinstance(value, typing.TypeAliasType) else value
        return f"  - `{attr_name}` = {shown}"
    if isinstance(value, type):
        # Tagged `[class]`, matching BOTH conventions already in this rendering: the header
        # of a class input is `` `Env()` [class] ``, and a non-callable member not shown by
        # value carries its type in brackets (`` `client` [Session] ``). Untagged, a class
        # member was the one thing with a type that did not say so — and on an instance input
        # it was indistinguishable from a method, since both render as name + signature +
        # docstring. Calling either is the same keystroke; what differs is that one hands back
        # an instance, which is what the agent needs to know before deciding to call it.
        doc = _first_paragraph(_get_doc(value))
        return f"  - `{attr_name}{_static_signature(value)}` {_class_tag(value)}: {doc}"
    if (inspect.isroutine(value) and callable(value)) or _defines_call(type(value)):
        # `isroutine` accepts any object whose type has `__get__` and no `__set__`
        # (https://github.com/python/cpython/blob/v3.12.12/Lib/inspect.py#L537-L543 and
        # https://github.com/python/cpython/blob/v3.12.12/Lib/inspect.py#L328),
        # and some are not callable: a stored `cached_property` or `classmethod` object would
        # render `x(...)` for a member whose call raises `TypeError`.
        return _callable_member_line(attr_name, value)
    if isinstance(value, types.ModuleType):
        return f"  - `{attr_name}` [module]: {_first_paragraph(_get_doc(value))}"
    if not _has_own_rendering(value) or isinstance(value, types.SimpleNamespace):
        doc = _first_paragraph(_get_doc(type(value)))
        return f"  - `{attr_name}` [{type(value).__name__}]: {doc}"
    literal = _literal_text(value)
    if literal is not None:
        return f"  - `{attr_name}` = {literal}"
    return f"  - `{attr_name}` [{type(value).__name__}]"


_SCALAR_TYPES = (int, float, bool, str, bytes, type(None))
_CONTAINER_TYPES = (list, tuple, dict, set, frozenset)


# Cut out of an abbreviated value in place of `...`, then put back: no builtin scalar's `repr`
# contains a NUL, since `repr` escapes a `str`'s non-printable characters
# (https://docs.python.org/3.12/library/stdtypes.html#str.isprintable) and a `bytes` value's
# (observed on 3.12.12: `repr(b"\0")` is `b'\x00'`), so finding it says the value was cut.
# Every cut `reprlib` makes inserts `fillvalue` and works out what fits assuming three
# characters, as `...` is, so the marker changes nothing else
# (https://github.com/python/cpython/blob/v3.12.12/Lib/reprlib.py#L115-L200; observed the
# same on 3.13.12 and 3.14.3).
_CUT = "\0\0\0"

# One past the largest int shown, which has the default `sys.get_int_max_str_digits()`
# digits: fixed, so neither the cost nor the output depends on that process-wide setting,
# which user code can lift. With it lifted, `repr` of a 2M-digit int took 0.9 s per render
# (observed on 3.12.12 and 3.13.12). Comparing against it is cheap because an int longer than
# it differs in size. https://docs.python.org/3.12/library/sys.html#sys.int_info
_INT_CAP = 10**sys.int_info.default_max_str_digits


class _LiteralRepr(reprlib.Repr):
    # `Repr` has no `repr_bytes`, so `bytes` would fall to `repr_instance`, which runs
    # `builtins.repr` on the whole value before truncating (observed: 0.6 s for 100 MB);
    # `repr_str` slices first, and slicing and `repr` work on `bytes` the same way:
    # https://github.com/python/cpython/blob/v3.12.12/Lib/reprlib.py#L72-L80
    # https://github.com/python/cpython/blob/v3.12.12/Lib/reprlib.py#L173-L201
    repr_bytes = reprlib.Repr.repr_str

    def repr_int(self, x: int, level: int) -> str:
        # 3.13 catches the `ValueError` of an int past the digit limit and returns its own
        # placeholder instead, which would show a value jaz cannot print; letting it raise, as
        # 3.12 does, keeps the type tag on every version:
        # https://github.com/python/cpython/blob/v3.13.12/Lib/reprlib.py#L183-L199
        # https://github.com/python/cpython/blob/v3.12.12/Lib/reprlib.py#L182-L188
        # The cap still leaves `repr` to raise below it, for a limit set lower.
        if abs(x) >= _INT_CAP:
            raise ValueError("int too long to show")
        s = repr(x)
        if len(s) > self.maxlong:
            i = max(0, (self.maxlong - 3) // 2)
            j = max(0, self.maxlong - 3 - i)
            s = s[:i] + self.fillvalue + s[len(s) - j :]
        return s


# The bounds pydoc's `TextRepr` sets, borrowed rather than invented; `help()` itself then
# cuts a data member's whole line at 70 columns, so it shows less than this:
# https://github.com/python/cpython/blob/v3.12.12/Lib/pydoc.py#L1197-L1203
# https://github.com/python/cpython/blob/v3.12.12/Lib/pydoc.py#L1625-L1632
_LITERAL_REPR = _LiteralRepr(
    maxlist=20, maxtuple=20, maxdict=10, maxstring=100, maxother=100, fillvalue=_CUT
)

# A longer container keeps its type tag: checking its elements, and `reprlib`'s sort of a
# dict's or set's keys, cost time in its length on every prompt build (observed: a 2M-element
# set of str took 1.5 s). The figure is an implementation choice, not decided by the user.
_MAX_LITERAL_ITEMS = 1000


def _literal_text(value: object) -> str | None:
    """A bounded ``repr`` of a builtin scalar or a short builtin container of them, else ``None``.

    An abbreviated one says so, and how long the whole value is.
    """
    # Exact types, not `isinstance`: a subclass may define its own `__repr__`, and showing
    # the value must not run it. Every element is checked the same way, not only the ones
    # shown, because `reprlib` sorts all of a dict's or set's keys, and sorting runs a key's
    # comparison methods:
    # https://github.com/python/cpython/blob/v3.12.12/Lib/reprlib.py#L204-L211
    # A container of containers keeps its type tag (implementation choice, not decided by the
    # user): checking nesting needs a guard against a container that holds itself.
    #
    # The mark is there because `= 'a...z'` is itself a valid literal, so an abbreviated value
    # read as the value an agent could copy; so did a string that really holds `...`.
    if type(value) in _CONTAINER_TYPES:
        if len(value) > _MAX_LITERAL_ITEMS:  # type: ignore[arg-type]
            return None
        items = (
            [*value.keys(), *value.values()]  # type: ignore[union-attr]
            if type(value) is dict
            else value
        )
        if not all(type(item) in _SCALAR_TYPES for item in items):  # type: ignore[union-attr]
            return None
    elif type(value) not in _SCALAR_TYPES:
        return None
    try:
        text = _LITERAL_REPR.repr(value)
    except ValueError:
        # An int past `sys.get_int_max_str_digits()` refuses `repr`:
        # https://docs.python.org/3.12/library/stdtypes.html#int-max-str-digits
        return None
    if _CUT not in text:
        return text
    if type(value) is int:
        size = f"{len(repr(abs(value)))} digits"  # type: ignore[arg-type]
    else:
        # The whole value's length, even when only an item was cut: the cut item shows its own
        # `...` (implementation choice, not decided by the user).
        n = len(value)  # type: ignore[arg-type]
        unit = {str: "character", bytes: "byte"}.get(type(value), "item")
        size = f"{n} {unit}{'' if n == 1 else 's'}"
    return f"{text.replace(_CUT, '...')} (abbreviated; {size})"


def _annotated_type_name(annotation: object) -> str:
    """Render an annotation the way its author wrote it.

    NOT `__name__` first: on a parameterised generic that is the bare origin, so
    `Optional[str]` rendered as `Optional` — naming a type that does not exist — and
    `list[int]` lost the `int`, while `int | None` kept everything because `UnionType` has
    no `__name__`. `inspect.formatannotation` keeps the parameters for every spelling and
    still collapses a plain class to its short name.
    """
    if isinstance(annotation, str):
        return annotation  # an unresolved forward reference; quote it as written
    try:
        return inspect.formatannotation(annotation)
    except Exception:  # noqa: BLE001 — a hand-rolled annotation object may do anything
        return str(annotation)


def _member_line(obj: object, attr_name: str, annotations: dict[str, object]) -> str:
    """`_render_member`, costing one ``(unreadable)`` line when rendering the member raises."""
    # The member walks' rule, the one `_safe_getattr` states for a value: a member that cannot
    # be read costs its line, not the description. `_render_member` classifies statically, but
    # `isinstance` and the `inspect` predicates answer through `__class__`, which any object can
    # claim; one claiming `property` is classified as a property and then read as one (`fget`,
    # through its `__getattr__`). Contained here, once, rather than by `type()` checks at each
    # predicate, since every one of them is open to the same claim. The choice to bind a member
    # is the exception, checked by `type()` in `_render_member`, because a liar's own `__get__`
    # runs there without raising. Logged at debug, because the catch also turns a bug in jaz's
    # own classification of an honest member into a quiet `(unreadable)`.
    try:
        return _render_member(obj, attr_name, annotations)
    except Exception as e:  # noqa: BLE001 — arbitrary user code; one member is not the description
        logger.debug(
            "Rendering member %r raised %s; rendered as unreadable",
            attr_name,
            type(e).__name__,
            exc_info=True,
        )
        return f"  - `{attr_name}` (unreadable)"


def _static_own_doc(value: object) -> str | None:
    """``value``'s docstring, cleaned, or None; read without running user code.

    A ``property``'s or ``cached_property``'s own; anything else's own, or its type's.
    """
    # A `property`'s sits in a C member slot
    # (https://github.com/python/cpython/blob/v3.12.12/Objects/descrobject.c#L1515-L1521),
    # which `getattr_static` returns as the slot descriptor and reading runs no Python; a
    # `cached_property` keeps it in its instance dict
    # (https://github.com/python/cpython/blob/v3.12.12/Lib/functools.py#L971). Exact type
    # for the plain read: a subclass's `__doc__` may be user code.
    doc = (
        value.__doc__
        if type(value) is property
        else inspect.getattr_static(value, "__doc__", None)
    )
    return inspect.cleandoc(doc) if isinstance(doc, str) and doc.strip() else None


def _stored_value_line(attr_name: str, value: object) -> str:
    """A member whose lookup hands back ``value`` itself, unbound and uninvoked."""
    if type(value) in (property, functools.cached_property):
        # The value line would read the TYPE's docstring ("Property attribute."); this
        # object's own is the getter's.
        own = _static_own_doc(value)
        doc = (
            _indent_continuation(_first_paragraph(own), "    ")
            if own
            else _NO_DESCRIPTION
        )
        return f"  - `{attr_name}` [{type(value).__name__}]: {doc}"
    return _value_member_line(attr_name, value)


def _c_method_wrapper(raw: object) -> type | None:
    """``staticmethod`` or ``classmethod`` if ``raw`` is one whose ``__get__`` is the C one."""
    # A subclass overriding `__get__` decides for itself what the lookup returns, so it is not
    # one: binding it would run that override. Read by `type()` and `getattr_static`, which
    # run nothing.
    for kind in (staticmethod, classmethod):
        if issubclass(type(raw), kind) and (
            inspect.getattr_static(type(raw), "__get__") is kind.__dict__["__get__"]
        ):
            return kind
    return None


def _wrapped_func(raw: object) -> object:
    """The ``__func__`` of a ``staticmethod`` or ``classmethod``, read from its C slot."""
    # Through the base's member descriptor, not `raw.__func__`: a subclass may shadow
    # `__func__` with a property, which attribute access would run.
    kind = staticmethod if issubclass(type(raw), staticmethod) else classmethod
    return kind.__dict__["__func__"].__get__(raw)


def _unwrapped_method(raw: object) -> object | None:
    """``raw`` with a ``staticmethod``/``classmethod`` wrapper taken off; ``raw`` if it has none.

    ``None`` for a wrapper whose ``__get__`` is overridden, since that code decides what the
    lookup returns.
    """
    # That holds for the dunders Python calls implicitly too. Observed on 3.12.12, 3.13.12 and
    # 3.14.3: a `staticmethod` or `classmethod` subclass with its own `__get__`, as `__call__`,
    # `__new__` or `__init__`, runs that `__get__` when called.
    if _c_method_wrapper(raw):
        return _wrapped_func(raw)
    if issubclass(type(raw), (staticmethod, classmethod)):
        return None
    return raw


def _render_member(
    obj: object, attr_name: str, annotations: dict[str, object] | None = None
) -> str:
    """One member line, classified without invoking anything the user wrote."""
    annotations = annotations or {}
    is_class = isinstance(obj, type)
    # TODO(#1881): this `getattr` runs a user-defined `__dict__` or `__getattribute__`.
    own: Mapping[str, object] = {} if is_class else getattr(obj, "__dict__", {})

    try:
        raw = inspect.getattr_static(obj, attr_name)
    except AttributeError:
        # Declared (`x: int`, or a `__slots__` name) but never assigned. A dataclass passed
        # as a CLASS is the common case: its undefaulted fields live only in `__annotations__`
        # and were invisible to a `vars()`-only walk, so the header advertised a constructor
        # parameter the member list denied.
        if attr_name in annotations:
            return f"  - `{attr_name}` [{_annotated_type_name(annotations[attr_name])}]"
        return f"  - `{attr_name}` (unreadable)"

    try:
        stored = attr_name in own and own[attr_name] is raw
    except Exception:  # noqa: BLE001 — `__dict__` can be user-defined and return any mapping
        stored = False
    if stored:
        # The instance's (or module's) own dict won the lookup: `getattr_static` applies
        # Python's order, in which a data descriptor ON THE CLASS beats the instance dict
        # (https://docs.python.org/3.12/howto/descriptor.html#invocation-from-an-instance), so
        # a class-level descriptor reaches here only if the identical object is also stored
        # in the instance dict. What does reach here is a stored VALUE, read by
        # identity rather than by name so a shadowed entry is not mistaken for the winner.
        # It is checked before the descriptor branches below because those are for class-body
        # definitions: a data descriptor or a property stored as a value is not invoked by
        # Python's lookup either, and renders with its type tag like any other value. Nor is
        # it bound: `self.handler = some_function` would otherwise render `handler(q)`,
        # implying `obj.handler(5)` works when it raises for want of `self`.
        return _stored_value_line(attr_name, raw)

    chained = False
    while (
        sys.version_info < (3, 13)
        and _c_method_wrapper(raw) is classmethod
        and type(_wrapped_func(raw)) is not types.FunctionType
        and not issubclass(type(_wrapped_func(raw)), _BINDABLE_C_KINDS)
        and hasattr(type(_wrapped_func(raw)), "__get__")
    ):
        # Before 3.13 a classmethod passes its `__get__` on to any descriptor it wraps, so
        # binding it as the classmethod branch below does calls the wrapped `__get__`: a
        # property's getter, or a user-defined `__get__`. Rendered statically as the descriptor
        # it wraps instead. A function or C method descriptor is left to bind, since its
        # `__get__` runs no user code. A loop, because the wrapped object may be a classmethod.
        # https://docs.python.org/3.13/library/functions.html#classmethod ("Deprecated since
        # version 3.11, removed in version 3.13: Class methods can no longer wrap other
        # descriptors such as property()").
        raw = _wrapped_func(raw)
        chained = True

    if isinstance(raw, (property, functools.cached_property)):
        getter = raw.fget if isinstance(raw, property) else raw.func
        if getter is None:
            return f"  - `{attr_name}` (write-only)"
        try:
            ret = inspect.signature(getter).return_annotation
        except (TypeError, ValueError):
            ret = inspect.Signature.empty
        suffix = (
            "" if ret is inspect.Signature.empty else f" [{_annotated_type_name(ret)}]"
        )
        own_doc = _static_own_doc(raw)
        if own_doc:
            doc_text = own_doc
        elif chained:
            # Not `_static_doc(getter)`: `inspect.getdoc`'s fallback does `getattr(cls, name)`
            # on the class the getter's `__qualname__` names, which for a class property is the
            # chained lookup that evaluates the getter
            # (https://github.com/python/cpython/blob/v3.12.12/Lib/inspect.py#L823-L825).
            # A function's `__doc__` is a C slot.
            getter_doc = (
                getter.__doc__
                if type(getter) is types.FunctionType
                else inspect.getattr_static(getter, "__doc__", None)
            )
            doc_text = (
                inspect.cleandoc(getter_doc)
                if isinstance(getter_doc, str) and getter_doc.strip()
                else _NO_DESCRIPTION
            )
        else:
            doc_text = _static_doc(getter)
        doc = _indent_continuation(doc_text, "    ")
        # A property says so, and whether assigning to it raises; a `cached_property` is not
        # tagged, since it is assignable and reads like a stored value after its first read. Nor
        # is a property chained under a classmethod: it is read off the class, where its `fset`
        # is never called.
        # A subclass overriding `__set__` decides for itself whether assignment raises, so its
        # `fset` says nothing and it is tagged without `read-only`.
        if isinstance(raw, property) and not chained:
            read_only = raw.fset is None and type(raw).__set__ is property.__set__
            suffix += " [property, read-only]" if read_only else " [property]"
        return f"  - `{attr_name}`{suffix}: {doc}"

    if inspect.isdatadescriptor(raw):
        c_storage = inspect.ismemberdescriptor(raw) or inspect.isgetsetdescriptor(raw)
        # A C member or getset descriptor keeps its docstring in a slot that `getattr_static`
        # does not see -- it returns the descriptor TYPE's `__doc__` slot -- so read it plainly:
        # it is a C object, and reading it runs no Python. (`timedelta.days`: "Number of days.")
        descriptor_doc = (
            getattr(raw, "__doc__", None)
            if c_storage
            else inspect.getattr_static(raw, "__doc__", None)
        )
        # Dedented and indented under the member line like every other member's: raw, a
        # multi-line one kept its source margin before 3.13 and fell to column 0 from 3.13.
        descriptor_doc = (
            _indent_continuation(inspect.cleandoc(descriptor_doc), "    ")
            if isinstance(descriptor_doc, str) and descriptor_doc.strip()
            else None
        )
        if c_storage:
            # C-level storage: the value itself is the only thing that says what it holds,
            # and reading it runs no Python. One of the two paths that still uses getattr.
            if not is_class:
                value, ok = _safe_getattr(obj, attr_name)
                if ok:
                    doc = f": {descriptor_doc}" if descriptor_doc else ""
                    literal = _literal_text(value)
                    if literal is not None:
                        return f"  - `{attr_name}` = {literal}{doc}"
                    return f"  - `{attr_name}` [{type(value).__name__}]{doc}"
                return f"  - `{attr_name}` (unreadable)"
        doc = f": {descriptor_doc}" if descriptor_doc else ""
        if attr_name in annotations:
            return f"  - `{attr_name}` [{_annotated_type_name(annotations[attr_name])}]{doc}"
        return f"  - `{attr_name}`{doc}"

    # By `type()`, not `isinstance` or `inspect.isfunction`, which answer through `__class__`:
    # an object claiming `types.FunctionType` would be bound here, and its own `__get__` would
    # run without raising, which the containment in `_member_line` does not catch.
    bindable = (
        type(raw) is types.FunctionType
        or issubclass(type(raw), _BINDABLE_C_KINDS)
        or (
            _c_method_wrapper(raw) is not None
            and type(_wrapped_func(raw)) is types.FunctionType
        )
        or issubclass(type(raw), functools.partialmethod)
    )
    if bindable:
        # `__get__(None, cls)` on a class input, not `__get__(cls, type(cls))`: the latter
        # strips `self` from every instance method — advertising `W.method(x)`, which raises
        # — and binds a classmethod to the METAclass rather than to the class.
        # Called explicitly rather than through `getattr`, which would route via
        # `type(obj).__getattribute__` and so run a user-defined one.
        descriptor_get = typing.cast(
            "Callable[[object, object | None, type | None], object]",
            typing.cast(typing.Any, type(raw)).__get__,
        )
        bound = (
            descriptor_get(raw, None, obj)
            if is_class
            else descriptor_get(raw, obj, type(obj))
        )
        return _callable_member_line(attr_name, bound, _method_kind(raw))

    if isinstance(raw, functools.singledispatchmethod):
        # Bound like a method, but `__get__` returns an `update_wrapper`-ed closure whose
        # `__wrapped__` points back at the UNDECORATED function, so `inspect.signature`
        # follows it and the receiver survives — the render would advertise
        # `obj.handle(self, arg)`, which raises, while `obj.handle(arg)` is the real call.
        # Read the underlying function directly and drop the receiver by hand instead.
        func = raw.func
        doc = _indent_continuation(_static_doc(func), "    ")
        # The stdlib's documented pattern wraps a classmethod or staticmethod in it
        # (https://docs.python.org/3.12/library/functools.html#functools.singledispatchmethod).
        # Neither takes the instance, so the walk does not decide what is dropped: a
        # staticmethod keeps every parameter, and a classmethod loses its `cls` on both.
        kind = _method_kind(func)
        wrapper = _c_method_wrapper(func)
        if wrapper is staticmethod:
            rendered = _get_signature(func)
        elif wrapper is classmethod:
            rendered = _drop_first_param(_read_signature(_wrapped_func(func)))  # type: ignore[arg-type]
        elif is_class:
            rendered = _get_signature(func)
        else:
            rendered = _drop_first_param(_read_signature(func))
        tag = f" [{kind}]" if kind else ""
        return f"  - `{attr_name}{rendered}`{tag}: {doc}"

    wrapper = _c_method_wrapper(raw)
    wrapped = _wrapped_func(raw) if wrapper else None
    innermost = wrapped
    while _c_method_wrapper(innermost) is staticmethod:
        # A staticmethod object is itself callable, and calls what it wraps.
        innermost = _wrapped_func(innermost)
    if wrapper and not callable(innermost):
        # `callable` reads the type's call slot and runs nothing
        # (https://github.com/python/cpython/blob/v3.12.12/Objects/object.c#L1715-L1720).
        # A staticmethod hands back `__func__` itself, so the member IS the wrapped object; a
        # classmethod binds it into a method
        # (https://docs.python.org/3.13/howto/descriptor.html#static-methods,
        # https://docs.python.org/3.13/howto/descriptor.html#class-methods), whose call then
        # raises `TypeError` (observed: `C.x()` for `x = classmethod(5)` on 3.12.12, 3.13.12
        # and 3.14.3). From 3.13 that includes a wrapped property or other descriptor, which
        # 3.13 stopped chaining
        # (https://docs.python.org/3.13/library/functions.html#classmethod). Either way a
        # `name(...)` line would advertise a call that cannot work.
        if wrapper is staticmethod:
            if _c_method_wrapper(wrapped):
                return f"  - `{attr_name}` [{type(wrapped).__name__}]"
            return _stored_value_line(attr_name, wrapped)
        wrapped_doc = _static_own_doc(wrapped)
        doc = (
            _indent_continuation(_first_paragraph(wrapped_doc), "    ")
            if wrapped_doc
            else _NO_DESCRIPTION
        )
        # Tagged `[classmethod]`, by executive call (user, 2026-10-28): the same tag a stored
        # `classmethod` object gets, and the missing signature already says it is not called.
        # It beat `[classmethod, not callable]` and `[classmethod of property]`, which are
        # clearer, because the case is low-stakes: realistically only `@classmethod @property`
        # code from 3.9-3.12 run on 3.13+, where the member is broken for every caller anyway.
        # Accepted cost: `staticmethod(classmethod(5))`, a real `classmethod` object, renders
        # the same.
        return f"  - `{attr_name}` [classmethod]: {doc}"

    if wrapper:
        # `__func__` is not a Python function — `staticmethod(len)`, a `partial`, a callable
        # object. `__get__` is the C one (`_c_method_wrapper`), so binding is safe, and the
        # result carries whatever signature and docstring the wrapped callable has; the
        # alternative is a bare `[staticmethod]` with both thrown away.
        return _callable_member_line(
            attr_name,
            typing.cast(typing.Any, raw).__get__(None, obj if is_class else type(obj)),
            _method_kind(raw),
        )

    if isinstance(raw, functools.partial):
        # 3.13 gave `functools.partial` a `__get__` and 3.14 made it actually bind, so from
        # 3.13 a partial stored in a class body reaches the non-data-descriptor branch below
        # and rendered as a bare `[partial]`. Render it as the callable it is instead: the
        # residual signature and the wrapped function's docstring, which is what `Cls.name(...)`
        # takes on every version. (Binding it is deliberately NOT done — on 3.14 `obj.name(x)`
        # passes `obj` through to the wrapped function and usually raises, which is the
        # behaviour change that `FutureWarning` on 3.13 is warning about; a caller who wants
        # the old meaning wraps it in `staticmethod`.)
        return _value_member_line(attr_name, raw)

    if hasattr(type(raw), "__get__"):
        # A non-data descriptor of the user's own making — pandas' `CachedAccessor` is the
        # one that mattered. Its `__get__` is user code, so it renders unbound.
        return f"  - `{attr_name}` [{type(raw).__name__}]"

    return _value_member_line(attr_name, raw)


def _member_names(obj: object, cls: type, annotations: dict[str, object]) -> list[str]:
    """Every public name the walk can see, from all four places one can hide."""
    names: set[str] = set(getattr(obj, "__dict__", ())) if obj is not cls else set()
    for base in cls.__mro__:
        if base is object:
            continue
        # `vars(base)` alone: CPython puts a `member_descriptor` in the class dict for every
        # `__slots__` entry, so reading `__slots__` would add nothing — while firing a
        # metaclass `__getattr__`, and iterating `__slots__ = "name"` character-wise into
        # four phantom members.
        names.update(vars(base))
    names.update(annotations)
    return sorted(n for n in names if not n.startswith("_"))


def _own_annotations(base: type | types.ModuleType) -> dict[str, object]:
    """``base``'s OWN declared annotations — never a base class's.

    Before 3.14 these are a plain dict in the class namespace. PEP 649 replaced it with a
    lazily-evaluated `__annotate__` function, so from 3.14 `vars(base)` has no
    `__annotations__` at all and every annotated field silently vanished from the walk.

    `FORWARDREF` rather than `VALUE`: it tolerates a name the annotation cannot resolve
    (returning a `ForwardRef` instead of raising) and yields the same objects the pre-3.14
    dict held, so the rendering is identical across versions. It is NOT cheaper in terms of
    user code — measured on 3.14, every format including `STRING` evaluates the annotation
    expressions at read time — which is the one place this module cannot keep its "classifying
    a member runs nothing of yours" property on 3.14, for a class and for a module alike. There
    is no format that avoids it.
    """
    if annotationlib is not None:
        try:
            return dict(
                annotationlib.get_annotations(
                    base, format=annotationlib.Format.FORWARDREF
                )
            )
        except Exception:  # noqa: BLE001 — an annotation expression is user code
            return {}
    # vars(), not getattr: `cls.__annotations__` fires a metaclass `__getattr__`, and on a
    # class with no annotations of its own it silently returns a BASE's dict, which would
    # attribute inherited fields to the wrong class.
    #
    # A dict only, as `annotationlib.get_annotations` accepts on 3.14 (it rejects anything
    # else, which the except above turns into `{}`), so both paths agree. The case that
    # needs it: on `type` itself, `vars(type)["__annotations__"]` is the getset descriptor
    # that serves every class's annotations, and every metaclass has `type` in its MRO --
    # rendering `abc.ABCMeta` or any user metaclass would crash iterating it.
    own = vars(base).get("__annotations__")
    return own if isinstance(own, dict) else {}


def _walk_members(obj: object, cls: type) -> list[str]:
    """One line per member the value itself defines, in full; then, per base class, the names of
    the members inherited from it."""
    # By executive call (user, 2026-10-04 and -05): what the value's own class adds is the part the
    # agent cannot know, so it renders in full. An inherited member is NAMED, not dropped and not
    # described: a base from a framework absent from the model's training data is as unknown as
    # the subclass, whether a base is well known cannot be decided here, and a name is what the
    # agent needs to look the member up with `help()` in its REPL.
    # TODO(#1937): the default REPL has no `help()` and refuses `__doc__`, so that lookup fails.
    #
    # Names, over a summary per member, was measured three ways before deciding, on 13 surveyed
    # objects and FLE's six pydantic models: summaries (signature and first sentence) totalled
    # 86,629 and 35,477 characters, names 60,027 and 5,510, omitting inherited members 55,692 and
    # 2,762. Names cost little more than omitting and keep every inherited member findable --
    # pyparsing's `parse_string`, the method the library is used through, is inherited -- while
    # summaries cost ~5,000 more characters per framework subclass. Bounding size further is #1601.
    #
    # A class's own annotations are its own members even when absent from `vars(cls)`: pydantic
    # removes its fields from the class namespace, so without them a model's fields would be
    # filed as inherited, under no base.
    #
    # Each base's annotations are read ONCE per walk and shared: on 3.14 reading them evaluates
    # their expressions (`_own_annotations` says why), and one that cannot resolve is not cached,
    # so reading per inherited name re-ran user code once per name.
    #
    # A value a base stores in `__slots__` is instance state like one in `__dict__`, so it is
    # the instance's own: a `@dataclass(slots=True)` base must not hide what a plain one shows.
    per_base = {
        base: _own_annotations(base) for base in cls.__mro__ if base is not object
    }
    annotations: dict[str, object] = {}
    for base in reversed(cls.__mro__):  # base-first, so a subclass's narrowing wins
        annotations.update(per_base.get(base, {}))
    instance = getattr(obj, "__dict__", ()) if obj is not cls else ()
    lines: list[str] = []
    inherited: dict[type, list[str]] = {}
    for n in _member_names(obj, cls, annotations):
        if _is_deprecated_member(obj, n):
            continue
        base = _defining_base(cls, n, per_base)
        if (
            n in instance
            or base is cls
            or (obj is not cls and inspect.ismemberdescriptor(vars(base).get(n)))
        ):
            lines.append(_member_line(obj, n, annotations))
        else:
            inherited.setdefault(base, []).append(n)
    for base in cls.__mro__:
        if base in inherited:
            lines.append(
                _named_group(f"inherited from `{_qualified(base)}`", inherited[base])
            )
    return [*_lookup_override_notes(obj), *lines] if lines else lines


def _is_deprecated(raw: object) -> bool:
    """Whether ``raw`` carries PEP 702's deprecation marker, read without running user code."""
    # The marker sits on a function or a class; anything else is followed to the function it
    # wraps -- a `staticmethod`/`classmethod`'s `__func__`, a property's getter, a
    # `cached_property`'s, `partialmethod`'s, `singledispatchmethod`'s or `partial`'s `func` --
    # since `@deprecated` is applied to the function and the wrapper goes on outside it.
    #
    # EXACT types, not `isinstance`: an object can claim any `__class__` to `isinstance`, and a
    # wrapper subclass could answer `.func` through its own `__getattr__`; either would run its
    # code. On the exact stdlib wrappers a plain attribute read runs nothing of the user's (and
    # `getattr_static` would return the C slot's descriptor, not the function in it). A
    # function's marker is read from its own dict.
    wrappers: dict[type, str] = {
        staticmethod: "__func__",
        classmethod: "__func__",
        property: "fget",
        functools.cached_property: "func",
        functools.partialmethod: "func",
        functools.singledispatchmethod: "func",
        functools.partial: "func",
    }
    # Bounded: a property of a cached_property of ... must not loop forever.
    for _ in range(8):
        attr = wrappers.get(type(raw))
        if attr is None:
            break
        raw = getattr(raw, attr, None)
    if type(raw) is types.FunctionType:
        marker = vars(raw).get("__deprecated__")
    elif issubclass(type(raw), type):  # not `isinstance`: it falls back to `__class__`
        marker = vars(raw).get("__deprecated__")
    else:
        return False
    return isinstance(marker, str)


def _is_deprecated_member(obj: object, name: str) -> bool:
    """Whether the member ``name`` of ``obj``, read statically, is marked deprecated."""
    try:
        raw = inspect.getattr_static(obj, name)
    except AttributeError:
        return False
    return _is_deprecated(raw)


def _defining_base(
    cls: type, name: str, per_base: dict[type, dict[str, object]]
) -> type:
    """The first class in ``cls``'s MRO that defines or annotates ``name``, else ``cls``.

    ``cls`` too for a name only the instance has, which is the instance's own.
    """
    for base in cls.__mro__:
        if name in vars(base) or name in per_base.get(base, {}):
            return base
    return cls


def _qualified(cls: type) -> str:
    """``module.QualName``, without the module for a builtin."""
    # Through `type`'s own descriptors, which no metaclass `__getattribute__` intercepts --
    # `cls.__qualname__` goes through it -- and which also give a C class its module, where
    # `vars(cls)` has none (`collections.OrderedDict`, `numpy.ndarray`).
    qualname = type.__dict__["__qualname__"].__get__(cls)
    module = type.__dict__["__module__"].__get__(cls)
    if not isinstance(module, str) or module == "builtins":
        return qualname
    return f"{module}.{qualname}"


def _named_group(label: str, names: list[str]) -> str:
    """One member line naming several members: ``  - <label>: a, b, c``."""
    return f"  - {label}: " + ", ".join(names)


def _lookup_override_notes(obj: object) -> list[str]:
    """The lines saying a lookup on ``obj``, or on an instance of the class ``obj``, is written
    in Python; empty if neither is."""
    # A note, by executive call (user, 2026-10-31): the members still render as the class
    # defines them, under one line saying a lookup may return something else. It beat
    # rendering every callable member's signature as `(...)`, the show-less form an overridden
    # `__get__` gets, because an override usually delegates for most names (logging, access
    # checks; inferred, not surveyed), so that form would cost every method its signature to
    # qualify the few the override changes.
    #
    # The lookup that decides `obj.name` is `type(obj)`'s: the class's for an instance, the
    # metaclass's for a class. A class ALSO gets a line for its own `__getattribute__`, which
    # decides what its instances' lookups return: a class handed to an agent is usually built
    # and its methods called on the instance (`_format_class`), so its member list describes
    # instance lookups too. Implementation choice, not decided by the user (asked to weigh the
    # trade-off and pick, 2026-10-31): it beat noting only the metaclass, which left the class
    # render silent about the lookups the agent would actually make, at the cost of a second
    # line when both are overridden.
    #
    # Every read goes through `type`'s own descriptors, as `_qualified` does: `isinstance`
    # would ask `obj.__class__`, and `vars()` or `.__name__` a metaclass, through the very
    # hook being detected.
    notes: list[str] = []
    lookup = type(obj)
    definer = _getattribute_definer(lookup)
    if definer is not None:
        owner = f"`{type.__dict__['__name__'].__get__(definer)}`"
        if issubclass(lookup, type):
            owner = (
                f"Its metaclass {owner}"
                if definer is lookup
                else f"Its metaclass's base {owner}"
            )
        notes.append(
            f"  {owner} overrides `__getattribute__`: a member may not be what the class defines."
        )
    if issubclass(lookup, type):
        definer = _getattribute_definer(obj)  # type: ignore[arg-type]  # `obj` is a class
        if definer is not None:
            notes.append(
                f"  `{type.__dict__['__name__'].__get__(definer)}` overrides `__getattribute__`:"
                " a member of an instance may not be what the class defines."
            )
    return notes


def _getattribute_definer(cls: type) -> type | None:
    """The class in ``cls``'s MRO whose Python-written ``__getattribute__`` its instances use,
    or None if theirs is C."""
    # `object`'s, `type`'s and a C type's own are slot wrappers, and so is what a Python type
    # that defines none inherits (observed on 3.12.12 and 3.14.3 for `object`, `type`, `super`
    # and `ModuleType`, and for `EnumType`, which inherits `type`'s), trusted here as the walk
    # trusts C elsewhere.
    #
    # Walks the MRO itself rather than asking `inspect.getattr_static`, which reads each
    # base's `__dict__` attribute and so, on a class, runs its metaclass's `__getattribute__`
    # (observed on 3.12.12, 3.13.12 and 3.14.3: `getattr_static` on such a class records a
    # `__dict__` read).
    for k in type.__dict__["__mro__"].__get__(cls):
        own = type.__dict__["__dict__"].__get__(k)
        if "__getattribute__" in own:
            hook = own["__getattribute__"]
            # `type()`, not `isinstance`, which reads `hook.__class__` and so runs the hook's own
            # class's `__getattribute__`; equivalent here, as `wrapper_descriptor` cannot be
            # subclassed (observed on 3.12.12, 3.13.12 and 3.14.3: "not an acceptable base type").
            return None if type(hook) is types.WrapperDescriptorType else k
    return None


def _format_class(name: str | None, cls: type) -> str:
    # A class always has `__name__`, so the fallback is total here — unlike `_format_object`,
    # where an unnamed value has nothing of its own to fall back to.
    label = name or _own_name(cls)
    # The constructor belongs in the header. A class handed to an agent is almost always
    # something it has to BUILD, and `__init__` is filtered out of the member walk by the
    # leading-underscore rule — so without this the top-level rendering was the one place the
    # constructor never appeared, while the same class nested as someone's attribute showed
    # it in full (`_value_member_line`). That asymmetry was backwards: the input case is the
    # one that needs it most.
    tag = _class_tag(cls)
    head = f"`{label}{_static_signature(cls)}` {tag}" if label else tag
    members = _walk_members(cls, cls)
    lines: list[str] = _head_block(head, _get_doc(cls), "  ", bool(members))
    lines.extend(members)
    return "\n".join(lines)


def render_constructors(name: str, cls: type) -> str:
    """Render ``cls``, bound under ``name``, as only the ways to build one.

    The header and docstring a class input renders with, followed by an enum's members, then the
    class's alternative constructors -- its own and inherited ones, other than ``object``'s --
    each as the member walk renders a class's own member, with its whole docstring. An
    alternative constructor is a public classmethod or staticmethod whose return annotation
    names the class itself or ``Self`` (or, for ``def make(cls: type[T]) -> T``, the type its
    first parameter names), or a public classmethod with no return annotation. No other member
    is listed, and one marked deprecated with PEP 702's ``@deprecated`` is left out. A member
    whose rendering raises costs one ``(unreadable)`` line, as in the member walk.
    """
    # Why `ReturnType` renders a class this way, with the measurements: the executive-call
    # comment on `ReturnType.on_invoke_send`. Bounding input rendering in general is #1601.
    #
    # The class docstring is kept whole, not cut to a paragraph: a library class often
    # documents its constructor's parameters there (observed: `pd.DataFrame`'s docstring holds
    # its Parameters section, `data`, `index`, `columns`, ...), and for a caller's own class it
    # is the documentation the agent has for filling one in.
    #
    # An enum's members are listed because they ARE how you get one: `Color.RED`, not
    # `Color(1)`, which needs the values the walk would otherwise hide.
    #
    # Which methods count as constructors is an executive call (user, 2026-11-29): the return
    # annotation decides when there is one, and an unannotated classmethod is kept because
    # there is no telling. Observed on Python 3.14.3 with pandas 3.1.1 and pydantic 2.12.5:
    # `pd.DataFrame`'s classmethods are annotated `-> DataFrame`; `datetime.date`'s,
    # `decimal.Decimal`'s and `dict`'s are C-level, with none, and `pathlib.Path`'s are
    # unannotated, so all of those stay; a pydantic model keeps `model_validate` and
    # `model_construct` (`-> Self`) and drops `model_json_schema`, `model_rebuild` and
    # `model_parametrized_name`, which build no instance. Rejected: every public classmethod,
    # which kept those three; and a classmethod's or staticmethod's name only, which loses the
    # signatures of real constructors. An unannotated staticmethod is left out: unlike a
    # classmethod, nothing about it suggests it builds the class. Not found: a factory outside
    # the class, such as `pd.read_csv`.
    #
    # The class itself, not its bases (executive call, user, 2026-11-29): a base names what a
    # helper returns, not that it builds this class, and a builtin base made `-> str` on
    # `class Status(str, Enum)` and `-> dict` on a `dict` subclass count. Rejected: every base
    # but `builtins`' and `typing`'s, which still lets a pydantic model's `-> BaseModel` helper
    # through. The cost is a factory inherited from a base and annotated with the base's name
    # (`-> "Base"`), which is left out; written `-> Self`, or unannotated, it is kept.
    head = f"`{name}{_static_signature(cls)}` {_class_tag(cls)}"
    # `_member_line`, the member walk's own renderer, for every line: it reads members
    # statically, so a metaclass `__getattribute__` does not run, and contains a member that
    # raises to one `(unreadable)` line.
    members = (
        [_member_line(cls, n, {}) for n in cls.__members__]
        if isinstance(cls, enum.EnumMeta)
        else []
    )
    members += _alternative_constructor_lines(cls)
    lines = _head_block(head, _get_doc(cls), "  ", bool(members))
    lines.extend(members)
    return "\n".join(lines)


def _alternative_constructor_lines(cls: type) -> list[str]:
    """One line per alternative constructor of ``cls`` (see `render_constructors`), in MRO order."""
    lines: list[str] = []
    seen: set[str] = set()
    names = {"Self", cls.__name__}
    for base in cls.__mro__:
        if base is object:
            continue
        # The raw class dict, as the member walk classifies members: through `getattr` a
        # classmethod is a bound method, indistinguishable from an instance method's.
        for attr_name, raw in vars(base).items():
            if attr_name.startswith("_") or attr_name in seen:
                continue
            # Settled at the first base that defines the name, whatever it is there: a
            # subclass's instance method shadows a base's classmethod of the same name.
            seen.add(attr_name)
            kind = _method_kind(raw)
            if not kind or _is_deprecated(raw):
                continue
            # The exact stdlib wrappers only: a subclass may answer `__func__` with its own code.
            func = raw.__func__ if type(raw) in (classmethod, staticmethod) else None
            returns_cls = _returns_one_of(func, names) if func is not None else None
            if returns_cls is False or (returns_cls is None and kind == "staticmethod"):
                continue
            # Whole (executive call, user, 2026-11-29): the agent cannot look up what is cut
            # (observed: `help(len)` raises `NameError` in a default `PythonREPL`).
            lines.append(_member_line(cls, attr_name, {}))
    return lines


def _returns_one_of(func: object, names: set[str]) -> bool | None:
    """Whether ``func``'s return annotation names one of ``names``; ``None`` if it has none.

    Read as text, so an annotation names a type by its last dotted part (``pd.DataFrame`` and
    ``"DataFrame"`` both name ``DataFrame``). An optional one (``Self | None``,
    ``Optional[Self]``) names what it would be without ``None``; any other union, or a generic,
    names none. A return annotation that is the type its first parameter is annotated
    ``type[...]`` with also counts, for the TypeVar spelling of ``Self``. An annotation that
    cannot be read counts as none.
    """
    # Contained as `_member_line` contains a member's line: rendering an annotation may run its
    # `__repr__`, which is user code, and one bad annotation must not cost the description.
    try:
        annotations = _function_annotations(func)
        if "return" not in annotations:
            return None
        returned = _without_none(_annotation_text(annotations["return"]))
        if returned.rsplit(".", 1)[-1] in names:
            return True
        first = getattr(getattr(func, "__code__", None), "co_varnames", ())[:1]
        receiver = _annotation_text(annotations.get(first[0])) if first else ""
        return receiver.replace("typing.", "") in (
            f"type[{returned}]",
            f"Type[{returned}]",
        )
    except Exception:  # noqa: BLE001 — an annotation's repr is user code
        logger.debug("Reading %r's return annotation raised", func, exc_info=True)
        return None


def _without_none(text: str) -> str:
    """``text`` without ``typing.`` prefixes and, for an optional type, without its ``None``."""
    text = text.replace("typing.", "").strip()
    if text.startswith("Optional[") and text.endswith("]"):
        return text[len("Optional[") : -1].strip()
    arms = [arm.strip() for arm in text.split("|")]
    rest = [arm for arm in arms if arm != "None"]
    return rest[0] if len(arms) == 2 and len(rest) == 1 else text


def _function_annotations(func: object) -> dict[str, object]:
    """``func``'s annotations as `_own_annotations` reads a class's, or ``{}`` if unreadable."""
    if annotationlib is not None:
        try:
            return dict(
                annotationlib.get_annotations(
                    func, format=annotationlib.Format.FORWARDREF
                )
            )
        except Exception:  # noqa: BLE001 — an annotation expression is user code
            return {}
    own = getattr(func, "__annotations__", None) if inspect.isfunction(func) else None
    return own if isinstance(own, dict) else {}


def _annotation_text(annotation: object) -> str:
    """An annotation as the text its author wrote, unquoted, for comparing names."""
    if annotation is None:
        return ""
    if isinstance(annotation, typing.ForwardRef):
        annotation = annotation.__forward_arg__
    if isinstance(annotation, str):
        return annotation.strip().strip("'\"")
    if isinstance(annotation, (type, typing.TypeVar)):
        return annotation.__name__
    # `~` is how a TypeVar prints inside a generic (`type[~T]`), not part of what was written.
    return _annotated_type_name(annotation).removeprefix("typing.").replace("~", "")


def _format_object(name: str | None, obj: object) -> str:
    # An instance has no name of its own — `__name__` belongs to its CLASS, and borrowing it
    # would label the value with its type twice. A placeholder like `value` is worse still: it
    # reads as a real binding the agent could reference and is not.
    #
    # Unnamed, it says so in prose rather than dropping to a bare `[Widget]:`. The bracket is
    # a type tag ATTACHED TO A NAME — every other bracket in this rendering sits after a
    # backticked name — so on its own it reads as a fragment, and it needs a convention the
    # reader may not have. (Square brackets are not a type notation in the wider world either;
    # they conventionally mean *optional*. Python writes `x: T`, Google docstrings `x (T):`.)
    # "Instance of Widget" also distinguishes the value from its CLASS, which renders as
    # `` `Widget` [class] `` — a confusion this module already guards against elsewhere.
    #
    # The NAMED form is left alone: it is agent-facing prompt text, and changing it would
    # break reproducibility against recorded eval runs. This branch is not — it is reachable
    # only from the console's `?expr` and a direct `render_value(x)` call.
    cls = type(obj)
    head = f"`{name}` [{cls.__name__}]" if name else f"Instance of {cls.__name__}"
    members = _walk_members(obj, cls)
    lines: list[str] = _head_block(head, _get_doc(cls), "  ", bool(members))
    lines.extend(members)
    return "\n".join(lines)


def _read_signature(obj: Callable[..., object]) -> inspect.Signature | None:
    """``inspect.signature(obj)``, or ``None`` when ``inspect`` cannot read one."""
    # So a signature `inspect` cannot read costs its own header, never the description:
    # `inspect` raises for a builtin it has no data on (`getattr`, `dir`, `anext`) and for a
    # `__signature__` that is not a `Signature`. Both exceptions are caught because the
    # second case changed type -- observed: running `inspect.signature` on each under
    # CPython 3.12.12, 3.13.12 and 3.14.3, the builtins raise ValueError on all three, the bad
    # `__signature__` ValueError on 3.12/3.13 and TypeError on 3.14.
    try:
        return inspect.signature(obj)
    except (TypeError, ValueError):
        return None


def _get_signature(obj: Callable[..., object]) -> str:
    sig = _read_signature(obj)
    # Unknown, as `_static_signature` says for a class it cannot read. `()` would claim no
    # arguments.
    return _UNKNOWN_SIGNATURE if sig is None else _render_signature(sig)


_NO_DESCRIPTION = "(no description available)"

# A signature that cannot be read renders as `(...)`, by executive call (user, 2026-10-04): it
# keeps "this is called, with arguments unknown" visible, as pydoc prints `getattr(...)`. `()`
# would claim no arguments, and an empty string (the earlier choice) left a callable member
# looking like a plain value -- `` `ga`: doc `` with no parentheses and no type tag.
_UNKNOWN_SIGNATURE = "(...)"


def _get_doc(obj: type | types.ModuleType | Callable[..., object]) -> str:
    doc = inspect.getdoc(obj)
    if not doc:
        return _NO_DESCRIPTION
    return doc.strip()


def _indent_continuation(text: str, indent: str) -> str:
    """Indent all lines of `text` after the first by `indent`.

    A blank line is left blank rather than indented, so a docstring's paragraph separator
    does not reach the prompt as a line of pure whitespace. Tested with `strip()`, not
    truthiness: `inspect.cleandoc` removes the COMMON margin, so a separator indented past
    it keeps its residual spaces and is not empty.
    """
    lines = text.splitlines()
    if len(lines) <= 1:
        return text
    return (
        lines[0]
        + "\n"
        + "\n".join(indent + line if line.strip() else "" for line in lines[1:])
    )


def _head_block(head: str, doc: str, indent: str, has_body: bool) -> list[str]:
    """The header line, plus the blank that separates it from whatever is listed beneath.

    Continuation lines of the docstring carry the same indent as the entries under it, so on
    a docstring of more than one line the prose and the body meet at the same column. The
    walks prefix each entry with ``- ``, which tells them apart once you are looking for it;
    a blank line is easier to read.

    It is a separator, NOT a unique signal — a docstring that blank-line-separates its own
    paragraphs already contains blanks, and a member's own docstring may contain more. What
    this guarantees is only that the head block and the body never meet without one.

    `has_body` is passed rather than inferred: whether anything follows is the caller's
    knowledge, and a trailing blank on a walk that found nothing would be noise.
    """
    rendered = _indent_continuation(doc, indent)
    lines = [f"{head}: {rendered}"]
    if has_body and "\n" in rendered:
        lines.append("")
    return lines
