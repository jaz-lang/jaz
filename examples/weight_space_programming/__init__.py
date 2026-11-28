"""Research example: drive an isolated weight-editing worker with JAZ.

The optional ``jaz-weight-space`` package is outside the stable ``jaz`` API.
"""

from ._backend import Backend, SocketBackend

__all__ = ["Backend", "Run", "SocketBackend", "run_editor"]


def __getattr__(name):
    # Inference and sandbox environments need no JAZ/controller dependencies.
    if name in {"Run", "run_editor"}:
        from . import _adapter

        return getattr(_adapter, name)
    raise AttributeError(name)
