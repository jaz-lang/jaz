"""Controller-side contract for an independently isolated experiment worker."""

from __future__ import annotations

import json
import math
from pathlib import Path
import socket
from typing import Any, Protocol


class Backend(Protocol):
    """Trusted worker operations; editor Python must execute outside this process.

    IDs are scoped to one run. Workers must reject a reused ID with a different
    payload and return stored receipts for completed requests. A successful
    ``submit`` freezes a checkpoint outside the editor's writable workspace.
    Kernel state persists across ``handoff``; only the editor conversation resets.
    """

    def python(self, code: str, run_id: int) -> dict[str, Any]: ...
    def forward(self, request: dict, request_id: int) -> dict[str, Any]: ...
    def handoff(self) -> dict[str, Any]: ...
    def submit(self) -> dict[str, Any]: ...


class SocketBackend:
    """Connect to the prototype supervisor's private Unix socket on the same host.

    This is a transport, not a sandbox or a worker launcher. The operator owns
    the worker's lifetime, permissions, GPU allocation, and persistent storage.
    Requests are never retried automatically after an ambiguous disconnect.
    """

    def __init__(self, socket_path: str | Path, *, timeout: float = 86400):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.path = Path(socket_path)
        self.timeout = timeout

    def _call(self, message: dict) -> dict:
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(self.timeout)
            connection.connect(str(self.path))
            connection.sendall(json.dumps(message).encode() + b"\n")
            with connection.makefile("rb") as stream:
                line = stream.readline()
        if not line:
            raise RuntimeError(
                "Worker disconnected; reconcile its receipt before resuming"
            )
        try:
            response = json.loads(line)
        except (ValueError, UnicodeError) as error:
            raise RuntimeError(
                "Invalid worker response; reconcile its receipt"
            ) from error
        if not isinstance(response, dict):
            raise RuntimeError("Worker response must be an object")
        if "error" in response:
            raise RuntimeError(f"Worker failed: {response['error']}")
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("Worker response has no result object")
        return result

    def python(self, code: str, run_id: int) -> dict:
        return self._call({"action": "python", "code": code, "id": run_id})

    def forward(self, request: dict, request_id: int) -> dict:
        return self._call({"action": "forward", "request": request, "id": request_id})

    def handoff(self) -> dict:
        return self._call({"action": "handoff"})

    def submit(self) -> dict:
        return self._call({"action": "submit"})

    def ping(self) -> dict:
        return self._call({"action": "ping"})

    def shutdown(self) -> dict:
        """Operator-only: stop this worker after its current request completes."""
        return self._call({"action": "shutdown"})
