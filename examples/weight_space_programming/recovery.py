"""Receipt-based recovery, without re-executing an editor action."""

import fcntl
import hashlib
import json
from pathlib import Path

from ._storage import atomic_json


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reconcile_action(
    controller: Path, worker_run: Path, *, state_sha256: str, receipt_sha256: str
) -> dict:
    """Resolve exactly one pending action from a hash-reviewed worker receipt.

    Controller and worker paths must belong to the same experiment. This function
    takes no GPU/API action and refuses a live controller or changed evidence.
    """
    controller, worker_run = Path(controller), Path(worker_run)
    with (controller / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = controller / "state.json"
        if file_hash(path) != state_sha256:
            raise RuntimeError("Controller state changed since reconciliation review")
        state = json.loads(path.read_text())
        pending = state.get("pending")
        if not pending:
            raise RuntimeError("No pending action to reconcile")
        kind, ident = pending["kind"], pending.get("id")
        if kind == "forward":
            receipt_path = worker_run / "receipts" / f"forward_{ident}" / "receipt.json"
        elif kind == "python":
            receipt_path = worker_run / "receipts" / f"python_{ident}.json"
        elif kind == "submit":
            receipt_path = worker_run / "submission.json"
        else:
            raise RuntimeError("Unknown pending action")
        if file_hash(receipt_path) != receipt_sha256:
            raise RuntimeError("Worker receipt changed since reconciliation review")
        receipt = json.loads(receipt_path.read_text())
        if kind == "forward":
            digest = hashlib.sha256(
                json.dumps(pending["request"], sort_keys=True).encode()
            ).hexdigest()
            if receipt.get("request_sha256") != digest or state["requests"] != ident:
                raise RuntimeError("Forward receipt does not match the pending request")
            ok = receipt.get("result", {}).get("ok")
            if type(ok) is not bool:
                raise RuntimeError("Forward receipt has no authoritative outcome")
            if state["passes"] + int(ok) > state["budget"]:
                raise RuntimeError("Reconciled pass would exceed the budget")
            state["passes"] += int(ok)
        elif kind == "python":
            if (
                receipt.get("sha256")
                != hashlib.sha256(pending["code"].encode()).hexdigest()
                or state["python_runs"] != ident
                or not isinstance(receipt.get("result", {}).get("output"), str)
            ):
                raise RuntimeError("Python receipt does not match the pending action")
        else:
            if not receipt.get("checkpoint") or state["passes"] != state["budget"]:
                raise RuntimeError("Submission receipt is incomplete")
            atomic_json(
                controller / "submission.json",
                {
                    "submitted": receipt,
                    "passes": state["passes"],
                    "explanation": pending["explanation"],
                },
            )
            state["finished"] = True
        record = {
            "kind": kind,
            "id": ident,
            "state_sha256": state_sha256,
            "receipt_sha256": receipt_sha256,
        }
        state.setdefault("reconciliations", []).append(record)
        state["pending"] = None
        atomic_json(path, state)
        return record
