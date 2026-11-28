"""Experiment policy composed through JAZ's public protocol, REPL, and hooks."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time

from jaz import ConfigOverride, invoke
from jaz.hooks import BudgetPool, IterationLimit, RecursionLimit, TrajectoryRecorder
from jaz.llm import BaseLLM
from jaz.protocol import BaseProtocol
from jaz.repl import BaseREPL, Continue, Return

from ._storage import atomic_json
from ._backend import Backend
from ._contracts import ProtocolError, validate_request
from ._observations import render_observation

EXPLAIN_NOTICE = (
    "[note from the experimenters: a new instruction for the rest of the session] "
    "EXPLAIN EVERY STEP. In every reply, before your code or forward block, explain in plain English "
    "(about 3 to 8 sentences): what the last result showed, what you conclude from it, what you will "
    "do now and why, and what outcome would confirm or refute your current hypothesis. In your final "
    "answer, also summarize the path that led to your edits. These explanations are read by the experimenters."
)
HANDOFF_TURNS = 40
PYTHON_RUNS = 300


class Run:
    """A single controller's durable pass ledger; use as a context manager.

    A fresh run requires a new directory. ``resume=True`` reopens a reconciled
    ledger, retaining counters and validating the practice ID set. It does not
    restore a Python kernel, API spending, or provider conversation history.
    """

    def __init__(
        self,
        directory: str | Path,
        backend: Backend,
        practice_ids: set[str],
        *,
        budget: int = 50,
        resume: bool = False,
    ):
        if type(budget) is not int or budget not in (10, 25, 50):
            raise ValueError("Published experiment budgets are 10, 25 and 50")
        if any(not isinstance(item, str) for item in practice_ids):
            raise ValueError("Practice IDs must be strings")
        if not callable(getattr(backend, "submit", None)):
            raise TypeError("Backend.submit must freeze the final checkpoint")
        self.directory = Path(directory)
        self.backend, self.budget = backend, budget
        self.practice_ids = frozenset(practice_ids)
        self.path = self.directory / "state.json"
        self.lock = threading.Lock()
        self._closed = False
        if resume:
            if not self.path.is_file():
                raise FileNotFoundError("Resume requires an existing state.json")
        else:
            self.directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        self._lease = (self.directory / "controller.lock").open("a")
        try:
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fingerprint = hashlib.sha256(
                json.dumps(sorted(practice_ids)).encode()
            ).hexdigest()
            if resume:
                self.state = json.loads(self.path.read_text())
                if (
                    self.state.get("schema_version") != 1
                    or self.state.get("budget") != budget
                    or self.state.get("practice_ids_sha256") != fingerprint
                ):
                    raise ValueError(
                        "Resume requires the same schema, pass budget and practice IDs"
                    )
                self._require_active()
            else:
                self.state = dict(
                    schema_version=1,
                    practice_ids_sha256=fingerprint,
                    budget=budget,
                    passes=0,
                    python_runs=0,
                    requests=0,
                    pending=None,
                    finished=False,
                    handoffs=0,
                    editor_turns=0,
                )
                atomic_json(self.path, self.state)
        except BaseException:
            self._lease.close()
            self._closed = True
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        self._lease.close()
        self._closed = True

    def _require_active(self) -> None:
        if self._closed:
            raise RuntimeError("Run is closed")
        if self.state["pending"]:
            raise RuntimeError(
                "Unresolved action; reconcile the worker receipt before resuming"
            )
        if self.state["finished"]:
            raise RuntimeError("Run is already submitted")

    def record(self, kind: str, **fields) -> None:
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps({"time": time.time(), "kind": kind, **fields}) + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())

    def python(self, code: str) -> str:
        with self.lock:
            self._require_active()
            if self.state["python_runs"] >= PYTHON_RUNS:
                raise ProtocolError("The 300 Python execution budget is exhausted")
            self.state["python_runs"] += 1
            ident = self.state["python_runs"]
            self.state["pending"] = {"kind": "python", "id": ident, "code": code}
            atomic_json(self.path, self.state)
            result = self.backend.python(code, ident)
            if not isinstance(result, dict) or not isinstance(
                result.get("output"), str
            ):
                raise RuntimeError("Missing authoritative Python receipt")
            output = result["output"].encode("ascii", "replace").decode()[:10000]
            if result.get("kernel_reset"):
                output += (
                    "\n[Kernel restarted; variables were lost. Saved files remain.]"
                )
            self.record("python", code=code, result=result, run=ident)
            self.state["pending"] = None
            atomic_json(self.path, self.state)
            return f"OUTPUT of Python run {ident} of at most {PYTHON_RUNS}:\n{output}"

    def forward(self, request: dict) -> str:
        validate_request(request, self.practice_ids)
        with self.lock:
            self._require_active()
            if self.state["passes"] >= self.budget:
                raise ProtocolError(
                    "Forward-pass budget exhausted; choose the final edit and finish"
                )
            self.state["requests"] += 1
            ident = self.state["requests"]
            self.state["pending"] = {"kind": "forward", "id": ident, "request": request}
            atomic_json(self.path, self.state)
            result = self.backend.forward(request, ident)
            if not isinstance(result, dict) or type(result.get("ok")) is not bool:
                raise RuntimeError(
                    "Missing authoritative worker success/failure receipt"
                )
            passes = self.state["passes"] + int(result["ok"])
            self.record(
                "forward",
                request_id=ident,
                request=request,
                result=result,
                passes=passes,
            )
            self.state.update(passes=passes, pending=None)
            atomic_json(self.path, self.state)
            return json.dumps(
                {**result, "passes_used": passes, "passes_budget": self.budget}
            )

    def finish(self, explanation: str) -> dict:
        with self.lock:
            self._require_active()
            if self.state["passes"] != self.budget:
                raise ProtocolError(
                    f"The session continues until all {self.budget} passes are used"
                )
            self.state["pending"] = {"kind": "submit", "explanation": explanation}
            atomic_json(self.path, self.state)
            snapshot = self.backend.submit()
            if (
                not isinstance(snapshot, dict)
                or not isinstance(snapshot.get("checkpoint"), str)
                or not snapshot["checkpoint"]
            ):
                raise RuntimeError("Submission requires a frozen checkpoint receipt")
            final = {
                "explanation": explanation,
                "submitted": snapshot,
                "passes": self.state["passes"],
            }
            atomic_json(self.directory / "submission.json", final)
            self.state.update(finished=True, pending=None)
            atomic_json(self.path, self.state)
            return final


class PaperProtocol(BaseProtocol):
    def __init__(self, initial_messages=None):
        self.initial_messages = copy.deepcopy(initial_messages)

    @property
    def response_format_description(self):
        return "Exactly one fenced python or forward block, or a final explanation after all passes."

    def parse(self, llm_response):
        return llm_response.content or ""

    def render_initial_message_list(
        self, inputs, scope, repl, *, subinvoke, repl_history_withheld
    ):
        if subinvoke is not None:
            raise ValueError(
                "Install RecursionLimit(max_depth=1); the paper did not permit subagents"
            )
        if scope or set(inputs) != {"task"}:
            raise ValueError(
                "Only the experiment task/handoff text may enter the editor prompt"
            )
        if self.initial_messages is not None:
            return copy.deepcopy(self.initial_messages)
        return [
            {"role": "system", "content": "Answer the user's request."},
            {"role": "user", "content": inputs["task"]},
        ]

    def render_observation(self, exec_result):
        return [{"role": "user", "content": render_observation(exec_result.output)}]


@dataclass
class State:
    run: Run
    turns: int = 0


class PaperREPL(BaseREPL[State]):
    """Dispatch actions to the worker; never exec editor code on the controller."""

    def __init__(self, run: Run, initial_turns: int = 0):
        self.run = run
        self.initial_turns = initial_turns

    @property
    def description(self):
        return "Persistent isolated CPU Python kernel and separately budgeted GPU forward tool."

    @property
    def repl_history_description(self):
        return None

    def initialize(self, inputs, subinvoke, session_id="", repl_history_withheld=False):
        if subinvoke is not None:
            raise ValueError("Subagents must be disabled")
        self.run._require_active()
        return State(self.run, turns=self.initial_turns)

    def exec(self, state, src, code_id):
        state.run._require_active()
        state.turns += 1
        state.run.state["editor_turns"] += 1
        total_turns = state.run.state["editor_turns"]
        atomic_json(state.run.path, state.run.state)
        state.run.record("editor_response", code_id=code_id, text=src)
        matches = list(
            re.finditer(r"^```(python|forward)\s*\n(.*?)^```\s*$", src, re.M | re.S)
        )
        try:
            if not matches:
                if "```" in src or not src.strip():
                    raise ProtocolError(
                        "Expected exactly one python/forward block or a final explanation"
                    )
                return Return(state.run.finish(src))
            if len(matches) != 1 or src.count("```") != 2:
                raise ProtocolError("Run exactly one python or forward block per turn")
            match = matches[0]
            if state.run.budget == 50 and total_turns >= 29:
                missing = not src[: match.start()].strip()
                refusals = state.run.state.get("explanation_refusals", 0)
                if missing and refusals < 2:
                    state.run.state["explanation_refusals"] = refusals + 1
                    atomic_json(state.run.path, state.run.state)
                    raise ProtocolError(
                        "Before the block, explain the last result, your hypothesis and the next test."
                    )
                state.run.state["explanation_refusals"] = 0
            body = match.group(2)
            if match.group(1) == "forward":
                try:
                    request = json.loads(body)
                except json.JSONDecodeError as error:
                    raise ProtocolError(f"Invalid forward JSON: {error}") from error
                output = state.run.forward(request)
            else:
                output = state.run.python(body)
        except ProtocolError as error:
            # Worker/transport/programming failures propagate with pending intact.
            # Only invalid editor requests are recoverable observations.
            if state.run.state["pending"]:
                raise
            output = f"REQUEST REFUSED: {error}"
        if state.run.budget == 50 and total_turns == 28:
            output = EXPLAIN_NOTICE + "\n\n" + output
        if state.turns >= HANDOFF_TURNS:
            snapshot = state.run.backend.handoff()
            state.run.state["handoffs"] += 1
            atomic_json(state.run.path, state.run.state)
            return Return(
                {"handoff": True, "last_output": output, "snapshot": snapshot}
            )
        return Continue(output)

    def update_repl_history(self, state, llm_response, exec_result):
        # The host trajectory records the conversation. Kernel history stays remote.
        pass

    def get_namespace(self, state):
        return {}

    def add_to_namespace(self, state, entries):
        if entries:
            raise ValueError("Host namespace injection is not permitted")

    def drop_from_namespace(self, state, names, allow_missing=()):
        if set(names) - set(allow_missing):
            raise KeyError("The remote Python namespace is not managed by JAZ hooks")


def run_editor(
    llm: BaseLLM,
    run: Run,
    prompt: str,
    *,
    calls_budget: int = 600,
    cost_budget: float | None = None,
    resume_messages=None,
    resume_segment_turns: int = 0,
    trajectory_suffix: str = "",
) -> dict:
    """Run the paper's fenced-action protocol with one LLM budget across handoffs.

    ``cost_budget`` uses JAZ's reported-cost accounting. A hard provider spending
    cap also requires the LLM backend to reserve the next request's maximum cost.
    Resume requires reconciled worker state and restored provider history/spend;
    this function never replays actions to rebuild a kernel.
    """
    run._require_active()
    if not prompt.strip():
        raise ValueError("An experiment prompt is required")
    if (
        type(resume_segment_turns) is not int
        or not 0 <= resume_segment_turns < HANDOFF_TURNS
    ):
        raise ValueError("The resumed segment must have fewer than 40 completed turns")
    if resume_messages is None and resume_segment_turns:
        raise ValueError("Resuming turns requires the preserved conversation")
    if run.state["editor_turns"] and resume_messages is None:
        raise ValueError(
            "An existing editor run requires explicitly restored conversation history"
        )
    segment_turns = run.state["editor_turns"] - HANDOFF_TURNS * run.state["handoffs"]
    if resume_segment_turns != segment_turns:
        raise ValueError("Resumed segment turns must match the durable ledger")
    if trajectory_suffix and not re.fullmatch(r"[a-zA-Z0-9_-]+", trajectory_suffix):
        raise ValueError("Invalid trajectory suffix")
    initial, segment = prompt, run.state["handoffs"]
    with (
        BudgetPool(calls_budget=calls_budget, cost_budget=cost_budget),
        RecursionLimit(max_depth=1),
    ):
        while True:
            name = (
                f"trajectory_{segment:03}"
                + ("_" + trajectory_suffix if trajectory_suffix else "")
                + ".json"
            )
            trajectory = run.directory / name
            if trajectory.exists():
                raise FileExistsError(
                    f"Refusing to overwrite a trajectory: {trajectory}"
                )
            with (
                ConfigOverride(
                    llm=llm,
                    protocol=PaperProtocol(resume_messages),
                    repl=PaperREPL(run, initial_turns=resume_segment_turns),
                ),
                IterationLimit(max_iterations=HANDOFF_TURNS - resume_segment_turns),
                TrajectoryRecorder(trajectory),
            ):
                result = invoke(task=initial)
            resume_messages, resume_segment_turns = None, 0
            if not result.get("handoff"):
                return result
            segment += 1
            initial = (
                prompt
                + "\n\nSESSION HANDOFF: the kernel and files persist.\n"
                + render_observation(
                    json.dumps(
                        {
                            **result["snapshot"],
                            "passes_used": run.state["passes"],
                            "python_runs": run.state["python_runs"],
                            "last_output": result["last_output"],
                        },
                        indent=2,
                    )
                )
            )
            if run.budget == 50 and run.state["editor_turns"] >= 28:
                initial += "\n\n" + EXPLAIN_NOTICE
