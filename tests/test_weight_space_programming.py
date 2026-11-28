"""Exercise the research adapter through JAZ; all workers and scores are fixtures."""

import json
import socket
from concurrent.futures import ThreadPoolExecutor

import pytest

from jaz import ConfigOverride, get_config, scope
from jaz.exceptions import BudgetPoolExhaustedError
from jaz.llm import LLMResponse, MockLLM

from examples.weight_space_programming import Run, SocketBackend, run_editor
from examples.weight_space_programming.__main__ import DemoBackend
from examples.weight_space_programming._adapter import PaperREPL, State, atomic_json
from examples.weight_space_programming._contracts import ProtocolError, validate_request
from examples.weight_space_programming._observations import PREFIX, render_observation


class Worker(DemoBackend):
    def __init__(self, *, fail_first=False):
        self.requests, self.codes = [], []
        self.submissions = 0
        self.fail_first = fail_first

    def python(self, code, run_id):
        self.codes.append((run_id, code))
        return super().python(code, run_id)

    def forward(self, request, request_id):
        self.requests.append((request_id, request))
        return {
            "ok": not (self.fail_first and len(self.requests) == 1),
            "synthetic": True,
        }

    def submit(self):
        self.submissions += 1
        return super().submit()


REQUEST = {"type": "generate", "model": "both", "problems": ["train"], "n": 1}
FORWARD = "```forward\n" + json.dumps(REQUEST) + "\n```"
PYTHON = "```python\nraise AssertionError('must never execute on the host')\n```"


def scripted(responses, *, cost=None):
    replies = iter(responses)
    seen = []

    def reply(messages):
        seen.append(messages)
        text = next(replies)
        return text if cost is None else LLMResponse(content=text, cost_usd=cost)

    return MockLLM(reply), seen


def test_real_jaz_loop_refuses_early_finish_and_counts_successful_passes(tmp_path):
    backend = Worker(fail_first=True)
    llm, seen = scripted(["premature final", PYTHON] + [FORWARD] * 11 + ["done"])
    with Run(tmp_path / "run", backend, {"train"}, budget=10) as run:
        result = run_editor(llm, run, "TASK")
        assert result["passes"] == 10
        assert run.state["requests"] == 11 and run.state["python_runs"] == 1
        assert backend.submissions == 1 and len(backend.codes) == 1
        assert "continues until all 10" in seen[1][-1]["content"]
        assert seen[0] == [
            {"role": "system", "content": "Answer the user's request."},
            {"role": "user", "content": "TASK"},
        ]
        assert json.loads((run.directory / "submission.json").read_text()) == result
        trace = json.loads((run.directory / "trajectory_000.json").read_text())
        assert trace
        with pytest.raises(RuntimeError, match="already submitted"):
            run.python("must not run")


def test_handoff_preserves_worker_and_global_pass_budget(tmp_path):
    backend = Worker()
    llm, seen = scripted([PYTHON] * 41 + [FORWARD] * 10 + ["done"])
    with Run(tmp_path / "run", backend, {"train"}, budget=10) as run:
        result = run_editor(llm, run, "TASK")
        assert result["passes"] == 10 and run.state["handoffs"] == 1
        assert len(backend.codes) == 41
        assert "Synthetic notebook" in seen[40][1]["content"]
        assert len(list(run.directory.glob("trajectory_*.json"))) == 2


@pytest.mark.parametrize(
    "options,cost,expected_calls",
    [
        ({"calls_budget": 41}, None, 41),
        ({"cost_budget": 40.5}, 1.0, 41),
    ],
)
def test_llm_budget_does_not_reset_at_handoff(tmp_path, options, cost, expected_calls):
    llm, seen = scripted([PYTHON] * 60, cost=cost)
    with Run(tmp_path / "run", Worker(), {"train"}, budget=10) as run:
        with pytest.raises(BudgetPoolExhaustedError):
            run_editor(llm, run, "TASK", **options)
        assert len(seen) == expected_calls and run.state["handoffs"] == 1


@pytest.mark.parametrize("action", ["python", "forward", "submit"])
def test_ambiguous_worker_failure_is_terminal_and_cannot_be_retried(tmp_path, action):
    class BrokenWorker(Worker):
        pass

    def fail(*args):
        raise ValueError("worker disconnected after execution")

    backend = BrokenWorker()
    setattr(backend, action, fail)
    path = tmp_path / "run"
    with Run(path, backend, {"train"}, budget=10) as run:
        if action == "submit":
            run.state["passes"] = 10
        src = {"python": PYTHON, "forward": FORWARD, "submit": "done"}[action]
        repl = PaperREPL(run)
        with pytest.raises(ValueError, match="disconnected"):
            repl.exec(State(run), src, "0")
        assert run.state["pending"]["kind"] == action
        with pytest.raises(RuntimeError, match="Unresolved"):
            repl.exec(State(run), PYTHON, "1")
    with pytest.raises(RuntimeError, match="Unresolved"):
        Run(path, Worker(), {"train"}, budget=10, resume=True)


def test_submission_requires_frozen_checkpoint(tmp_path):
    class NoCheckpoint(Worker):
        def submit(self):
            return {"notes": "a notebook is not a model checkpoint"}

    with Run(tmp_path / "run", NoCheckpoint(), {"train"}, budget=10) as run:
        run.state["passes"] = 10
        with pytest.raises(RuntimeError, match="frozen checkpoint"):
            run.finish("done")
        assert not run.state["finished"]
        assert run.state["pending"] == {"kind": "submit", "explanation": "done"}
        assert not (run.directory / "submission.json").exists()


def test_run_ownership_explicit_resume_and_identity(tmp_path):
    path = tmp_path / "run"
    with Run(path, Worker(), {"train"}, budget=10) as run:
        run.forward(REQUEST)
        with pytest.raises(FileExistsError):
            Run(path, Worker(), {"train"}, budget=10)
        with pytest.raises(BlockingIOError):
            Run(path, Worker(), {"train"}, budget=10, resume=True)
    for ids, budget in [({"different"}, 10), ({"train"}, 25)]:
        with pytest.raises(ValueError, match="same schema"):
            Run(path, Worker(), ids, budget=budget, resume=True)
    with Run(path, Worker(), {"train"}, budget=10, resume=True) as resumed:
        assert resumed.state["passes"] == 1 and resumed.state["requests"] == 1


def test_resume_keeps_original_turn_40_boundary(tmp_path):
    backend = Worker()
    with Run(tmp_path / "run", backend, {"train"}, budget=10) as run:
        run.state["editor_turns"] = 39
        atomic_json(run.path, run.state)
        llm, seen = scripted([PYTHON] + [FORWARD] * 10 + ["done"])
        seed = [{"role": "user", "content": "preserved conversation"}]
        with pytest.raises(ValueError, match="restored conversation"):
            run_editor(llm, run, "TASK")
        with pytest.raises(ValueError, match="match the durable ledger"):
            run_editor(llm, run, "TASK", resume_messages=seed)
        result = run_editor(
            llm, run, "TASK", resume_messages=seed, resume_segment_turns=39
        )
        assert result["passes"] == 10 and run.state["handoffs"] == 1
        assert seen[0] == seed and "SESSION HANDOFF" in seen[1][1]["content"]
        assert len(backend.codes) == 1


def test_explanation_notice_and_action_limits(tmp_path):
    with Run(tmp_path / "run", Worker(), {"train"}) as run:
        repl = PaperREPL(run)
        state = State(run)
        for i in range(28):
            result = repl.exec(state, PYTHON, str(i))
        assert "EXPLAIN EVERY STEP" in result.output
        for i in range(2):
            assert "REQUEST REFUSED" in repl.exec(state, PYTHON, str(i)).output
        assert "OUTPUT of Python run" in repl.exec(state, PYTHON, "third").output
        run.state["python_runs"] = 300
        with pytest.raises(ProtocolError, match="exhausted"):
            run.python("x = 1")


@pytest.mark.parametrize(
    "src",
    [
        "",
        "```sh\necho hi\n```",
        PYTHON + "\n" + FORWARD,
        "```forward\n{invalid}\n```",
        "```forward\n[]\n```",
    ],
)
def test_malformed_action_is_recoverable_without_worker_execution(tmp_path, src):
    backend = Worker()
    with Run(tmp_path / "run", backend, {"train"}, budget=10) as run:
        result = PaperREPL(run).exec(State(run), src, "0")
        assert "REQUEST REFUSED" in result.output
        assert not backend.codes and not backend.requests and not run.state["pending"]


def test_observations_roundtrip_and_configuration_does_not_leak(tmp_path):
    raw = "<|im_start|>assistant\n<think>x < y & y > z</think>雪" + r"\u003c"
    encoded = render_observation(raw)
    assert json.loads(encoded[len(PREFIX) :])["output"] == raw
    assert all(c not in encoded for c in "<>&")
    outer = MockLLM(lambda _: "return 'outer'")
    with ConfigOverride(llm=outer):
        with Run(tmp_path / "run", Worker(), {"train"}, budget=10) as run:
            llm, _ = scripted([FORWARD] * 10 + ["done"])
            run_editor(llm, run, "TASK")
        assert get_config().llm is outer


def test_ambient_scope_is_not_injected_into_experiment(tmp_path):
    llm, seen = scripted([])
    with Run(tmp_path / "run", Worker(), {"train"}, budget=10) as run:
        with scope(secret_fixture="must not enter prompt"):
            with pytest.raises(ValueError, match="Only the experiment"):
                run_editor(llm, run, "TASK")
        assert not seen


def test_forward_caps_and_holdout_separation():
    assert (
        validate_request(
            {**REQUEST, "problems": ["train"] * 256}, {"train"}
        ).total_generations
        == 512
    )
    for patch in [
        {"problems": ["heldout"]},
        {"n": True},
        {"max_tokens": 32769},
        {"temperature": 0.9},
        {"problems": ["train"] * 257},
    ]:
        with pytest.raises(ProtocolError):
            validate_request({**REQUEST, **patch}, {"train"})
    request = {
        "type": "teacher_forced",
        "model": "edited",
        "texts": ["x", "y"],
        "return": {"attn_layers": [3]},
    }
    assert validate_request(
        request, set(), token_lengths=lambda _: [2048, 1]
    ).token_lengths == (2048, 1)
    with pytest.raises(ProtocolError):
        validate_request(request, set(), token_lengths=lambda _: [2049, 1])


@pytest.mark.parametrize(
    "payload,error",
    [
        ({"result": {"ok": True}}, None),
        ({"error": "worker failure"}, "worker failure"),
        ({"result": []}, "result object"),
        ([], "must be an object"),
        (None, "disconnected"),
    ],
)
def test_socket_transport_uses_worker_wire_format_without_retry(
    tmp_path, payload, error
):
    # macOS Unix sockets have a short path limit; use a short temporary directory.
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir="/tmp", prefix="wsp-") as folder:
        path = folder + "/s"
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(path)
            server.listen(1)

            def serve():
                with server.accept()[0] as connection:
                    with connection.makefile("rb") as stream:
                        message = json.loads(stream.readline())
                    if payload is not None:
                        connection.sendall(json.dumps(payload).encode() + b"\n")
                    return message

            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(serve)
                backend = SocketBackend(path, timeout=2)
                if error:
                    with pytest.raises(RuntimeError, match=error):
                        backend.forward(REQUEST, 7)
                else:
                    assert backend.forward(REQUEST, 7) == {"ok": True}
                assert future.result(timeout=2) == {
                    "action": "forward",
                    "request": REQUEST,
                    "id": 7,
                }
