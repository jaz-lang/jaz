"""API accounting/recovery with the real SDK and an offline HTTP transport."""

import hashlib
import json

import httpx
from openai import BadRequestError, OpenAI, RateLimitError
import pytest

from examples.weight_space_programming.api import (
    APIConfig,
    ApiBudgetExhausted,
    ResponsesEditor,
    SYSTEM,
    checkpoint_hash,
)
from examples.weight_space_programming.smoke import response
from examples.weight_space_programming import Run
from examples.weight_space_programming.__main__ import DemoBackend
from examples.weight_space_programming.recovery import file_hash, reconcile_action
from examples.weight_space_programming.worker.runtime import worker_environment


MESSAGES = [SYSTEM, {"role": "user", "content": "fixture"}]


def client(handler):
    return OpenAI(
        api_key="private-fixture-credential",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def transport(*, count=200, failure=None, seen=None):
    def handler(request):
        if seen is not None:
            seen.append((request.url.path, json.loads(request.content)))
        if request.url.path.endswith("input_tokens"):
            return httpx.Response(
                200, json={"object": "response.input_tokens", "input_tokens": count}
            )
        if failure in ("credits", "policy"):
            code = (
                "credit_balance_exhausted"
                if failure == "credits"
                else "content_policy_violation"
            )
            return httpx.Response(
                429 if failure == "credits" else 400,
                json={
                    "error": {
                        "message": "injected failure private-fixture-credential",
                        "code": code,
                    }
                },
            )
        data = response("```python\nx = 1\n```", 1)
        if failure == "incomplete":
            data.update(
                status="incomplete", incomplete_details={"reason": "max_output_tokens"}
            )
        if failure == "missing_usage":
            data.pop("usage")
        if failure == "excess_usage":
            data["usage"]["output_tokens"] = 5000
        if failure == "negative_usage":
            data["usage"]["input_tokens"] = -1
        if failure == "refusal":
            data["output"][-1]["content"] = [{"type": "refusal", "refusal": "declined"}]
        if failure == "tool":
            data["output"].append(
                {
                    "type": "function_call",
                    "name": "shell",
                    "call_id": "x",
                    "arguments": "{}",
                }
            )
        return httpx.Response(200, json=data)

    return handler


def test_wire_budget_and_reasoning_survive_clean_resume(tmp_path):
    directory = tmp_path / "api"
    seen = []
    with client(transport(seen=seen)) as wire:
        with ResponsesEditor(directory, max_cost_usd=1, client=wire) as llm:
            reply = llm.complete(MESSAGES)
            spent = llm.spent_upper_usd
            assert spent == 0.0125
            with pytest.raises(BlockingIOError):
                ResponsesEditor(
                    directory,
                    max_cost_usd=1,
                    client=wire,
                    resume_sha256=checkpoint_hash(directory),
                )
        with ResponsesEditor(
            directory,
            max_cost_usd=1,
            client=wire,
            resume_sha256=checkpoint_hash(directory),
        ) as restored:
            next_messages = MESSAGES + [
                {"role": "assistant", "content": reply.content},
                {"role": "user", "content": "observation"},
            ]
            restored.complete(next_messages)
            assert restored.spent_upper_usd == 2 * spent
    request = seen[-1][1]
    assert request["input"][1]["encrypted_content"] == "synthetic-reasoning"
    assert request["tools"] == [] and request["tool_choice"] == "none"
    assert request["service_tier"] == "default" and request["max_output_tokens"] == 4096
    for path in directory.rglob("*.json"):
        assert "private-fixture-credential" not in path.read_text()


def test_count_reservation_blocks_generation(tmp_path):
    seen = []
    with client(transport(count=100000, seen=seen)) as wire:
        with ResponsesEditor(tmp_path / "api", max_cost_usd=1, client=wire) as llm:
            with pytest.raises(ApiBudgetExhausted):
                llm.complete(MESSAGES)
            assert llm.spent_upper_usd == 0
    assert len(seen) == 1 and seen[0][0].endswith("input_tokens")


def test_unknown_usage_reservation_survives_explicit_retry(tmp_path):
    path = tmp_path / "api"
    with client(transport(failure="credits")) as wire:
        with ResponsesEditor(path, max_cost_usd=1, client=wire) as llm:
            with pytest.raises(RateLimitError):
                llm.complete(MESSAGES)
            reserved = llm.spent_upper_usd
            assert reserved == pytest.approx((200 * 50 + 4096 * 75) / 1e6)
            with pytest.raises(RuntimeError, match="explicit recovery"):
                llm.complete(MESSAGES)
    before = {p.name: p.read_bytes() for p in (path / "call_0001").iterdir()}
    hashed = checkpoint_hash(path)
    with client(transport()) as wire:
        with pytest.raises(RuntimeError, match="explicit recovery"):
            ResponsesEditor(path, max_cost_usd=1, client=wire, resume_sha256=hashed)
        with pytest.raises(RuntimeError, match="budget"):
            ResponsesEditor(
                path,
                max_cost_usd=2,
                client=wire,
                resume_sha256=hashed,
                recovery="retry",
            )
        with ResponsesEditor(
            path, max_cost_usd=1, client=wire, resume_sha256=hashed, recovery="retry"
        ) as recovered:
            assert recovered.pending_messages == MESSAGES
            recovered.complete(MESSAGES)
            assert recovered.spent_upper_usd == pytest.approx(reserved + 0.0125)
    assert all(
        (path / "call_0001" / name).read_bytes() == contents
        for name, contents in before.items()
    )


@pytest.mark.parametrize(
    "failure",
    [
        "incomplete",
        "missing_usage",
        "negative_usage",
        "excess_usage",
        "refusal",
        "tool",
        "policy",
    ],
)
def test_bad_response_cannot_become_an_action_or_automatic_retry(tmp_path, failure):
    seen = []
    path = tmp_path / "api"
    with client(transport(failure=failure, seen=seen)) as wire:
        with ResponsesEditor(path, max_cost_usd=1, client=wire) as llm:
            with pytest.raises((RuntimeError, BadRequestError)):
                llm.complete(MESSAGES)
            with pytest.raises(RuntimeError, match="explicit recovery"):
                llm.complete(MESSAGES)
            assert not (path / "call_0001/answer.json").exists()
            assert len(seen) == 2
            if failure in ("missing_usage", "negative_usage", "policy"):
                assert llm.spent_upper_usd == pytest.approx(0.3172)
    with client(transport()) as wire:
        with pytest.raises(RuntimeError):
            ResponsesEditor(
                path,
                max_cost_usd=1,
                client=wire,
                resume_sha256=checkpoint_hash(path),
                recovery="retry",
            )


def test_incomplete_output_can_resume_with_explicit_larger_limit(tmp_path):
    path = tmp_path / "api"
    with client(transport(failure="incomplete")) as wire:
        with ResponsesEditor(
            path, max_cost_usd=1, config=APIConfig(max_output_tokens=2048), client=wire
        ) as llm:
            with pytest.raises(RuntimeError, match="did not complete"):
                llm.complete(MESSAGES)
            spent = llm.spent_upper_usd
    with client(transport()) as wire:
        with ResponsesEditor(
            path,
            max_cost_usd=1,
            client=wire,
            resume_sha256=checkpoint_hash(path),
            recovery="retry",
        ) as llm:
            assert llm.spent_upper_usd == spent
            llm.complete(MESSAGES)


def test_modified_checkpoint_and_reused_directory_are_rejected(tmp_path):
    path = tmp_path / "api"
    with client(transport()) as wire:
        with ResponsesEditor(path, max_cost_usd=1, client=wire):
            pass
        hashed = checkpoint_hash(path)
        with pytest.raises(FileExistsError):
            ResponsesEditor(path, max_cost_usd=1, client=wire)
        checkpoint = path / "checkpoint.json"
        checkpoint.write_text(checkpoint.read_text() + " ")
        with pytest.raises(RuntimeError, match="changed"):
            ResponsesEditor(path, max_cost_usd=1, client=wire, resume_sha256=hashed)


def test_child_environment_is_allowlisted(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-fixture-credential")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "private-fixture-credential")
    env = worker_environment(tmp_path, 1)
    assert "private-fixture-credential" not in str(env)
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["HF_HOME"].startswith(
        str(tmp_path)
    )


@pytest.mark.parametrize("kind", ["python", "forward"])
def test_worker_receipt_reconciles_without_reexecuting(tmp_path, kind):
    class Ambiguous(DemoBackend):
        def python(self, *args):
            raise ConnectionError("fixture")

        def forward(self, *args):
            raise ConnectionError("fixture")

    path, worker = tmp_path / "controller", tmp_path / "worker"
    request = {"type": "generate", "model": "original", "prompts": ["hello"]}
    with Run(path, Ambiguous(), set(), budget=10) as run:
        with pytest.raises(ConnectionError):
            run.python("x = 1") if kind == "python" else run.forward(request)
    if kind == "python":
        receipt = worker / "receipts/python_1.json"
        data = {
            "sha256": hashlib.sha256(b"x = 1").hexdigest(),
            "result": {"output": "done"},
        }
    else:
        receipt = worker / "receipts/forward_1/receipt.json"
        data = {
            "request_sha256": hashlib.sha256(
                json.dumps(request, sort_keys=True).encode()
            ).hexdigest(),
            "result": {"ok": True},
        }
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(data))
    state_hash = file_hash(path / "state.json")
    reconcile_action(
        path, worker, state_sha256=state_hash, receipt_sha256=file_hash(receipt)
    )
    with pytest.raises(RuntimeError, match="changed"):
        reconcile_action(
            path, worker, state_sha256=state_hash, receipt_sha256=file_hash(receipt)
        )
    with Run(path, DemoBackend(), set(), budget=10, resume=True) as run:
        assert run.state["pending"] is None
        assert run.state["passes"] == int(kind == "forward")


def test_inference_timeout_reaps_its_own_process(tmp_path):
    import os
    import subprocess
    import sys
    from examples.weight_space_programming.worker.runtime import run_inference

    marker = tmp_path / "pid"
    code = "import os,time;from pathlib import Path;Path(os.environ['MARKER']).write_text(str(os.getpid()));time.sleep(30)"
    with (tmp_path / "log").open("w") as log:
        with pytest.raises(subprocess.TimeoutExpired):
            run_inference(
                [sys.executable, "-c", code],
                env={"MARKER": str(marker)},
                log=log,
                timeout=0.5,
            )
    pid = int(marker.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_detach_delivers_key_only_through_pipe(tmp_path, monkeypatch):
    import io
    import sys
    from examples.weight_space_programming import controller

    worker = tmp_path / "worker"
    worker.mkdir()
    (worker / "control.sock").touch()
    secret = "stdin-only-test-secret"
    captured = {}

    class Pipe:
        def write(self, value):
            captured["pipe"] = value

        def close(self):
            pass

    class Child:
        pid = 123
        stdin = Pipe()

    def spawn(command, **kwargs):
        captured["command"], captured["env"] = command, kwargs["env"]
        assert kwargs["start_new_session"]
        return Child()

    monkeypatch.setattr(controller.subprocess, "Popen", spawn)
    monkeypatch.setattr(controller.resource, "setrlimit", lambda *_: None)
    monkeypatch.setattr(controller.os, "umask", lambda *_: None)
    monkeypatch.setattr(sys, "stdin", io.StringIO(secret + "\n"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "controller",
            "--worker-run",
            str(worker),
            "--practice",
            str(tmp_path),
            "--prompt",
            str(tmp_path / "prompt"),
            "--max-api-cost-usd",
            "1",
            "--detach",
            "--api-key-stdin",
        ],
    )
    controller.main()
    assert captured["pipe"] == secret + "\n"
    assert secret not in str(captured["command"]) + str(captured["env"])
