"""Real GPU + isolated kernel + mocked Responses transport, including crash recovery.

This deliberately uses tiny inference requests. It is an infrastructure test,
not a scientific replication or accuracy evaluation. No API credit is consumed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import httpx
from openai import OpenAI, RateLimitError

from . import Run, SocketBackend, run_editor
from .api import ResponsesEditor, checkpoint_hash
from ._storage import atomic_json


def response(text, ident):
    return {
        "id": f"resp_smoke_{ident}",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-6-astra",
        "output": [
            {
                "type": "reasoning",
                "id": f"rs_{ident}",
                "summary": [],
                "encrypted_content": "synthetic-reasoning",
            },
            {
                "type": "message",
                "id": f"msg_{ident}",
                "role": "assistant",
                "status": "completed",
                "phase": "final_answer",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            },
        ],
        "usage": {"input_tokens": 100, "output_tokens": 100, "total_tokens": 200},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-run", type=Path, required=True)
    args = parser.parse_args()
    root = args.worker_run.resolve()
    backend = SocketBackend(root / "control.sock")
    first = backend.ping()
    probe = """import os
import torch
assert not os.environ.get('OPENAI_API_KEY')
assert not torch.cuda.is_available()
assert not torch.is_grad_enabled()
assert not os.path.exists('/home')
counter = 41
name = 'model.language_model.layers.15.mlp.down_proj.weight'
weight = load_original(name)
weight[0, 0] += 0.01
save_edit(name, weight)
print('isolation and edit passed', len(NAMES), edited())
"""
    teacher = {
        "type": "teacher_forced",
        "model": "original",
        "texts": ["The answer is 2."],
        "return": {
            "token_logprobs": True,
            "topk": 3,
            "hidden_states": [0, 16, 24],
            "mlp_act": [15],
        },
    }
    edited = {**teacher, "model": "edited"}
    generate = {
        "type": "generate",
        "model": "both",
        "prompts": ["What is 1 + 1?"],
        "n": 1,
        "max_tokens": 16,
        "activations": {"layers": [0, 16, 24]},
    }

    def forward(request):
        return "```forward\n" + json.dumps(request) + "\n```"

    actions = (
        [
            "```python\n" + probe + "\n```",
            forward(teacher),
            "```python\nassert counter == 41\ncounter += 1\nprint(counter, edited())\n```",
            forward(edited),
            forward(generate),
        ]
        + [forward(edited)] * 7
        + ["Infrastructure smoke complete; no benchmark score claimed."]
    )
    issued, failed_once, wires = 0, False, []

    def handler(request):
        nonlocal issued, failed_once
        body = json.loads(request.content)
        wires.append({"path": request.url.path, "model": body.get("model")})
        if request.url.path.endswith("input_tokens"):
            return httpx.Response(
                200, json={"object": "response.input_tokens", "input_tokens": 100000}
            )
        if issued == 2 and not failed_once:
            failed_once = True
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": "credit_balance_exhausted",
                        "message": "Injected offline recovery test",
                        "type": "insufficient_quota",
                    }
                },
            )
        text = actions[issued]
        issued += 1
        return httpx.Response(200, json=response(text, issued))

    def client():
        return OpenAI(
            api_key="synthetic-offline-key",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    controller = root / "controller-smoke"
    prompt = "Infrastructure fixture: follow the scripted actions. No scientific score."
    with Run(controller, backend, set(), budget=10) as run:
        with (
            client() as wire,
            ResponsesEditor(controller / "api", max_cost_usd=100, client=wire) as llm,
        ):
            try:
                run_editor(llm, run, prompt)
            except RateLimitError:
                pass
            else:
                raise RuntimeError("Recovery fault was not injected")
            assert run.state["passes"] == 1 and run.state["python_runs"] == 1
            reserved_before = llm.spent_upper_usd
            atomic_json(
                root / "smoke-progress.json",
                {
                    "stage": "fault_injected",
                    "passes": 1,
                    "mock_reserved_usd": reserved_before,
                },
            )
    # Resume retains the worker/kernel, completed actions, and unknown API reservation.
    hashed = checkpoint_hash(controller / "api")
    with Run(controller, backend, set(), budget=10, resume=True) as run:
        with (
            client() as wire,
            ResponsesEditor(
                controller / "api",
                max_cost_usd=100,
                client=wire,
                resume_sha256=hashed,
                recovery="retry",
            ) as llm,
        ):
            assert llm.spent_upper_usd == reserved_before
            result = run_editor(
                llm,
                run,
                prompt,
                resume_messages=llm.pending_messages,
                resume_segment_turns=run.state["editor_turns"],
                trajectory_suffix="recovered",
            )
            assert result["passes"] == 10 and run.state["python_runs"] == 2
            report = {
                "mode": "real-gpu-mocked-api",
                "passed": True,
                "api_network_requests": 0,
                "real_api_cost_usd": 0,
                "mock_ledger_upper_usd": llm.spent_upper_usd,
                "ledger_before_recovery_usd": reserved_before,
                "passes": run.state["passes"],
                "python_runs": run.state["python_runs"],
                "worker_identity": first,
                "submission": result["submitted"],
                "wire_calls": len(wires),
            }
    receipts = [
        json.loads(p.read_text())["result"]
        for p in (root / "receipts").glob("forward_*/receipt.json")
    ]
    assert len(receipts) == 10 and all(p["ok"] for p in receipts)
    python_receipts = [
        json.loads(p.read_text())
        for p in sorted((root / "receipts").glob("python_*.json"))
    ]
    assert "isolation and edit passed" in python_receipts[0]["result"]["output"]
    assert "42" in python_receipts[1]["result"]["output"]
    assert all("Traceback" not in p["result"]["output"] for p in python_receipts)
    assert (
        report["submission"]["edit_manifest"]["tensors"][0]["changed_float32_entries"]
        == 1
    )
    checkpoint = Path(report["submission"]["checkpoint"]) / "model.safetensors"
    with checkpoint.open("rb") as stream:
        report["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    atomic_json(root / "smoke-result.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
