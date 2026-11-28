"""Launch or explicitly resume the packaged controller against its own worker."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

from . import Run, SocketBackend, run_editor
from ._storage import atomic_json
from .api import APIConfig, ResponsesEditor
from .recovery import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-run", type=Path, required=True)
    parser.add_argument("--practice", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--max-api-cost-usd", type=float, required=True)
    parser.add_argument("--passes", type=int, choices=(10, 25, 50), default=50)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument(
        "--calls-budget",
        type=int,
        default=600,
        help="Remaining editor calls, including all handoffs",
    )
    parser.add_argument("--api-key-stdin", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--resume-api-sha256")
    parser.add_argument("--resume-state-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    key = (
        sys.stdin.readline().strip()
        if args.api_key_stdin
        else os.environ.pop("OPENAI_API_KEY", "")
    )
    if not key:
        parser.error("Supply the credential through --api-key-stdin or OPENAI_API_KEY")
    if bool(args.resume_api_sha256) != bool(args.resume_state_sha256):
        parser.error("Resume requires both checkpoint hashes")
    root = args.worker_run.resolve()
    if not (root / "control.sock").exists():
        parser.error("Start a dedicated worker before its controller")
    if args.detach:
        command = [sys.executable, "-m", "jaz_weight_space.controller"] + [
            a for a in sys.argv[1:] if a != "--detach"
        ]
        if "--api-key-stdin" not in command:
            command.append("--api-key-stdin")
        env = {
            "PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with (root / "controller.log").open("a") as log:
            child = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                start_new_session=True,
            )
            child.stdin.write(key + "\n")
            child.stdin.close()
        print(json.dumps({"pid": child.pid, "worker_run": str(root)}))
        return
    backend = SocketBackend(root / "control.sock")
    ping = backend.ping()
    prompt = args.prompt.read_text()
    ids = {
        json.loads(line)["id"]
        for p in args.practice.glob("*.jsonl")
        if not p.name.startswith(".")
        for line in p.open()
    }
    controller = root / "controller"
    resume = args.resume_api_sha256 is not None
    identity = {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "service": json.loads((root / "service.json").read_text()),
    }
    if resume:
        if identity != json.loads((controller / "identity.json").read_text()):
            raise RuntimeError(
                "Prompt or worker identity changed; reconcile before recovery"
            )
        if file_hash(controller / "state.json") != args.resume_state_sha256:
            raise RuntimeError("Controller state changed since recovery review")
        old = json.loads((controller / "state.json").read_text())
        if old["python_runs"] and not ping.get("kernel_alive"):
            raise RuntimeError(
                "Persistent kernel is missing; reconstruction is required"
            )
    with Run(controller, backend, ids, budget=args.passes, resume=resume) as run:
        if resume and file_hash(run.path) != args.resume_state_sha256:
            raise RuntimeError("Controller state changed before the lease was acquired")
        if not resume:
            atomic_json(controller / "identity.json", identity)
        try:
            with ResponsesEditor(
                controller / "api",
                max_cost_usd=args.max_api_cost_usd,
                config=APIConfig(max_output_tokens=args.max_output_tokens),
                api_key=key,
                resume_sha256=args.resume_api_sha256,
                recovery="retry" if resume else None,
            ) as llm:
                if resume and llm.pending_messages is None:
                    raise RuntimeError(
                        "Completed response needs action reconciliation; refusing to replay it"
                    )
                atomic_json(
                    root / "controller-status.json",
                    {"status": "running", "pid": os.getpid()},
                )
                run_editor(
                    llm,
                    run,
                    prompt,
                    calls_budget=args.calls_budget,
                    resume_messages=llm.pending_messages,
                    resume_segment_turns=run.state["editor_turns"]
                    - 40 * run.state["handoffs"],
                    trajectory_suffix=f"resume_{llm.state['calls']}" if resume else "",
                )
                atomic_json(
                    root / "controller-status.json",
                    {"status": "completed", "spent_upper_usd": llm.spent_upper_usd},
                )
        except BaseException as error:
            atomic_json(
                root / "controller-status.json",
                {"status": "failed", "exception": type(error).__name__},
            )
            raise


if __name__ == "__main__":
    main()
