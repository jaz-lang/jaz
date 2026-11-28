"""Offline plumbing check: scripted responses and receipts, no neural inference."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from jaz.llm import MockLLM

from . import Run, run_editor


class DemoBackend:
    """Test double only. Never executes Python or loads/edits model weights."""

    def python(self, code, run_id):
        return {"output": "Synthetic kernel receipt; code was not executed."}

    def forward(self, request, request_id):
        return {"ok": True, "synthetic": True}

    def handoff(self):
        return {"notes": "Synthetic notebook", "edit_manifest": {"tensors": []}}

    def submit(self):
        return {"checkpoint": "synthetic://no-model", "synthetic": True}


def main():
    request = {"type": "generate", "model": "both", "problems": ["fixture"]}
    forward = "```forward\n" + json.dumps(request) + "\n```"
    replies = iter(
        [
            "```python\nprint('fixture')\n```",
            *([forward] * 10),
            "Offline check complete.",
        ]
    )
    with TemporaryDirectory(prefix="jaz-weight-space-demo-") as folder:
        with Run(
            Path(folder) / "controller", DemoBackend(), {"fixture"}, budget=10
        ) as run:
            result = run_editor(
                MockLLM(lambda _: next(replies)),
                run,
                "Exercise scripted fixture actions.",
            )
            print(
                json.dumps(
                    {
                        "mode": "mock-plumbing-only",
                        "model_inference": False,
                        "result": result,
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
