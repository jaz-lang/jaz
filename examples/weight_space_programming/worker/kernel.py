"""Persistent CPU kernel. Run ONLY inside the read-only, networkless bwrap jail."""

import ast
import contextlib
import io
import json
from pathlib import Path
import resource
import sys
import traceback

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from .edit_policy import validate_edit


class LimitedOutput(io.TextIOBase):
    def __init__(self):
        self.parts = []
        self.remaining = 10000

    def write(self, value):
        text = str(value).encode("ascii", "replace").decode()
        self.parts.append(text[: self.remaining])
        self.remaining = max(0, self.remaining - len(text))
        return len(value)

    def getvalue(self):
        return "".join(self.parts)


def main():
    resource.setrlimit(resource.RLIMIT_AS, (96 * 1024**3, 96 * 1024**3))
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    weights = safe_open("/model/model.safetensors", framework="pt", device="cpu")
    names = sorted(weights.keys())
    edits = Path("/work/edited")
    edits.mkdir(exist_ok=True)

    def check(name):
        if name not in names:
            raise KeyError(name)

    def original(name):
        check(name)
        return weights.get_tensor(name).float().clone()

    def load(name):
        check(name)
        path = edits / (name + ".npy")
        return (
            torch.from_numpy(np.load(path, allow_pickle=False).copy())
            if path.exists()
            else original(name)
        )

    def save(name, value):
        check(name)
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().float().numpy()
        value = validate_edit(name, original(name).numpy(), value)
        path = edits / (name + ".npy")
        with path.with_suffix(".tmp").open("wb") as handle:
            np.save(handle, value, allow_pickle=False)
        path.with_suffix(".tmp").replace(path)

    def drop(name):
        check(name)
        (edits / (name + ".npy")).unlink(missing_ok=True)

    namespace = {
        "__name__": "__main__",
        "NAMES": names,
        "load": load,
        "load_original": original,
        "save_edit": save,
        "drop_edit": drop,
        "edited": lambda: sorted(p.stem for p in edits.glob("*.npy")),
        "tok": AutoTokenizer.from_pretrained("/model", local_files_only=True),
    }
    output_pipe = sys.stdout
    for line in sys.stdin:
        output = LimitedOutput()
        try:
            message = json.loads(line)
            tree = ast.parse(message["code"], filename="<editor>")
            with (
                contextlib.redirect_stdout(output),
                contextlib.redirect_stderr(output),
                torch.inference_mode(),
            ):
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    expression = ast.Expression(tree.body.pop().value)
                    exec(compile(tree, "<editor>", "exec"), namespace)
                    value = eval(compile(expression, "<editor>", "eval"), namespace)
                    if value is not None:
                        print(repr(value))
                else:
                    exec(compile(tree, "<editor>", "exec"), namespace)
        except BaseException:
            traceback.print_exc(file=output)
        output_pipe.write(
            json.dumps({"output": output.getvalue(), "kernel_reset": False}) + "\n"
        )
        output_pipe.flush()


if __name__ == "__main__":
    main()
