"""Explicit, strict loading: preserve the paper's public tensor names on disk."""

from pathlib import Path
import os
import shutil
import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
from .edit_policy import audit_edits


def load_base(model, name):
    with safe_open(str(Path(model) / "model.safetensors"), framework="pt") as source:
        return source.get_tensor(name).float().numpy()


def audit(model, edits):
    with safe_open(str(Path(model) / "model.safetensors"), framework="pt") as source:
        return audit_edits(
            lambda name: source.get_tensor(name).float().numpy(),
            set(source.keys()),
            Path(edits),
        )


def checkpoint(model, edits, destination):
    """Build an immutable BF16 snapshot outside the editor's /work mount."""
    import torch

    model, edits, destination = map(Path, (model, edits, destination))
    manifest = audit(model, edits)
    destination.mkdir(parents=True, exist_ok=False)
    for file in model.iterdir():
        if file.suffix != ".safetensors":
            shutil.copy2(file, destination / file.name)
    with safe_open(str(model / "model.safetensors"), framework="pt") as source:
        state = {}
        for name in source.keys():
            value = source.get_tensor(name)
            candidate = edits / (name + ".npy")
            state[name] = (
                torch.from_numpy(np.load(candidate, allow_pickle=False)).to(value.dtype)
                if candidate.exists()
                else value
            )
        save_file(state, destination / "model.safetensors", metadata={"format": "pt"})
    for path in destination.iterdir():
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
    descriptor = os.open(destination, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return manifest


def torch_model(path, attention=False):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    cfg._attn_implementation = "eager" if attention else "sdpa"
    # Allocate nonpersistent rotary buffers normally, then strictly replace every
    # parameter from the checkpoint; meta initialization leaves these buffers empty.
    with torch.device("cpu"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    with safe_open(str(Path(path) / "model.safetensors"), framework="pt") as source:
        state = {
            name.replace("model.language_model.", "model.", 1): source.get_tensor(name)
            for name in source.keys()
        }
    if "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    model.tie_weights()
    model.eval().to("cuda")
    return model
