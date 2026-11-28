"""Tensor edit validation, separate from the editor's mutable Python kernel."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import numpy as np

FORBIDDEN = {
    "model.language_model.norm.weight",
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
}


def validate_edit(name: str, original: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    if (
        name in FORBIDDEN
        or name.endswith(".embed_tokens.weight")
        or name.endswith(".lm_head.weight")
    ):
        raise ValueError("The final norm and embedding/output layer are fixed")
    if not re.fullmatch(r"[A-Za-z0-9_.]+", name):
        raise ValueError("Invalid tensor name")
    value = np.asarray(candidate, dtype=np.float32)
    base = np.asarray(original, dtype=np.float32)
    if value.shape != base.shape:
        raise ValueError(f"Shape must stay {base.shape}, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("Edits must contain only finite values")
    if np.array_equal(value, base):
        return value.copy()
    x, y = base.ravel().astype(np.float64), value.ravel().astype(np.float64)
    norm = np.dot(x, x)
    if norm:
        scale = float(np.dot(x, y) / norm)
        if np.allclose(y, scale * x, rtol=1e-6, atol=1e-8):
            raise ValueError("Whole-tensor scalar rescaling is forbidden")
    return value.copy()


def audit_edits(base_loader, names: set[str], edit_dir: Path) -> dict:
    """Revalidate every file before GPU inference; do not trust save_edit alone."""
    entries = []
    for path in sorted(edit_dir.glob("*.npy")):
        name = path.name[:-4]
        if name not in names or path.is_symlink():
            raise ValueError(f"Unrecognized or linked edit file: {path.name}")
        candidate = np.load(path, allow_pickle=False)
        base = base_loader(name)
        value = validate_edit(name, base, candidate)
        entries.append(
            {
                "name": name,
                "shape": list(value.shape),
                "changed_float32_entries": int(np.count_nonzero(value != base)),
                "sha256_float32": hashlib.sha256(value.tobytes()).hexdigest(),
            }
        )
    return {"tensors": entries}
