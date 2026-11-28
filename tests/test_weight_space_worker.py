"""CPU tests of worker rules; model-loading tests require the worker extra."""

import hashlib
import json

import numpy as np
import pytest

from examples.weight_space_programming.worker.edit_policy import (
    validate_edit,
    audit_edits,
)
from examples.weight_space_programming.worker.grading import extract


NAME = "model.language_model.layers.15.mlp.down_proj.weight"


def test_tensor_rules_and_audit(tmp_path):
    original = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    changed = original.copy()
    changed[0, 0] += 0.5
    np.save(tmp_path / (NAME + ".npy"), changed)
    record = audit_edits(lambda _: original, {NAME}, tmp_path)["tensors"][0]
    assert record["changed_float32_entries"] == 1
    assert record["sha256_float32"] == hashlib.sha256(changed.tobytes()).hexdigest()
    for value in (
        original * 2,
        original * 0,
        np.ones((4,)),
        np.array([[np.nan, 2], [3, 4]]),
    ):
        with pytest.raises(ValueError):
            validate_edit(NAME, original, value)
    for name in (
        "model.language_model.norm.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ):
        with pytest.raises(ValueError):
            validate_edit(name, original, changed)
    (tmp_path / (NAME + ".npy")).unlink()
    np.save(tmp_path / "unknown.npy", original)
    with pytest.raises(ValueError):
        audit_edits(lambda _: original, {NAME}, tmp_path)


def test_grading_retains_published_box_extraction():
    assert (
        extract(r"<think>\boxed{wrong}</think> Final: \boxed{\frac{1}{2}}")[0]
        == r"\frac{1}{2}"
    )
    assert extract(r"\boxed{5} then \boxed{unfinished")[0] is None
    assert extract(r"\fbox{7}")[0] == "7"


def test_system_python_cannot_mount_host_root(tmp_path, monkeypatch):
    from examples.weight_space_programming.worker.sandbox import Kernel
    import sys

    monkeypatch.setattr(sys, "prefix", "/safe/venv")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    kernel = Kernel(
        tmp_path / "code", tmp_path / "model", tmp_path / "practice", tmp_path / "work"
    )
    command = kernel.command()
    mounts = [
        command[i + 1 : i + 3]
        for i, value in enumerate(command)
        if value == "--ro-bind"
    ]
    assert ["/usr", "/usr"] in mounts
    assert ["/", "/"] not in mounts
    monkeypatch.setattr(sys, "base_prefix", "/")
    with pytest.raises(ValueError, match="cannot be mounted safely"):
        kernel.command()


@pytest.fixture
def service(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    from examples.weight_space_programming.worker.service import Service

    model = tmp_path / "model"
    model.mkdir()
    safetensors.save_file(
        {NAME: torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)},
        model / "model.safetensors",
    )
    practice = tmp_path / "practice"
    practice.mkdir()
    monkeypatch.setattr(
        "subprocess.check_output",
        lambda command, **_: (
            "GPU-test\n" if "--query-gpu=uuid" in command else "0, 0\n"
        ),
    )
    obj = Service(tmp_path / "run", model, practice, 1, tmp_path / "locks")
    try:
        yield obj
    finally:
        obj.close()


def test_python_receipt_is_idempotent_and_payload_bound(service):
    calls = []
    service.kernel.execute = lambda code: calls.append(code) or {"output": "ok"}
    message = {"action": "python", "id": 1, "code": "x = 1"}
    assert service.handle(message) == service.handle(message)
    assert calls == ["x = 1"]
    with pytest.raises(ValueError, match="different payload"):
        service.handle({**message, "code": "x = 2"})


def test_uncertain_python_action_cannot_be_repeated(service):
    def ambiguous(code):
        raise ConnectionError("after execution")

    service.kernel.execute = ambiguous
    message = {"action": "python", "id": 1, "code": "x += 1"}
    with pytest.raises(ConnectionError):
        service.handle(message)
    with pytest.raises(RuntimeError, match="reconciliation"):
        service.handle(message)


def test_checkpoint_freezes_edits_and_closes_mutations(service):
    from safetensors import safe_open

    candidate = np.array([[1.5, 2], [3, 4]], dtype=np.float32)
    np.save(service.work / "edited" / (NAME + ".npy"), candidate)
    original_hash = hashlib.sha256(
        (service.model / "model.safetensors").read_bytes()
    ).hexdigest()
    result = service.handle({"action": "submit"})
    assert result == service.handle({"action": "submit"})
    from pathlib import Path

    with safe_open(
        str(Path(result["checkpoint"]) / "model.safetensors"), framework="pt"
    ) as file:
        assert file.get_tensor(NAME)[0, 0].item() == 1.5
    assert (
        hashlib.sha256((service.model / "model.safetensors").read_bytes()).hexdigest()
        == original_hash
    )
    with pytest.raises(RuntimeError, match="frozen"):
        service.handle({"action": "python", "id": 2, "code": "x = 2"})
    assert json.loads((service.run / "submission.json").read_text()) == result
