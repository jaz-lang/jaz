"""Validate published request limits before a forward pass is dispatched."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

FULL_ATTENTION_LAYERS = (3, 7, 11, 15, 19, 23)


class ProtocolError(ValueError):
    pass


def integer(value: Any, label: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ProtocolError(f"{label} must be an integer in [{low}, {high}]")
    return value


def keys(value: dict, allowed: set[str], label: str) -> None:
    if extra := set(value) - allowed:
        raise ProtocolError(f"Unsupported {label} fields: {sorted(extra)}")


def layers(value: Any, label: str, allowed: Iterable[int]) -> list[int]:
    valid = set(allowed)
    if not isinstance(value, list) or any(
        type(v) is not int or v not in valid for v in value
    ):
        raise ProtocolError(f"Invalid {label}")
    if len(value) != len(set(value)):
        raise ProtocolError(f"Duplicate {label}")
    return value


@dataclass(frozen=True)
class RequestInfo:
    kind: str
    items: int
    total_generations: int = 0
    token_lengths: tuple[int, ...] = ()


def validate_request(
    request: dict,
    practice_ids: set[str],
    *,
    token_lengths: Callable[[dict], list[int]] | None = None,
) -> RequestInfo:
    if not isinstance(request, dict):
        raise ProtocolError("A forward request must be a JSON object")
    kind, model = request.get("type"), request.get("model")
    if kind == "generate":
        keys(
            request,
            {"type", "model", "problems", "prompts", "n", "max_tokens", "activations"},
            "generation",
        )
        if model not in ("original", "edited", "both"):
            raise ProtocolError("Invalid generation model")
        problems, prompts = request.get("problems", []), request.get("prompts", [])
        if not isinstance(problems, list) or any(
            not isinstance(p, str) or p not in practice_ids for p in problems
        ):
            raise ProtocolError(
                "Unknown practice id; evaluation examples are unavailable"
            )
        if not isinstance(prompts, list) or any(
            not isinstance(p, str) or not p.strip() for p in prompts
        ):
            raise ProtocolError("Custom prompts must be nonempty strings")
        n = integer(request.get("n", 1), "n", 1, 512)
        count = len(problems) + len(prompts)
        total = count * n * (2 if model == "both" else 1)
        if not 1 <= total <= 512:
            raise ProtocolError(
                "A pass allows 512 total generations, or 256 per model for both"
            )
        integer(request.get("max_tokens", 32768), "max_tokens", 1, 32768)
        acts = request.get("activations", {})
        if not isinstance(acts, dict):
            raise ProtocolError("activations must be an object")
        keys(acts, {"layers", "mlp"}, "activations")
        layers(acts.get("layers", []), "residual layers", range(25))
        if type(acts.get("mlp", False)) is not bool:
            raise ProtocolError("mlp must be boolean")
        return RequestInfo(kind, count, total)
    if kind != "teacher_forced":
        raise ProtocolError("type must be generate or teacher_forced")
    keys(
        request,
        {"type", "model", "texts", "chats", "enable_thinking", "return"},
        "teacher-forced",
    )
    if model not in ("original", "edited"):
        raise ProtocolError("Teacher-forced requests use original or edited, not both")
    if ("texts" in request) == ("chats" in request):
        raise ProtocolError("Supply exactly one of texts or chats")
    if type(request.get("enable_thinking", False)) is not bool:
        raise ProtocolError("enable_thinking must be boolean")
    items = request.get("texts", request.get("chats"))
    if not isinstance(items, list) or not 1 <= len(items) <= 1024:
        raise ProtocolError("A teacher-forced pass allows 1 to 1024 texts")
    if "texts" in request:
        if any(not isinstance(x, str) or not x for x in items):
            raise ProtocolError("texts must contain nonempty strings")
    else:
        for chat in items:
            if not isinstance(chat, list) or not chat:
                raise ProtocolError("Each chat must be a nonempty message list")
            for message in chat:
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in ("system", "user", "assistant")
                    or not isinstance(message.get("content"), str)
                ):
                    raise ProtocolError("Invalid chat message")
                keys(message, {"role", "content"}, "chat message")
    outputs = request.get("return", {})
    if not isinstance(outputs, dict):
        raise ProtocolError("return must be an object")
    keys(
        outputs,
        {"token_logprobs", "topk", "hidden_states", "mlp_act", "attn_layers"},
        "return",
    )
    if type(outputs.get("token_logprobs", False)) is not bool:
        raise ProtocolError("token_logprobs must be boolean")
    integer(outputs.get("topk", 0), "topk", 0, 50)
    layers(outputs.get("hidden_states", []), "hidden_states", range(25))
    layers(outputs.get("mlp_act", []), "mlp_act", range(24))
    attention = layers(
        outputs.get("attn_layers", []), "attn_layers", FULL_ATTENTION_LAYERS
    )
    if attention and len(items) > 2:
        raise ProtocolError("Attention probabilities allow at most two texts")
    lengths = ()
    if token_lengths is not None:
        lengths = tuple(token_lengths(request))
        if len(lengths) != len(items):
            raise ProtocolError("Tokenizer length count mismatch")
        for n in lengths:
            integer(n, "tokenized length", 1, 2048 if attention else 32768)
        if sum(lengths) > 524288:
            raise ProtocolError("Teacher-forced total exceeds 524288 tokens")
    return RequestInfo(kind, len(items), token_lengths=lengths)
