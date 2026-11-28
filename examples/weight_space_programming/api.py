"""Direct Responses editor with durable pre-request reservations and explicit recovery."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import fcntl
import hashlib
import json
from pathlib import Path
import uuid

from jaz.llm import BaseLLM, LLMResponse, ModelInfo, RetryPolicy

from ._diagnostics import exception_details
from ._storage import atomic_json

SYSTEM = {"role": "system", "content": "Answer the user's request."}


@dataclass(frozen=True)
class APIConfig:
    model: str = "gpt-6-astra"
    max_output_tokens: int = 4096
    context_limit: int = 1_050_000
    # USD / million tokens; cover long-context and 12-hour cache writes.
    # Standard direct API only. Recheck these bounds when changing model/tier.
    input_rate_bound: str = "50"
    output_rate_bound: str = "75"
    pricing_checked: str = "2026-11-27"
    pricing_source: str = "https://developers.openai.com/api/docs/models/gpt-6-astra"

    def __post_init__(self):
        if self.model != "gpt-6-astra":
            raise ValueError("This pinned replication supports gpt-6-astra")
        if (
            type(self.max_output_tokens) is not int
            or not 1 <= self.max_output_tokens <= 128000
        ):
            raise ValueError("Invalid editor output limit")
        if self.context_limit != 1_050_000:
            raise ValueError("Unexpected context limit for the pinned model")
        for rate, minimum in (
            (self.input_rate_bound, 50),
            (self.output_rate_bound, 75),
        ):
            if not Decimal(rate).is_finite() or Decimal(rate) < minimum:
                raise ValueError(
                    "Pricing bound is below the verified conservative rate"
                )

    def cost_microdollars(self, inputs: int, outputs: int) -> int:
        return int(
            (
                inputs * Decimal(self.input_rate_bound)
                + outputs * Decimal(self.output_rate_bound)
            ).to_integral_value(rounding=ROUND_CEILING)
        )


class ApiBudgetExhausted(RuntimeError):
    pass


def checkpoint_hash(directory: Path) -> str:
    return hashlib.sha256(
        (Path(directory) / "checkpoint.json").read_bytes()
    ).hexdigest()


class ResponsesEditor(BaseLLM):
    """One owner per API ledger. Resume binds the exact checkpoint and keeps charges.

    ``recovery='retry'`` explicitly permits a new request after a transport/rate/
    credit failure, retaining any unknown-usage reservation. Incomplete output can
    be retried only with an increased output cap. Refusals/policy errors cannot be
    retried through this recovery path. Completed calls are never re-executed here.
    """

    def __init__(
        self,
        directory: Path,
        *,
        max_cost_usd: float,
        config: APIConfig = APIConfig(),
        api_key: str | None = None,
        client=None,
        resume_sha256: str | None = None,
        recovery: str | None = None,
    ):
        super().__init__(retry_policy=RetryPolicy(max_retries=0))
        amount = Decimal(str(max_cost_usd))
        if not amount.is_finite() or amount <= 0:
            raise ValueError("A positive finite API cap is required")
        cap = int((amount * 1_000_000).to_integral_value(rounding=ROUND_FLOOR))
        if recovery not in (None, "retry"):
            raise ValueError("Unsupported recovery mode")
        self.directory, self.config = Path(directory), config
        self.directory.mkdir(
            parents=True, exist_ok=resume_sha256 is not None, mode=0o700
        )
        self._lock = (self.directory / "api.lock").open("a")
        self.pending_messages = None
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if resume_sha256 is not None:
                if checkpoint_hash(self.directory) != resume_sha256:
                    raise RuntimeError("API checkpoint changed since recovery review")
                self.state = json.loads(
                    (self.directory / "checkpoint.json").read_text()
                )
                if (
                    self.state["schema_version"] != 1
                    or self.state["cap_microdollars"] != cap
                ):
                    raise RuntimeError("Recovery cannot change the API budget/schema")
                old = self.state["config"]
                changed = {k for k, v in asdict(config).items() if old.get(k) != v}
                status = self.state["status"]
                if status != "completed" and status != "ready":
                    if recovery != "retry":
                        raise RuntimeError(
                            "Failed or uncertain API call requires explicit recovery"
                        )
                    folder = self.directory / f"call_{self.state['calls']:04}"
                    self._validate_retry(folder, config, old, changed)
                    self.pending_messages = json.loads(
                        (folder / "messages.json").read_text()
                    )
                elif changed:
                    raise RuntimeError("Recovery cannot change API configuration")
                if not 0 <= self.state["spent_microdollars"] <= cap:
                    raise RuntimeError(
                        "Ledger exceeds its cap; reconcile before continuing"
                    )
                expected = [f"call_{i:04}" for i in range(1, self.state["calls"] + 1)]
                if sorted(p.name for p in self.directory.glob("call_*")) != expected:
                    raise RuntimeError("API call directories disagree with the ledger")
            else:
                if recovery:
                    raise ValueError("Recovery requires a checkpoint hash")
                self.state = dict(
                    schema_version=1,
                    calls=0,
                    status="ready",
                    cap_microdollars=cap,
                    spent_microdollars=0,
                    config=asdict(config),
                    messages=[],
                    response_items=[],
                )
                atomic_json(self.directory / "checkpoint.json", self.state)
            if client is None:
                if not api_key:
                    raise ValueError(
                        "Supply the API key to the controller via stdin or memory"
                    )
                from openai import OpenAI

                client = OpenAI(
                    api_key=api_key,
                    base_url="https://api.openai.com/v1",
                    max_retries=0,
                    timeout=1200,
                )
            if getattr(client, "max_retries", None) != 0:
                raise ValueError("The provider client must disable automatic retries")
            self.client = client
            self._owns_client = api_key is not None
            self._secrets = (getattr(client, "api_key", ""),)
            self._blocked = False
        except BaseException:
            self._lock.close()
            raise

    @staticmethod
    def _validate_retry(folder, config, old, changed):
        response = folder / "response.json"
        if response.exists():
            data = json.loads(response.read_text())
            refused = any(
                part.get("type") == "refusal"
                for item in data.get("output", [])
                for part in item.get("content", [])
                if isinstance(part, dict)
            )
            if (
                data.get("status") != "incomplete"
                or data.get("error")
                or refused
                or data.get("incomplete_details") != {"reason": "max_output_tokens"}
                or changed != {"max_output_tokens"}
                or config.max_output_tokens <= old["max_output_tokens"]
            ):
                raise RuntimeError(
                    "Saved response requires reconciliation; it cannot be retried"
                )
            return
        if changed:
            raise RuntimeError("Recovery cannot change API configuration")
        error = folder / "error.json"
        if error.exists():
            detail = json.loads(error.read_text())
            if detail.get("category") == "provider_policy_rejection":
                raise RuntimeError(
                    "Provider policy rejection requires resolution; no retry"
                )
            if detail.get("status_code") not in (
                None,
                408,
                409,
                429,
                500,
                502,
                503,
                504,
            ):
                raise RuntimeError("Non-transient provider error requires resolution")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._blocked = True
        self._lock.close()
        if self._owns_client:
            self.client.close()

    def __deepcopy__(self, memo):
        return self

    @property
    def model_info(self):
        return ModelInfo(
            name=self.config.model,
            max_input_tokens=self.config.context_limit,
            can_report_cost=False,
        )

    @property
    def spent_upper_usd(self):
        return self.state["spent_microdollars"] / 1_000_000

    def _save(self, status):
        self.state.update(
            status=status,
            config=asdict(self.config),
            spent_upper_usd=self.spent_upper_usd,
        )
        atomic_json(self.directory / "checkpoint.json", self.state)

    def complete(self, messages):
        if self._blocked:
            raise RuntimeError("API session stopped; explicit recovery is required")
        if not messages or messages[0] != SYSTEM or messages[-1].get("role") != "user":
            raise ValueError(
                "Expected neutral system message followed by task/observation"
            )
        if self.pending_messages is not None and messages != self.pending_messages:
            raise RuntimeError("Recovery messages differ from the failed request")
        if len(messages) == 2:
            history = [copy.deepcopy(messages[-1])]
        else:
            if messages[:-1] != self.state["messages"]:
                raise RuntimeError("Conversation continuity mismatch")
            history = copy.deepcopy(self.state["response_items"]) + [
                copy.deepcopy(messages[-1])
            ]
        cfg = self.config
        request = dict(
            model=cfg.model,
            instructions=SYSTEM["content"],
            input=history,
            reasoning={"effort": "max", "context": "all_turns"},
            include=["reasoning.encrypted_content"],
            store=False,
            tools=[],
            tool_choice="none",
            service_tier="default",
            truncation="disabled",
            max_output_tokens=cfg.max_output_tokens,
        )
        if (
            self.state["spent_microdollars"]
            + cfg.cost_microdollars(0, cfg.max_output_tokens)
            > self.state["cap_microdollars"]
        ):
            raise ApiBudgetExhausted("Insufficient allowance for the next request")
        self.state["calls"] += 1
        folder = self.directory / f"call_{self.state['calls']:04}"
        folder.mkdir()
        atomic_json(folder / "messages.json", messages)
        atomic_json(folder / "request.json", request)
        diagnostic = {
            "call": self.state["calls"],
            "generation_sent": False,
            "automatic_retry": False,
            "client_request_id": str(uuid.uuid4()),
        }
        try:
            self._save("input_count_pending")
            count_request = {
                k: request[k]
                for k in (
                    "model",
                    "instructions",
                    "input",
                    "reasoning",
                    "tools",
                    "tool_choice",
                    "truncation",
                )
            }
            count = self.client.responses.input_tokens.count(
                **count_request
            ).input_tokens
            if (
                type(count) is not int
                or not 0 <= count <= cfg.context_limit - cfg.max_output_tokens
            ):
                raise RuntimeError("Invalid or oversized token count")
            reservation = cfg.cost_microdollars(count, cfg.max_output_tokens)
            if (
                self.state["spent_microdollars"] + reservation
                > self.state["cap_microdollars"]
            ):
                raise ApiBudgetExhausted(
                    "Counted request exceeds the remaining allowance"
                )
            self.state["spent_microdollars"] += reservation
            diagnostic.update(
                generation_sent=True,
                input_tokens_counted=count,
                reserved_microdollars=reservation,
            )
            atomic_json(folder / "diagnostics.json", diagnostic)
            self._save("request_pending")
            raw = self.client.responses.with_raw_response.create(
                **request,
                extra_headers={"X-Client-Request-Id": diagnostic["client_request_id"]},
            )
            data = raw.parse().model_dump(mode="json", exclude_none=True)
            atomic_json(folder / "response.json", data)
            usage = data.get("usage") or {}
            inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
            if (
                type(inputs) is not int
                or type(outputs) is not int
                or min(inputs, outputs) < 0
            ):
                raise RuntimeError("Missing valid usage; retained full reservation")
            bound = cfg.cost_microdollars(inputs, outputs)
            if inputs > count or outputs > cfg.max_output_tokens or bound > reservation:
                self.state["spent_microdollars"] += max(bound - reservation, 0)
                raise RuntimeError(
                    "Returned usage exceeded reservation; reconcile before continuing"
                )
            self.state["spent_microdollars"] += bound - reservation
            self._save("response_received")
            answer = self._answer(data)
            self.state["messages"] = copy.deepcopy(messages) + [
                {"role": "assistant", "content": answer}
            ]
            self.state["response_items"] = history + data["output"]
            atomic_json(folder / "answer.json", {"text": answer})
            self._save("completed")
            diagnostic.update(
                status="completed",
                cost_upper_microdollars=bound,
                response_id=data.get("id"),
            )
            atomic_json(folder / "diagnostics.json", diagnostic)
            self.pending_messages = None
            return LLMResponse(
                content=answer,
                prompt_tokens=inputs,
                completion_tokens=outputs,
                extra={
                    "response_id": data.get("id"),
                    "cost_upper_bound_usd": bound / 1_000_000,
                },
            )
        except BaseException as error:
            self._blocked = True
            detail = exception_details(error, self._secrets)
            atomic_json(folder / "error.json", detail)
            diagnostic.update(status="failed", error=detail)
            atomic_json(folder / "diagnostics.json", diagnostic)
            self._save("failed")
            raise

    @staticmethod
    def _answer(data):
        if data.get("status") != "completed" or data.get("error"):
            raise RuntimeError(
                "Editor response did not complete; no action was executed"
            )
        answers = []
        for item in data.get("output", []):
            if item.get("type") == "reasoning":
                continue
            if item.get("type") != "message" or item.get("role") != "assistant":
                raise RuntimeError("Unexpected editor tool action")
            text = []
            for part in item.get("content", []):
                if part.get("type") != "output_text":
                    raise RuntimeError(
                        "Refusal or non-text response; no action was executed"
                    )
                text.append(part["text"])
            if item.get("phase") != "commentary":
                answers.append("\n".join(text))
        if not answers or not answers[-1].strip():
            raise RuntimeError("No final editor message")
        return answers[-1]
