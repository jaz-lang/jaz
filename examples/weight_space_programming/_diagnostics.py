"""Offline request summaries and credential-safe API diagnostics.

These functions observe payloads; they never rewrite, probe, or retry them.
Opaque reasoning is represented by length/hash, not decoded or printed.
"""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import re

BOUNDARY_MARKERS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
SENSITIVE_FIELDS = {
    "authorization",
    "proxy-authorization",
    "api_key",
    "openai_api_key",
    "access_token",
    "refresh_token",
    "client_secret",
    "cookie",
    "set-cookie",
}
SAFE_HEADERS = {
    "x-request-id",
    "x-client-request-id",
    "openai-processing-ms",
    "openai-version",
    "date",
    "content-type",
    "retry-after",
    "cf-ray",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def encoded(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def redact(value, secrets=()):
    if isinstance(value, dict):
        return {
            k: (
                "[REDACTED]"
                if k.lower().replace("-", "_")
                in {x.replace("-", "_") for x in SENSITIVE_FIELDS}
                else {"omitted": True, "chars": len(str(v)), "sha256": digest(v)}
                if k == "encrypted_content"
                else redact(v, secrets)
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v, secrets) for v in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"(?i)\bBearer\s+[^\s,;\"\']+", "Bearer [REDACTED]", value)
        return re.sub(r"\bsk-[A-Za-z0-9_-]{12,}", "[REDACTED]", value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return redact(str(value), secrets)


def safe_headers(headers, secrets=()):
    return {
        k.lower(): redact(v, secrets)
        for k, v in headers.items()
        if k.lower() in SAFE_HEADERS or k.lower().startswith("x-ratelimit-")
    }


def visible_text(item):
    content = item.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def describe_request(request, previous=None):
    items = request.get("input", [])
    if not isinstance(items, list):
        items = [{"role": "user", "content": items}]
    summaries = []
    for index, item in enumerate(items):
        text = visible_text(item)
        summary = {
            "index": index,
            "type": item.get("type", "message"),
            "role": item.get("role"),
            "sha256": digest(item),
            "bytes": len(encoded(item)),
            "visible_chars": len(text),
            "boundary_markers": {
                s: text.count(s) for s in BOUNDARY_MARKERS if s in text
            },
        }
        if "encrypted_content" in item:
            summary["encrypted_chars"] = len(item["encrypted_content"] or "")
        summaries.append(summary)
    settings = {k: v for k, v in request.items() if k != "input"}
    result = {
        "sha256": digest(request),
        "canonical_json_bytes": len(encoded(request)),
        "settings": settings,
        "items": summaries,
        "item_types": dict(Counter(x["type"] for x in summaries)),
        "boundary_markers": {
            s: sum(x["boundary_markers"].get(s, 0) for x in summaries)
            for s in BOUNDARY_MARKERS
        },
    }
    if previous is not None:
        previous_items = previous.get("input", [])
        common = 0
        for a, b in zip(previous_items, items):
            if a != b:
                break
            common += 1
        result["previous_request_comparison"] = {
            "previous_sha256": digest(previous),
            "common_prefix_items": common,
            "previous_input_preserved": common == len(previous_items),
            "appended_items": len(items) - common,
            "settings_unchanged": settings
            == {k: v for k, v in previous.items() if k != "input"},
        }
    return result


def exception_details(error, secrets=()):
    response = getattr(error, "response", None)
    body = getattr(error, "body", None)
    headers = {}
    wire = None
    if response is not None:
        headers = safe_headers(response.headers, secrets)
        try:
            body = response.json()
        except (ValueError, UnicodeDecodeError):
            body = response.text
        try:
            request = response.request
            wire = {
                "method": request.method,
                "host": request.url.host,
                "path": request.url.path,
                "body_bytes": len(request.content),
                "body_sha256": hashlib.sha256(request.content).hexdigest(),
            }
        except (AttributeError, RuntimeError):
            pass
    body = redact(body, secrets)
    detail = body.get("error", body) if isinstance(body, dict) else {}
    detail = detail if isinstance(detail, dict) else {}
    message = str(detail.get("message") or redact(str(error), secrets))
    code = detail.get("code")
    policy = code in {
        "content_policy_violation",
        "misalignment_policy_violation",
        "bio_policy",
        "cyber_policy",
    } or ("flagged" in message.lower() and "policy" in message.lower())
    body_json = json.dumps(body, ensure_ascii=False)
    return {
        "exception": type(error).__name__,
        "status_code": getattr(error, "status_code", None),
        "request_id": getattr(error, "request_id", None) or headers.get("x-request-id"),
        "code": code,
        "type": detail.get("type"),
        "param": detail.get("param"),
        "message": message[:16000],
        "category": "provider_policy_rejection" if policy else "api_or_client_error",
        "response_headers": headers,
        "response_body": body
        if len(body_json) <= 65536
        else {"truncated_json": body_json[:65536]},
        "wire_request": wire,
        "automatic_retry": False,
    }
