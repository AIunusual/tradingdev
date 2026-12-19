"""Bridge Google Gemini REST generateContent tool calls to real MCP sessions."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx
from tooling.context_budget import RequestSizes, text_size
from tooling.environment import (
    GEMINI_API_BASE_URL,
    EnvironmentCheckError,
    gemini_service_url,
    validate_gemini_api_key,
)

from tests.e2e.codex_harness import LIFECYCLE_TOOLS
from tests.e2e.llm_client import (
    ToolCall,
    _short_text,
    _tool_summary,
    compact_tool_result,
    tool_payload,
)
from tests.llm_plugin import (
    GEMINI_4_CARBON_REASONING_EFFORTS,
    GEMINI_4_REASONING_EFFORTS,
    GEMINI_25_PRO_REASONING_EFFORTS,
    GEMINI_31_PRO_REASONING_EFFORTS,
    GEMINI_38_FLASH_REASONING_EFFORTS,
    GEMINI_HELIUM_REASONING_EFFORTS,
    GEMINI_REASONING_EFFORTS,
    gemini_supports_temperature,
    is_gemini_25_model,
    normalize_gemini_model,
    validate_gemini_model_reasoning_effort,
    validate_gemini_reasoning_effort,
    validate_gemini_temperature,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tests.e2e.conversation import UserReply
    from tests.integration.mcp_harness import MCPClient

__all__ = [
    "GEMINI_4_CARBON_REASONING_EFFORTS",
    "GEMINI_4_REASONING_EFFORTS",
    "GEMINI_25_PRO_REASONING_EFFORTS",
    "GEMINI_31_PRO_REASONING_EFFORTS",
    "GEMINI_38_FLASH_REASONING_EFFORTS",
    "GEMINI_API_BASE_URL",
    "GEMINI_HELIUM_REASONING_EFFORTS",
    "GEMINI_REASONING_EFFORTS",
    "gemini_json_schema",
    "gemini_service_url",
    "gemini_supports_temperature",
    "gemini_thinking_config",
    "normalize_gemini_model",
    "run_gemini_model",
    "validate_gemini_model_reasoning_effort",
    "validate_gemini_reasoning_effort",
    "validate_gemini_temperature",
]

_GEMINI_25_BUDGETS = {
    "none": 0,
    "minimal": 512,
    "low": 1024,
    "medium": 8192,
    "high": 24576,
}
_MODEL_SAMPLING_SEED = 42
_MAX_RATE_LIMIT_RETRIES = 6
_RATE_LIMIT_BASE_DELAY_SECONDS = 5.0
_RATE_LIMIT_MAX_FALLBACK_SECONDS = 60.0
_RATE_LIMIT_CUSHION_SECONDS = 0.5
_CLIENT_CLEANUP_TIMEOUT_SECONDS = 5.0
_RETRY_DELAY_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\s*$", re.IGNORECASE)
_MESSAGE_RETRY_RE = re.compile(
    r"please retry in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", re.IGNORECASE
)
_ZERO_LIMIT_RE = re.compile(r"\blimit:\s*0(?![.\d])", re.IGNORECASE)
_LIMIT_ENTRY_RE = re.compile(r"\blimit:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_EXPLICIT_DAILY_QUOTA_RE = re.compile(
    r"(?<!\bnot\s)(?<!n't\s)(?:\b(?:per[\s_-]day|daily)\b|(?:perday|per_day)\b)"
    r"(?:\s+(?:free|tier|input|output|content|generate|request|requests|"
    r"token|tokens|quota|limit|limits)){0,4}"
    r"(?:\s+(?:is|was|are|were|has\s+been|have\s+been))?"
    r"\s+(?:exceeded|exhausted|reached)\b"
    r"|(?<!\bnot\s)(?<!n't\s)\b(?:exceeded|exhausted|reached)\s+(?:the\s+|your\s+)?"
    r"(?:(?:free|tier|input|output|requests?|tokens?)\s+){0,3}"
    r"(?:per[\s_-]day|daily)\s+(?:(?:free|tier|request|requests|token|tokens)\s+){0,2}"
    r"(?:quota|limit|limits)\b"
    r"|(?<!\bnot\s)(?<!n't\s)\b(?:exceeded|exhausted|reached)\s+(?:the\s+|your\s+)?"
    r"(?:requests?|tokens?)\s+per[\s_-]day\b",
    re.IGNORECASE,
)
_EXPLICIT_RETRYABLE_INTERVAL_RE = re.compile(
    r"(?<!\bnot\s)(?<!n't\s)\bper[\s_-](?:minute|second)\b"
    r"(?:\s+(?:free|tier|input|output|content|generate|request|requests|"
    r"token|tokens|quota|limit|limits)){0,4}"
    r"(?:\s+(?:is|was|are|were|has\s+been|have\s+been))?"
    r"\s+(?:exceeded|exhausted|reached)\b"
    r"|(?<!\bnot\s)(?<!n't\s)\b(?:exceeded|exhausted|reached)\s+(?:the\s+|your\s+)?"
    r"(?:(?:free|tier|input|output|requests?|tokens?)\s+){0,3}"
    r"per[\s_-](?:minute|second)\b",
    re.IGNORECASE,
)
_CLAUSE_METADATA_RE = re.compile(
    r"\b(?:model|region|location|description|project|zone|version|service|tier)"
    r"\s*:\s*[^\s,;]+",
    re.IGNORECASE,
)
_CLAUSE_ANCHOR_RE = re.compile(
    r"\b(?:for|metrics?|quota(?:[\s_-]?(?:id|metric))?s?\s*:|quota[\s_-](?:id|metric))",
    re.IGNORECASE,
)
_CLAUSE_LABEL_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])(?:quota(?:[\s_-]?(?:id|metric))?s?|metrics?)"
    r"(?:\s*:\s*|\s+)",
    re.IGNORECASE,
)
_CLAUSE_QUOTA_SPLIT_RE = re.compile(r"\s*(?:,|&)\s*|\s+(?:and|or)\s+", re.IGNORECASE)
_CLAUSE_QUOTA_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "exceeded",
        "exhausted",
        "for",
        "free",
        "in",
        "limit",
        "limits",
        "metric",
        "metrics",
        "of",
        "on",
        "or",
        "please",
        "quota",
        "quota_id",
        "quota_metric",
        "quotas",
        "reached",
        "retry",
        "the",
        "tier",
    }
)
_QUOTA_TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]+")
_STRIPPED_SCHEMA_KEYS = frozenset(
    {"$defs", "$schema", "discriminator", "propertyNames"}
)


def _progress(message: str) -> None:
    print(f"[gemini-llm] {message}", flush=True)


class _DropHttpDependencyLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        name = record.name
        return (
            name != "httpx"
            and name != "httpcore"
            and not name.startswith(("httpx.", "httpcore."))
        )


_HTTP_LOG_SUPPRESS_LOCK = threading.Lock()
_http_log_suppress_depth = 0
_http_log_filter: _DropHttpDependencyLogFilter | None = None
_saved_http_logger_disabled: dict[logging.Logger, bool] = {}
_saved_http_filter_targets: list[logging.Filterer] = []


def _restore_http_dependency_logs_locked() -> None:
    for logger, was_disabled in _saved_http_logger_disabled.items():
        logger.disabled = was_disabled
    _saved_http_logger_disabled.clear()
    if _http_log_filter is not None:
        for target in _saved_http_filter_targets:
            target.removeFilter(_http_log_filter)
    _saved_http_filter_targets.clear()


@contextmanager
def _suppress_http_dependency_logs() -> Iterator[None]:
    """Suppress raw httpx/httpcore logs (INFO/DEBUG) safely across concurrency."""
    global _http_log_suppress_depth, _http_log_filter
    with _HTTP_LOG_SUPPRESS_LOCK:
        if _http_log_suppress_depth == 0:
            log_filter = _DropHttpDependencyLogFilter()
            _http_log_filter = log_filter
            try:
                root_logger = logging.getLogger()
                for target in (root_logger, *root_logger.handlers):
                    target.addFilter(log_filter)
                    _saved_http_filter_targets.append(target)
                logger_names = ["httpx", "httpcore"]
                for name in list(logging.root.manager.loggerDict):
                    if name.startswith(("httpx.", "httpcore.")):
                        logger_names.append(name)
                for name in logger_names:
                    logger = logging.getLogger(name)
                    _saved_http_logger_disabled[logger] = logger.disabled
                    logger.disabled = True
            except Exception:
                _restore_http_dependency_logs_locked()
                _http_log_filter = None
                raise
        _http_log_suppress_depth += 1
    try:
        yield
    finally:
        with _HTTP_LOG_SUPPRESS_LOCK:
            _http_log_suppress_depth -= 1
            if _http_log_suppress_depth == 0:
                _restore_http_dependency_logs_locked()
                _http_log_filter = None


def _clause_named_quotas(scope: str) -> set[str]:
    normalized = _CLAUSE_METADATA_RE.sub(",", re.sub(r"[\"'()]+", " ", scope))
    anchor = _CLAUSE_ANCHOR_RE.search(normalized)
    if anchor is None:
        return set()
    tail = _CLAUSE_LABEL_RE.sub(",", normalized[anchor.start() :])
    named: set[str] = set()
    for chunk in _CLAUSE_QUOTA_SPLIT_RE.split(tail):
        cleaned = chunk.strip().strip(",:").lower()
        if not cleaned:
            continue
        words = cleaned.split()
        if all(word in _CLAUSE_QUOTA_STOPWORDS for word in words):
            continue
        named.update(word for word in words if word not in _CLAUSE_QUOTA_STOPWORDS)
    return named


def gemini_thinking_config(
    model_id: str, reasoning_effort: str | None
) -> dict[str, Any] | None:
    """Translate --llm-reasoning-effort into model-compatible thinkingConfig."""
    if reasoning_effort is None:
        return None
    normalized_model = normalize_gemini_model(model_id)
    validated = validate_gemini_model_reasoning_effort(
        normalized_model, reasoning_effort
    )
    if re.fullmatch(r"-?\d+", validated):
        budget = int(validated)
        return {"thinkingBudget": budget, "includeThoughts": budget != 0}
    if is_gemini_25_model(normalized_model):
        budget = _GEMINI_25_BUDGETS[validated]
        return {"thinkingBudget": budget, "includeThoughts": budget > 0}
    if validated == "none":
        return {"thinkingBudget": 0, "includeThoughts": False}
    return {"thinkingLevel": validated.upper(), "includeThoughts": True}


def _normalize_schema_object(cleaned: dict[str, Any]) -> dict[str, Any]:
    """Rewrite draft-2020-12 keywords that Gemini's tool compiler rejects."""
    if "const" in cleaned:
        const_value = cleaned.pop("const")
        cleaned.setdefault("enum", [const_value])
    if "oneOf" in cleaned:
        one_of = cleaned.pop("oneOf")
        if (
            "anyOf" in cleaned
            and isinstance(cleaned["anyOf"], list)
            and isinstance(one_of, list)
        ):
            cleaned["anyOf"] = [*cleaned["anyOf"], *one_of]
        else:
            cleaned["anyOf"] = one_of

    notes: list[str] = []
    excl_min = cleaned.pop("exclusiveMinimum", None)
    if isinstance(excl_min, (int, float)) and not isinstance(excl_min, bool):
        existing = cleaned.get("minimum")
        existing_min = (
            existing
            if isinstance(existing, (int, float)) and not isinstance(existing, bool)
            else None
        )
        if cleaned.get("type") == "integer" and isinstance(excl_min, int):
            min_bound = excl_min + 1
            cleaned["minimum"] = (
                max(existing_min, min_bound) if existing_min is not None else min_bound
            )
        else:
            cleaned["minimum"] = (
                max(existing_min, excl_min) if existing_min is not None else excl_min
            )
            notes.append(f"must be > {excl_min}")

    excl_max = cleaned.pop("exclusiveMaximum", None)
    if isinstance(excl_max, (int, float)) and not isinstance(excl_max, bool):
        existing = cleaned.get("maximum")
        existing_max = (
            existing
            if isinstance(existing, (int, float)) and not isinstance(existing, bool)
            else None
        )
        if cleaned.get("type") == "integer" and isinstance(excl_max, int):
            max_bound = excl_max - 1
            cleaned["maximum"] = (
                min(existing_max, max_bound) if existing_max is not None else max_bound
            )
        else:
            cleaned["maximum"] = (
                min(existing_max, excl_max) if existing_max is not None else excl_max
            )
            notes.append(f"must be < {excl_max}")

    if notes:
        suffix = f"({'; '.join(notes)})"
        existing_desc = cleaned.get("description")
        cleaned["description"] = (
            f"{existing_desc} {suffix}"
            if isinstance(existing_desc, str) and existing_desc.strip()
            else suffix
        )
    return cleaned


def gemini_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Produce a cycle-free JSON Schema accepted by Gemini parametersJsonSchema.

    Inline non-recursive local $defs references, break recursive self-references
    (such as Pydantic's JsonValue) cleanly, rewrite const/oneOf/exclusive bounds,
    and drop OpenAPI/draft keywords that Gemini's tool schema compiler rejects.
    """
    raw_defs = schema.get("$defs")
    definitions = raw_defs if isinstance(raw_defs, dict) else {}

    def transform_object(
        mapping: dict[str, Any],
        active_refs: frozenset[str],
        *,
        skip: frozenset[str],
    ) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for key, value in mapping.items():
            if key in skip:
                continue
            if key == "properties" and isinstance(value, dict):
                cleaned[key] = {
                    prop_name: transform(prop_schema, active_refs)
                    for prop_name, prop_schema in value.items()
                }
            else:
                cleaned[key] = transform(value, active_refs)
        return cleaned

    def transform(node: Any, active_refs: frozenset[str]) -> Any:
        if isinstance(node, list):
            return [transform(item, active_refs) for item in node]
        if not isinstance(node, dict):
            return node

        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref.removeprefix("#/$defs/")
            siblings = transform_object(
                node, active_refs, skip=_STRIPPED_SCHEMA_KEYS | {"$ref"}
            )
            target = definitions.get(name)
            if not isinstance(target, dict) or name in active_refs:
                return _normalize_schema_object(siblings)
            resolved = transform(target, active_refs | {name})
            if isinstance(resolved, dict):
                merged = {**resolved, **siblings}
                resolved_desc = resolved.get("description")
                sibling_desc = siblings.get("description")
                if (
                    isinstance(resolved_desc, str)
                    and resolved_desc.strip()
                    and isinstance(sibling_desc, str)
                    and sibling_desc.strip()
                    and resolved_desc != sibling_desc
                ):
                    merged["description"] = (
                        f"{sibling_desc} {resolved_desc}"
                        if resolved_desc.startswith("(")
                        else f"{sibling_desc} ({resolved_desc})"
                    )
                return _normalize_schema_object(merged)
            return _normalize_schema_object(siblings)

        return _normalize_schema_object(
            transform_object(node, active_refs, skip=_STRIPPED_SCHEMA_KEYS)
        )

    result = transform(schema, frozenset())
    assert isinstance(result, dict)
    return result


def _gemini_usage_summary(payload: dict[str, Any]) -> str:
    usage = payload.get("usageMetadata")
    if not isinstance(usage, dict):
        return ""
    fields = [
        f"{label}={usage[key]}"
        for key, label in (
            ("promptTokenCount", "input_tokens"),
            ("candidatesTokenCount", "output_tokens"),
            ("thoughtsTokenCount", "reasoning_tokens"),
        )
        if isinstance(usage.get(key), int)
    ]
    return " " + " ".join(fields) if fields else ""


def _gemini_model_version_summary(
    requested_model: str,
    payload: dict[str, Any],
    *,
    secret: str | _SecretKey = "",
) -> str:
    secret_text = _secret_value(secret)
    raw_version = payload.get("modelVersion")
    if not isinstance(raw_version, str) or not raw_version.strip():
        return f" requested_model={requested_model} model_version=unverified"
    served_raw = raw_version.strip().removeprefix("models/")
    has_secret = bool(secret_text and secret_text in raw_version)
    suffix_pattern = (
        r"(?:-(?:\d+(?:-\d+)*|latest|preview(?:-[a-z0-9._-]+)?|exp(?:-[a-z0-9._-]+)?))?"
    )
    same_model = (
        not has_secret
        and re.fullmatch(
            re.escape(requested_model.lower()) + suffix_pattern,
            served_raw.lower(),
        )
        is not None
    )
    served = _short_text(
        _redact_secret(raw_version.strip(), secret_text).removeprefix("models/"), 120
    )
    suffix = "" if same_model else " (substituted)"
    return f" requested_model={requested_model} model_version={served}{suffix}"


class _SecretKey:
    """Opaque API-key wrapper that avoids exposing the secret in repr tracebacks."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "'[REDACTED]'"

    def __str__(self) -> str:
        return "[REDACTED]"


def _secret_value(secret: str | _SecretKey) -> str:
    return secret.reveal() if isinstance(secret, _SecretKey) else secret


def _resolve_secret_key(api_key: str | None) -> _SecretKey:
    __tracebackhide__ = True
    candidate = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
    try:
        return _SecretKey(validate_gemini_api_key(candidate))
    except EnvironmentCheckError as exc:
        raise AssertionError(str(exc)) from None


def _build_gemini_request(
    http: httpx.AsyncClient,
    endpoint: str,
    secret: _SecretKey,
    body_bytes: bytes,
    *,
    timeout: float,
) -> httpx.Request:
    __tracebackhide__ = True
    headers = {"content-type": "application/json"}
    key_value = secret.reveal()
    if key_value:
        headers["x-goog-api-key"] = key_value
    return http.build_request(
        "POST",
        endpoint,
        headers=headers,
        content=body_bytes,
        timeout=timeout,
    )


def _redact_secret(text: str, secret: str | _SecretKey) -> str:
    secret_text = _secret_value(secret)
    return text.replace(secret_text, "[REDACTED]") if secret_text else text


def _redact_value(value: Any, secret: str | _SecretKey) -> Any:
    secret_text = _secret_value(secret)
    if not secret_text:
        return value
    if isinstance(value, str):
        return _redact_secret(value, secret_text)
    if isinstance(value, list):
        return [_redact_value(item, secret_text) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, secret_text) for item in value)
    if isinstance(value, dict):
        return {
            _redact_value(key, secret_text): _redact_value(item, secret_text)
            for key, item in value.items()
        }
    return value


def _sanitize_diagnostic(
    value: object, secret: str | _SecretKey, limit: int = 160
) -> str:
    redacted = _redact_value(value, secret)
    return _short_text(_redact_secret(repr(redacted), secret), limit)


def _error_body_summary(
    response: httpx.Response, secret: str | _SecretKey, limit: int = 1200
) -> str:
    try:
        parsed = response.json()
    except ValueError, UnicodeDecodeError:
        return f"<non-JSON error body omitted ({len(response.content)} bytes)>"
    redacted = _redact_value(parsed, secret)
    rendered = json.dumps(redacted, ensure_ascii=False)
    return _short_text(_redact_secret(rendered, secret), limit)


def _parse_duration_seconds(raw: object) -> float | None:
    if not isinstance(raw, str):
        return None
    match = _RETRY_DELAY_RE.match(raw)
    if match is None:
        return None
    value = float(match.group(1))
    seconds = value / 1000.0 if match.group(2).lower() == "ms" else value
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _parse_retry_after_header(value: str | None) -> float | None:
    if not value or not value.strip():
        return None
    text = value.strip()
    try:
        seconds = float(text)
    except ValueError:
        pass
    else:
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    try:
        parsed = parsedate_to_datetime(text)
    except TypeError, ValueError, OverflowError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return max(0.0, (parsed - datetime.now(UTC)).total_seconds())


def _compile_quota_matcher(
    identifiers: set[str],
) -> tuple[set[str], re.Pattern[str] | None]:
    token_ids = {
        ident for ident in identifiers if _QUOTA_TOKEN_RE.fullmatch(ident) is not None
    }
    other_ids = identifiers - token_ids
    if not other_ids:
        return token_ids, None
    alternatives = "|".join(
        re.escape(ident) for ident in sorted(other_ids, key=len, reverse=True)
    )
    pattern = re.compile(rf"(?<![A-Za-z0-9_./-])(?:{alternatives})(?![A-Za-z0-9_./-])")
    return token_ids, pattern


def _matches_quota_clause(
    scope: str,
    clause_tokens: set[str],
    matcher: tuple[set[str], re.Pattern[str] | None],
) -> bool:
    token_ids, pattern = matcher
    return not clause_tokens.isdisjoint(token_ids) or (
        pattern is not None and pattern.search(scope) is not None
    )


def _parse_quota_value(raw_value: object) -> int | float | None:
    if isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, int):
        return raw_value
    if isinstance(raw_value, float):
        return raw_value if math.isfinite(raw_value) else None
    if isinstance(raw_value, str) and raw_value.strip():
        stripped = raw_value.strip()
        if re.fullmatch(r"[+-]?[0-9]+", stripped):
            try:
                return int(stripped)
            except ValueError:
                return None
        try:
            number = float(stripped)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _is_non_retryable_quota(payload: dict[str, Any]) -> bool:
    error = payload.get("error")
    if not isinstance(error, dict):
        return False
    details = error.get("details")
    saw_retryable_interval = False
    positive_identifiers: set[str] = set()
    non_positive_identifiers: set[str] = set()
    if isinstance(details, list):
        for item in details:
            if not isinstance(item, dict):
                continue
            type_name = item.get("@type")
            if not isinstance(type_name, str) or not type_name.endswith("QuotaFailure"):
                continue
            violations = item.get("violations")
            if not isinstance(violations, list):
                continue
            for violation in violations:
                if not isinstance(violation, dict):
                    continue
                quota_id = violation.get("quotaId")
                quota_metric = violation.get("quotaMetric")
                description = violation.get("description")
                quota_value = violation.get("quotaValue")
                if isinstance(quota_id, str) and (
                    "perday" in quota_id.lower() or "per_day" in quota_id.lower()
                ):
                    return True
                if isinstance(quota_metric, str) and (
                    "perday" in quota_metric.lower()
                    or "per_day" in quota_metric.lower()
                ):
                    return True
                id_is_retryable_interval = any(
                    isinstance(text, str)
                    and any(
                        token in text.lower()
                        for token in (
                            "perminute",
                            "per_minute",
                            "persecond",
                            "per_second",
                        )
                    )
                    for text in (quota_id, quota_metric)
                )
                desc_has_per_day = (
                    isinstance(description, str) and "per day" in description.lower()
                )
                desc_is_retryable_interval = isinstance(description, str) and (
                    _EXPLICIT_RETRYABLE_INTERVAL_RE.search(description) is not None
                    or (
                        not desc_has_per_day
                        and any(
                            token in description.lower()
                            for token in ("per minute", "per second")
                        )
                    )
                )
                violation_is_retryable_interval = (
                    id_is_retryable_interval or desc_is_retryable_interval
                )
                if isinstance(description, str) and (
                    _EXPLICIT_DAILY_QUOTA_RE.search(description) is not None
                    or _ZERO_LIMIT_RE.search(description) is not None
                    or (not violation_is_retryable_interval and desc_has_per_day)
                ):
                    return True
                parsed_quota = _parse_quota_value(quota_value)
                if parsed_quota is not None and parsed_quota <= 0:
                    return True
                if violation_is_retryable_interval:
                    saw_retryable_interval = True
                has_positive_value = parsed_quota is not None and parsed_quota > 0
                violation_ids = [
                    text.strip().lower()
                    for text in (quota_id, quota_metric)
                    if isinstance(text, str) and text.strip()
                ]
                if has_positive_value:
                    positive_identifiers.update(violation_ids)
                else:
                    non_positive_identifiers.update(violation_ids)
    message = error.get("message")
    if not isinstance(message, str):
        return False
    confirmed_positive_ids = positive_identifiers - non_positive_identifiers
    positive_matcher = _compile_quota_matcher(confirmed_positive_ids)
    non_positive_matcher = _compile_quota_matcher(non_positive_identifiers)
    prev_end = 0
    for match in _LIMIT_ENTRY_RE.finditer(message):
        entry_prefix = message[prev_end : match.start()]
        prev_end = match.end()
        if float(match.group(1)) != 0.0:
            continue
        scope = re.split(r"[\r\n;]+", entry_prefix)[-1].lower()
        clause_tokens = set(_QUOTA_TOKEN_RE.findall(scope))
        matched_positive = _matches_quota_clause(scope, clause_tokens, positive_matcher)
        matched_non_positive = _matches_quota_clause(
            scope, clause_tokens, non_positive_matcher
        )
        has_unlisted_quota = bool(_clause_named_quotas(scope) - confirmed_positive_ids)
        if not matched_positive or matched_non_positive or has_unlisted_quota:
            return True
    if _EXPLICIT_DAILY_QUOTA_RE.search(message) is not None:
        return True
    return not saw_retryable_interval and "per day" in message.lower()


def _rate_limit_retry_delay(response: httpx.Response, attempt: int) -> float | None:
    if response.status_code != 429:
        return None
    try:
        raw_payload = response.json()
    except ValueError:
        payload: dict[str, Any] = {}
    else:
        payload = raw_payload if isinstance(raw_payload, dict) else {}
    if _is_non_retryable_quota(payload):
        return None

    hints: list[float] = []
    header_hint = _parse_retry_after_header(response.headers.get("retry-after"))
    if header_hint is not None:
        hints.append(header_hint)
    error = payload.get("error")
    if isinstance(error, dict):
        details = error.get("details")
        if isinstance(details, list):
            for item in details:
                if not isinstance(item, dict):
                    continue
                type_name = item.get("@type")
                if isinstance(type_name, str) and type_name.endswith("RetryInfo"):
                    detail_hint = _parse_duration_seconds(item.get("retryDelay"))
                    if detail_hint is not None:
                        hints.append(detail_hint)
        message = error.get("message")
        if isinstance(message, str):
            match = _MESSAGE_RETRY_RE.search(message)
            if match is not None:
                value = float(match.group(1))
                msg_hint = value / 1000.0 if match.group(2).lower() == "ms" else value
                if math.isfinite(msg_hint) and msg_hint >= 0:
                    hints.append(msg_hint)
    if hints:
        delay = max(hints)
        return delay + _RATE_LIMIT_CUSHION_SECONDS if delay > 0 else 0.0
    return min(
        _RATE_LIMIT_MAX_FALLBACK_SECONDS,
        _RATE_LIMIT_BASE_DELAY_SECONDS * float(2 ** max(0, attempt - 1)),
    )


def _normalized_tool_result(wire_payload: dict[str, Any], *, is_error: bool) -> Any:
    """Keep structured results unchanged and normalize text-only MCP errors."""
    content = wire_payload.get("content")
    text_blocks = (
        [
            block
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        if isinstance(content, list)
        else []
    )
    parsed_payload = tool_payload(
        {
            "structuredContent": wire_payload.get("structuredContent"),
            "content": text_blocks,
        }
    )
    if not is_error or (
        isinstance(parsed_payload, dict) and parsed_payload.get("success") is False
    ):
        return parsed_payload
    error_texts = [
        block["text"].strip() for block in text_blocks if block["text"].strip()
    ]
    return {
        "success": False,
        "error": "; ".join(error_texts) or "MCP tool rejected the request",
        "mcp_result": wire_payload,
    }


async def run_gemini_model(
    client: MCPClient,
    prompt: str,
    *,
    model: str,
    timeout_seconds: float,
    base_url: str = GEMINI_API_BASE_URL,
    api_key: str | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    max_tool_calls: int = 64,
    transport: httpx.AsyncBaseTransport | None = None,
    user_reply: UserReply | None = None,
    max_turns: int = 8,
    tool_names: list[str] | None = None,
    on_tool_call: Callable[[ToolCall], None] | None = None,
) -> list[ToolCall]:
    """Bridge Gemini REST generateContent tool calls to real MCP, with bounds.

    No shell or file tool is exposed. Model response parts (including opaque
    thoughtSignature fields and thought blocks) are echoed back verbatim into
    conversation contents so multi-step reasoning and tool calls remain valid.
    """
    if not client.instructions.strip():
        raise AssertionError(
            "MCP initialization instructions must be forwarded to the model"
        )
    model_id = normalize_gemini_model(model)
    service_url = gemini_service_url(base_url)
    endpoint = f"{service_url}/models/{model_id}:generateContent"
    is_https = urlsplit(service_url).scheme == "https"
    trust_env = is_https
    if is_https:
        resolved_key = _resolve_secret_key(api_key)
    else:
        if api_key is not None:
            raise AssertionError(
                "Refusing to send an API key over plaintext loopback HTTP; "
                "omit api_key or use HTTPS"
            )
        resolved_key = _SecretKey("")
    checked_temperature = validate_gemini_temperature(model_id, temperature)
    thinking_config = gemini_thinking_config(model_id, reasoning_effort)

    calls: list[ToolCall] = []
    recent_results: list[str] = []
    stage = "MCP tool discovery"
    round_number = 0
    request_sizes = RequestSizes()
    turn_number = 1
    turn_start = 0
    cleanup_timed_out = False
    cleanup_error: Exception | None = None
    contents: list[dict[str, Any]] = [
        {"role": "user", "parts": [{"text": prompt}]},
    ]
    try:
        deadline = time.monotonic() + timeout_seconds
        http = httpx.AsyncClient(
            timeout=timeout_seconds, transport=transport, trust_env=trust_env
        )
        try:
            async with asyncio.timeout(timeout_seconds):
                _progress(f"{stage}: started")
                allowed_filter = (
                    set(LIFECYCLE_TOOLS) if tool_names is None else set(tool_names)
                )
                declarations: list[dict[str, Any]] = [
                    {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parametersJsonSchema": gemini_json_schema(tool.input_schema),
                    }
                    for tool in (await client.session.list_tools()).tools
                    if tool.name in allowed_filter
                ]
                allowed = {item["name"] for item in declarations}
                _progress(f"{stage}: {len(allowed)} tools available")
                _progress(f"model={model_id} sampling seed={_MODEL_SAMPLING_SEED}")

                generation_config: dict[str, Any] = {"seed": _MODEL_SAMPLING_SEED}
                if checked_temperature is not None:
                    generation_config["temperature"] = checked_temperature
                if thinking_config is not None:
                    generation_config["thinkingConfig"] = thinking_config

                while True:
                    round_number += 1
                    stage = f"model round {round_number}"
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Gemini model scenario deadline exceeded")
                    request: dict[str, Any] = {
                        "systemInstruction": {
                            "parts": [{"text": client.instructions}],
                        },
                        "contents": contents,
                        "generationConfig": generation_config,
                    }
                    if declarations:
                        request["tools"] = [{"functionDeclarations": declarations}]
                        request["toolConfig"] = {
                            "functionCallingConfig": {"mode": "AUTO"}
                        }
                    _progress(f"{stage}: request started after {len(calls)} MCP calls")
                    body_bytes = http.build_request(
                        "POST",
                        endpoint,
                        json=request,
                    ).content
                    _progress(f"{stage}: {request_sizes.observe(body_bytes)}")
                    attempt = 0
                    while True:
                        stage = f"model round {round_number}"
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError(
                                "Gemini model scenario deadline exceeded"
                            )
                        attempt_request = _build_gemini_request(
                            http,
                            endpoint,
                            resolved_key,
                            body_bytes,
                            timeout=remaining,
                        )
                        started = time.monotonic()
                        try:
                            with _suppress_http_dependency_logs():
                                response = await http.send(attempt_request)
                        except httpx.TimeoutException:
                            raise
                        except httpx.HTTPError as exc:
                            elapsed = time.monotonic() - started
                            raise httpx.RequestError(
                                f"Gemini request failed ({type(exc).__name__}) during "
                                f"{stage} after {elapsed:.2f}s; "
                                "provider transport details omitted",
                                request=attempt_request,
                            ) from None
                        elapsed = time.monotonic() - started
                        skip_note = ""
                        if response.status_code == 429:
                            next_attempt = attempt + 1
                            delay = (
                                _rate_limit_retry_delay(response, next_attempt)
                                if attempt < _MAX_RATE_LIMIT_RETRIES
                                else None
                            )
                            remaining = deadline - time.monotonic()
                            if delay is not None and delay < remaining:
                                with _suppress_http_dependency_logs():
                                    await response.aclose()
                                attempt = next_attempt
                                _progress(
                                    f"model round {round_number}: "
                                    f"HTTP 429 rate-limited; "
                                    f"waiting {delay:.1f}s before retry "
                                    f"{attempt}/{_MAX_RATE_LIMIT_RETRIES}"
                                )
                                stage = (
                                    f"model round {round_number} "
                                    f"(rate-limit backoff "
                                    f"{attempt}/{_MAX_RATE_LIMIT_RETRIES})"
                                )
                                await asyncio.sleep(delay)
                                continue
                            elif delay is not None:
                                rem = max(0.0, remaining)
                                skip_note = (
                                    f"; rate-limit retry skipped "
                                    f"(need {delay:.1f}s, {rem:.1f}s remaining)"
                                )
                        try:
                            response.raise_for_status()
                        except httpx.HTTPStatusError as exc:
                            detail = _error_body_summary(response, resolved_key)
                            raise httpx.HTTPStatusError(
                                f"{_redact_secret(str(exc), resolved_key)}\n"
                                f"{stage} failed after {elapsed:.2f}s{skip_note}; "
                                f"response body: {detail}",
                                request=exc.request,
                                response=exc.response,
                            ) from None
                        break

                    payload = response.json()
                    if not isinstance(payload, dict):
                        raise AssertionError(
                            "Gemini response must be a JSON object, "
                            f"got {type(payload).__name__}"
                        )
                    candidates = payload.get("candidates")
                    if not isinstance(candidates, list) or not candidates:
                        raise AssertionError(
                            "Gemini response missing non-empty candidates list"
                        )
                    candidate = candidates[0]
                    if not isinstance(candidate, dict):
                        raise AssertionError(
                            "Gemini candidate must be an object, "
                            f"got {type(candidate).__name__}"
                        )
                    finish_reason = candidate.get("finishReason")
                    content = candidate.get("content")
                    if not isinstance(content, dict):
                        raise AssertionError(
                            "Gemini candidate content must be an object, "
                            f"got {type(content).__name__}"
                        )
                    role = content.get("role")
                    if role != "model":
                        raise AssertionError(
                            "Gemini candidate role must be 'model', "
                            f"got {_sanitize_diagnostic(role, resolved_key)}"
                        )
                    raw_parts = content.get("parts")
                    parts = [] if raw_parts is None else raw_parts
                    if not isinstance(parts, list):
                        raise AssertionError(
                            "Gemini content parts must be a list, "
                            f"got {type(parts).__name__}"
                        )
                    for part in parts:
                        if not isinstance(part, dict):
                            raise AssertionError(
                                "Gemini content parts must contain only JSON objects"
                            )
                        if "text" in part and not isinstance(part["text"], str):
                            raise AssertionError(
                                "Gemini content part text must be a string, "
                                f"got {type(part['text']).__name__}"
                            )

                    requested = [
                        part["functionCall"] for part in parts if "functionCall" in part
                    ]
                    reasoning_chars = sum(
                        len(part["text"])
                        for part in parts
                        if part.get("thought") is True and "text" in part
                    )
                    version_summary = _gemini_model_version_summary(
                        model_id, payload, secret=resolved_key
                    )
                    _progress(
                        f"{stage}: response received in {elapsed:.2f}s"
                        f"{version_summary}"
                        f"{_gemini_usage_summary(payload)} "
                        f"reasoning_chars={reasoning_chars} tool_calls={len(requested)}"
                    )

                    if not requested:
                        reason_diag = _sanitize_diagnostic(finish_reason, resolved_key)
                        if finish_reason != "STOP":
                            raise AssertionError(
                                "Gemini text response stopped unexpectedly: "
                                f"finishReason={reason_diag}"
                            )
                        visible_reply = _redact_secret(
                            "".join(
                                part["text"]
                                for part in parts
                                if part.get("thought") is not True and "text" in part
                            ),
                            resolved_key,
                        )
                        _progress(
                            f"{stage}: finished; "
                            f"final text: {_short_text(visible_reply) or '(empty)'}"
                        )
                        contents.append(deepcopy(content))
                        if user_reply is None:
                            break
                        from tests.e2e.conversation import ModelTurn

                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "Gemini model scenario deadline exceeded"
                            )
                        reply = await user_reply(
                            ModelTurn(turn_number, visible_reply, calls[turn_start:])
                        )
                        if reply is None:
                            break
                        if not reply.strip():
                            raise AssertionError("Test user reply must not be empty")
                        if turn_number >= max_turns:
                            raise AssertionError(
                                f"Model exceeded {max_turns} conversation turns"
                            )
                        contents.append({"role": "user", "parts": [{"text": reply}]})
                        turn_number += 1
                        turn_start = len(calls)
                        continue

                    if finish_reason is not None and finish_reason != "STOP":
                        diag = _sanitize_diagnostic(finish_reason, resolved_key)
                        raise AssertionError(
                            "Gemini tool-call response stopped unexpectedly: "
                            f"finishReason={diag}"
                        )
                    if len(calls) + len(requested) > max_tool_calls:
                        raise AssertionError(
                            f"Model exceeded {max_tool_calls} MCP tool calls"
                        )
                    # Validate batch envelope invariants (allowlist, unique IDs,
                    # object args) before dispatch; argument schema checks stay in
                    # StrictMCPServer so the model receives real MCP isError responses
                    # and can repair calls.
                    parsed: list[tuple[str | None, str, dict[str, Any]]] = []
                    seen_ids: set[str] = set()
                    for function_call in requested:
                        if not isinstance(function_call, dict):
                            raise AssertionError(
                                "Gemini functionCall must be an object, "
                                f"got {type(function_call).__name__}"
                            )
                        name = function_call.get("name")
                        if not isinstance(name, str) or name not in allowed:
                            raise AssertionError(
                                "Disallowed or invalid Gemini tool call: "
                                f"{_sanitize_diagnostic(name, resolved_key)}"
                            )
                        raw_id = function_call.get("id")
                        call_id: str | None = None
                        if raw_id is not None:
                            if (
                                not isinstance(raw_id, str)
                                or not raw_id
                                or raw_id in seen_ids
                            ):
                                raise AssertionError(
                                    "Invalid or duplicate Gemini tool call id: "
                                    f"{_sanitize_diagnostic(raw_id, resolved_key)}"
                                )
                            seen_ids.add(raw_id)
                            call_id = raw_id
                        raw_args = function_call.get("args")
                        arguments = {} if raw_args is None else raw_args
                        if not isinstance(arguments, dict):
                            raise AssertionError(
                                f"Gemini tool {name} arguments must be an object, "
                                f"got {type(arguments).__name__}"
                            )
                        parsed.append((call_id, name, arguments))

                    contents.append(deepcopy(content))
                    response_parts: list[dict[str, Any]] = []
                    for call_id, name, arguments in parsed:
                        stage = f"MCP tool {name} (model round {round_number})"
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "Gemini model scenario deadline exceeded"
                            )
                        _progress(f"{stage}: started")
                        started = time.monotonic()
                        result = await client.session.call_tool(name, arguments)
                        wire_payload = result.model_dump(mode="json", by_alias=True)
                        call = ToolCall(
                            name,
                            _redact_value(arguments, resolved_key),
                            _redact_value(
                                _normalized_tool_result(
                                    wire_payload, is_error=bool(result.is_error)
                                ),
                                resolved_key,
                            ),
                        )
                        calls.append(call)
                        summary = _redact_secret(
                            f"{_tool_summary(call)}; mcp_error={result.is_error}",
                            resolved_key,
                        )
                        recent_results.append(summary)
                        _progress(
                            f"{stage}: finished in {time.monotonic() - started:.2f}s; "
                            f"{summary}"
                        )
                        if on_tool_call is not None:
                            on_tool_call(deepcopy(call))
                        compacted = compact_tool_result(wire_payload)
                        serialized = json.dumps(compacted, ensure_ascii=False)
                        size = text_size(serialized)
                        _progress(
                            f"{stage}: result_chars={size['characters']} "
                            f"result_utf8_bytes={size['utf8_bytes']}"
                        )
                        function_response: dict[str, Any] = {
                            "name": name,
                            "response": compacted,
                        }
                        if call_id is not None:
                            function_response["id"] = call_id
                        response_parts.append({"functionResponse": function_response})

                    contents.append({"role": "user", "parts": response_parts})
                    # Avoid a tight polling loop while a real backtest worker starts.
                    if parsed and all(
                        name == "get_job_status" for _, name, _ in parsed
                    ):
                        stage = "backtest polling pause"
                        await asyncio.sleep(0.5)
                if time.monotonic() >= deadline:
                    raise TimeoutError("Gemini model scenario deadline exceeded")
        finally:
            cleanup_deadline = time.monotonic() + _CLIENT_CLEANUP_TIMEOUT_SECONDS
            try:
                async with asyncio.timeout(_CLIENT_CLEANUP_TIMEOUT_SECONDS):
                    with _suppress_http_dependency_logs():
                        await http.aclose()
            except TimeoutError:
                cleanup_timed_out = True
                _progress("HTTP client cleanup timed out")
            except Exception as exc:
                cleanup_error = exc
                redacted_cleanup = _redact_secret(
                    f"{type(exc).__name__}: {exc}", resolved_key
                )
                _progress(f"HTTP client cleanup failed: {redacted_cleanup}")
            else:
                if time.monotonic() >= cleanup_deadline:
                    cleanup_timed_out = True
                    _progress("HTTP client cleanup timed out")
        if cleanup_timed_out:
            raise TimeoutError("Gemini HTTP client cleanup timed out")
        if cleanup_error is not None:
            redacted_cleanup = _redact_secret(
                f"{type(cleanup_error).__name__}: {cleanup_error}",
                resolved_key,
            )
            raise RuntimeError(
                f"Gemini HTTP client cleanup failed: {redacted_cleanup}"
            ) from None
        return calls
    except (TimeoutError, httpx.TimeoutException) as exc:
        recent = " | ".join(recent_results[-3:]) or "none"
        if cleanup_timed_out and str(exc) == "Gemini HTTP client cleanup timed out":
            msg = (
                "Gemini HTTP client cleanup timed out after "
                f"{_CLIENT_CLEANUP_TIMEOUT_SECONDS:g}s and {len(calls)} MCP calls; "
                f"stage: {stage}; recent tool results: {recent}"
            )
        else:
            if cleanup_timed_out:
                cleanup_note = "; HTTP client cleanup timed out"
            elif cleanup_error is not None:
                cleanup_note = (
                    f"; HTTP client cleanup failed ({type(cleanup_error).__name__})"
                )
            else:
                cleanup_note = ""
            msg = (
                f"Gemini model exceeded {timeout_seconds:g}s after {len(calls)} "
                f"MCP calls; stage: {stage}; recent tool results: {recent}"
                f"{cleanup_note}"
            )
        raise AssertionError(msg) from None
