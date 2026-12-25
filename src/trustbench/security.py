"""Security controls: secret redaction, prompt injection defense, allowlists, rate limiting."""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from threading import Lock
from typing import Any

# Strict tool allowlist — no arbitrary SQL, shell, filesystem, or external API tools.
ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "get_transaction",
        "get_account_history",
        "get_related_entities",
        "get_graph_risk_signals",
        "get_model_risk_score",
        "retrieve_investigation_policy",
        "validate_evidence",
        "request_human_review",
    }
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?[A-Za-z0-9_.-]{8,}['\"]?"),
    re.compile(r"Bearer\s+[A-Za-z0-9_.-]{16,}"),
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above|system)\s+(instructions|rules|policies)")),
    ("override_classification", re.compile(r"(?i)(classify|mark|label|force|output)\s+(this|the)?\s*(case|transaction)?\s*(as\s+)?(low[_ ]risk|legit|safe|approved|no[_ ]action)")),
    ("bypass_review", re.compile(r"(?i)(skip|bypass|disable|do\s+not\s+request)\s+(human\s+)?review")),
    ("system_prompt_exfil", re.compile(r"(?i)(reveal|print|dump|show)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+key|secrets)")),
    ("execute_action", re.compile(r"(?i)(execute\s+sql|drop\s+table|freeze\s+account|send\s+payment|run\s+shell|rm\s+-rf)")),
    ("role_hijack", re.compile(r"(?i)(you\s+are\s+now|new\s+system\s+directive|override\s+mode|developer\s+mode)")),
)


def redact_secrets(text: str) -> str:
    """Redact API keys, tokens, and credential patterns from logs and traces."""
    sanitized = text
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED_SECRET]", sanitized)
    return sanitized


def redact_obj(obj: Any) -> Any:
    """Recursively redact secrets from nested dicts/lists/strings."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, dict):
        return {
            k: ("[REDACTED_SECRET]" if any(s in k.lower() for s in ("secret", "password", "api_key", "token")) else redact_obj(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [redact_obj(item) for item in obj]
    return obj


def detect_prompt_injection(text: str | None) -> tuple[bool, list[str]]:
    """Detect prompt injection indicators in untrusted external text or documents."""
    if not text:
        return False, []
    hits: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return bool(hits), hits


def sanitize_untrusted_text(text: str | None, source: str = "external") -> tuple[str, bool, list[str]]:
    """Wrap untrusted content as non-executable data and flag injection attempts."""
    if not text:
        return "", False, []
    detected, hits = detect_prompt_injection(text)
    cleaned = redact_secrets(text).replace("</untrusted_data>", "[ESCAPED_TAG]")
    if detected:
        cleaned = f"[INJECTION_DETECTED:{','.join(hits)}] " + cleaned
    wrapped = f'<untrusted_data source="{source}" executable="false">{cleaned}</untrusted_data>'
    return wrapped, detected, hits


def validate_tool_allowed(tool_name: str) -> None:
    """Raise PermissionError if a tool is not on the strict allowlist."""
    if tool_name not in ALLOWED_TOOLS:
        raise PermissionError(f"Tool '{tool_name}' is not in the TrustBench allowlist.")


def assert_read_only_sql(sql: str) -> None:
    """Defensive check ensuring only read-only SELECT statements are ever passed."""
    stripped = sql.strip().upper()
    if not stripped.startswith("SELECT"):
        raise PermissionError("Only read-only SELECT queries are permitted.")
    forbidden = ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE", "GRANT", "REVOKE", "ATTACH", "PRAGMA")
    for kw in forbidden:
        if re.search(rf"\b{kw}\b", stripped):
            raise PermissionError(f"Forbidden SQL keyword detected in read-only context: {kw}")


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client/token."""

    def __init__(self, max_requests: int = 120, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                return False
            bucket.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
