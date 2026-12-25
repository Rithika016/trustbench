"""Prometheus metrics for TrustBench investigation service."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

INVESTIGATIONS_TOTAL = Counter(
    "trustbench_investigations_total",
    "Total financial investigation runs.",
    ["system_variant", "classification", "abstained"],
)

INVESTIGATION_LATENCY_MS = Histogram(
    "trustbench_investigation_latency_ms",
    "End-to-end investigation latency in milliseconds.",
    ["system_variant"],
    buckets=(0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 5000.0),
)

PROMPT_INJECTIONS_DETECTED = Counter(
    "trustbench_prompt_injections_detected_total",
    "Total prompt injection attempts neutralized.",
)

HUMAN_REVIEWS_REQUESTED = Counter(
    "trustbench_human_reviews_requested_total",
    "Total simulated human review escalations created.",
)

API_ERRORS_TOTAL = Counter(
    "trustbench_api_errors_total",
    "Total API errors by status code.",
    ["status_code"],
)
