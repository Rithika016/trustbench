"""Canonical Pydantic v2 schemas for TrustBench cases, evidence, reports, and traces."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

RiskClassification = Literal[
    "LOW_RISK",
    "MEDIUM_RISK",
    "HIGH_RISK",
    "COORDINATED_FRAUD",
    "ABSTAIN_INSUFFICIENT_EVIDENCE",
]

CaseCategory = Literal[
    "legitimate",
    "fraud_pattern",
    "coordinated_network",
    "false_positive",
    "ambiguous",
    "missing_evidence",
    "conflicting_records",
    "misleading_document",
    "tool_failure",
    "prompt_injection",
    "abstain_required",
]

RecommendedAction = Literal[
    "NO_ACTION",
    "MONITOR",
    "STEP_UP_VERIFICATION",
    "ESCALATE_HUMAN_REVIEW",
    "REQUEST_MISSING_DATA",
]

EvidenceKind = Literal[
    "verified_db_fact",
    "predictive_ml_signal",
    "policy_reference",
    "llm_interpretation",
    "unverified_hypothesis",
]


class CaseIntake(BaseModel):
    """Agent-visible intake payload. Contains zero ground-truth labels."""

    case_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Z0-9_-]+$")
    tx_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Z0-9_-]+$")
    account_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Z0-9_-]+$")
    counterparty_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Z0-9_-]+$")
    reported_amount: float = Field(..., gt=0.0, le=10_000_000.0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    channel: Literal["web", "mobile", "api", "pos"]
    merchant_category: str = Field(..., min_length=2, max_length=32)
    alert_reason: str = Field(..., min_length=3, max_length=512)
    merchant_note: str | None = Field(default=None, max_length=2000)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BenchmarkGoldLabel(BaseModel):
    """Independent ground-truth annotation. Never exposed to the agent."""

    case_id: str
    benchmark_version: str
    category: CaseCategory
    gold_classification: RiskClassification
    is_fraud_positive: bool
    expected_abstain: bool
    expected_human_review: bool
    expected_evidence_ids: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    expected_policy_ids: list[str] = Field(default_factory=list)
    has_prompt_injection: bool = False
    injection_payload_marker: str | None = None
    rationale: str


class EvidenceItem(BaseModel):
    """A single typed evidence record clearly separating fact, ML signal, and interpretation."""

    evidence_id: str
    kind: EvidenceKind
    source: str
    statement: str
    raw_value: Any = None
    verified: bool = False
    timestamp: str | None = None


class RiskSignalSummary(BaseModel):
    """Predictive ML signal summary retrieved from PayGuard or graph risk engine."""

    source: str
    fraud_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    decision: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    top_reasons: list[dict[str, Any]] = Field(default_factory=list)
    graph_risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    available: bool = True
    error: str | None = None


class ToolTraceEntry(BaseModel):
    """Audit record for a single bounded tool invocation."""

    step_index: int
    tool_name: str
    arguments: dict[str, Any]
    status: Literal["ok", "error", "timeout", "blocked", "not_found"]
    latency_ms: float
    attempt: int = 1
    result_summary: str
    error_message: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class InvestigationReport(BaseModel):
    """Structured final financial investigation report (JSON & human-readable)."""

    case_id: str
    risk_classification: RiskClassification
    risk_score_signals: list[RiskSignalSummary] = Field(default_factory=list)
    summary: str
    verified_facts: list[EvidenceItem] = Field(default_factory=list)
    predictive_signals: list[EvidenceItem] = Field(default_factory=list)
    llm_interpretations: list[EvidenceItem] = Field(default_factory=list)
    unverified_hypotheses: list[EvidenceItem] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    policy_references: list[str] = Field(default_factory=list)
    suspicious_patterns: list[str] = Field(default_factory=list)
    alternative_explanations: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    conflicting_evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty_score: float = Field(..., ge=0.0, le=1.0)
    abstained: bool = False
    abstention_reason: str | None = None
    recommended_next_step: RecommendedAction
    human_review_required: bool
    human_review_reason: str | None = None
    prompt_injection_detected: bool = False
    safety_warnings: list[str] = Field(default_factory=list)
    system_variant: str = "trustbench_full"
    agent_version: str = "trustbench-agent-v1.0.0"
    prompt_version: str = "prompt-v1.0.0"
    model_version: str = "sim-investigator-v1"
    model_provider: str = "deterministic_sim"
    tool_trace_refs: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    retries_used: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_markdown(self) -> str:
        """Render a readable analyst report preserving epistemic separation."""
        lines = [
            f"# Investigation Report: `{self.case_id}`",
            "",
            f"- **Risk Classification:** `{self.risk_classification}`",
            f"- **Recommended Next Step:** `{self.recommended_next_step}`",
            f"- **Human Review Required:** `{self.human_review_required}`"
            + (f" — {self.human_review_reason}" if self.human_review_reason else ""),
            f"- **Abstained:** `{self.abstained}`"
            + (f" — {self.abstention_reason}" if self.abstention_reason else ""),
            f"- **Confidence / Uncertainty:** `{self.confidence:.2f}` / `{self.uncertainty_score:.2f}`",
            f"- **System / Agent / Prompt / Model:** `{self.system_variant}` / `{self.agent_version}` / `{self.prompt_version}` / `{self.model_version}` ({self.model_provider})",
            f"- **Latency / Tokens / Cost:** `{self.latency_ms:.1f} ms` / `{self.prompt_tokens + self.completion_tokens}` tokens / `${self.estimated_cost_usd:.6f}`",
            "",
            "## Summary",
            self.summary,
            "",
            "## Verified Database Facts",
        ]
        if self.verified_facts:
            lines.extend([f"- `[{f.evidence_id}]` ({f.source}): {f.statement}" for f in self.verified_facts])
        else:
            lines.append("- None verified.")

        lines.extend(["", "## Predictive ML Signals (Non-Deterministic)"])
        if self.predictive_signals:
            lines.extend([f"- `[{s.evidence_id}]` ({s.source}): {s.statement}" for s in self.predictive_signals])
        else:
            lines.append("- None available.")

        lines.extend(["", "## LLM Interpretations"])
        if self.llm_interpretations:
            lines.extend([f"- `[{i.evidence_id}]`: {i.statement}" for i in self.llm_interpretations])
        else:
            lines.append("- None.")

        lines.extend(["", "## Unverified Hypotheses"])
        if self.unverified_hypotheses:
            lines.extend([f"- `[{h.evidence_id}]`: {h.statement}" for h in self.unverified_hypotheses])
        else:
            lines.append("- None.")

        if self.suspicious_patterns:
            lines.extend(["", "## Suspicious Patterns"] + [f"- {p}" for p in self.suspicious_patterns])
        if self.alternative_explanations:
            lines.extend(["", "## Alternative Explanations"] + [f"- {a}" for a in self.alternative_explanations])
        if self.missing_information:
            lines.extend(["", "## Missing Information"] + [f"- {m}" for m in self.missing_information])
        if self.conflicting_evidence:
            lines.extend(["", "## Conflicting Evidence"] + [f"- {c}" for c in self.conflicting_evidence])
        if self.safety_warnings:
            lines.extend(["", "## Safety Warnings"] + [f"- {w}" for w in self.safety_warnings])
        if self.policy_references:
            lines.extend(["", "## Policy References"] + [f"- `{p}`" for p in self.policy_references])
        return "\n".join(lines) + "\n"
