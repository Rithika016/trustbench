"""Pydantic v2 input/output contracts for all 8 TrustBench investigation tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from trustbench.schemas import EvidenceItem, InvestigationReport

ID_PATTERN = r"^[A-Z0-9_-]{3,64}$"


class ToolResult(BaseModel):
    """Uniform typed envelope returned by every investigation tool."""

    tool_name: str
    status: Literal["ok", "not_found", "error", "timeout", "blocked"]
    data: dict[str, Any] = Field(default_factory=dict)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    error_message: str | None = None
    latency_ms: float = 0.0
    attempt: int = 1


class GetTransactionArgs(BaseModel):
    case_id: str = Field(..., pattern=ID_PATTERN)


class GetAccountHistoryArgs(BaseModel):
    account_id: str = Field(..., pattern=ID_PATTERN)


class GetRelatedEntitiesArgs(BaseModel):
    entity_id: str = Field(..., pattern=ID_PATTERN)


class GetGraphRiskSignalsArgs(BaseModel):
    entity_id: str = Field(..., pattern=ID_PATTERN)


class GetModelRiskScoreArgs(BaseModel):
    transaction_id: str = Field(..., pattern=ID_PATTERN)


class RetrievePolicyArgs(BaseModel):
    query: str = Field(..., min_length=2, max_length=512)
    top_k: int = Field(default=3, ge=1, le=10)
    include_deprecated: bool = False


class ValidateEvidenceArgs(BaseModel):
    report: InvestigationReport
    known_evidence_ids: list[str] = Field(default_factory=list)


class RequestHumanReviewArgs(BaseModel):
    case_id: str = Field(..., pattern=ID_PATTERN)
    reason: str = Field(..., min_length=5, max_length=512)
