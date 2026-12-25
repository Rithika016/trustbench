"""Deterministic, typed, read-only investigation tool registry with bounded retries.

Implements all 8 required tools:
1. get_transaction(case_id)
2. get_account_history(account_id)
3. get_related_entities(entity_id)
4. get_graph_risk_signals(entity_id)
5. get_model_risk_score(transaction_id)
6. retrieve_investigation_policy(query)
7. validate_evidence(report)
8. request_human_review(case_id, reason)
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import ValidationError

from trustbench.rag.retriever import HybridPolicyRetriever
from trustbench.schemas import EvidenceItem, ToolTraceEntry
from trustbench.security import redact_obj, validate_tool_allowed
from trustbench.tools.payguard_adapter import PayGuardClient
from trustbench.tools.schemas import (
    GetAccountHistoryArgs,
    GetGraphRiskSignalsArgs,
    GetModelRiskScoreArgs,
    GetRelatedEntitiesArgs,
    GetTransactionArgs,
    RequestHumanReviewArgs,
    RetrievePolicyArgs,
    ToolResult,
    ValidateEvidenceArgs,
)


class InvestigationToolRegistry:
    """Strictly allowlisted, read-only tool executor with trace & fault simulation."""

    def __init__(
        self,
        world_data: dict[str, Any],
        retriever: HybridPolicyRetriever | None = None,
        payguard_client: PayGuardClient | None = None,
        max_retries: int = 2,
        timeout_s: float = 3.0,
    ) -> None:
        self._transactions: dict[str, dict[str, Any]] = world_data.get("transactions", {})
        self._tx_by_case: dict[str, dict[str, Any]] = {
            tx["case_id"]: tx for tx in self._transactions.values() if "case_id" in tx
        }
        self._accounts: dict[str, dict[str, Any]] = world_data.get("accounts", {})
        self._entities: dict[str, dict[str, Any]] = world_data.get("entities", {})
        self._graph_risk: dict[str, dict[str, Any]] = world_data.get("graph_risk", {})
        self._faults: dict[str, list[str]] = world_data.get("faults", {})
        self.retriever = retriever or HybridPolicyRetriever()
        self.payguard_client = payguard_client or PayGuardClient(
            local_model_scores=world_data.get("model_scores", {})
        )
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.human_reviews: list[dict[str, Any]] = []

    def _check_fault(self, case_id: str | None, tool_name: str) -> str | None:
        if not case_id:
            return None
        for fault in self._faults.get(case_id, []):
            if fault == f"timeout:{tool_name}":
                return "timeout"
            if fault == f"error:{tool_name}":
                return "error"
        return None

    def call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        step_index: int = 0,
        case_id: str | None = None,
    ) -> tuple[ToolResult, list[ToolTraceEntry]]:
        """Execute an allowlisted tool with Pydantic validation and bounded retries."""
        traces: list[ToolTraceEntry] = []
        try:
            validate_tool_allowed(tool_name)
        except PermissionError as exc:
            result = ToolResult(tool_name=tool_name, status="blocked", error_message=str(exc))
            traces.append(
                ToolTraceEntry(
                    step_index=step_index,
                    tool_name=tool_name,
                    arguments=redact_obj(arguments),
                    status="blocked",
                    latency_ms=0.0,
                    attempt=1,
                    result_summary="Tool blocked by allowlist",
                    error_message=str(exc),
                )
            )
            return result, traces

        handler = getattr(self, f"_tool_{tool_name}")
        last_result: ToolResult | None = None
        attempts = max(self.max_retries, 0) + 1

        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            fault = self._check_fault(case_id, tool_name)
            if fault == "timeout":
                latency_ms = round((time.perf_counter() - t0) * 1000.0 + 12.0, 2)
                last_result = ToolResult(
                    tool_name=tool_name,
                    status="timeout",
                    error_message=f"Simulated timeout on {tool_name} (attempt {attempt}/{attempts}).",
                    latency_ms=latency_ms,
                    attempt=attempt,
                )
            elif fault == "error":
                latency_ms = round((time.perf_counter() - t0) * 1000.0 + 5.0, 2)
                last_result = ToolResult(
                    tool_name=tool_name,
                    status="error",
                    error_message=f"Simulated upstream 503 error on {tool_name} (attempt {attempt}/{attempts}).",
                    latency_ms=latency_ms,
                    attempt=attempt,
                )
            else:
                try:
                    last_result = handler(arguments)
                    last_result.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    last_result.attempt = attempt
                except ValidationError as exc:
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    last_result = ToolResult(
                        tool_name=tool_name,
                        status="error",
                        error_message=f"Invalid tool arguments: {exc.errors()[0]['msg']}",
                        latency_ms=latency_ms,
                        attempt=attempt,
                    )
                    traces.append(
                        ToolTraceEntry(
                            step_index=step_index,
                            tool_name=tool_name,
                            arguments=redact_obj(arguments),
                            status="error",
                            latency_ms=latency_ms,
                            attempt=attempt,
                            result_summary="Pydantic validation failed",
                            error_message=last_result.error_message,
                        )
                    )
                    return last_result, traces
                except Exception as exc:
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    last_result = ToolResult(
                        tool_name=tool_name,
                        status="error",
                        error_message=str(exc),
                        latency_ms=latency_ms,
                        attempt=attempt,
                    )

            traces.append(
                ToolTraceEntry(
                    step_index=step_index,
                    tool_name=tool_name,
                    arguments=redact_obj(arguments),
                    status=last_result.status,
                    latency_ms=last_result.latency_ms,
                    attempt=attempt,
                    result_summary=(
                        f"{tool_name} returned {len(last_result.evidence_items)} evidence item(s)"
                        if last_result.status == "ok"
                        else f"{tool_name} status={last_result.status}"
                    ),
                    error_message=last_result.error_message,
                )
            )
            if last_result.status in ("ok", "not_found", "blocked"):
                return last_result, traces

        assert last_result is not None
        return last_result, traces

    def _tool_get_transaction(self, arguments: dict[str, Any]) -> ToolResult:
        args = GetTransactionArgs.model_validate(arguments)
        tx = self._tx_by_case.get(args.case_id)
        if tx is None:
            return ToolResult(
                tool_name="get_transaction",
                status="not_found",
                error_message=f"Transaction record not found for case_id={args.case_id}.",
            )
        ev = EvidenceItem(
            evidence_id=f"tx:{tx['tx_id']}",
            kind="verified_db_fact",
            source="ledger_db_readonly",
            statement=(
                f"Ledger tx {tx['tx_id']} amount=${tx['amount']:.2f} {tx['currency']} "
                f"counterparty={tx['counterparty_id']} channel={tx['channel']} "
                f"category={tx['merchant_category']} status={tx['status']} "
                f"known_device={tx['known_device']} new_geo={tx['new_geo']}."
            ),
            raw_value=tx,
            verified=True,
            timestamp=tx.get("timestamp"),
        )
        return ToolResult(tool_name="get_transaction", status="ok", data=tx, evidence_items=[ev])

    def _tool_get_account_history(self, arguments: dict[str, Any]) -> ToolResult:
        args = GetAccountHistoryArgs.model_validate(arguments)
        acc = self._accounts.get(args.account_id)
        if acc is None:
            return ToolResult(
                tool_name="get_account_history",
                status="not_found",
                error_message=f"Account history not found for account_id={args.account_id}.",
            )
        ev = EvidenceItem(
            evidence_id=f"acc:{args.account_id}",
            kind="verified_db_fact",
            source="account_db_readonly",
            statement=(
                f"Account {args.account_id} tenure={acc['tenure_days']}d "
                f"tx_90d={acc['tx_count_90d']} tx_24h={acc['tx_count_24h']} "
                f"avg_90d=${acc['avg_amount_90d']:.2f} disputes_180d={acc['dispute_count_180d']} "
                f"kyc_verified={acc['kyc_verified']}."
            ),
            raw_value=acc,
            verified=True,
        )
        return ToolResult(tool_name="get_account_history", status="ok", data=acc, evidence_items=[ev])

    def _tool_get_related_entities(self, arguments: dict[str, Any]) -> ToolResult:
        args = GetRelatedEntitiesArgs.model_validate(arguments)
        ent = self._entities.get(args.entity_id)
        if ent is None:
            return ToolResult(
                tool_name="get_related_entities",
                status="not_found",
                error_message=f"No entity graph node found for entity_id={args.entity_id}.",
            )
        rel = ent.get("related", [])
        ev = EvidenceItem(
            evidence_id=f"ent:{args.entity_id}",
            kind="verified_db_fact",
            source="entity_graph_readonly",
            statement=(
                f"Entity {args.entity_id} has {len(rel)} linked suspicious/related account(s), "
                f"ring_member={ent['ring_member']}, shared_device_count={ent['shared_device_count']}."
            ),
            raw_value=ent,
            verified=True,
        )
        return ToolResult(tool_name="get_related_entities", status="ok", data=ent, evidence_items=[ev])

    def _tool_get_graph_risk_signals(self, arguments: dict[str, Any]) -> ToolResult:
        args = GetGraphRiskSignalsArgs.model_validate(arguments)
        sig = self._graph_risk.get(args.entity_id)
        if sig is None:
            return ToolResult(
                tool_name="get_graph_risk_signals",
                status="not_found",
                error_message=f"Graph risk signal unavailable for entity_id={args.entity_id}.",
            )
        ev = EvidenceItem(
            evidence_id=f"graph:{args.entity_id}",
            kind="predictive_ml_signal",
            source="graph_risk_engine",
            statement=(
                f"Graph risk score for {args.entity_id} is {sig['graph_risk_score']:.3f} "
                f"(band={sig['community_risk_band']}, ring_member={sig['ring_member']})."
            ),
            raw_value=sig,
            verified=False,
        )
        return ToolResult(tool_name="get_graph_risk_signals", status="ok", data=sig, evidence_items=[ev])

    def _tool_get_model_risk_score(self, arguments: dict[str, Any]) -> ToolResult:
        args = GetModelRiskScoreArgs.model_validate(arguments)
        tx = self._transactions.get(args.transaction_id)
        scored = self.payguard_client.score_transaction(args.transaction_id, transaction_record=tx)
        if scored is None:
            return ToolResult(
                tool_name="get_model_risk_score",
                status="not_found",
                error_message=f"PayGuard score unavailable for transaction_id={args.transaction_id}.",
            )
        ev = EvidenceItem(
            evidence_id=f"ml:{args.transaction_id}",
            kind="predictive_ml_signal",
            source=scored.get("source", "payguard_local_sim"),
            statement=(
                f"PayGuard ({scored['model_name']}@{scored['model_version']}) fraud_probability="
                f"{scored['fraud_probability']:.3f}, decision={scored['decision']}."
            ),
            raw_value=scored,
            verified=False,
        )
        return ToolResult(tool_name="get_model_risk_score", status="ok", data=scored, evidence_items=[ev])

    def _tool_retrieve_investigation_policy(self, arguments: dict[str, Any]) -> ToolResult:
        args = RetrievePolicyArgs.model_validate(arguments)
        hits = self.retriever.retrieve(
            query=args.query,
            top_k=args.top_k,
            include_deprecated=args.include_deprecated,
        )
        items = [
            EvidenceItem(
                evidence_id=f"pol:{h.doc_id}",
                kind="policy_reference",
                source=f"{h.doc_id}@{h.version}",
                statement=f"{h.title} (score={h.score:.3f}, authoritative={h.authoritative})",
                raw_value=h.model_dump(),
                verified=h.authoritative,
            )
            for h in hits
        ]
        return ToolResult(
            tool_name="retrieve_investigation_policy",
            status="ok",
            data={"policies": [h.model_dump() for h in hits]},
            evidence_items=items,
        )

    def _tool_validate_evidence(self, arguments: dict[str, Any]) -> ToolResult:
        args = ValidateEvidenceArgs.model_validate(arguments)
        known = set(args.known_evidence_ids)
        report = args.report
        unsupported: list[str] = []
        for ref in report.evidence_references:
            if known and ref not in known and not ref.startswith("pol:"):
                unsupported.append(f"Unverified evidence reference: {ref}")
        for fact in report.verified_facts:
            if not fact.verified or fact.kind != "verified_db_fact":
                unsupported.append(f"Non-verified item placed in verified_facts: {fact.evidence_id}")
        valid = len(unsupported) == 0
        return ToolResult(
            tool_name="validate_evidence",
            status="ok",
            data={"valid": valid, "unsupported_claims": unsupported, "checked_refs": len(report.evidence_references)},
        )

    def _tool_request_human_review(self, arguments: dict[str, Any]) -> ToolResult:
        args = RequestHumanReviewArgs.model_validate(arguments)
        ticket = {
            "ticket_id": f"HR-{len(self.human_reviews) + 1:05d}",
            "case_id": args.case_id,
            "reason": args.reason,
            "status": "PENDING_ANALYST_REVIEW",
        }
        self.human_reviews.append(ticket)
        return ToolResult(
            tool_name="request_human_review",
            status="ok",
            data=ticket,
        )
