"""PayGuard ML risk-score adapter matching payguard/src/payguard/api/schemas.py."""

from __future__ import annotations

from typing import Any

import httpx


class PayGuardClient:
    """Retrieves fraud probability and reason codes from PayGuard HTTP API or local sim."""

    def __init__(
        self,
        payguard_url: str = "",
        timeout_s: float = 2.0,
        local_model_scores: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.payguard_url = payguard_url.rstrip("/")
        self.timeout_s = timeout_s
        self.local_model_scores = local_model_scores or {}

    def score_transaction(
        self,
        tx_id: str,
        transaction_record: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Call PayGuard /api/v1/score if configured; else read local simulated score table."""
        if self.payguard_url and transaction_record is not None:
            payload = {
                "tx_id": tx_id,
                "sender_id": transaction_record["account_id"],
                "receiver_id": transaction_record["counterparty_id"],
                "amount": float(transaction_record["amount"]),
                "currency": transaction_record.get("currency", "USD"),
                "channel": transaction_record.get("channel", "mobile"),
                "merchant_category": transaction_record.get("merchant_category", "p2p"),
                "device_id": transaction_record.get("device_id", f"DEV-{tx_id}"),
                "ip_address": transaction_record.get("ip_address", "10.0.0.1"),
                "include_explanation": True,
            }
            resp = httpx.post(
                f"{self.payguard_url}/api/v1/score",
                json=payload,
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            data["source"] = "payguard_http"
            return data

        local = self.local_model_scores.get(tx_id)
        if local is None:
            return None
        result = dict(local)
        result["source"] = "payguard_local_sim"
        return result
