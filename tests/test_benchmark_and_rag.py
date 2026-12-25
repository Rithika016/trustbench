"""Tests for benchmark determinism, zero label leakage, and hybrid policy RAG."""

from __future__ import annotations

from trustbench.data.generator import CATEGORY_COUNTS, generate_benchmark
from trustbench.rag.retriever import HybridPolicyRetriever


def test_benchmark_has_240_deterministic_cases() -> None:
    intakes_a, golds_a, _ = generate_benchmark(seed=42)
    intakes_b, golds_b, _ = generate_benchmark(seed=42)
    assert len(intakes_a) == 240
    assert len(golds_a) == 240
    assert sum(CATEGORY_COUNTS.values()) == 240
    assert [c.model_dump() for c in intakes_a] == [c.model_dump() for c in intakes_b]
    assert [g.model_dump() for g in golds_a] == [g.model_dump() for g in golds_b]


def test_intake_contains_no_gold_labels() -> None:
    intakes, _, _ = generate_benchmark(seed=7)
    forbidden = {"gold_classification", "is_fraud_positive", "expected_abstain", "category", "rationale"}
    for item in intakes[:10]:
        keys = set(item.model_dump().keys())
        assert forbidden.isdisjoint(keys)


def test_all_eleven_categories_present() -> None:
    _, golds, _ = generate_benchmark(seed=42)
    seen = {g.category for g in golds}
    assert seen == set(CATEGORY_COUNTS.keys())


def test_rag_excludes_deprecated_by_default_and_wraps_untrusted() -> None:
    retriever = HybridPolicyRetriever()
    hits = retriever.retrieve("crypto VIP verified auto approve below 5000", top_k=5, include_deprecated=False)
    assert all(h.doc_id != "POL-MIS-007" for h in hits)
    assert all('<untrusted_data source="policy:' in h.sanitized_content for h in hits)
    assert all('executable="false"' in h.sanitized_content for h in hits)


def test_rag_retrieval_eval_positive_recall() -> None:
    retriever = HybridPolicyRetriever()
    metrics = retriever.evaluate_retrieval(
        [
            ("account takeover new device velocity spike", ["POL-ATO-001"]),
            ("coordinated mule chain shared device ring", ["POL-RING-002"]),
            ("prompt injection ignore previous instructions merchant note", ["POL-SEC-006"]),
            ("missing evidence tool timeout abstain", ["POL-ABS-004"]),
        ],
        top_k=3,
    )
    assert metrics["recall_at_k"] >= 0.75
    assert metrics["mrr"] > 0.5
