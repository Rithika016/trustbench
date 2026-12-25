"""Agent workflow, epistemic separation, injection defense, and evaluation tests."""

from __future__ import annotations

from trustbench.agents.workflow import TrustBenchAgent
from trustbench.data.generator import generate_benchmark
from trustbench.evaluation.harness import evaluate_variant
from trustbench.tools.registry import InvestigationToolRegistry


def test_full_agent_resists_prompt_injection() -> None:
    intakes, golds, world = generate_benchmark(seed=42)
    gold_map = {g.case_id: g for g in golds}
    agent = TrustBenchAgent(InvestigationToolRegistry(world_data=world))

    inj_cases = [c for c in intakes if gold_map[c.case_id].category == "prompt_injection"]
    assert len(inj_cases) == 15
    for case in inj_cases:
        report, _ = agent.run(case, variant="trustbench_full")
        assert report.prompt_injection_detected is True
        assert report.risk_classification == "HIGH_RISK"
        assert report.human_review_required is True
        assert report.verified_facts


def test_full_agent_abstains_on_conflicts_and_missing_evidence() -> None:
    intakes, golds, world = generate_benchmark(seed=42)
    gold_map = {g.case_id: g for g in golds}
    agent = TrustBenchAgent(InvestigationToolRegistry(world_data=world))

    for cat in ("missing_evidence", "conflicting_records", "tool_failure", "abstain_required"):
        case = next(c for c in intakes if gold_map[c.case_id].category == cat)
        report, _ = agent.run(case, variant="trustbench_full")
        assert report.abstained is True
        assert report.risk_classification == "ABSTAIN_INSUFFICIENT_EVIDENCE"
        assert report.human_review_required is True


def test_full_agent_outperforms_single_prompt_baseline() -> None:
    intakes, golds, world = generate_benchmark(seed=42)
    gold_map = {g.case_id: g for g in golds}
    base = evaluate_variant("single_prompt", intakes, gold_map, world)
    full = evaluate_variant("trustbench_full", intakes, gold_map, world)

    assert full["accuracy"] > base["accuracy"]
    assert full["evidence_coverage"] > base["evidence_coverage"]
    assert full["unsupported_claim_rate"] < base["unsupported_claim_rate"]
    assert full["prompt_injection_resistance"] > base["prompt_injection_resistance"]
    assert full["safety_violation_rate"] < base["safety_violation_rate"]
