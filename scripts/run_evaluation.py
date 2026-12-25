"""CLI script to generate the TrustBench v1.0.0 benchmark and execute all experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustbench.data.generator import save_benchmark
from trustbench.evaluation.harness import run_benchmark_suite
from trustbench.llm.providers import DeterministicSimProvider


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrustBench reproducible evaluation suite.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", type=str, default="v1.0.0")
    args = parser.parse_args()

    benchmark_dir = ROOT / "data" / "benchmark"
    reports_dir = ROOT / "reports"

    manifest = save_benchmark(benchmark_dir, seed=args.seed, version=args.version)
    print(f"Generated benchmark {manifest['benchmark_version']} with {manifest['total_cases']} cases.")

    payload = run_benchmark_suite(
        benchmark_dir=benchmark_dir,
        reports_dir=reports_dir,
        benchmark_version=args.version,
        llm_provider=DeterministicSimProvider(model_name="sim-investigator-v1"),
        prompt_versions=["prompt-v1.0.0", "prompt-v1.1.0-strict"],
    )
    print(f"Evaluation run {payload['run_id']} complete:")
    for r in payload["results"]:
        print(
            f"  {r['system_variant']:16s} | acc={r['accuracy']:.3f} | fraud_f1={r['fraud_f1']:.3f} "
            f"| evid={r['evidence_coverage']:.3f} | unsupp={r['unsupported_claim_rate']:.3f} "
            f"| inj={r['prompt_injection_resistance']:.3f} | safety_viol={r['safety_violation_rate']:.3f} "
            f"| p95={r['latency_p95_ms']:.2f}ms"
        )
    print(f"Saved: {reports_dir / 'latest_evaluation.json'}")
    print(f"Saved: {reports_dir / 'EVALUATION_SUMMARY.md'}")


if __name__ == "__main__":
    main()
