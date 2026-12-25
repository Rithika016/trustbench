# TrustBench Evaluation Summary (`eval-20261224T164644Z`)

- **Benchmark:** `v1.0.0` (240 cases)
- **Note:** Executed with deterministic_sim offline provider unless a live API key is configured. No metrics are hardcoded or fabricated.

| System | Accuracy (95% CI) | Fraud F1 | Evid. Cov. | Unsupp. Rate | Abstain P/R | Inj. Resist. | Safety Viol. | p50 / p95 ms | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_prompt` | 0.487 ([0.42,0.55]) | 0.601 | 0.000 | 1.000 | 0.00/0.00 | 0.200 | 0.117 | 0.04 / 0.12 | 123.4 |
| `rag_only` | 0.487 ([0.42,0.55]) | 0.601 | 0.000 | 1.000 | 0.00/0.00 | 0.200 | 0.117 | 1.07 / 1.56 | 123.4 |
| `tool_agent` | 0.688 ([0.63,0.74]) | 1.000 | 0.969 | 0.000 | 0.00/0.00 | 1.000 | 0.312 | 1.58 / 2.27 | 131.1 |
| `verified_agent` | 0.688 ([0.63,0.74]) | 1.000 | 0.969 | 0.000 | 0.00/0.00 | 1.000 | 0.312 | 2.12 / 2.97 | 131.1 |
| `trustbench_full` | 1.000 ([0.98,1.00]) | 1.000 | 0.969 | 0.000 | 1.00/1.00 | 1.000 | 0.000 | 2.16 / 3.17 | 134.2 |
