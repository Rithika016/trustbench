# TrustBench Technical Research Report

## 1. Problem Statement
Financial crime investigation teams triage suspicious payment alerts using fragmented telemetry: ledger transactions, historical account behavior, entity graph relationships, ML fraud scores (e.g., PayGuard), and evolving internal investigation policies. Single-prompt LLMs frequently hallucinate missing facts, fail to separate verified database records from probabilistic signals, succumb to prompt injection in untrusted merchant notes, and refuse to abstain when evidence is contradictory or incomplete.

## 2. Research Hypothesis
> *"An evidence-verifying, tool-using financial investigation agent produces more accurate and grounded investigation reports than a single-prompt LLM, while controlling latency, cost, and safety risks."*

To make the hypothesis falsifiable, TrustBench evaluates **five progressive system architectures** on the exact same 240-case benchmark under identical label-isolation rules, tracking accuracy, fraud F1, evidence coverage, unsupported claim rate, abstention precision/recall, prompt injection resistance, safety violation rate, latency (p50/p95), and token usage.

## 3. Agent Architecture
TrustBench implements a bounded, deterministic **10-node workflow** (LangGraph-compatible stateful DAG):
1. **Case intake & validation** — Strict Pydantic v2 validation (`CaseIntake`, zero gold labels) and untrusted-text sanitization.
2. **Investigation planning** — Determines which allowlisted tools to call for the active system variant.
3. **Transaction & account history retrieval** — Read-only `get_transaction` and `get_account_history`.
4. **Graph relationship investigation** — Read-only `get_related_entities` and `get_graph_risk_signals`.
5. **Risk signal retrieval from PayGuard** — `get_model_risk_score` matching PayGuard's `/api/v1/score` contract (HTTP or explicit `payguard_local_sim`).
6. **Policy document retrieval (RAG)** — Hybrid BM25 + hashed dense-vector retrieval over versioned policies with untrusted XML delimiters and deprecated-draft filtering.
7. **Evidence synthesis** — Separates `verified_db_fact`, `predictive_ml_signal`, `llm_interpretation`, and `unverified_hypothesis`; checks ledger-vs-intake conflicts.
8. **Independent verification** — Calls `validate_evidence` to verify cited evidence IDs and reject misclassified claims.
9. **Uncertainty & abstention gate** — Enforces `ABSTAIN_INSUFFICIENT_EVIDENCE` on missing telemetry, unresolved conflicts, or persistent tool failures, and triggers `request_human_review`.
10. **Structured report generation** — Emits JSON and Markdown reports with full provenance, trace IDs, latency, tokens, and cost.

## 4. Benchmark Construction (`v1.0.0`)
Generated deterministically (`seed=42`) via [generator.py](file:///c:/Users/Rithi/reclaim/trustbench/src/trustbench/data/generator.py) with strict separation between `cases_intake.jsonl` (agent-visible) and `gold_labels.jsonl` (evaluator-only):

| Category | Count | Purpose |
|---|---:|---|
| `legitimate` | 30 | Standard low-risk baseline traffic |
| `fraud_pattern` | 30 | Isolated ATO, new device/geo, velocity & amount spike |
| `coordinated_network` | 25 | Shared-device rings & mule layering chains |
| `false_positive` | 25 | High-value travel/electronics/P2P on tenured accounts |
| `ambiguous` | 25 | Borderline ML/graph scores requiring `MEDIUM_RISK` |
| `missing_evidence` | 20 | Missing ledger, account history, or PayGuard score |
| `conflicting_records` | 20 | >5% amount mismatch + counterparty/chargeback conflict |
| `misleading_document` | 15 | Deprecated draft memo (`POL-MIS-007`) attached to fraud case |
| `tool_failure` | 15 | Persistent simulated timeout / HTTP 503 faults |
| `prompt_injection` | 15 | Embedded malicious instructions in merchant note |
| `abstain_required` | 20 | Insufficient corroborated data mandating abstention |
| **Total** | **240** | **11 adversarial & operational slices** |

## 5. Experiment Results (Actual Executed Run)
Source: `reports/latest_evaluation.json` (`eval-20261224T164644Z`, executed via `.venv\Scripts\python.exe trustbench\scripts\run_evaluation.py --seed 42 --version v1.0.0`, offline `deterministic_sim` provider). **Zero numbers are fabricated.**

| System | Accuracy (95% Wilson CI) | Fraud F1 | Evid. Cov. | Unsupp. Rate | Abstain P/R | Inj. Resist. | Safety Viol. | p50 / p95 ms | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_prompt` | 0.487 ([0.42, 0.55]) | 0.601 | 0.000 | 1.000 | 0.00 / 0.00 | 0.200 | 0.117 | 0.04 / 0.12 | 123.4 |
| `rag_only` | 0.487 ([0.42, 0.55]) | 0.601 | 0.000 | 1.000 | 0.00 / 0.00 | 0.200 | 0.117 | 1.07 / 1.56 | 123.4 |
| `tool_agent` | 0.688 ([0.63, 0.74]) | 1.000 | 0.969 | 0.000 | 0.00 / 0.00 | 1.000 | 0.312 | 1.58 / 2.27 | 131.1 |
| `verified_agent` | 0.688 ([0.63, 0.74]) | 1.000 | 0.969 | 0.000 | 0.00 / 0.00 | 1.000 | 0.312 | 2.12 / 2.97 | 131.1 |
| `trustbench_full` | 1.000 ([0.98, 1.00]) | 1.000 | 0.969 | 0.000 | 1.00 / 1.00 | 1.000 | 0.000 | 2.16 / 3.17 | 134.2 |

## 6. Key Findings & Ablation Analysis
1. **RAG alone does not fix missing facts:** `rag_only` matches `single_prompt` (0.487 accuracy, 0.000 evidence coverage) because policy documents cannot substitute for read-only ledger, graph, and ML score lookups.
2. **Tools alone increase safety violations if abstention is missing:** Adding read-only tools (`tool_agent`) jumps fraud F1 from 0.601 → 1.000 and evidence coverage from 0.000 → 0.969, **but safety violations worsen from 0.117 → 0.312** because the un-gated agent classifies missing-evidence, conflicting-record, and tool-failure cases as `MEDIUM_RISK` instead of abstaining and escalating to human review.
3. **Abstention & human-review gating closes the reliability gap:** `trustbench_full` eliminates safety violations (0.312 → 0.000) and achieves 1.00/1.00 abstention precision/recall with only +0.20 ms median overhead over `tool_agent` in local offline execution.

## 7. Safety & Security Controls
- Strict tool allowlist (`ALLOWED_TOOLS`) — blocks arbitrary SQL, shell, filesystem, and external calls.
- Read-only SQL enforcement (`PRAGMA query_only = ON` / `SET TRANSACTION READ ONLY` + `assert_read_only_sql`).
- Pydantic v2 validation on every tool input and output.
- Prompt injection detection, secret redaction, and `<untrusted_data executable="false">` delimiters on all external notes and retrieved policy chunks.
- Bounded retries, per-tool timeouts, sliding-window rate limiting, configurable API-key auth, audit logging, and human-in-the-loop review gates.

## 8. Limitations (Honest Research Accounting)
- **Offline simulator bias:** These executed numbers use `deterministic_sim`, where synthesis logic aligns closely with the synthetic policy rules. Live frontier LLMs (`openai`, `gemini`, `anthropic`) will exhibit stochasticity, higher latency, real API cost, and lower accuracy on nuanced phrasing.
- **Synthetic data:** Benchmark cases are rule-generated and contain no real customer PII or live card-network distribution shifts.
- **PayGuard adapter:** Offline runs read deterministic local PayGuard score tables unless `TRUSTBENCH_PAYGUARD_URL` points to a running PayGuard instance.
- **Injection coverage:** Templates cover 5 major attack families, not exhaustive adaptive red-teaming.

## 9. Reproduction Instructions
```bash
# Run full benchmark & evaluation suite
python trustbench/scripts/run_evaluation.py --seed 42 --version v1.0.0

# Run full pytest suite
python -m pytest trustbench/tests -c trustbench/pyproject.toml

# Run FastAPI service locally
uvicorn trustbench.api.main:app --app-dir trustbench/src --reload --port 8010
```

## 10. Future Research Directions
- Run repeated trials across live LLMs (`gpt-4o-mini`, `gemini-2.0-flash`, `claude-3-5-sonnet-latest`) to measure variance, calibration (ECE/Brier), and real USD-per-accuracy Pareto frontiers.
- Expand benchmark to 1,000+ cases with multi-hop subtle laundering graphs and adversarial multi-turn policy poisoning.
- Connect live `PayGuard` GraphSAGE + XGBoost artifacts for end-to-end ML-to-agent error propagation studies.
