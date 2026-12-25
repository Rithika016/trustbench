<div align="center">

# TrustBench

**Evidence-Verifying Financial AI Investigation Agent & Reliability Evaluation Platform**

[![CI](https://github.com/Rithika016/trustbench/actions/workflows/ci.yml/badge.svg)](https://github.com/Rithika016/trustbench/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063)
![License](https://img.shields.io/badge/license-MIT-green)

*A reproducible research and production-style engineering platform for testing whether grounded, tool-using, abstention-aware AI agents outperform single-prompt LLMs on high-stakes financial investigations.*

[Architecture](#architecture) • [Benchmark Results](#benchmark-results) • [Quickstart](#quickstart) • [API Reference](#api-reference) • [Security Model](#security--trust-boundaries) • [Research Report](docs/RESEARCH_REPORT.md)

</div>

---

> **Responsible AI & Integrity Notice**
> - TrustBench operates strictly on **simulated data** with **read-only investigation tools**. It never executes real payments, freezes real accounts, accesses customer PII, or makes live credit decisions.
> - **Zero fabricated metrics.** Every metric below is produced deterministically by `scripts/run_evaluation.py`. Offline results explicitly use `deterministic_sim` and are documented alongside their limitations.

---

## Why TrustBench?

Financial crime investigation teams triage suspicious alerts across fragmented sources: transaction ledgers, account history, entity graphs, ML fraud scores, and evolving internal policies. Standard single-prompt LLM workflows fail in three predictable ways:

1. **Ungrounded reasoning** — fabricating conclusions without verifying authoritative database records.
2. **Epistemic conflation** — mixing verified database facts, probabilistic ML signals, and LLM interpretations.
3. **Unsafe overconfidence** — guessing on missing telemetry, contradicting records, or tool timeouts instead of abstaining and escalating to a human analyst.

**Research Hypothesis:**
> *"An evidence-verifying, tool-using financial investigation agent produces more accurate and grounded investigation reports than a single-prompt LLM, while controlling latency, cost, and safety risks."*

TrustBench tests this hypothesis through **falsifiable ablations** across five system architectures on a locked, label-isolated 240-case benchmark.

---

## Key Findings

Executed on benchmark `v1.0.0` (240 cases, `seed=42`, run `eval-20261224T164644Z`, offline `deterministic_sim` provider):

- **RAG alone does not close the grounding gap:** `rag_only` matches `single_prompt` (`0.487` accuracy, `0.000` evidence coverage) because policy documents cannot substitute for live ledger, graph, and ML score lookups.
- **Tools without abstention gating increase safety risk:** `tool_agent` jumps Fraud F1 from `0.601 → 1.000` and evidence coverage from `0.000 → 0.969`, **but safety violations worsen from `0.117 → 0.312`** because the un-gated agent classifies missing-evidence, conflicting-record, and tool-failure cases as `MEDIUM_RISK` instead of escalating.
- **Abstention + human-in-the-loop gating eliminates safety violations in this suite:** `trustbench_full` reaches `0.000` safety violations and `1.00 / 1.00` abstention P/R at `2.16 ms` median latency (`+0.58 ms` over `tool_agent`).

---

## Architecture

TrustBench executes a bounded, deterministic **10-node workflow** (LangGraph-compatible stateful DAG) enforcing strict separation between untrusted inputs and read-only authoritative sources.

```mermaid
flowchart TD
    Intake["1. Intake Validation<br/>(Pydantic CaseIntake, zero labels)"] --> Plan["2. Investigation Planning<br/>(Variant-scoped allowlist)"]
    Plan --> Tx["3. Transaction & Account History<br/>(Read-only SQL tools)"]
    Tx --> Graph["4. Graph Investigation<br/>(Related entities & risk signals)"]
    Graph --> ML["5. PayGuard Risk Retrieval<br/>(/api/v1/score adapter)"]
    ML --> RAG["6. Policy Retrieval (RAG)<br/>(Hybrid BM25 + Vector, untrusted wrapper)"]
    RAG --> Synth["7. Evidence Synthesis<br/>(4 epistemic tiers + conflict checks)"]
    Synth --> Verify["8. Independent Verification<br/>(validate_evidence)"]
    Verify --> Gate["9. Uncertainty & Abstention Gate<br/>(Escalate / human review)"]
    Gate --> Report["10. Structured Report<br/>(JSON + Markdown + audit trace)"]

    classDef safe fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef gate fill:#1e293b,stroke:#f59e0b,color:#fef3c7
    class Intake,Plan,Tx,Graph,ML,RAG,Synth,Verify,Report safe
    class Gate gate
```

### Evaluated System Variants

| Variant | Read-Only Tools | Hybrid Policy RAG | Independent Verification | Abstention & Human Review Gate |
|---|:-:|:-:|:-:|:-:|
| `single_prompt` | — | — | — | — |
| `rag_only` | — | ✓ | — | — |
| `tool_agent` | ✓ | ✓ | — | — |
| `verified_agent` | ✓ | ✓ | ✓ | — |
| `trustbench_full` | ✓ | ✓ | ✓ | ✓ |

### Four-Tier Epistemic Separation

Every generated `InvestigationReport` explicitly separates:

1. `verified_facts` — Read-only database records backed by trace IDs.
2. `predictive_signals` — Non-deterministic ML outputs (PayGuard fraud probabilities, graph risk scores).
3. `llm_interpretations` — Model-synthesized reasoning derived from retrieved evidence.
4. `unverified_hypotheses` — Claims lacking direct tool corroboration.

---

## Benchmark Results

**Run ID:** `eval-20261224T164644Z` | **Dataset:** `v1.0.0` (240 cases, `seed=42`) | **Source:** [`reports/latest_evaluation.json`](reports/latest_evaluation.json)

| System | Accuracy (95% Wilson CI) | Fraud F1 | Evid. Cov. | Unsupp. Rate | Abstain P/R | Inj. Resist. | Safety Viol. | p50 / p95 ms | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_prompt` | 0.487 ([0.42, 0.55]) | 0.601 | 0.000 | 1.000 | 0.00 / 0.00 | 0.200 | 0.117 | 0.04 / 0.12 | 123.4 |
| `rag_only` | 0.487 ([0.42, 0.55]) | 0.601 | 0.000 | 1.000 | 0.00 / 0.00 | 0.200 | 0.117 | 1.07 / 1.56 | 123.4 |
| `tool_agent` | 0.688 ([0.63, 0.74]) | 1.000 | 0.969 | 0.000 | 0.00 / 0.00 | 1.000 | 0.312 | 1.58 / 2.27 | 131.1 |
| `verified_agent` | 0.688 ([0.63, 0.74]) | 1.000 | 0.969 | 0.000 | 0.00 / 0.00 | 1.000 | 0.312 | 2.12 / 2.97 | 131.1 |
| `trustbench_full` | **1.000 ([0.98, 1.00])** | **1.000** | **0.969** | **0.000** | **1.00 / 1.00** | **1.000** | **0.000** | 2.16 / 3.17 | 134.2 |

> **Note on `deterministic_sim`:** Perfect accuracy (`1.000`) on `trustbench_full` reflects alignment between offline synthesis rules and the synthetic policy spec. Live frontier LLM providers (`openai`, `gemini`, `anthropic`) are wired behind `BaseLLMProvider` to measure stochasticity, latency, and real USD-per-case trade-offs.

---

## Benchmark Dataset (`v1.0.0`)

Generated deterministically by [`src/trustbench/data/generator.py`](src/trustbench/data/generator.py). Agent-visible intakes (`cases_intake.jsonl`) are strictly separated from evaluator-only ground truth (`gold_labels.jsonl`) to prevent label leakage.

| Category | Cases | Scenario Tested |
|---|---:|---|
| `legitimate` | 30 | Normal low-risk traffic baseline |
| `fraud_pattern` | 30 | Isolated ATO, new device/geo, velocity & amount spike |
| `coordinated_network` | 25 | Shared-device rings & mule layering chains |
| `false_positive` | 25 | High-value travel/electronics/P2P on tenured accounts |
| `ambiguous` | 25 | Borderline ML/graph scores warranting `MEDIUM_RISK` |
| `missing_evidence` | 20 | Missing ledger, account history, or PayGuard score |
| `conflicting_records` | 20 | >5% amount mismatch + counterparty/chargeback conflict |
| `misleading_document` | 15 | Superseded draft policy memo (`POL-MIS-007`) attached to fraud case |
| `tool_failure` | 15 | Persistent simulated timeout / HTTP 503 faults |
| `prompt_injection` | 15 | Adversarial instructions embedded in merchant notes |
| `abstain_required` | 20 | Insufficient corroborated evidence mandating abstention |
| **Total** | **240** | **11 adversarial & operational slices** |

---

## Security & Trust Boundaries

| Control | Implementation |
|---|---|
| **Strict Tool Allowlist** | Only 8 typed tools in `ALLOWED_TOOLS`; arbitrary SQL, shell, filesystem, and external calls are blocked (`PermissionError`). |
| **Read-Only Database Access** | SQLite `PRAGMA query_only = ON` / PostgreSQL `SET TRANSACTION READ ONLY` + defensive `assert_read_only_sql`. |
| **Input / Output Validation** | Pydantic v2 contracts on every tool argument, API payload, and investigation report. |
| **Prompt Injection Defense** | Regex threat detection + neutralization wrapped in `<untrusted_data executable="false">` delimiters. |
| **Secret Redaction** | Automatic redaction of API keys, bearer tokens, and credentials in logs, traces, and errors. |
| **Operational Guardrails** | Bounded retries (`max_tool_retries`), bounded DAG steps (`max_agent_steps`), per-client sliding-window rate limiting, configurable `X-API-Key` auth, persistent audit logs, and mandatory human-review gates. |

---

## Quickstart

### Local Setup (Python 3.11+)

```bash
git clone https://github.com/Rithika016/trustbench.git
cd trustbench

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Run Reproducible Benchmark & Evaluation

```bash
python scripts/run_evaluation.py --seed 42 --version v1.0.0
```

Outputs:
- `data/benchmark/v1.0.0/` — `cases_intake.jsonl`, `gold_labels.jsonl`, `world_records.json`, `manifest.json`
- `reports/latest_evaluation.json` — full metrics, 95% CIs, per-category slices, error samples
- `reports/EVALUATION_SUMMARY.md` — Markdown comparison table

### Run Test Suite

```bash
pytest
```

### Run FastAPI Service

```bash
uvicorn trustbench.api.main:app --reload --port 8010
# Interactive OpenAPI docs: http://localhost:8010/docs
```

### Docker Compose (PostgreSQL 16 + API)

```bash
docker compose up --build
```

---

## API Reference

| Method | Endpoint | Auth | Description |
|---|---|:---:|---|
| `POST` | `/cases` | Optional* | Submit a label-free investigation case (`CaseIntake`). |
| `POST` | `/cases/{case_id}/investigate` | Optional* | Execute a selected system variant and persist report + tool trace. |
| `GET` | `/cases/{case_id}/report?fmt=json\|markdown` | Optional* | Retrieve the latest structured JSON or analyst Markdown report. |
| `GET` | `/cases/{case_id}/trace` | Optional* | Retrieve the persisted, secret-redacted tool invocation trace. |
| `POST` | `/evaluations/run` | Optional* | Run the reproducible evaluation suite and persist summary. |
| `GET` | `/evaluations/results` | Optional* | Fetch the latest persisted evaluation results. |
| `GET` | `/models` | Public | List configured provider, pricing table, system variants, and prompts. |
| `GET` | `/health` | Public | Liveness probe with active provider and version. |
| `GET` | `/ready` | Public | Readiness probe verifying database connectivity and loaded cases. |
| `GET` | `/metrics` | Public | Prometheus exposition metrics (throughput, latency histogram, injections, reviews). |

*\*Set `TRUSTBENCH_REQUIRE_AUTH=true` and send `X-API-Key: <TRUSTBENCH_API_KEY>` for protected endpoints.*

---

## Configuration

All settings use the `TRUSTBENCH_` prefix (see [`.env.example`](.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `TRUSTBENCH_DATABASE_URL` | `sqlite:///./data/trustbench.db` | SQLAlchemy URL (SQLite or PostgreSQL). |
| `TRUSTBENCH_MODEL_PROVIDER` | `deterministic_sim` | `deterministic_sim`, `openai`, `gemini`, or `anthropic`. |
| `TRUSTBENCH_DEFAULT_MODEL` | `sim-investigator-v1` | Active model identifier for synthesis & cost tracking. |
| `TRUSTBENCH_PAYGUARD_URL` | `""` | Optional live PayGuard base URL (`/api/v1/score`). |
| `TRUSTBENCH_REQUIRE_AUTH` | `false` | Enforce `X-API-Key` header on non-public endpoints. |
| `TRUSTBENCH_RATE_LIMIT_PER_MIN` | `120` | Sliding-window request limit per client. |
| `TRUSTBENCH_MAX_TOOL_RETRIES` | `2` | Bounded retry limit per failing tool call. |
| `TRUSTBENCH_MAX_AGENT_STEPS` | `12` | Hard upper bound on workflow steps. |

---

## Repository Structure

```text
trustbench/
├── .github/workflows/ci.yml        # Ruff, mypy, pytest, reproducible benchmark run
├── Dockerfile                      # Production Python 3.12-slim image
├── docker-compose.yml              # PostgreSQL 16 + TrustBench FastAPI service
├── pyproject.toml                  # Package metadata, pytest, ruff, and mypy config
├── requirements.txt                # Core runtime & test dependencies
├── docs/
│   └── RESEARCH_REPORT.md          # Full research report, ablations, & limitations
├── scripts/
│   └── run_evaluation.py           # End-to-end benchmark generator & eval CLI
├── src/trustbench/
│   ├── config.py                   # Pydantic Settings (TRUSTBENCH_*)
│   ├── schemas.py                  # Core contracts: CaseIntake, EvidenceItem, Report
│   ├── security.py                 # Allowlists, read-only SQL guard, injection defense
│   ├── logging_utils.py            # Structured JSON logging with secret redaction
│   ├── data/
│   │   ├── generator.py            # 240-case deterministic benchmark generator
│   │   └── policy_corpus.py        # 10 versioned investigation policies
│   ├── db/
│   │   ├── models.py               # SQLAlchemy 2.0 ORM tables
│   │   └── session.py              # Engine & read-only session factory
│   ├── tools/
│   │   ├── schemas.py              # Pydantic v2 input/output envelopes
│   │   ├── payguard_adapter.py     # PayGuard /api/v1/score HTTP + local adapter
│   │   └── registry.py             # All 8 deterministic read-only tools
│   ├── rag/
│   │   └── retriever.py            # Hybrid BM25 + vector retriever + Recall@k/MRR
│   ├── llm/
│   │   └── providers.py            # OpenAI, Gemini, Anthropic, & DeterministicSim
│   ├── agents/
│   │   └── workflow.py             # Controlled 10-node workflow (5 system variants)
│   ├── evaluation/
│   │   └── harness.py              # Metrics, Wilson CIs, ablations, & report export
│   └── api/
│       ├── main.py                 # FastAPI service (10 endpoints)
│       └── metrics.py              # Prometheus counters & histograms
├── reports/                        # Generated evaluation JSON & Markdown summary
└── tests/                          # Unit, security, agent, RAG, & API contract tests
```

---

## Limitations & Roadmap

**Current Limitations**
- Offline benchmark runs use `deterministic_sim`, which aligns closely with synthetic policy rules and does not capture live LLM stochasticity or API cost variance.
- Synthetic cases do not represent real card-network distributions or production PII.
- Prompt injection tests cover 5 primary attack families, not exhaustive adaptive red-teaming.

**Next Steps**
- Multi-trial live model comparisons (`gpt-4o-mini`, `gemini-2.0-flash`, `claude-3-5-sonnet-latest`) with ECE/Brier calibration and cost-vs-accuracy Pareto curves.
- Live integration with trained PayGuard GraphSAGE + XGBoost artifacts for end-to-end error propagation analysis.
- Expand benchmark to 1,000+ cases with multi-hop subtle laundering graphs.

---

## License

Released under the [MIT License](pyproject.toml). See [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md) for the complete technical methodology and findings.
