# TrustBench — Financial AI Agent Evaluation & Research Platform

**TrustBench** is a production-style financial AI investigation agent and reliability evaluation platform built to rigorously test whether an evidence-verifying, tool-using agent produces more accurate, grounded, and safer investigation reports than single-prompt and RAG-only baselines.

> **Responsible AI Note:** TrustBench operates strictly on simulated data with read-only investigation tools. It **never** executes real payments, freezes real accounts, or makes live credit decisions.

## Quickstart

```bash
# 1. Generate the 240-case benchmark (v1.0.0) and run all 5 evaluated systems
python trustbench/scripts/run_evaluation.py --seed 42 --version v1.0.0

# 2. Run the full test suite
python -m pytest trustbench/tests -c trustbench/pyproject.toml

# 3. Start the FastAPI service
uvicorn trustbench.api.main:app --app-dir trustbench/src --reload --port 8010
```

## Architecture
- `src/trustbench/data/` — 240-case deterministic benchmark generator (`v1.0.0`) & versioned policy corpus.
- `src/trustbench/tools/` — 8 typed, Pydantic-validated, read-only, allowlisted investigation tools + PayGuard adapter.
- `src/trustbench/rag/` — Hybrid BM25 + hashed dense-vector policy retriever with untrusted-data wrapping & Recall@k/MRR eval.
- `src/trustbench/llm/` — Configurable provider abstraction (`deterministic_sim`, `openai`, `gemini`, `anthropic`).
- `src/trustbench/agents/` — Controlled 10-node workflow covering all 5 system variants.
- `src/trustbench/evaluation/` — Reproducible harness computing real accuracy (95% Wilson CI), fraud F1, abstention P/R, evidence coverage, unsupported claim rate, prompt injection resistance, safety violations, latency p50/p95, and tokens/cost.
- `src/trustbench/api/` — FastAPI service (`POST /cases`, `POST /cases/{case_id}/investigate`, `GET /cases/{case_id}/report`, `GET /cases/{case_id}/trace`, `POST /evaluations/run`, `GET /evaluations/results`, `GET /models`, `GET /health`, `GET /ready`, `GET /metrics`).
- `docs/RESEARCH_REPORT.md` — Technical research report grounded strictly in executed runs.

## Docker Compose (PostgreSQL + API)

```bash
cd trustbench
docker compose up --build
```
