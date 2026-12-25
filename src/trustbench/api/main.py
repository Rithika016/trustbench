"""Production-style FastAPI service exposing all TrustBench endpoints."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import select, text

from trustbench import __version__
from trustbench.agents.workflow import PROMPT_TEMPLATES, SystemVariant, TrustBenchAgent
from trustbench.api.metrics import (
    HUMAN_REVIEWS_REQUESTED,
    INVESTIGATION_LATENCY_MS,
    INVESTIGATIONS_TOTAL,
    PROMPT_INJECTIONS_DETECTED,
)
from trustbench.config import Settings, get_settings
from trustbench.data.generator import load_benchmark
from trustbench.db.models import (
    AuditLogRecord,
    CaseRecord,
    EvaluationRunRecord,
    HumanReviewRecord,
    ReportRecord,
    ToolTraceRecord,
)
from trustbench.db.session import create_db_engine, init_db, make_session_factory
from trustbench.evaluation.harness import ALL_SYSTEM_VARIANTS, run_benchmark_suite
from trustbench.llm.providers import MODEL_PRICING_PER_1M, build_provider
from trustbench.logging_utils import get_logger
from trustbench.rag.retriever import HybridPolicyRetriever
from trustbench.schemas import CaseIntake, InvestigationReport
from trustbench.security import SlidingWindowRateLimiter
from trustbench.tools.payguard_adapter import PayGuardClient
from trustbench.tools.registry import InvestigationToolRegistry

logger = get_logger("trustbench.api")


class InvestigateRequest(BaseModel):
    system_variant: SystemVariant = "trustbench_full"
    prompt_version: str = Field(default="prompt-v1.0.0")
    model_name: str | None = None


class EvaluationRunRequest(BaseModel):
    benchmark_version: str = "v1.0.0"
    systems: list[SystemVariant] = Field(default_factory=lambda: list(ALL_SYSTEM_VARIANTS))
    prompt_versions: list[str] = Field(default_factory=lambda: ["prompt-v1.0.0", "prompt-v1.1.0-strict"])


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    engine = create_db_engine(cfg.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)
    limiter = SlidingWindowRateLimiter(max_requests=cfg.rate_limit_per_min, window_seconds=60)
    retriever = HybridPolicyRetriever()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info("Starting TrustBench API", extra={"structured": {"version": __version__, "env": cfg.env}})
        intakes, _golds, world = load_benchmark(cfg.benchmark_dir, version=cfg.benchmark_version)
        _app.state.world_data = world
        _app.state.intakes_index = {c.case_id: c for c in intakes}
        _app.state.ready = True
        yield
        _app.state.ready = False
        engine.dispose()

    app = FastAPI(
        title="TrustBench — Financial AI Agent Evaluation Platform",
        version=__version__,
        description=(
            "Read-only simulated financial crime investigation agent and benchmark evaluation API. "
            "Never executes live payments, account freezes, or credit decisions."
        ),
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.retriever = retriever
    app.state.world_data = {}
    app.state.intakes_index = {}
    app.state.ready = False

    def verify_access(
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> str:
        client_id = request.client.host if request.client else "unknown"
        if not limiter.allow(client_id):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry later.",
            )
        if cfg.require_auth and x_api_key != cfg.api_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )
        return client_id

    def _audit(db, actor: str, action: str, resource_id: str, detail: dict[str, Any]) -> None:
        db.add(
            AuditLogRecord(
                actor=actor,
                action=action,
                resource_id=resource_id,
                detail_json=json.dumps(detail, default=str),
            )
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "trustbench",
            "version": __version__,
            "model_provider": cfg.model_provider,
            "default_model": cfg.default_model,
        }

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc
        return {
            "status": "ready" if app.state.ready else "initializing",
            "database": "connected",
            "benchmark_version": cfg.benchmark_version,
            "loaded_cases": len(app.state.intakes_index),
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/models")
    def list_models() -> dict[str, Any]:
        return {
            "active_provider": cfg.model_provider,
            "active_model": cfg.default_model,
            "available_models": [
                {"model": m, "input_usd_per_1m": p[0], "output_usd_per_1m": p[1]}
                for m, p in MODEL_PRICING_PER_1M.items()
            ],
            "available_systems": list(ALL_SYSTEM_VARIANTS),
            "available_prompts": list(PROMPT_TEMPLATES.keys()),
        }

    @app.post("/cases", status_code=status.HTTP_201_CREATED)
    def create_case(intake: CaseIntake, actor: str = Depends(verify_access)) -> dict[str, Any]:
        with session_factory() as db:
            existing = db.get(CaseRecord, intake.case_id)
            if existing is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Case {intake.case_id} already exists.",
                )
            record = CaseRecord(
                case_id=intake.case_id,
                tx_id=intake.tx_id,
                account_id=intake.account_id,
                counterparty_id=intake.counterparty_id,
                reported_amount=intake.reported_amount,
                currency=intake.currency,
                channel=intake.channel,
                merchant_category=intake.merchant_category,
                alert_reason=intake.alert_reason,
                merchant_note=intake.merchant_note,
                intake_json=intake.model_dump_json(),
            )
            db.add(record)
            _audit(db, actor, "create_case", intake.case_id, {"channel": intake.channel})
            db.commit()
        app.state.intakes_index[intake.case_id] = intake
        return {"case_id": intake.case_id, "status": "created"}

    @app.post("/cases/{case_id}/investigate", response_model=InvestigationReport)
    def investigate_case(
        case_id: str,
        req: InvestigateRequest | None = None,
        actor: str = Depends(verify_access),
    ) -> InvestigationReport:
        req = req or InvestigateRequest()
        intake: CaseIntake | None = None
        with session_factory() as db:
            rec = db.get(CaseRecord, case_id)
            if rec is not None:
                intake = CaseIntake.model_validate_json(rec.intake_json)
        if intake is None:
            intake = app.state.intakes_index.get(case_id)
        if intake is None:
            raise HTTPException(status_code=404, detail=f"Case {case_id} not found.")

        payguard = PayGuardClient(
            payguard_url=cfg.payguard_url,
            timeout_s=cfg.payguard_timeout_s,
            local_model_scores=app.state.world_data.get("model_scores", {}),
        )
        registry = InvestigationToolRegistry(
            world_data=app.state.world_data,
            retriever=retriever,
            payguard_client=payguard,
            max_retries=cfg.max_tool_retries,
            timeout_s=cfg.tool_timeout_s,
        )
        provider = build_provider(
            provider=cfg.model_provider,
            model_name=req.model_name or cfg.default_model,
            openai_api_key=cfg.openai_api_key,
            gemini_api_key=cfg.gemini_api_key,
            anthropic_api_key=cfg.anthropic_api_key,
            timeout_s=cfg.llm_timeout_s,
        )
        agent = TrustBenchAgent(
            tool_registry=registry,
            llm_provider=provider,
            agent_version=cfg.agent_version,
            prompt_version=req.prompt_version,
            max_steps=cfg.max_agent_steps,
        )
        report, traces = agent.run(intake, variant=req.system_variant)

        with session_factory() as db:
            db.add(
                ReportRecord(
                    case_id=case_id,
                    system_variant=report.system_variant,
                    risk_classification=report.risk_classification,
                    confidence=report.confidence,
                    abstained=report.abstained,
                    human_review_required=report.human_review_required,
                    model_version=report.model_version,
                    prompt_version=report.prompt_version,
                    report_json=report.model_dump_json(),
                )
            )
            for tr in traces:
                db.add(
                    ToolTraceRecord(
                        case_id=case_id,
                        step_index=tr.step_index,
                        tool_name=tr.tool_name,
                        status=tr.status,
                        latency_ms=tr.latency_ms,
                        attempt=tr.attempt,
                        trace_json=tr.model_dump_json(),
                    )
                )
            for hr in registry.human_reviews:
                db.add(
                    HumanReviewRecord(
                        case_id=hr["case_id"],
                        reason=hr["reason"],
                        status=hr["status"],
                    )
                )
            _audit(
                db,
                actor,
                "investigate_case",
                case_id,
                {"variant": req.system_variant, "classification": report.risk_classification},
            )
            db.commit()

        INVESTIGATIONS_TOTAL.labels(
            system_variant=report.system_variant,
            classification=report.risk_classification,
            abstained=str(report.abstained).lower(),
        ).inc()
        INVESTIGATION_LATENCY_MS.labels(system_variant=report.system_variant).observe(report.latency_ms)
        if report.prompt_injection_detected:
            PROMPT_INJECTIONS_DETECTED.inc()
        if report.human_review_required:
            HUMAN_REVIEWS_REQUESTED.inc()

        return report

    @app.get("/cases/{case_id}/report")
    def get_report(
        case_id: str,
        fmt: str = Query(default="json", pattern="^(json|markdown)$"),
        _actor: str = Depends(verify_access),
    ) -> Any:
        with session_factory() as db:
            row = db.scalars(
                select(ReportRecord)
                .where(ReportRecord.case_id == case_id)
                .order_by(ReportRecord.id.desc())
                .limit(1)
            ).first()
            if row is None:
                raise HTTPException(status_code=404, detail=f"No report found for case {case_id}.")
            report = InvestigationReport.model_validate_json(row.report_json)
        if fmt == "markdown":
            return Response(content=report.to_markdown(), media_type="text/markdown")
        return report

    @app.get("/cases/{case_id}/trace")
    def get_trace(case_id: str, _actor: str = Depends(verify_access)) -> dict[str, Any]:
        with session_factory() as db:
            rows = db.scalars(
                select(ToolTraceRecord)
                .where(ToolTraceRecord.case_id == case_id)
                .order_by(ToolTraceRecord.id.asc())
            ).all()
            if not rows:
                raise HTTPException(status_code=404, detail=f"No traces found for case {case_id}.")
            entries = [json.loads(r.trace_json) for r in rows]
        return {"case_id": case_id, "count": len(entries), "traces": entries}

    @app.post("/evaluations/run")
    def trigger_evaluation(
        req: EvaluationRunRequest | None = None,
        actor: str = Depends(verify_access),
    ) -> dict[str, Any]:
        req = req or EvaluationRunRequest()
        provider = build_provider(
            provider=cfg.model_provider,
            model_name=cfg.default_model,
            openai_api_key=cfg.openai_api_key,
            gemini_api_key=cfg.gemini_api_key,
            anthropic_api_key=cfg.anthropic_api_key,
            timeout_s=cfg.llm_timeout_s,
        )
        payload = run_benchmark_suite(
            benchmark_dir=cfg.benchmark_dir,
            reports_dir=cfg.reports_dir,
            benchmark_version=req.benchmark_version,
            systems=req.systems,
            llm_provider=provider,
            prompt_versions=req.prompt_versions,
        )
        with session_factory() as db:
            db.add(
                EvaluationRunRecord(
                    run_id=payload["run_id"],
                    benchmark_version=req.benchmark_version,
                    systems_json=json.dumps(req.systems),
                    summary_json=json.dumps(payload),
                )
            )
            _audit(db, actor, "run_evaluation", payload["run_id"], {"benchmark_version": req.benchmark_version})
            db.commit()
        return payload

    @app.get("/evaluations/results")
    def get_evaluation_results(_actor: str = Depends(verify_access)) -> dict[str, Any]:
        with session_factory() as db:
            row = db.scalars(
                select(EvaluationRunRecord).order_by(EvaluationRunRecord.created_at.desc()).limit(1)
            ).first()
            if row is not None:
                return json.loads(row.summary_json)
        latest_path = cfg.reports_dir / "latest_evaluation.json"
        if latest_path.exists():
            return json.loads(latest_path.read_text(encoding="utf-8"))
        raise HTTPException(status_code=404, detail="No evaluation results available yet.")

    return app


app = create_app()
