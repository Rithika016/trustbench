"""API contract tests for every required TrustBench FastAPI endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from trustbench.api.main import create_app
from trustbench.config import Settings


def _make_client(tmp_path: Path, require_auth: bool = False) -> TestClient:
    cfg = Settings(
        env="test",
        database_url=f"sqlite:///{(tmp_path / 'test_tb.db').as_posix()}",
        require_auth=require_auth,
        api_key="secret-test-key",
        reports_dir=tmp_path / "reports",
        benchmark_dir=tmp_path / "benchmark",
    )
    app = create_app(cfg)
    return TestClient(app)


def test_api_end_to_end_lifecycle(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["loaded_cases"] == 240

        models = client.get("/models")
        assert models.status_code == 200
        assert "trustbench_full" in models.json()["available_systems"]

        # Create a new case
        new_case = {
            "case_id": "CASE-TEST-001",
            "tx_id": "TX-999001",
            "account_id": "ACC-9990",
            "counterparty_id": "ENT-9990",
            "reported_amount": 420.0,
            "channel": "mobile",
            "merchant_category": "retail",
            "alert_reason": "API contract smoke test alert.",
        }
        created = client.post("/cases", json=new_case)
        assert created.status_code == 201
        assert client.post("/cases", json=new_case).status_code == 409

        # Investigate an existing benchmark case
        inv = client.post("/cases/CASE-0001/investigate", json={"system_variant": "trustbench_full"})
        assert inv.status_code == 200
        assert inv.json()["case_id"] == "CASE-0001"

        rep_json = client.get("/cases/CASE-0001/report")
        assert rep_json.status_code == 200
        rep_md = client.get("/cases/CASE-0001/report?fmt=markdown")
        assert rep_md.status_code == 200
        assert "# Investigation Report:" in rep_md.text

        trace = client.get("/cases/CASE-0001/trace")
        assert trace.status_code == 200
        assert trace.json()["count"] >= 5

        eval_run = client.post(
            "/evaluations/run",
            json={"benchmark_version": "v1.0.0", "systems": ["single_prompt", "trustbench_full"]},
        )
        assert eval_run.status_code == 200
        assert len(eval_run.json()["results"]) == 2

        eval_res = client.get("/evaluations/results")
        assert eval_res.status_code == 200
        assert eval_res.json()["run_id"] == eval_run.json()["run_id"]

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "trustbench_investigations_total" in metrics.text


def test_api_enforces_auth_when_enabled(tmp_path: Path) -> None:
    with _make_client(tmp_path, require_auth=True) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/evaluations/results").status_code == 401
        res = client.post(
            "/cases/CASE-0001/investigate",
            json={"system_variant": "trustbench_full"},
            headers={"X-API-Key": "secret-test-key"},
        )
        assert res.status_code == 200
