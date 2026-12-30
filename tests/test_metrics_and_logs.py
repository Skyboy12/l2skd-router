"""Tests for 24h metrics, filtered logs, CSV export, bulk key import, and Prometheus /metrics."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from l2skd_router.config import Settings
from l2skd_router.db import RouterDB
from l2skd_router.main import create_app


def test_metrics_logs_filter_csv_and_prometheus():
    cfg = Settings(
        DB_PATH=":memory:",
        ROUTER_API_KEYS="sk-test",
        ADMIN_TOKEN="adm-secret",
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="",
    )
    db = RouterDB(":memory:")
    db.add_key("AIzaKeyAlpha11111111", label="alpha")
    now = time.time()
    lid = db.log_request(
        endpoint="/v1/chat/completions",
        requested_model="auto",
        routed_model="gemini-3.5-flash-lite",
        tier="balanced",
        transport="rest",
        classifier="guard",
        key_label="alpha",
        client_key_name="app-a",
        status_code=200,
        latency_ms=420,
        prompt_tokens=100,
        completion_tokens=0,
        ts=now - 300,
    )
    db.update_request_log_tokens(lid, completion_tokens=55, latency_ms=480)
    db.log_request(
        endpoint="/v1/chat/completions",
        requested_model="smart",
        routed_model="gemini-3.8-flash",
        tier="smart",
        transport="rest",
        classifier="explicit",
        key_label="alpha",
        client_key_name="app-b",
        status_code=503,
        latency_ms=1200,
        error="upstream overloaded",
        ts=now - 60,
    )

    app = create_app(settings=cfg, db=db)
    headers = {"X-Admin-Token": "adm-secret"}
    with TestClient(app) as client:
        m = client.get("/admin/api/metrics", headers=headers)
        assert m.status_code == 200
        md = m.json()
        assert md["total_requests"] == 2
        assert md["error_requests"] == 1
        assert md["prompt_tokens"] == 100
        assert md["completion_tokens"] == 55
        assert len(md["hourly"]) == 24

        # Filtered logs
        errs = client.get("/admin/api/logs?status=error", headers=headers).json()["logs"]
        assert len(errs) == 1
        assert errs[0]["status_code"] == 503

        bal = client.get("/admin/api/logs?tier=balanced", headers=headers).json()["logs"]
        assert len(bal) == 1
        assert bal[0]["completion_tokens"] == 55

        # CSV export
        csv_resp = client.get("/admin/api/logs/export?tier=balanced", headers=headers)
        assert csv_resp.status_code == 200
        assert "text/csv" in csv_resp.headers["content-type"]
        assert "gemini-3.5-flash-lite" in csv_resp.text

        # Bulk import keys
        bulk = client.post(
            "/admin/api/keys/bulk",
            headers=headers,
            json={"raw_text": "# comment\nbeta=AIzaKeyBeta222222222\nAIzaKeyGamma33333333\nbeta2=AIzaKeyBeta222222222\n"},
        )
        assert bulk.status_code == 200
        bd = bulk.json()
        assert len(bd["added"]) == 2
        assert len(bd["skipped"]) == 1

        # Prometheus endpoint (requires auth when ADMIN_TOKEN is configured)
        prom = client.get("/metrics", headers=headers)
        assert prom.status_code == 200
        assert "l2skd_up 1" in prom.text
        assert "l2skd_requests_24h 2" in prom.text
