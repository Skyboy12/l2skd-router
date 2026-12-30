"""Tests for login auth, scrypt hashing, session cookies, rate limiting, security headers, and client keys."""

from __future__ import annotations

from fastapi.testclient import TestClient

from l2skd_router.auth import hash_password, verify_password
from l2skd_router.config import Settings
from l2skd_router.db import RouterDB
from l2skd_router.main import create_app


def _make_client(**overrides) -> TestClient:
    cfg = Settings(
        DB_PATH=":memory:",
        ROUTER_API_KEYS="sk-env-master-key",
        ADMIN_USERNAME="admin",
        ADMIN_TOKEN="super-secret-admin-token",
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="",
        LOGIN_RATE_LIMIT_MAX=3,
        LOGIN_RATE_LIMIT_WINDOW_S=600,
        **overrides,
    )
    db = RouterDB(":memory:")
    app = create_app(settings=cfg, db=db)
    return TestClient(app)


def test_scrypt_password_roundtrip():
    h = hash_password("correct-horse-battery-staple")
    assert verify_password("correct-horse-battery-staple", h)
    assert not verify_password("wrong-password", h)


def test_admin_redirect_and_login_flow_with_security_headers():
    with _make_client() as client:
        r = client.get("/admin", follow_redirects=False)
        assert r.status_code == 302
        assert r.headers["location"] == "/login"

        login_page = client.get("/login")
        assert login_page.status_code == 200
        assert login_page.headers["x-content-type-options"] == "nosniff"
        assert login_page.headers["x-frame-options"] == "DENY"
        assert "script-src 'self'" in login_page.headers["content-security-policy"]

        # Unauthenticated API call returns 401
        assert client.get("/admin/api/status").status_code == 401

        # Valid login sets HttpOnly cookie
        ok = client.post(
            "/admin/api/auth/login",
            json={"username": "admin", "password": "super-secret-admin-token"},
        )
        assert ok.status_code == 200
        set_cookie = ok.headers.get("set-cookie", "").lower()
        assert "httponly" in set_cookie
        assert "l2skd_session=" in set_cookie

        # Now /admin and /admin/api/status succeed via cookie
        assert client.get("/admin", follow_redirects=False).status_code == 200
        st = client.get("/admin/api/status")
        assert st.status_code == 200
        assert st.json()["version"] == "0.2.2"

        # Logout invalidates cookie
        assert client.post("/admin/api/auth/logout").status_code == 200
        assert client.get("/admin/api/status").status_code == 401


def test_login_rate_limiter_blocks_after_threshold():
    with _make_client() as client:
        for _ in range(3):
            r = client.post(
                "/admin/api/auth/login",
                json={"username": "admin", "password": "wrong"},
            )
            assert r.status_code == 401
        blocked = client.post(
            "/admin/api/auth/login",
            json={"username": "admin", "password": "wrong"},
        )
        assert blocked.status_code == 429
        assert "retry-after" in blocked.headers


def test_password_change_overrides_admin_token():
    with _make_client() as client:
        r = client.post(
            "/admin/api/auth/login",
            json={"username": "admin", "password": "super-secret-admin-token"},
        )
        assert r.status_code == 200

        chg = client.post(
            "/admin/api/auth/password",
            json={
                "current_password": "super-secret-admin-token",
                "new_password": "new-strong-password-123",
            },
        )
        assert chg.status_code == 200
        client.post("/admin/api/auth/logout")

        # Old token no longer logs in through UI login
        old = client.post(
            "/admin/api/auth/login",
            json={"username": "admin", "password": "super-secret-admin-token"},
        )
        assert old.status_code == 401

        # New password works
        new = client.post(
            "/admin/api/auth/login",
            json={"username": "admin", "password": "new-strong-password-123"},
        )
        assert new.status_code == 200


def test_client_key_mint_rpm_limit_and_model_allowlist():
    with _make_client() as client:
        headers = {"X-Admin-Token": "super-secret-admin-token"}
        created = client.post(
            "/admin/api/client-keys",
            headers=headers,
            json={"name": "bot-app", "rpm_limit": 2, "allowed_models": ["balanced"]},
        )
        assert created.status_code == 201
        data = created.json()
        raw_key = data["api_key"]
        assert raw_key.startswith("sk-l2skd-")

        # Prefix listed, plaintext never returned again
        listed = client.get("/admin/api/client-keys", headers=headers).json()["client_keys"]
        assert len(listed) == 1
        assert "api_key" not in listed[0]

        # 2 allowed requests succeed
        auth_h = {"Authorization": f"Bearer {raw_key}"}
        assert client.get("/v1/models", headers=auth_h).status_code == 200
        assert client.get("/v1/models", headers=auth_h).status_code == 200
        # 3rd request hits RPM limit
        limited = client.get("/v1/models", headers=auth_h)
        assert limited.status_code == 429
        assert "retry-after" in limited.headers

        # Delete client key
        assert client.delete(f"/admin/api/client-keys/{data['id']}", headers=headers).status_code == 200
        assert client.get("/v1/models", headers=auth_h).status_code == 401
