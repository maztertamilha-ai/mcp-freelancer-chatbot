"""FastAPI endpoint tests via TestClient — MCP, OAuth and LLM all mocked."""

import httpx
from fastapi.testclient import TestClient
from urllib.parse import parse_qs, urlparse

from backend import main
from backend.config import get_settings
from backend.oauth import OAuthError, OAuthManager

from .conftest import FakeLlm, FakeMcp, make_test_settings, mcp_client

TOKENS = {
    "access_token": "tok",
    "refresh_token": "rt",
    "expires_at": 4102444800.0,
    "scope": "hire:read hire:write",
}


def patch_tokens(monkeypatch, tokens):
    monkeypatch.setattr(main, "load_tokens", lambda *a, **k: tokens)
    monkeypatch.setattr(main, "delete_tokens", lambda *a, **k: True)


# --------------------------------------------------------------------- health


def test_health_reports_status(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, None)
    data = api_client.get("/api/health").json()
    assert data["status"] == "ok"
    assert data["mcp_connected"] is False
    assert data["llm_configured"] is True
    assert data["model"] == "gemini-test"


def test_health_reports_missing_llm_key(api_client, monkeypatch, settings):
    s = get_settings()
    old = s.gemini_api_key
    s.gemini_api_key = "your-google-gemini-api-key"
    try:
        data = api_client.get("/api/health").json()
    finally:
        s.gemini_api_key = old
    assert data["llm_configured"] is False


def test_home_serves_the_frontend(api_client):
    response = api_client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Freelancer AI" in response.text


# ------------------------------------------------------------------ mcp status


def test_mcp_status_unauthenticated(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, None)
    data = api_client.get("/api/mcp/status").json()
    assert data["authenticated"] is False
    assert data["token_expires_at"] is None
    assert data["scopes"] == []
    assert data["tools_count"] == 0
    assert data["server_url"].startswith("https://")


def test_mcp_status_authenticated_with_tool_count(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, dict(TOKENS))
    fake = FakeMcp()
    monkeypatch.setattr(main, "build_mcp_client", lambda token: mcp_client(fake, access_token=token))
    data = api_client.get("/api/mcp/status").json()
    assert data["authenticated"] is True
    assert data["token_expires_at"] == 4102444800.0
    assert data["scopes"] == ["hire:read", "hire:write"]
    assert data["tools_count"] == 2


def test_mcp_status_downgrades_to_unsigned_when_refresh_fails(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, {"access_token": "stale", "refresh_token": "rt", "expires_at": 1.0, "scope": "hire:read"})
    fake = FakeMcp(status_overrides={"tools/list": 401})
    monkeypatch.setattr(main, "build_mcp_client", lambda token: mcp_client(fake, access_token=token))

    class DeadRefresh:
        def refresh(self, refresh_token):
            raise OAuthError("refresh token expired")

    monkeypatch.setattr(main, "oauth", DeadRefresh())
    data = api_client.get("/api/mcp/status").json()
    assert data["authenticated"] is False
    assert data["tools_count"] == 0


# ----------------------------------------------------------------------- tools


def test_tools_requires_auth(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, None)
    response = api_client.get("/api/tools")
    assert response.status_code == 401
    assert response.json()["error"] == "needs_auth"


def test_tools_lists_mcp_tools(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, dict(TOKENS))
    fake = FakeMcp()
    monkeypatch.setattr(main, "build_mcp_client", lambda token: mcp_client(fake, access_token=token))
    response = api_client.get("/api/tools")
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert data["tools"][0]["name"] == "search_projects"
    assert data["inspector"][0]["method"] == "tools/list"


# ------------------------------------------------------------------- oauth api


def test_oauth_start_returns_authorize_url(api_client, monkeypatch, settings):
    monkeypatch.setattr(main, "oauth", OAuthManager(make_test_settings()))
    response = api_client.get("/api/oauth/start")
    assert response.status_code == 200
    params = {k: v[0] for k, v in parse_qs(urlparse(response.json()["authorize_url"]).query).items()}
    assert params["client_id"] == "test-client-id"
    assert params["code_challenge_method"] == "S256"
    assert params["response_type"] == "code"
    assert params["redirect_uri"] == "http://localhost:8000/api/oauth/callback"


def test_oauth_start_without_client_id_is_a_clear_error(api_client, monkeypatch, settings):
    s = get_settings()
    old = s.mcp_oauth_client_id
    s.mcp_oauth_client_id = ""
    try:
        response = api_client.get("/api/oauth/start")
    finally:
        s.mcp_oauth_client_id = old
    assert response.status_code == 400
    assert response.json()["error"] == "oauth_not_configured"


def test_oauth_callback_redirects_home_on_success(api_client, monkeypatch, settings):
    manager = OAuthManager(make_test_settings())
    monkeypatch.setattr(main, "oauth", manager)
    monkeypatch.setattr(
        manager, "handle_callback", lambda code, state: {"access_token": "a"}
    )
    response = api_client.get(
        "/api/oauth/callback", params={"code": "c", "state": "s"}, follow_redirects=False
    )
    assert response.status_code == 307
    assert response.headers["location"] == "/?connected=1"


def test_oauth_callback_error_param_redirects_with_reason(api_client, settings):
    response = api_client.get(
        "/api/oauth/callback",
        params={"error": "access_denied", "error_description": "user denied"},
        follow_redirects=False,
    )
    assert response.status_code == 307
    assert "connected=0" in response.headers["location"]
    assert "user%20denied" in response.headers["location"]


def test_oauth_callback_failure_redirects_with_message(api_client, monkeypatch, settings):
    manager = OAuthManager(make_test_settings())
    monkeypatch.setattr(main, "oauth", manager)

    def boom(code, state):
        raise OAuthError("state mismatch, retry")

    monkeypatch.setattr(manager, "handle_callback", boom)
    response = api_client.get(
        "/api/oauth/callback", params={"code": "c", "state": "bad"}, follow_redirects=False
    )
    assert response.status_code == 307
    assert "connected=0" in response.headers["location"]
    assert "state%20mismatch" in response.headers["location"]


def test_oauth_disconnect_deletes_tokens_and_revokes(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, dict(TOKENS))
    deleted = []
    monkeypatch.setattr(main, "delete_tokens", lambda *a, **k: deleted.append(True) or True)
    revoked = []

    class FakeOAuth:
        def revoke(self, token):
            revoked.append(token)
            return True

    monkeypatch.setattr(main, "oauth", FakeOAuth())
    response = api_client.post("/api/oauth/disconnect")
    assert response.status_code == 200
    assert response.json() == {"disconnected": True, "revoked": True}
    assert deleted == [True]
    assert revoked == ["tok"]


# ------------------------------------------------------------------------ chat


def test_chat_requires_auth(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, None)
    response = api_client.post("/api/chat", json={"message": "hello", "history": []})
    assert response.status_code == 401
    assert response.json()["error"] == "needs_auth"


def test_chat_validates_empty_message(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, None)
    response = api_client.post("/api/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_with_mocked_mcp_and_llm_returns_reply_and_events(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, dict(TOKENS))
    fake_mcp = FakeMcp()
    monkeypatch.setattr(
        main, "build_mcp_client", lambda token: mcp_client(fake_mcp, access_token=token)
    )
    fake_llm = FakeLlm()
    monkeypatch.setattr(
        main, "build_llm_transport", lambda: httpx.MockTransport(fake_llm.handler)
    )
    response = api_client.post(
        "/api/chat",
        json={
            "message": "Find React Native jobs",
            "history": [
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": "sure"},
            ],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["reply"] == "Top pick: a React Native app project at $500."
    assert data["events"][0]["tool"] == "search_projects"
    assert data["events"][0]["arguments"]["query"] == "react native"
    assert any(e["method"] == "tools/call" for e in data["inspector"])


def test_chat_auto_refreshes_once_on_401(api_client, monkeypatch, settings):
    tokens = {"access_token": "stale", "refresh_token": "rt", "expires_at": 1.0, "scope": "hire:read"}
    monkeypatch.setattr(main, "load_tokens", lambda *a, **k: tokens)

    refresh_calls = []

    class RefreshableManager:
        def refresh(self, refresh_token):
            refresh_calls.append(refresh_token)
            tokens.update({"access_token": "fresh", "expires_at": 4102444800.0})
            return tokens

    monkeypatch.setattr(main, "oauth", RefreshableManager())

    stale = FakeMcp(status_overrides={"tools/list": 401})
    fresh = FakeMcp()

    def build(token):
        return mcp_client(stale if token == "stale" else fresh, access_token=token)

    monkeypatch.setattr(main, "build_mcp_client", build)
    fake_llm = FakeLlm()
    monkeypatch.setattr(
        main, "build_llm_transport", lambda: httpx.MockTransport(fake_llm.handler)
    )

    response = api_client.post("/api/chat", json={"message": "Find jobs", "history": []})
    assert response.status_code == 200
    assert refresh_calls == ["rt"]
    assert response.json()["reply"].startswith("Top pick:")


def test_chat_returns_needs_auth_when_refresh_also_fails(api_client, monkeypatch, settings):
    patch_tokens(
        monkeypatch,
        {"access_token": "stale", "refresh_token": "rt", "expires_at": 1.0, "scope": "hire:read"},
    )
    stale = FakeMcp(status_overrides={"tools/list": 401})
    monkeypatch.setattr(main, "build_mcp_client", lambda token: mcp_client(stale, access_token=token))

    class DeadRefresh:
        def refresh(self, refresh_token):
            raise OAuthError("expired")

    monkeypatch.setattr(main, "oauth", DeadRefresh())
    response = api_client.post("/api/chat", json={"message": "hi", "history": []})
    assert response.status_code == 401
    assert response.json()["error"] == "needs_auth"


def test_chat_surfaces_missing_llm_key_as_structured_error(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, dict(TOKENS))
    monkeypatch.setattr(
        main, "build_mcp_client", lambda token: mcp_client(FakeMcp(), access_token=token)
    )
    s = get_settings()
    old = s.gemini_api_key
    s.gemini_api_key = ""
    try:
        response = api_client.post("/api/chat", json={"message": "hi", "history": []})
    finally:
        s.gemini_api_key = old
    assert response.status_code == 400
    data = response.json()
    assert data["error"] == "llm_not_configured"
    assert "GEMINI_API_KEY" in data["message"]


def test_chat_surfaces_mcp_transport_error(api_client, monkeypatch, settings):
    patch_tokens(monkeypatch, dict(TOKENS))

    def broken_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("mcp down")

    broken = httpx.MockTransport(broken_handler)

    class BrokenClientBuilder:
        pass

    monkeypatch.setattr(
        main,
        "build_mcp_client",
        lambda token: main.McpClient(
            server_url="https://mcp.test/mcp", access_token=token, transport=broken
        ),
    )
    response = api_client.post("/api/chat", json={"message": "hi", "history": []})
    assert response.status_code == 502
    assert response.json()["error"] == "mcp_error"
