"""OAuth + PKCE correctness (RFC 7636 vector) and token persistence."""

import os
import re
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from backend.oauth import (
    OAuthError,
    OAuthManager,
    delete_tokens,
    load_tokens,
    make_code_challenge,
    make_code_verifier,
    make_state,
    save_tokens,
)

from .conftest import make_test_settings

# RFC 7636 appendix B test vector for the S256 challenge method.
RFC_VERIFIER = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
RFC_CHALLENGE = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"


def test_pkce_s256_known_vector():
    assert make_code_challenge(RFC_VERIFIER) == RFC_CHALLENGE


def test_code_verifier_is_urlsafe_unique_and_long_enough():
    seen = set()
    for _ in range(20):
        verifier = make_code_verifier()
        assert 43 <= len(verifier) <= 128
        assert re.fullmatch(r"[A-Za-z0-9_-]+", verifier)
        seen.add(verifier)
    assert len(seen) == 20  # unique
    assert len(make_state()) >= 16


def test_authorize_url_contains_pkce_and_public_client_params(tmp_path):
    manager = OAuthManager(make_test_settings(), tokens_path=tmp_path / "tokens.json")
    url = manager.start_authorization()
    parsed = urlparse(url)
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == "https://auth.test/oauth/authorize"
    params = {k: v[0] for k, v in parse_qs(parsed.query).items()}
    assert params["response_type"] == "code"
    assert params["client_id"] == "test-client-id"
    assert params["redirect_uri"] == "http://localhost:8000/api/oauth/callback"
    assert params["scope"] == "hire:read hire:write"
    assert params["code_challenge_method"] == "S256"
    assert params["code_challenge"] == make_code_challenge(manager.pending_verifier)
    assert params["state"] == manager.pending_state
    # two flows never share state or verifier
    url2 = OAuthManager(make_test_settings(), tokens_path=tmp_path / "tokens.json").start_authorization()
    params2 = {k: v[0] for k, v in parse_qs(urlparse(url2).query).items()}
    assert params2["state"] != params["state"]


def test_callback_exchanges_code_without_client_secret(tmp_path):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["form"] = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        return httpx.Response(
            200,
            json={
                "access_token": "at-xyz",
                "refresh_token": "rt-abc",
                "expires_in": 3600,
                "scope": "hire:read",
            },
        )

    manager = OAuthManager(
        make_test_settings(),
        transport=httpx.MockTransport(handler),
        tokens_path=tmp_path / "tokens.json",
    )
    url = manager.start_authorization()
    state = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}["state"]
    verifier = manager.pending_verifier
    before = time.time()
    tokens = manager.handle_callback(code="the-code", state=state)

    assert captured["url"] == "https://auth.test/oauth/token"
    form = captured["form"]
    assert form["grant_type"] == "authorization_code"
    assert form["code"] == "the-code"
    assert form["redirect_uri"] == "http://localhost:8000/api/oauth/callback"
    assert form["client_id"] == "test-client-id"
    assert form["code_verifier"] == verifier
    assert "client_secret" not in form  # public client — never a secret

    assert tokens["access_token"] == "at-xyz"
    assert tokens["refresh_token"] == "rt-abc"
    assert before + 3500 <= tokens["expires_at"] <= time.time() + 3600
    assert tokens["scope"] == "hire:read"

    stored = load_tokens(tmp_path / "tokens.json")
    assert stored == tokens
    assert (os.stat(tmp_path / "tokens.json").st_mode & 0o777) == 0o600
    # flow state is consumed
    assert manager.pending_state is None and manager.pending_verifier is None


def test_callback_state_mismatch_raises(tmp_path):
    manager = OAuthManager(make_test_settings(), tokens_path=tmp_path / "tokens.json")
    manager.start_authorization()
    with pytest.raises(OAuthError):
        manager.handle_callback(code="c", state="wrong-state")


def test_callback_without_started_flow_raises(tmp_path):
    manager = OAuthManager(make_test_settings(), tokens_path=tmp_path / "tokens.json")
    with pytest.raises(OAuthError):
        manager.handle_callback(code="c", state="anything")


def test_refresh_grant_retains_refresh_token_when_not_reissued(tmp_path):
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append({k: v[0] for k, v in parse_qs(request.content.decode()).items()})
        # No refresh_token in the response — the old one must be kept.
        return httpx.Response(200, json={"access_token": "at-new", "expires_in": 1800})

    manager = OAuthManager(
        make_test_settings(),
        transport=httpx.MockTransport(handler),
        tokens_path=tmp_path / "tokens.json",
    )
    tokens = manager.refresh("rt-old")
    assert captured[0]["grant_type"] == "refresh_token"
    assert captured[0]["refresh_token"] == "rt-old"
    assert captured[0]["client_id"] == "test-client-id"
    assert "client_secret" not in captured[0]
    assert tokens["access_token"] == "at-new"
    assert tokens["refresh_token"] == "rt-old"
    assert load_tokens(tmp_path / "tokens.json")["access_token"] == "at-new"


def test_token_endpoint_error_raises_oauth_error(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "refresh token expired"},
        )

    manager = OAuthManager(
        make_test_settings(),
        transport=httpx.MockTransport(handler),
        tokens_path=tmp_path / "tokens.json",
    )
    with pytest.raises(OAuthError) as excinfo:
        manager.refresh("rt-bad")
    assert "refresh token expired" in str(excinfo.value)


def test_revoke_is_best_effort_and_never_raises(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    manager = OAuthManager(
        make_test_settings(),
        transport=httpx.MockTransport(handler),
        tokens_path=tmp_path / "tokens.json",
    )
    assert manager.revoke("tok") is False


def test_token_store_roundtrip_and_delete(tmp_path):
    path: Path = tmp_path / "tokens.json"
    assert load_tokens(path) is None
    save_tokens(
        {"access_token": "a", "refresh_token": "r", "expires_at": 1.0, "scope": "hire:read"},
        path,
    )
    assert load_tokens(path)["access_token"] == "a"
    assert delete_tokens(path) is True
    assert load_tokens(path) is None
    assert delete_tokens(path) is False  # already gone


def test_load_tokens_ignores_corrupt_file(tmp_path):
    path = tmp_path / "tokens.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_tokens(path) is None
