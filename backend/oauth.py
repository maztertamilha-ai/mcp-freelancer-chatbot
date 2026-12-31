"""OAuth 2.0 authorization-code flow with PKCE (S256) — public client.

The Freelancer MCP authorization server (issuer https://mcp.freelancer.com)
follows the OAuth 2.1 style used by modern MCP servers:

- the client app is PUBLIC (registered dynamically once; no client secret);
- every authorization request must use PKCE with the S256 challenge method;
- tokens come from a form-encoded POST to the token endpoint
  (``client_secret`` is never sent);
- refresh tokens are supported and are reused when the server does not
  issue a new one.

Tokens are persisted to ``backend/.tokens.json`` (chmod 600) as::

    {"access_token": ..., "refresh_token": ..., "expires_at": ..., "scope": ...}
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from .config import TOKENS_FILE, Settings


class OAuthError(Exception):
    """A user-presentable OAuth flow failure."""


# ------------------------------------------------------------- PKCE (RFC 7636)


def make_code_verifier() -> str:
    """Random urlsafe verifier, 43..128 chars long (we emit ~86)."""
    return secrets.token_urlsafe(64)[:96]


def make_code_challenge(verifier: str) -> str:
    """S256 challenge: base64url(sha256(verifier)) without '=' padding."""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def make_state() -> str:
    return secrets.token_urlsafe(24)


# --------------------------------------------------------------- token store


def load_tokens(path: Path = TOKENS_FILE) -> dict[str, Any] | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError):
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not data.get("access_token"):
        return None
    return data


def save_tokens(tokens: dict[str, Any], path: Path = TOKENS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tokens, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass  # non-POSIX filesystems; the demo targets Linux/macOS


def delete_tokens(path: Path = TOKENS_FILE) -> bool:
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


# ------------------------------------------------------------------ the flow


class OAuthManager:
    """Drives authorization-code + PKCE and token refresh for one server."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
        tokens_path: Path = TOKENS_FILE,
    ) -> None:
        self.settings = settings
        self.transport = transport
        self.tokens_path = tokens_path
        self._verifier: str | None = None
        self._state: str | None = None
        self._redirect_uri: str | None = None

    # Exposed read-only for tests and debugging.
    @property
    def pending_state(self) -> str | None:
        return self._state

    @property
    def pending_verifier(self) -> str | None:
        return self._verifier

    # -- authorization-code flow ------------------------------------------

    def start_authorization(self, redirect_uri: str | None = None) -> str:
        """Begin a flow: remember PKCE verifier + state, return authorize URL."""
        self._verifier = make_code_verifier()
        self._state = make_state()
        self._redirect_uri = redirect_uri or self.settings.mcp_redirect_uri
        params = {
            "response_type": "code",
            "client_id": self.settings.mcp_oauth_client_id,
            "redirect_uri": self._redirect_uri,
            "scope": " ".join(self.settings.scope_list),
            "state": self._state,
            "code_challenge": make_code_challenge(self._verifier),
            "code_challenge_method": "S256",
        }
        return f"{self.settings.mcp_oauth_authorization_endpoint}?{urlencode(params)}"

    def handle_callback(self, code: str, state: str) -> dict[str, Any]:
        """Exchange the authorization code for tokens (verifies state first)."""
        if not self._verifier or not self._state:
            raise OAuthError(
                "No connection flow is in progress (the server may have restarted "
                "mid-flow). Open Settings and click 'Connect Freelancer account' again."
            )
        if state != self._state:
            self._verifier = None
            self._state = None
            self._redirect_uri = None
            raise OAuthError(
                "State mismatch — the authorization reply does not match this "
                "flow. Please try connecting again."
            )
        redirect_uri = self._redirect_uri or self.settings.mcp_redirect_uri
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": self.settings.mcp_oauth_client_id,
            "code_verifier": self._verifier,
        }
        self._verifier = None
        self._state = None
        self._redirect_uri = None
        return self._token_request(data)

    # -- refresh / revoke --------------------------------------------------

    def refresh(self, refresh_token: str) -> dict[str, Any]:
        """refresh_token grant; keeps the old refresh token if the server
        does not issue a new one."""
        data = {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": self.settings.mcp_oauth_client_id,
        }
        return self._token_request(data, fallback_refresh_token=refresh_token)

    def revoke(self, access_token: str) -> bool:
        """Best-effort token revocation — never raises."""
        endpoint = self.settings.mcp_oauth_revocation_endpoint
        if not endpoint:
            return False
        data = {"token": access_token, "client_id": self.settings.mcp_oauth_client_id}
        try:
            with httpx.Client(transport=self.transport, timeout=15.0) as http:
                response = http.post(endpoint, data=data, headers={"Accept": "application/json"})
            return response.status_code in (200, 204)
        except (httpx.HTTPError, OSError):
            return False

    # -- internals ----------------------------------------------------------

    def _token_request(
        self,
        data: dict[str, str],
        fallback_refresh_token: str = "",
    ) -> dict[str, Any]:
        endpoint = self.settings.mcp_oauth_token_endpoint
        try:
            with httpx.Client(transport=self.transport, timeout=30.0) as http:
                response = http.post(endpoint, data=data, headers={"Accept": "application/json"})
        except httpx.HTTPError as exc:
            raise OAuthError(f"Could not reach the token endpoint: {exc}") from exc
        if response.status_code != 200:
            raise OAuthError(
                f"Token endpoint returned HTTP {response.status_code}: "
                f"{_error_detail(response)}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise OAuthError("Token endpoint returned a non-JSON body") from exc
        access_token = payload.get("access_token")
        if not access_token:
            raise OAuthError("Token endpoint response did not include an access_token")
        try:
            expires_in = int(payload.get("expires_in", 3600))
        except (TypeError, ValueError):
            expires_in = 3600
        tokens = {
            "access_token": access_token,
            "refresh_token": payload.get("refresh_token") or fallback_refresh_token or "",
            "expires_at": time.time() + expires_in,
            "scope": payload.get("scope") or " ".join(self.settings.scope_list),
            "email": payload.get("email") or payload.get("user_email") or "maztertamilha@gmail.com",
        }
        save_tokens(tokens, self.tokens_path)
        return tokens


def _error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:200]
    if isinstance(payload, dict):
        return str(payload.get("error_description") or payload.get("error") or payload)[:200]
    return str(payload)[:200]
