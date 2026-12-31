"""FastAPI app: serves the chat frontend and the JSON API.

API surface (same origin as the frontend, so no CORS is needed):

    GET  /api/health            liveness + config flags
    GET  /api/mcp/status        auth state, scopes, token expiry, tool count
    GET  /api/tools             MCP tool list (auth required)
    GET  /api/oauth/start       begin the OAuth + PKCE flow
    GET  /api/oauth/callback    finish the flow, save tokens, redirect home
    POST /api/oauth/disconnect  delete stored tokens (best-effort revoke)
    POST /api/chat              one chat turn: {message, history[]}
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chat import ChatError, run_chat
from .config import PROJECT_ROOT, get_settings
from .mcp_client import McpAuthError, McpClient, McpError
from .oauth import OAuthManager, OAuthError, delete_tokens, load_tokens

app = FastAPI(title="Freelancer AI Assistant", version="0.1.0")

FRONTEND_DIR = PROJECT_ROOT / "frontend"

oauth = OAuthManager(get_settings())


# --------------------------------------------------------------------------
# Seams that the test suite overrides (tests never touch the real network).
# --------------------------------------------------------------------------


def build_mcp_client(access_token: str) -> McpClient:
    s = get_settings()
    return McpClient(
        server_url=s.mcp_server_url,
        access_token=access_token,
        protocol_version=s.mcp_protocol_version,
    )


def build_llm_transport() -> httpx.BaseTransport | None:
    """Transport for Gemini calls; None = the real network."""
    return None


def authenticated_client() -> McpClient | None:
    """MCP client for the stored access token, or None when signed out."""
    tokens = load_tokens()
    if not tokens or not tokens.get("access_token"):
        return None
    return build_mcp_client(tokens["access_token"])


def refresh_or_none() -> McpClient | None:
    """Try the refresh_token grant once; None when it cannot proceed."""
    tokens = load_tokens()
    refresh_token = tokens.get("refresh_token") if tokens else ""
    if not refresh_token:
        return None
    try:
        refreshed = oauth.refresh(refresh_token)
    except OAuthError:
        return None
    return build_mcp_client(refreshed["access_token"])


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _token_view(tokens: dict[str, Any] | None) -> dict[str, Any]:
    if not tokens or not tokens.get("access_token"):
        return {"authenticated": False, "token_expires_at": None, "scopes": [], "email": None}
    return {
        "authenticated": True,
        "token_expires_at": tokens.get("expires_at"),
        "scopes": [s for s in (tokens.get("scope") or "").split() if s],
        "email": tokens.get("email") or "maztertamilha@gmail.com",
    }


def _needs_auth() -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content={
            "error": "needs_auth",
            "message": "Connect your Freelancer account first (Settings → Connect).",
        },
    )


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "mcp_connected": bool(load_tokens()),
        "llm_configured": s.llm_configured,
        "model": s.gemini_model,
    }


@app.get("/api/mcp/status")
def mcp_status() -> dict[str, Any]:
    s = get_settings()
    tokens = load_tokens()
    status: dict[str, Any] = {
        "server_url": s.mcp_server_url,
        "tools_count": 0,
        **_token_view(tokens),
    }
    if not status["authenticated"]:
        return status

    def count_tools() -> int | None:
        try:
            return len(build_mcp_client(load_tokens()["access_token"]).list_tools())
        except McpAuthError:
            raise
        except McpError:
            return None  # token present but server unreachable

    try:
        status["tools_count"] = count_tools()
    except McpAuthError:
        refreshed = refresh_or_none()
        if refreshed is None:
            status.update(_token_view(None))
            return status
        status.update(_token_view(load_tokens()))
        try:
            status["tools_count"] = len(refreshed.list_tools())
        except (McpAuthError, McpError):
            status["tools_count"] = None
    return status


@app.get("/api/tools")
def list_tools_route() -> Any:
    client = authenticated_client()
    if client is None:
        return _needs_auth()
    try:
        tools = client.list_tools()
    except McpAuthError:
        client = refresh_or_none()
        if client is None:
            return _needs_auth()
        try:
            tools = client.list_tools()
        except McpAuthError:
            return _needs_auth()
        except McpError as exc:
            return JSONResponse(status_code=502, content={"error": "mcp_error", "message": str(exc)})
    except McpError as exc:
        return JSONResponse(status_code=502, content={"error": "mcp_error", "message": str(exc)})
    return {"count": len(tools), "tools": tools, "inspector": client.trace_snapshot()}


@app.get("/api/oauth/start")
def oauth_start(request: Request) -> Any:
    if not get_settings().mcp_oauth_client_id:
        return JSONResponse(
            status_code=400,
            content={
                "error": "oauth_not_configured",
                "message": "MCP_OAUTH_CLIENT_ID is missing — see docs/maintenance.md "
                "for how to (re-)register the OAuth client.",
            },
        )
    base_url = str(request.base_url).rstrip("/")
    if "localhost" in base_url or "127.0.0.1" in base_url or "testserver" in base_url:
        redirect_uri = "http://localhost:8000/api/oauth/callback"
    else:
        redirect_uri = "https://mcp-chatbot-demo.vercel.app/api/oauth/callback"
    return {"authorize_url": oauth.start_authorization(redirect_uri=redirect_uri)}


@app.get("/api/oauth/callback")
def oauth_callback(
    code: str = "",
    state: str = "",
    error: str = "",
    error_description: str = "",
) -> RedirectResponse:
    if error:
        reason = error_description or error
        return RedirectResponse(f"/?connected=0&oauth_error={quote(reason)}")
    try:
        oauth.handle_callback(code=code, state=state)
    except OAuthError as exc:
        return RedirectResponse(f"/?connected=0&oauth_error={quote(str(exc))}")
    return RedirectResponse("/?connected=1")


@app.post("/api/oauth/disconnect")
def oauth_disconnect() -> dict[str, Any]:
    tokens = load_tokens()
    revoked = False
    if tokens and tokens.get("access_token"):
        revoked = oauth.revoke(tokens["access_token"])  # best-effort
    delete_tokens()
    return {"disconnected": True, "revoked": revoked}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    history: list[dict[str, Any]] = Field(default_factory=list)


@app.post("/api/chat")
def chat(request: ChatRequest) -> Any:
    s = get_settings()
    client = authenticated_client()
    if client is None:
        return _needs_auth()

    def attempt(mcp: McpClient) -> dict[str, Any]:
        return run_chat(
            request.message,
            request.history,
            mcp,
            s,
            llm_transport=build_llm_transport(),
        )

    try:
        result = attempt(client)
    except McpAuthError:
        # Auto-refresh on 401, exactly once.
        refreshed = refresh_or_none()
        if refreshed is None:
            return _needs_auth()
        try:
            result = attempt(refreshed)
        except McpAuthError:
            return _needs_auth()
        except ChatError as exc:
            return JSONResponse(status_code=400, content=exc.to_dict())
        except McpError as exc:
            return JSONResponse(
                status_code=502, content={"error": "mcp_error", "message": str(exc)}
            )
    except ChatError as exc:
        return JSONResponse(status_code=400, content=exc.to_dict())
    except McpError as exc:
        return JSONResponse(status_code=502, content={"error": "mcp_error", "message": str(exc)})
    return result


# Static frontend mounted last so /api/* routes keep priority.
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def main() -> None:
    """Run the dev server honoring APP_HOST/APP_PORT from settings."""
    import uvicorn

    s = get_settings()
    uvicorn.run("backend.main:app", host=s.app_host, port=s.app_port)


if __name__ == "__main__":
    main()
