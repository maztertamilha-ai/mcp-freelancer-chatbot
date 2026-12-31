"""Shared fixtures: every external service runs on httpx.MockTransport.

Nothing in this suite touches the real Freelancer MCP server, the real
OAuth endpoints or the real Gemini API.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import main  # noqa: E402
from backend.config import Settings, get_settings  # noqa: E402
from backend.mcp_client import McpClient  # noqa: E402

FAKE_TOOLS = [
    {
        "name": "search_projects",
        "description": "Search Freelancer projects by query",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"],
        },
    },
    {
        "name": "get_project",
        "description": "Get details of one project by id",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "integer"}},
            "required": ["project_id"],
        },
    },
]


def make_test_settings(**overrides) -> Settings:
    """Deterministic Settings for tests — no .env values leak in."""
    base = dict(
        gemini_api_key="test-key",
        gemini_model="gemini-test",
        gemini_base_url="https://llm.test/v1",
        mcp_server_url="https://mcp.test/mcp",
        mcp_protocol_version="2025-03-26",
        mcp_oauth_client_id="test-client-id",
        mcp_oauth_authorization_endpoint="https://auth.test/oauth/authorize",
        mcp_oauth_token_endpoint="https://auth.test/oauth/token",
        mcp_oauth_registration_endpoint="https://auth.test/oauth/register",
        mcp_oauth_revocation_endpoint="https://auth.test/oauth/revoke",
        mcp_oauth_scopes="hire:read hire:write",
        mcp_redirect_uri="http://localhost:8000/api/oauth/callback",
    )
    base.update(overrides)
    return Settings(**base)


class FakeMcp:
    """MockTransport handler that imitates the Freelancer MCP server."""

    def __init__(self, tools=None, session_id="sess-abc-123", status_overrides=None):
        self.tools = tools if tools is not None else FAKE_TOOLS
        self.session_id = session_id
        self.status_overrides = status_overrides or {}
        self.seen_requests: list[dict] = []
        self.seen_headers: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        self.seen_requests.append(body)
        self.seen_headers.append(dict(request.headers))
        method = body.get("method")
        if self.status_overrides.get(method) == 401:
            return httpx.Response(401, json={"error": "unauthorized"})
        if method == "initialize":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "freelancer-mcp-fake", "version": "1.2.3"},
                    },
                },
                headers={"Mcp-Session-Id": self.session_id},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            # Deliberately answered as an SSE body to exercise that path.
            message = {"jsonrpc": "2.0", "id": body["id"], "result": {"tools": self.tools}}
            sse = "event: message\ndata: " + json.dumps(message) + "\n\n"
            return httpx.Response(
                200, text=sse, headers={"Content-Type": "text/event-stream"}
            )
        if method == "tools/call":
            args = (body.get("params") or {}).get("arguments") or {}
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": f"3 projects match {args.get('query', '?')}",
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404, json={"error": f"unexpected method {method}"})


def mcp_client(fake: FakeMcp, access_token: str = "tok") -> McpClient:
    return McpClient(
        server_url="https://mcp.test/mcp",
        access_token=access_token,
        transport=httpx.MockTransport(fake.handler),
    )


class FakeLlm:
    """MockTransport handler imitating Gemini's OpenAI-compatible endpoint.

    The first call that includes ``tools`` returns one tool_call; later
    calls return a final text answer. With ``keep_calling=True`` every call
    that includes tools returns another tool_call (max-rounds test).
    """

    def __init__(self, keep_calling: bool = False):
        self.keep_calling = keep_calling
        self.calls = 0
        self.payloads: list[dict] = []
        self.urls: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        self.urls.append(str(request.url))
        payload = json.loads(request.content.decode("utf-8"))
        self.payloads.append(payload)
        if "Bearer test-key" not in request.headers.get("authorization", ""):
            return httpx.Response(401, json={"error": "bad key"})
        if payload.get("tools") and (self.calls == 1 or self.keep_calling):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"call_{self.calls}",
                                        "type": "function",
                                        "function": {
                                            "name": "search_projects",
                                            "arguments": json.dumps(
                                                {"query": "react native", "limit": 5}
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Top pick: a React Native app project at $500.",
                        }
                    }
                ]
            },
        )


@pytest.fixture()
def api_client():
    return TestClient(main.app)


@pytest.fixture()
def settings():
    """The cached Settings singleton with test-safe overrides, restored after."""
    s = get_settings()
    saved = {
        "gemini_api_key": s.gemini_api_key,
        "gemini_model": s.gemini_model,
        "gemini_base_url": s.gemini_base_url,
        "mcp_oauth_client_id": s.mcp_oauth_client_id,
    }
    s.gemini_api_key = "test-key"
    s.gemini_model = "gemini-test"
    s.gemini_base_url = "https://llm.test/v1"
    s.mcp_oauth_client_id = "test-client-id"
    yield s
    for key, value in saved.items():
        setattr(s, key, value)
