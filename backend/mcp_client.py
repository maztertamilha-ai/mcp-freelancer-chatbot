"""Minimal MCP client for Freelancer's Streamable HTTP endpoint.

Protocol summary (Streamable HTTP transport, JSON-RPC 2.0):

- Every call is an HTTP POST of one JSON-RPC message to ``MCP_SERVER_URL``.
- The server answers either with ``application/json`` or with
  ``text/event-stream`` (SSE) where each ``data:`` line carries one
  JSON-RPC message — both shapes are handled here.
- After ``initialize`` the server may return a ``Mcp-Session-Id`` header,
  which is captured and echoed on every following request.
- HTTP 401 means the bearer token is missing/expired (``McpAuthError``).

The client also keeps an in-memory trace of every raw JSON-RPC exchange,
which the UI shows in the MCP Inspector drawer.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

CLIENT_INFO = {"name": "mcp-chatbot-demo", "version": "0.1.0"}


class McpAuthError(Exception):
    """MCP server answered 401 — token refresh or re-authorization needed."""


class McpError(Exception):
    """Transport/protocol failure: network error, bad JSON, JSON-RPC error."""


def summarize_result(result: Any, limit: int = 300) -> str:
    """Short human-readable summary of an MCP tools/call result."""
    if isinstance(result, dict):
        if "error" in result:
            err = result["error"]
            if isinstance(err, dict):
                message = str(err.get("message") or json.dumps(err, default=str))
            else:
                message = str(err)
            return f"Error: {message}"[:limit]
        content = result.get("content")
        if isinstance(content, list):
            texts = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            if texts:
                joined = "\n".join(texts).strip()
                return joined[:limit] + ("…" if len(joined) > limit else "")
    text = json.dumps(result, default=str)
    return text[:limit] + ("…" if len(text) > limit else "")


class McpClient:
    """Stateful MCP client: tracks the session id and a raw JSON-RPC trace."""

    def __init__(
        self,
        server_url: str,
        access_token: str | None = None,
        protocol_version: str = "2025-03-26",
        transport: httpx.BaseTransport | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.server_url = server_url
        self.access_token = access_token
        self.protocol_version = protocol_version
        self.transport = transport
        self.timeout = timeout
        self.session_id: str | None = None
        self.trace: list[dict[str, Any]] = []
        self._id = 0

    # ------------------------------------------------------------------ internals

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json, text/event-stream"}
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        with httpx.Client(transport=self.transport, timeout=self.timeout) as http:
            response = http.post(self.server_url, json=body, headers=self._headers())
        session = response.headers.get("mcp-session-id")
        if session:
            self.session_id = session
        if response.status_code == 401:
            raise McpAuthError(
                "MCP server returned 401 Unauthorized (token missing or expired)"
            )
        return response

    def _decode_messages(self, response: httpx.Response) -> list[dict[str, Any]]:
        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            return self._parse_sse(response.text)
        body = response.text.strip()
        if not body:
            return []
        try:
            message = json.loads(body)
        except json.JSONDecodeError as exc:
            raise McpError(f"MCP server returned invalid JSON: {exc}") from exc
        if not isinstance(message, dict):
            raise McpError("MCP server returned a non-object JSON body")
        return [message]

    @staticmethod
    def _parse_sse(text: str) -> list[dict[str, Any]]:
        """Collect JSON-RPC messages from SSE ``data:`` lines."""
        messages: list[dict[str, Any]] = []
        data_lines: list[str] = []
        for line in text.splitlines() + [""]:
            if not line.strip():
                if data_lines:
                    payload = "\n".join(data_lines)
                    try:
                        parsed = json.loads(payload)
                    except json.JSONDecodeError:
                        parsed = None  # keep-alive or comment frame — skip
                    if isinstance(parsed, dict):
                        messages.append(parsed)
                    data_lines = []
                continue
            if line.startswith("data:"):
                data_lines.append(line[len("data:") :].lstrip())
            # event:/id:/retry:/comment lines are intentionally ignored
        return messages

    # ------------------------------------------------------------- core request

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        notification: bool = False,
    ) -> dict[str, Any] | None:
        """Send one JSON-RPC message; return the matched response message.

        Raises ``McpAuthError`` on 401 and ``McpError`` on transport problems.
        JSON-RPC level errors come back as a message containing an "error" key
        — callers decide how to surface them.
        """
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notification:
            body["id"] = self._next_id()
        if params is not None:
            body["params"] = params

        entry: dict[str, Any] = {
            "type": "mcp_rpc",
            "method": method,
            "request": body,
        }
        self.trace.append(entry)
        try:
            response = self._post(body)
        except McpAuthError:
            entry["http_status"] = 401
            entry["ok"] = False
            entry["response"] = {"error": "unauthorized"}
            raise
        except httpx.HTTPError as exc:
            entry["ok"] = False
            entry["response"] = {"transport_error": str(exc)}
            raise McpError(f"MCP transport error: {exc}") from exc

        entry["http_status"] = response.status_code
        if notification:
            entry["ok"] = response.status_code < 400
            entry["response"] = None
            return None

        try:
            messages = self._decode_messages(response)
        except McpError as exc:
            entry["ok"] = False
            entry["response"] = {"error": str(exc)}
            raise

        message: dict[str, Any] | None = None
        for candidate in messages:
            if candidate.get("id") == body["id"]:
                message = candidate
                break
        if message is None and messages:
            message = messages[-1]
        if message is None:
            entry["ok"] = False
            entry["response"] = {"error": "no JSON-RPC message in server reply"}
            raise McpError("MCP server reply contained no JSON-RPC message")

        entry["ok"] = "error" not in message
        entry["response"] = message
        return message

    # ------------------------------------------------------------ high-level API

    def initialize(self) -> dict[str, Any]:
        """MCP handshake: initialize + notifications/initialized."""
        params = {
            "protocolVersion": self.protocol_version,
            "capabilities": {},
            "clientInfo": CLIENT_INFO,
        }
        message = self.request("initialize", params)
        if message is None or "error" in message:
            detail = (message or {}).get("error", "no response")
            raise McpError(f"MCP initialize failed: {detail}")
        self.request("notifications/initialized", notification=True)
        return message.get("result", {})

    def list_tools(self) -> list[dict[str, Any]]:
        """tools/list — returns the raw MCP tool descriptors."""
        message = self.request("tools/list", {})
        if message is None or "error" in message:
            detail = (message or {}).get("error", "no response")
            raise McpError(f"MCP tools/list failed: {detail}")
        result = message.get("result", {})
        tools = result.get("tools", [])
        return tools if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """tools/call one tool. Tool-level failures return structured error
        dicts instead of raising, so the chat loop can show them in the UI.

        Only authentication (401) and transport failures raise.
        """
        params = {"name": name, "arguments": arguments or {}}
        try:
            message = self.request("tools/call", params)
        except McpAuthError:
            raise
        except McpError as exc:
            return {"error": {"type": "mcp_transport_error", "message": str(exc)}}
        if message is None or "error" in message:
            rpc_error = (message or {}).get("error", "no response")
            if isinstance(rpc_error, dict):
                detail = rpc_error.get("message", rpc_error)
            else:
                detail = rpc_error
            return {"error": {"type": "mcp_jsonrpc_error", "message": f"{name}: {detail}"}}
        result = message.get("result", {})
        if isinstance(result, dict) and result.get("isError"):
            return {
                "error": {
                    "type": "mcp_tool_error",
                    "message": f"{name}: {summarize_result(result, 400)}",
                },
                "raw": result,
            }
        return result

    def trace_snapshot(self) -> list[dict[str, Any]]:
        """Copy of the raw JSON-RPC trace, for the UI inspector."""
        return [dict(entry) for entry in self.trace]
