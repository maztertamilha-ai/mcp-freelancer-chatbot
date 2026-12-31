"""McpClient unit tests: JSON + SSE bodies, session header, 401, tool errors."""

import json

import httpx
import pytest

from backend.mcp_client import McpAuthError, McpClient, McpError, summarize_result

from .conftest import FakeMcp, mcp_client


def test_initialize_handshake_and_session_header_roundtrip():
    fake = FakeMcp()
    client = mcp_client(fake)
    result = client.initialize()
    assert result["serverInfo"]["name"] == "freelancer-mcp-fake"
    assert client.session_id == "sess-abc-123"

    client.list_tools()

    # initialize followed the MCP spec
    init = fake.seen_requests[0]
    assert init["method"] == "initialize"
    assert init["params"]["protocolVersion"] == "2025-03-26"
    assert init["params"]["capabilities"] == {}
    assert init["params"]["clientInfo"]["name"] == "mcp-chatbot-demo"
    assert init["params"]["clientInfo"]["version"] == "0.1.0"

    # auth + Accept headers were sent
    assert fake.seen_headers[0]["authorization"] == "Bearer tok"
    accept = fake.seen_headers[0]["accept"]
    assert "application/json" in accept and "text/event-stream" in accept

    # the follow-up request echoed the Mcp-Session-Id header
    assert fake.seen_headers[2].get("mcp-session-id") == "sess-abc-123"


def test_tools_list_via_sse_body():
    client = mcp_client(FakeMcp())
    tools = client.list_tools()
    assert [t["name"] for t in tools] == ["search_projects", "get_project"]


def test_call_tool_plain_json_body():
    client = mcp_client(FakeMcp())
    result = client.call_tool("search_projects", {"query": "logo design"})
    assert result["content"][0]["text"] == "3 projects match logo design"


def test_call_tool_iserror_returns_structured_dict_without_raising():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": "project not found"}],
                },
            },
        )

    client = McpClient("https://mcp.test/mcp", access_token="t", transport=httpx.MockTransport(handler))
    result = client.call_tool("get_project", {"project_id": 999999})
    assert result["error"]["type"] == "mcp_tool_error"
    assert "project not found" in result["error"]["message"]
    assert result["raw"]["isError"] is True


def test_call_tool_jsonrpc_error_returns_structured_dict():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "error": {"code": -32602, "message": "Invalid params: project_id is required"},
            },
        )

    client = McpClient("https://mcp.test/mcp", transport=httpx.MockTransport(handler))
    result = client.call_tool("get_project", {})
    assert result["error"]["type"] == "mcp_jsonrpc_error"
    assert "Invalid params" in result["error"]["message"]


def test_401_on_initialize_raises_auth_error():
    client = mcp_client(FakeMcp(status_overrides={"initialize": 401}))
    with pytest.raises(McpAuthError):
        client.initialize()


def test_401_on_tools_call_raises_auth_error():
    client = mcp_client(FakeMcp(status_overrides={"tools/call": 401}))
    with pytest.raises(McpAuthError):
        client.call_tool("search_projects", {"query": "x"})


def test_invalid_json_body_raises_mcp_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text="not json at all", headers={"Content-Type": "application/json"}
        )

    client = McpClient("https://mcp.test/mcp", transport=httpx.MockTransport(handler))
    with pytest.raises(McpError):
        client.list_tools()


def test_notification_has_no_id_and_expects_no_body():
    fake = FakeMcp()
    client = mcp_client(fake)
    client.initialize()
    notification = fake.seen_requests[1]
    assert notification["method"] == "notifications/initialized"
    assert "id" not in notification


def test_trace_records_raw_jsonrpc_for_the_inspector():
    client = mcp_client(FakeMcp())
    client.initialize()
    client.list_tools()
    trace = client.trace_snapshot()
    assert [e["method"] for e in trace] == ["initialize", "notifications/initialized", "tools/list"]
    assert trace[0]["request"]["method"] == "initialize"
    assert trace[1]["response"] is None  # notification
    assert trace[2]["response"]["result"]["tools"][0]["name"] == "search_projects"


def test_summarize_result_variants():
    text = summarize_result({"content": [{"type": "text", "text": "hello world"}]})
    assert text == "hello world"
    assert summarize_result({"error": {"message": "boom"}}).startswith("Error: boom")
    long = summarize_result({"content": [{"type": "text", "text": "x" * 1000}]})
    assert len(long) <= 301 and long.endswith("…")
