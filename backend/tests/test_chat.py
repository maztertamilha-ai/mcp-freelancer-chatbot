"""Chat tool-loop tests against a fake Gemini endpoint (MockTransport)."""

import httpx
import pytest

from backend.chat import MAX_HISTORY_TURNS, ChatError, run_chat, tools_to_openai
from backend.mcp_client import McpAuthError

from .conftest import FAKE_TOOLS, FakeLlm, FakeMcp, mcp_client, make_test_settings


def test_tools_to_openai_conversion():
    converted = tools_to_openai(FAKE_TOOLS)
    assert converted[0] == {
        "type": "function",
        "function": {
            "name": "search_projects",
            "description": "Search Freelancer projects by query",
            "parameters": FAKE_TOOLS[0]["inputSchema"],
        },
    }
    assert converted[1]["function"]["name"] == "get_project"


def test_tool_call_then_final_answer():
    fake_llm = FakeLlm()
    client = mcp_client(FakeMcp())
    result = run_chat(
        "Find React Native jobs",
        [],
        client,
        make_test_settings(),
        llm_transport=httpx.MockTransport(fake_llm.handler),
    )

    assert result["reply"] == "Top pick: a React Native app project at $500."
    assert fake_llm.calls == 2
    assert fake_llm.urls[0].endswith("/chat/completions")

    # the tool_call event carries everything the UI chip needs
    assert len(result["events"]) == 1
    event = result["events"][0]
    assert event["type"] == "tool_call"
    assert event["tool"] == "search_projects"
    assert event["arguments"] == {"query": "react native", "limit": 5}
    assert "3 projects match react native" in event["result_summary"]
    assert event["raw_json"]["content"][0]["type"] == "text"

    # message flow seen by the LLM: system → user → assistant(tool_calls) → tool
    second = fake_llm.payloads[1]
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert second["messages"][-1]["tool_call_id"] == "call_1"
    assert "3 projects match react native" in second["messages"][-1]["content"]
    assert second["messages"][0]["role"] == "system"

    # inspector carries the raw JSON-RPC trace
    methods = [e["method"] for e in result["inspector"]]
    assert "tools/list" in methods and "tools/call" in methods


def test_direct_answer_without_tool_calls():
    fake_llm = FakeLlm()
    fake_llm.calls = 1  # make the first real call skip the tool_call branch
    client = mcp_client(FakeMcp())
    result = run_chat(
        "Hello!",
        [],
        client,
        make_test_settings(),
        llm_transport=httpx.MockTransport(fake_llm.handler),
    )
    assert result["reply"] == "Top pick: a React Native app project at $500."
    assert result["events"] == []
    assert fake_llm.calls == 2  # 1 synthetic bump + 1 real call


def test_history_is_normalized_and_capped():
    fake_llm = FakeLlm()
    fake_llm.calls = 1  # first real call returns the final answer directly
    client = mcp_client(FakeMcp())
    history = [{"role": "user", "content": f"msg {i}"} for i in range(50)]
    history.append({"role": "assistant", "content": "hi"})
    history.append({"role": "bogus", "content": "skip me"})
    history.append({"role": "user", "content": None})

    run_chat(
        "next",
        history,
        client,
        make_test_settings(),
        llm_transport=httpx.MockTransport(fake_llm.handler),
    )

    messages = fake_llm.payloads[0]["messages"]
    # system + capped history (MAX_HISTORY_TURNS valid turns) + new user msg
    assert len(messages) == 1 + MAX_HISTORY_TURNS + 1
    assert messages[0]["role"] == "system"
    assert messages[-1] == {"role": "user", "content": "next"}
    assert messages[-2] == {"role": "assistant", "content": "hi"}
    contents = [m.get("content") for m in messages]
    assert "msg 31" in contents  # newest kept
    assert "msg 30" not in contents  # older than the cap
    assert "skip me" not in contents  # invalid role dropped


def test_max_rounds_forces_final_answer_without_tools():
    fake_llm = FakeLlm(keep_calling=True)
    client = mcp_client(FakeMcp())
    result = run_chat(
        "loop forever",
        [],
        client,
        make_test_settings(),
        llm_transport=httpx.MockTransport(fake_llm.handler),
    )
    # 6 tool rounds + 1 forced final call without tools
    assert fake_llm.calls == 7
    assert len(result["events"]) == 6
    assert result["reply"] == "Top pick: a React Native app project at $500."
    assert "tools" not in fake_llm.payloads[-1]


def test_missing_gemini_key_is_a_structured_error():
    client = mcp_client(FakeMcp())
    with pytest.raises(ChatError) as excinfo:
        run_chat("hi", [], client, make_test_settings(gemini_api_key=""))
    assert excinfo.value.code == "llm_not_configured"
    assert "GEMINI_API_KEY" in excinfo.value.message
    assert excinfo.value.to_dict()["error"] == "llm_not_configured"


def test_llm_http_error_becomes_chat_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "quota exceeded"}})

    client = mcp_client(FakeMcp())
    with pytest.raises(ChatError) as excinfo:
        run_chat(
            "hi",
            [],
            client,
            make_test_settings(),
            llm_transport=httpx.MockTransport(handler),
        )
    assert excinfo.value.code == "llm_rate_limited"


def test_mcp_401_during_the_loop_bubbles_up_for_refresh():
    fake_llm = FakeLlm()
    client = mcp_client(FakeMcp(status_overrides={"tools/call": 401}))
    with pytest.raises(McpAuthError):
        run_chat(
            "hi",
            [],
            client,
            make_test_settings(),
            llm_transport=httpx.MockTransport(fake_llm.handler),
        )
