"""Gemini ↔ MCP tool-calling chat loop (OpenAI-compatible REST, no SDK).

Gemini is used through its OpenAI-compatible endpoint
(``{GEMINI_BASE_URL}/chat/completions``) with plain httpx POSTs. MCP tools
from ``tools/list`` are converted to OpenAI function-tool format, and the
model's ``tool_calls`` are executed against the MCP server until the model
produces a final text answer — at most 6 tool rounds, then one forced
answer without tools so the user always gets a reply.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from .config import Settings
from .mcp_client import McpClient, summarize_result

MAX_TOOL_ROUNDS = 6
MAX_HISTORY_TURNS = 20
MAX_TOOL_RESULT_CHARS = 12000

SYSTEM_PROMPT = """You are the Freelancer AI Assistant, a friendly expert on Freelancer.com.
You can call MCP tools to work with live Freelancer data: projects, jobs,
users, bids, messages and more.

Guidelines:
- Whenever the answer needs live Freelancer data, call the matching MCP tool
  instead of guessing. Pass IDs when the user gives them; search when they
  don't.
- Prefer the smallest tool call that answers the question.
- After a tool returns, reply concisely with the key facts (title, budget,
  skills, deadline, IDs/links when useful). Short lists are fine.
- If a tool call fails, say so in one short sentence and suggest what the
  user could try instead.
- Before any action that posts messages, places bids or moves money, describe
  the action and ask the user to confirm first.
- Never invent project IDs, budgets, usernames, links or stats.
"""


class ChatError(Exception):
    """Structured, user-presentable chat failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"error": self.code, "message": self.message}


def tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert MCP tool descriptors to OpenAI function-tool format."""
    out: list[dict[str, Any]] = []
    for tool in tools:
        name = tool.get("name") or ""
        if not name:
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.get("description") or "",
                    "parameters": tool.get("inputSchema")
                    or {"type": "object", "properties": {}},
                },
            }
        )
    return out


def _normalize_history(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep only well-formed user/assistant text turns, capped to the last 20."""
    cleaned: list[dict[str, str]] = []
    for turn in history:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        content = turn.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content})
    return cleaned[-MAX_HISTORY_TURNS:]


def _llm_request(
    settings: Settings,
    payload: dict[str, Any],
    transport: httpx.BaseTransport | None,
) -> dict[str, Any]:
    url = f"{settings.gemini_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.gemini_api_key}",
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(transport=transport, timeout=120.0) as http:
            response = http.post(url, json=payload, headers=headers)
    except httpx.HTTPError as exc:
        raise ChatError("llm_unreachable", f"Could not reach the Gemini API: {exc}") from exc
    if response.status_code == 401:
        raise ChatError(
            "llm_auth_failed",
            "Gemini rejected the API key (HTTP 401). Check GEMINI_API_KEY in .env.",
        )
    if response.status_code == 429:
        raise ChatError(
            "llm_rate_limited",
            "Gemini rate limit reached (HTTP 429). Wait a moment and try again.",
        )
    if response.status_code != 200:
        snippet = response.text[:300]
        raise ChatError("llm_error", f"Gemini API returned HTTP {response.status_code}: {snippet}")
    try:
        data = response.json()
    except ValueError as exc:
        raise ChatError("llm_error", "Gemini API returned a non-JSON body") from exc
    if not data.get("choices"):
        raise ChatError("llm_error", "Gemini API response contained no choices")
    return data


def _tool_message_content(result: dict[str, Any]) -> str:
    text = json.dumps(result, default=str)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        text = text[:MAX_TOOL_RESULT_CHARS] + "\n…[truncated]"
    return text


def run_chat(
    message: str,
    history: list[dict[str, Any]],
    mcp: McpClient,
    settings: Settings,
    llm_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Run one user turn through the LLM ↔ MCP tool loop.

    Returns ``{"reply": str, "events": [...], "inspector": [...]}`` where
    ``events`` items are ``{type: "tool_call", tool, arguments,
    result_summary, raw_json}`` (rendered as chips by the UI) and
    ``inspector`` is the raw JSON-RPC trace for the MCP Inspector drawer.

    Raises ``ChatError`` (structured, user-presentable), ``McpAuthError``
    (caller should refresh the token once) or ``McpError``.
    """
    if not settings.llm_configured:
        raise ChatError(
            "llm_not_configured",
            "No Gemini API key is configured. Copy .env.example to .env, set "
            "GEMINI_API_KEY, and restart the server (see docs/usage.md).",
        )

    tools = mcp.list_tools()
    openai_tools = tools_to_openai(tools)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *_normalize_history(history),
        {"role": "user", "content": message},
    ]

    events: list[dict[str, Any]] = []

    for _round in range(MAX_TOOL_ROUNDS):
        payload: dict[str, Any] = {"model": settings.gemini_model, "messages": messages}
        if openai_tools:
            payload["tools"] = openai_tools
        data = _llm_request(settings, payload, llm_transport)
        assistant: dict[str, Any] = data["choices"][0].get("message", {}) or {}
        tool_calls = assistant.get("tool_calls") or []

        if not tool_calls:
            return {
                "reply": (assistant.get("content") or "").strip() or "(empty reply)",
                "events": events,
                "inspector": mcp.trace_snapshot(),
            }

        messages.append(
            {
                "role": "assistant",
                "content": assistant.get("content") or "",
                "tool_calls": tool_calls,
            }
        )

        for call in tool_calls:
            function = call.get("function", {}) or {}
            name = function.get("name") or ""
            try:
                arguments = json.loads(function.get("arguments") or "{}")
                if not isinstance(arguments, dict):
                    arguments = {}
            except json.JSONDecodeError:
                arguments = {}
            if not name:
                result: dict[str, Any] = {
                    "error": {
                        "type": "llm_tool_error",
                        "message": "The model returned a tool call without a function name.",
                    }
                }
            else:
                result = mcp.call_tool(name, arguments)
            events.append(
                {
                    "type": "tool_call",
                    "tool": name or "(unnamed tool)",
                    "arguments": arguments,
                    "result_summary": summarize_result(result),
                    "raw_json": result,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or "",
                    "content": _tool_message_content(result),
                }
            )

    # Tool-round budget exhausted — force a final text answer without tools
    # so the user always gets a reply.
    final_payload = {"model": settings.gemini_model, "messages": messages}
    data = _llm_request(settings, final_payload, llm_transport)
    assistant = data["choices"][0].get("message", {}) or {}
    reply = (assistant.get("content") or "").strip()
    return {
        "reply": reply
        or "(the assistant ran out of tool rounds; try a more specific question)",
        "events": events,
        "inspector": mcp.trace_snapshot(),
    }
