"""Configuration for the MCP chatbot demo.

Loads the project-root ``.env`` file with a tiny built-in parser (no extra
dependency), then exposes a typed ``Settings`` object. Precedence:

    real environment variable  >  .env file value  >  built-in default

The variable names mirror ``.env.example`` exactly. No secrets are hardcoded
here — everything comes from the environment / ``.env``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# backend/config.py -> backend/ -> project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
TOKENS_FILE = Path(__file__).resolve().parent / ".tokens.json"


def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse a .env file: KEY=VALUE lines, '#' comments, blank lines skipped.

    Understands simple single/double-quoted values; no shell expansion.
    """
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def _lookup(env: dict[str, str], key: str, default: str = "") -> str:
    return os.environ.get(key) or env.get(key) or default


@dataclass
class Settings:
    """Typed application settings (mutable so tests can override fields)."""

    # --- LLM (Google Gemini, OpenAI-compatible REST API) ---
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"

    # --- Freelancer MCP server ---
    mcp_server_url: str = "https://mcp.freelancer.com/mcp"
    mcp_protocol_version: str = "2025-03-26"

    # --- Freelancer MCP OAuth (dynamically registered public client) ---
    mcp_oauth_client_id: str = ""
    mcp_oauth_authorization_endpoint: str = "https://mcp.freelancer.com/oauth/authorize"
    mcp_oauth_token_endpoint: str = "https://mcp.freelancer.com/oauth/token"
    mcp_oauth_registration_endpoint: str = "https://mcp.freelancer.com/oauth/register"
    mcp_oauth_revocation_endpoint: str = "https://mcp.freelancer.com/oauth/revoke"
    mcp_oauth_scopes: str = "hire:read hire:write messages:write money:write"
    mcp_redirect_uri: str = "https://mcp-chatbot-demo.vercel.app/api/oauth/callback"

    # --- App server ---
    app_host: str = "127.0.0.1"
    app_port: int = 8000

    @property
    def scope_list(self) -> list[str]:
        return [s for s in self.mcp_oauth_scopes.split() if s]

    @property
    def llm_configured(self) -> bool:
        value = self.gemini_api_key.strip()
        if not value or value.lower().startswith("your-"):
            return False
        return True


def load_settings() -> Settings:
    env = _parse_env_file(ENV_FILE)
    return Settings(
        gemini_api_key=_lookup(env, "GEMINI_API_KEY"),
        gemini_model=_lookup(env, "GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_base_url=_lookup(
            env,
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai",
        ),
        mcp_server_url=_lookup(env, "MCP_SERVER_URL", "https://mcp.freelancer.com/mcp"),
        mcp_protocol_version=_lookup(env, "MCP_PROTOCOL_VERSION", "2025-03-26"),
        mcp_oauth_client_id=_lookup(env, "MCP_OAUTH_CLIENT_ID"),
        mcp_oauth_authorization_endpoint=_lookup(
            env,
            "MCP_OAUTH_AUTHORIZATION_ENDPOINT",
            "https://mcp.freelancer.com/oauth/authorize",
        ),
        mcp_oauth_token_endpoint=_lookup(
            env, "MCP_OAUTH_TOKEN_ENDPOINT", "https://mcp.freelancer.com/oauth/token"
        ),
        mcp_oauth_registration_endpoint=_lookup(
            env,
            "MCP_OAUTH_REGISTRATION_ENDPOINT",
            "https://mcp.freelancer.com/oauth/register",
        ),
        mcp_oauth_revocation_endpoint=_lookup(
            env, "MCP_OAUTH_REVOCATION_ENDPOINT", "https://mcp.freelancer.com/oauth/revoke"
        ),
        mcp_oauth_scopes=_lookup(
            env, "MCP_OAUTH_SCOPES", "hire:read hire:write messages:write money:write"
        ),
        mcp_redirect_uri=_lookup(
            env, "MCP_REDIRECT_URI", "https://mcp-chatbot-demo.vercel.app/api/oauth/callback"
        ),
        app_host=_lookup(env, "APP_HOST", "127.0.0.1"),
        app_port=int(_lookup(env, "APP_PORT", "8000") or 8000),
    )


_settings: Settings | None = None


def get_settings() -> Settings:
    """Cached settings singleton (tests may mutate fields directly)."""
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings


def reset_settings_cache() -> None:
    """Force a reload on the next get_settings() call (tests / tooling)."""
    global _settings
    _settings = None
