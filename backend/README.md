# Freelancer AI Assistant — backend

FastAPI backend that wires the chat UI to Freelancer.com's official MCP
server (Streamable HTTP, OAuth + PKCE) and to Google Gemini through its
OpenAI-compatible REST API. No SDKs — just FastAPI, httpx and pydantic.

## Quickstart

From the project root:

1. Copy `.env.example` to `.env` and fill in your Gemini API key
   (see `docs/usage.md`).
2. Create a virtualenv and install dependencies:

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r backend/requirements.txt
   ```

3. Run the dev server (it also serves the frontend at the same origin):

   ```bash
   .venv/bin/uvicorn backend.main:app --reload
   ```

   or, to honor `APP_HOST`/`APP_PORT` from `.env`:

   ```bash
   .venv/bin/python -m backend.main
   ```

4. Open http://127.0.0.1:8000 → Settings → "Connect Freelancer account",
   approve the OAuth consent once, then chat.

## Tests (no network access required)

```bash
.venv/bin/python -m pytest backend/tests -q
```

All external services (Freelancer MCP, OAuth, Gemini) are faked with
httpx MockTransport, so the suite runs fully offline.

See `docs/usage.md` (how to use) and `docs/maintenance.md` (how it works,
troubleshooting, how to extend).
