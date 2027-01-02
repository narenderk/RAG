# MCP Server Development Guide — Multi-Tenant Local RAG API

This guide documents the design, tool contract, implementation plan, and client integration for an **MCP (Model Context Protocol) server** (`mcp_server.py`) that exposes **all 8 endpoints** of the local FastAPI RAG server (`http://127.0.0.1:8000`) to any MCP-compatible AI agent tool (Antigravity, Claude Desktop, Cursor, Windsurf, VS Code).

## Architecture

```mermaid
flowchart LR
    Agent["AI Agent Tool<br/>(Antigravity, Claude Desktop, Cursor)"]
    MCP["mcp_server.py<br/>(FastMCP · stdio / streamable-http)"]
    API["api.py (FastAPI)<br/>http://127.0.0.1:8000"]
    DB["SQLite Master Config<br/>+ ChromaDB (org_*)"]
    LLM["Ollama<br/>(gemma4:12b / phi4-mini)"]

    Agent -- "MCP Protocol (stdio)" --> MCP
    MCP -- "HTTP REST (requests)" --> API
    API --> DB
    API --> LLM
```

## Libraries & Technologies Used

No **LangChain**, **OpenAI SDK**, or **Anthropic SDK** are needed in `mcp_server.py`. All RAG and LLM logic already lives inside `api.py`, so the MCP server is a thin, vendor-neutral adapter built with plain Python plus one lightweight package:

| Library / Tech | Status | Role in `mcp_server.py` |
| --- | --- | --- |
| **`mcp`** *(official MCP Python SDK, includes `FastMCP`)* | Only new package to install | Implements the MCP protocol (JSON-RPC over `stdio` or `streamable-http`), `@mcp.tool()` registration, and automatic input schema generation from Python type hints. |
| **`requests`** | Already installed | Sends HTTP REST calls to the FastAPI backend (`http://127.0.0.1:8000`). |
| **Python stdlib** (`argparse`, `logging`, `os`, `sys`) | Built-in | CLI flags (`--transport`, `--host`, `--port`), `stderr`-only logging, and env config (`RAG_API_BASE_URL`). |
| **`tenant_db.validate_org_id`** | Already in repo | Validates `org_id` locally before constructing URLs like `/orgs/{org_id}`. |

## Tool Mapping (All `api.py` Endpoints)

| MCP Tool Name | FastAPI Endpoint | Key Parameters | Timeout |
| --- | --- | --- | --- |
| `rag_health` | `GET /health` | `org_id: str \| None = None` (`X-Org-ID`) | `15s` |
| `rag_list_orgs` | `GET /orgs` | `include_disabled: bool = True` | `15s` |
| `rag_get_org` | `GET /orgs/{org_id}` | `org_id: str` | `15s` |
| `rag_create_org` | `POST /orgs` | `org_id`, `org_name`, `description=""`, `contact_email=""`, `default_chat_model="gemma4:12b"`, `default_mode="strict"`, `retriever_k=4` | `15s` |
| `rag_update_org` | `PATCH /orgs/{org_id}` | `org_id`, optional `org_name`, `description`, `contact_email`, `default_chat_model`, `default_mode`, `retriever_k`, `status` | `15s` |
| `rag_delete_org` | `DELETE /orgs/{org_id}` | `org_id: str`, `delete_data: bool = False` *(safe default)* | `30s` |
| `rag_ingest` | `POST /ingest` | `org_id: str`, `force_rebuild: bool = False` (`X-Org-ID`) | `180s` |
| `rag_ask` | `POST /ask` | `org_id: str`, `question: str`, `model: str \| None = None`, `mode: str \| None = None` (`stream=False` for structured JSON + `sources`) | `120s` |

## Design & Security Principles

- **Official SDK:** Uses `mcp` (`FastMCP` from `mcp.server.fastmcp`). Add `mcp` to `requirements.txt` (`requests` is already installed).
- **Transports:** Defaults to **`stdio`** (universal across MCP clients), with optional `--transport streamable-http --host 127.0.0.1 --port 8001` CLI flags.
- **No `stdout` pollution:** Logging must go to **`stderr`** so `stdio` JSON-RPC framing is never corrupted.
- **Configurable target URL:** Reads `RAG_API_BASE_URL` (default `http://127.0.0.1:8000`).
- **Path-traversal protection:** Reuses `validate_org_id()` from `tenant_db.py` before interpolating `org_id` into `/orgs/{org_id}`.
- **Graceful error handling:** Connection failures and HTTP 4xx/5xx responses return structured dicts (`{"error": True, "status_code": ..., "detail": ...}`) rather than crashing the MCP server.
- **Destructive-action warnings:** Tool docstrings explicitly warn AI agents before calling `rag_delete_org(delete_data=True)` or `rag_ingest(force_rebuild=True)`.

## Files to Create / Update

1. **`requirements.txt`** — add `mcp`.
2. **`mcp_server.py`** — FastMCP server exposing all 8 tools with `_request()` helper, timeouts, error handling, and `--transport` / `--host` / `--port` CLI args.
3. **`tests/test_mcp_server.py`** — `unittest` suite mocking `requests.request` to verify all 8 tools, `X-Org-ID` headers, invalid `org_id` rejection, and HTTP/connection error handling.
4. **`README.md`** — link to `MCP_SERVER.md` and note MCP integration.

## MCP Client Configuration Snippet

First start the FastAPI backend:

```bash
uv run uvicorn api:app --reload
```

Then register `mcp_server.py` in your AI agent tool (Antigravity, Claude Desktop, Cursor, VS Code):

```json
{
  "mcpServers": {
    "local-rag": {
      "command": "/Users/naren/R&D/RAG/.venv/bin/python",
      "args": ["/Users/naren/R&D/RAG/mcp_server.py"],
      "env": {
        "RAG_API_BASE_URL": "http://127.0.0.1:8000"
      }
    }
  }
}
```

## Verification Checklist

1. Install dependency:
   ```bash
   uv pip install mcp
   ```
2. Syntax check:
   ```bash
   .venv/bin/python -m py_compile mcp_server.py tests/test_mcp_server.py
   ```
3. Run all unit tests (security hardening, multi-tenant isolation, MCP tools):
   ```bash
   .venv/bin/python -m unittest discover -s tests -v
   ```
4. Live check via any MCP client:
   - Call `rag_health` to confirm API connectivity.
   - Call `rag_list_orgs` to list configured organizations.
   - Call `rag_ask(org_id="acme", question="...")` to verify org-isolated Q&A and citations.
