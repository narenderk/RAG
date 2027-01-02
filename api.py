"""FastAPI REST server for the multi-tenant local RAG platform."""

from __future__ import annotations

import os
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ingest import ingest_pdfs
from rag_core import (
    DEFAULT_ANSWER_MODE,
    DEFAULT_CHAT_MODEL,
    DEFAULT_RETRIEVER_K,
    EMBED_MODEL,
    MAX_QUESTION_LENGTH,
    SUPPORTED_CHAT_MODELS,
    build_rag_chain,
    delete_org_collection,
    get_index_stats,
    get_org_data_dir,
    get_vector_store,
    resolve_answer_mode,
    resolve_chat_model,
    sanitize_llm_output,
    unload_model,
    validate_org_id,
)
from tenant_db import (
    ORG_STATUS_VALUES,
    create_org,
    delete_org,
    get_org,
    init_db,
    list_orgs,
    update_org,
)

ALLOW_HYBRID_MODE = os.getenv("ALLOW_HYBRID_MODE", "true").strip().lower() == "true"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize the SQLite master config database on server startup."""
    init_db()
    yield


app = FastAPI(
    title="Multi-Tenant Local RAG API",
    description=(
        "Multi-tenant Retrieval-Augmented Generation API powered by "
        "SQLite master config, LangChain, Ollama, and per-org ChromaDB collections."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# Track the last active chat model so we can unload it cleanly when switching models.
_active_chat_model: str | None = None


# --- Pydantic Schemas ---

class OrgCreateRequest(BaseModel):
    org_id: str = Field(..., min_length=1, max_length=59, description="Unique org slug (e.g. acme).")
    org_name: str = Field(..., min_length=1, description="Display name (e.g. Acme Corp).")
    description: str = Field(default="")
    contact_email: str = Field(default="")
    default_chat_model: str = Field(default=DEFAULT_CHAT_MODEL)
    default_mode: str = Field(default=DEFAULT_ANSWER_MODE)
    retriever_k: int = Field(default=DEFAULT_RETRIEVER_K, ge=1, le=20)


class OrgUpdateRequest(BaseModel):
    org_name: str | None = None
    description: str | None = None
    contact_email: str | None = None
    default_chat_model: str | None = None
    default_mode: str | None = None
    retriever_k: int | None = Field(default=None, ge=1, le=20)
    status: str | None = Field(default=None, description=f"One of: {', '.join(ORG_STATUS_VALUES)}")


class IngestRequest(BaseModel):
    org_id: str | None = Field(default=None, description="Org ID (or pass X-Org-ID header).")
    force_rebuild: bool = Field(
        default=False,
        description="If true, clear this org's ChromaDB collection and re-index from scratch.",
    )


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="Question to answer from org documents.",
    )
    org_id: str | None = Field(default=None, description="Org ID (or pass X-Org-ID header).")
    model: str | None = Field(
        default=None,
        description=f"Optional override ({', '.join(SUPPORTED_CHAT_MODELS)}). Defaults to org config.",
    )
    mode: str | None = Field(
        default=None,
        description="Optional override: 'strict' or 'hybrid'. Defaults to org config.",
    )
    stream: bool = Field(default=False, description="If true, stream plain-text answer chunks.")


class SourceItem(BaseModel):
    source: str
    page: int | str


class AskResponse(BaseModel):
    org_id: str
    answer: str
    model: str
    mode: str
    sources: list[SourceItem]


def _resolve_active_org(header_org_id: str | None, body_org_id: str | None) -> dict[str, Any]:
    raw_org_id = header_org_id or body_org_id
    if not raw_org_id:
        raise HTTPException(
            status_code=400,
            detail="Missing organization ID. Provide the X-Org-ID header or org_id field.",
        )
    try:
        tid = validate_org_id(raw_org_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    org = get_org(tid)
    if not org:
        raise HTTPException(status_code=404, detail=f"Organization '{tid}' not found.")
    if org["status"] != "active":
        raise HTTPException(status_code=403, detail=f"Organization '{tid}' is disabled.")
    return org


# --- Organization Management Endpoints (Master Config DB) ---

@app.post("/orgs", status_code=201)
def create_organization(request: OrgCreateRequest) -> dict[str, Any]:
    """Register a new organization in SQLite and create its isolated document folder."""
    try:
        model = resolve_chat_model(request.default_chat_model)
        mode = resolve_answer_mode(request.default_mode)
        return create_org(
            org_id=request.org_id,
            org_name=request.org_name,
            description=request.description,
            contact_email=request.contact_email,
            default_chat_model=model,
            default_mode=mode,
            retriever_k=request.retriever_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/orgs")
def get_organizations(include_disabled: bool = Query(default=True)) -> dict[str, Any]:
    """List organizations from SQLite along with their ChromaDB file and chunk counts."""
    orgs = list_orgs(include_disabled=include_disabled)
    enriched: list[dict[str, Any]] = []
    for org in orgs:
        try:
            stats = get_index_stats(org_id=org["org_id"])
            file_count = stats["file_count"]
            total_chunks = stats["total_chunks"]
        except Exception:
            file_count = 0
            total_chunks = 0
        enriched.append({**org, "file_count": file_count, "total_chunks": total_chunks})
    return {"organizations": enriched, "count": len(enriched)}


@app.get("/orgs/{org_id}")
def get_organization(org_id: str) -> dict[str, Any]:
    """Get configuration and knowledge base stats for a single organization."""
    try:
        tid = validate_org_id(org_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    org = get_org(tid)
    if not org:
        raise HTTPException(status_code=404, detail=f"Organization '{tid}' not found.")

    stats = get_index_stats(org_id=tid)
    return {**org, **stats}


@app.patch("/orgs/{org_id}")
def update_organization(org_id: str, request: OrgUpdateRequest) -> dict[str, Any]:
    """Update organization metadata, default model/mode, retriever_k, or status."""
    try:
        tid = validate_org_id(org_id)
        updates = request.model_dump(exclude_none=True)
        if "default_chat_model" in updates:
            updates["default_chat_model"] = resolve_chat_model(updates["default_chat_model"])
        if "default_mode" in updates:
            updates["default_mode"] = resolve_answer_mode(updates["default_mode"])
        return update_org(tid, **updates)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/orgs/{org_id}")
def delete_organization(
    org_id: str,
    delete_data: bool = Query(
        default=False,
        description="If true, also delete the org's ChromaDB collection and document folder.",
    ),
) -> dict[str, Any]:
    """Delete an organization from the master config DB (and optionally its KB data)."""
    try:
        tid = validate_org_id(org_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    deleted_db = delete_org(tid)
    if not deleted_db:
        raise HTTPException(status_code=404, detail=f"Organization '{tid}' not found.")

    deleted_collection = False
    deleted_folder = False
    if delete_data:
        deleted_collection = delete_org_collection(tid)
        org_dir = get_org_data_dir(tid)
        if org_dir.exists():
            shutil.rmtree(org_dir)
            deleted_folder = True

    return {
        "org_id": tid,
        "deleted_config": True,
        "deleted_collection": deleted_collection,
        "deleted_folder": deleted_folder,
    }


# --- Health & Org-Scoped RAG Endpoints ---

@app.get("/health")
def health(x_org_id: str | None = Header(default=None, alias="X-Org-ID")) -> dict[str, Any]:
    """Return server status, model configuration, org count, and optional org KB stats."""
    all_orgs = list_orgs(include_disabled=True)
    payload: dict[str, Any] = {
        "status": "ok",
        "embedding_model": EMBED_MODEL,
        "default_chat_model": DEFAULT_CHAT_MODEL,
        "supported_chat_models": SUPPORTED_CHAT_MODELS,
        "org_count": len(all_orgs),
    }
    if x_org_id:
        org = _resolve_active_org(x_org_id, None)
        payload["org_stats"] = get_index_stats(org_id=org["org_id"])
    return payload


@app.post("/ingest")
def ingest(
    force_rebuild_query: bool | None = Query(default=None, alias="force_rebuild"),
    x_org_id: str | None = Header(default=None, alias="X-Org-ID"),
    body: IngestRequest | None = None,
) -> dict[str, Any]:
    """Run incremental document indexing for the specified organization."""
    org = _resolve_active_org(x_org_id, body.org_id if body else None)
    force_rebuild = (
        force_rebuild_query
        if force_rebuild_query is not None
        else (body.force_rebuild if body is not None else False)
    )
    try:
        return ingest_pdfs(org_id=org["org_id"], force_rebuild=force_rebuild)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    x_org_id: str | None = Header(default=None, alias="X-Org-ID"),
):
    """Answer a question from the requested organization's isolated ChromaDB collection."""
    global _active_chat_model

    org = _resolve_active_org(x_org_id, request.org_id)
    org_id = org["org_id"]

    try:
        selected_model = resolve_chat_model(request.model or org["default_chat_model"])
        selected_mode = resolve_answer_mode(request.mode or org["default_mode"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if selected_mode == "hybrid" and not ALLOW_HYBRID_MODE:
        raise HTTPException(
            status_code=403,
            detail="Hybrid mode is disabled by server policy (ALLOW_HYBRID_MODE=false).",
        )

    if _active_chat_model and _active_chat_model != selected_model:
        unload_model(_active_chat_model)
    _active_chat_model = selected_model

    try:
        vector_store = get_vector_store(org_id=org_id)
        chain, sources = build_rag_chain(
            question=request.question,
            org_id=org_id,
            chat_model=selected_model,
            vector_store=vector_store,
            k=org["retriever_k"],
            mode=selected_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to run RAG pipeline: {exc}") from exc

    if request.stream:
        def token_generator():
            for chunk in chain.stream({}):
                yield chunk

        return StreamingResponse(token_generator(), media_type="text/plain")

    try:
        answer = sanitize_llm_output(chain.invoke({}))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {exc}") from exc

    return AskResponse(
        org_id=org_id,
        answer=answer,
        model=selected_model,
        mode=selected_mode,
        sources=[SourceItem(**src) for src in sources],
    )
