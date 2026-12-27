"""FastAPI REST server for the local RAG pipeline."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ingest import ingest_pdfs
from rag_core import (
    DEFAULT_ANSWER_MODE,
    DEFAULT_CHAT_MODEL,
    EMBED_MODEL,
    SUPPORTED_CHAT_MODELS,
    build_rag_chain,
    get_index_stats,
    get_vector_store,
    resolve_answer_mode,
    resolve_chat_model,
    unload_model,
)

app = FastAPI(
    title="Local RAG API",
    description="Local Retrieval-Augmented Generation API powered by LangChain, Ollama, and ChromaDB.",
    version="1.0.0",
)

# Track the last active chat model so we can unload it cleanly when switching models.
_active_chat_model: str | None = None


class IngestRequest(BaseModel):
    force_rebuild: bool = Field(
        default=False,
        description="If true, clear ChromaDB and re-index all PDFs from scratch.",
    )


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to answer from indexed documents.")
    model: str = Field(
        default=DEFAULT_CHAT_MODEL,
        description=f"Chat model to use ({', '.join(SUPPORTED_CHAT_MODELS)}).",
    )
    mode: str = Field(
        default=DEFAULT_ANSWER_MODE,
        description="Answer mode: 'strict' (documents only) or 'hybrid' (documents + general knowledge).",
    )
    stream: bool = Field(
        default=False,
        description="If true, stream plain-text answer chunks.",
    )


class SourceItem(BaseModel):
    source: str
    page: int | str


class AskResponse(BaseModel):
    answer: str
    model: str
    mode: str
    sources: list[SourceItem]


@app.get("/health")
def health() -> dict[str, Any]:
    """Return server status, model configuration, indexed files, and chunk count."""
    try:
        stats = get_index_stats()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read ChromaDB stats: {exc}") from exc

    return {
        "status": "ok",
        "embedding_model": EMBED_MODEL,
        "default_chat_model": DEFAULT_CHAT_MODEL,
        "supported_chat_models": SUPPORTED_CHAT_MODELS,
        "indexed_files": stats["indexed_files"],
        "file_count": stats["file_count"],
        "total_chunks": stats["total_chunks"],
    }


@app.post("/ingest")
def ingest(
    force_rebuild_query: bool | None = Query(default=None, alias="force_rebuild"),
    body: IngestRequest | None = None,
) -> dict[str, Any]:
    """Run incremental PDF indexing (or full rebuild when force_rebuild=true)."""
    force_rebuild = (
        force_rebuild_query
        if force_rebuild_query is not None
        else (body.force_rebuild if body is not None else False)
    )
    try:
        return ingest_pdfs(force_rebuild=force_rebuild)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Answer a question from indexed PDFs using the selected Ollama chat model."""
    global _active_chat_model

    try:
        selected_model = resolve_chat_model(request.model)
        selected_mode = resolve_answer_mode(request.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if _active_chat_model and _active_chat_model != selected_model:
        unload_model(_active_chat_model)
    _active_chat_model = selected_model

    try:
        vector_store = get_vector_store()
        chain, sources = build_rag_chain(
            question=request.question,
            chat_model=selected_model,
            vector_store=vector_store,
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
        answer = chain.invoke({})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {exc}") from exc

    return AskResponse(
        answer=answer,
        model=selected_model,
        mode=selected_mode,
        sources=[SourceItem(**src) for src in sources],
    )
