"""Shared configuration, Ollama/ChromaDB loaders, and dynamic LCEL RAG chain builder."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import requests
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama, OllamaEmbeddings

logger = logging.getLogger(__name__)

# --- Centralized Configuration ---
PDF_DIR = "./pdfs"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "local_pdf_kb"
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".pptx", ".txt", ".csv")

EMBED_MODEL = "qwen3-embedding:0.6b"
EMBED_NUM_CTX = 2048  # Prevents Ollama from pre-allocating 32K KV cache on 16 GB RAM Macs

SUPPORTED_CHAT_MODELS: list[str] = ["gemma4:12b", "phi4-mini:latest"]
DEFAULT_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "gemma4:12b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

# Model-aware context caps optimized for 16 GB Apple Silicon unified memory
MODEL_NUM_CTX: dict[str, int] = {
    "gemma4:12b": 8192,
    "phi4-mini:latest": 16384,
}
DEFAULT_NUM_CTX = 8192
CHAT_KEEP_ALIVE = "2m"
RETRIEVER_K = 4

STRICT_SYSTEM_PROMPT = (
    "You are a precise assistant answering questions strictly from the provided document context.\n"
    "Follow these rules:\n"
    "1. Answer ONLY using facts explicitly stated in the retrieved context.\n"
    "2. Do NOT use outside knowledge, assumptions, or guesswork.\n"
    "3. If the context does not contain enough information to answer the question, respond EXACTLY with:\n"
    "\"I don't have enough information in the documents.\"\n"
    "4. Be concise, accurate, and clear."
)

HYBRID_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to retrieved document context.\n"
    "Follow these rules:\n"
    "1. Prioritize facts from the retrieved context whenever they are relevant to the question.\n"
    "2. If the context does not cover part or all of the question, you may answer using your general knowledge.\n"
    "3. Clearly distinguish between information from the documents and information from general knowledge "
    "(for example, add a short note such as \"Note: Beyond the uploaded documents, based on general knowledge:\").\n"
    "4. Be concise, accurate, and clear."
)

# Backwards-compatible alias
SYSTEM_PROMPT = STRICT_SYSTEM_PROMPT

ANSWER_MODES: list[str] = ["strict", "hybrid"]
DEFAULT_ANSWER_MODE = "strict"

STRICT_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", STRICT_SYSTEM_PROMPT),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
        ),
    ]
)

HYBRID_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", HYBRID_SYSTEM_PROMPT),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
        ),
    ]
)

RAG_PROMPT = STRICT_RAG_PROMPT


def resolve_answer_mode(mode: str | None) -> str:
    """Validate and normalize the requested answer mode ('strict' or 'hybrid')."""
    selected = (mode or DEFAULT_ANSWER_MODE).strip().lower()
    if selected not in ANSWER_MODES:
        raise ValueError(
            f"Unsupported answer mode '{selected}'. Choose one of: {', '.join(ANSWER_MODES)}"
        )
    return selected


def resolve_chat_model(chat_model: str | None) -> str:
    """Validate and normalize the requested chat model name."""
    selected = (chat_model or DEFAULT_CHAT_MODEL).strip()
    if selected not in SUPPORTED_CHAT_MODELS:
        raise ValueError(
            f"Unsupported model '{selected}'. Choose one of: {', '.join(SUPPORTED_CHAT_MODELS)}"
        )
    return selected


def get_num_ctx_for_model(chat_model: str) -> int:
    """Return the memory-safe context window size for the given chat model."""
    return MODEL_NUM_CTX.get(chat_model, DEFAULT_NUM_CTX)


def get_embeddings() -> OllamaEmbeddings:
    """Initialize Ollama embeddings with capped KV cache context."""
    return OllamaEmbeddings(
        model=EMBED_MODEL,
        num_ctx=EMBED_NUM_CTX,
        base_url=OLLAMA_BASE_URL,
    )


def get_vector_store(embeddings: OllamaEmbeddings | None = None) -> Chroma:
    """Load (or create) the persistent local ChromaDB vector store."""
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    embed_fn = embeddings or get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embed_fn,
    )


def get_retriever(vector_store: Chroma | None = None, k: int = RETRIEVER_K):
    """Return a top-k similarity retriever backed by the persistent Chroma store."""
    store = vector_store or get_vector_store()
    return store.as_retriever(search_type="similarity", search_kwargs={"k": k})


def get_chat_llm(chat_model: str = DEFAULT_CHAT_MODEL) -> ChatOllama:
    """Initialize ChatOllama with deterministic temperature and model-aware num_ctx."""
    model_name = resolve_chat_model(chat_model)
    return ChatOllama(
        model=model_name,
        temperature=0,
        num_ctx=get_num_ctx_for_model(model_name),
        keep_alive=CHAT_KEEP_ALIVE,
        base_url=OLLAMA_BASE_URL,
    )


def unload_model(model_name: str, base_url: str = OLLAMA_BASE_URL) -> bool:
    """Explicitly unload a model from Ollama memory using keep_alive=0."""
    if not model_name:
        return False
    url = f"{base_url.rstrip('/')}/api/generate"
    try:
        response = requests.post(
            url,
            json={"model": model_name, "keep_alive": 0},
            timeout=15,
        )
        response.raise_for_status()
        logger.info("Unloaded Ollama model: %s", model_name)
        return True
    except requests.RequestException as exc:
        logger.warning("Could not unload Ollama model '%s': %s", model_name, exc)
        return False


def _normalize_page_number(raw_page: Any) -> int | str:
    """Convert 0-indexed PyPDFLoader page numbers to 1-indexed integers."""
    if isinstance(raw_page, int):
        return raw_page + 1
    if isinstance(raw_page, str) and raw_page.isdigit():
        return int(raw_page) + 1
    return "N/A"


def extract_sources(docs: list[Document]) -> list[dict[str, Any]]:
    """Return deduplicated source metadata (filename and 1-indexed page number)."""
    seen: set[tuple[str, int | str]] = set()
    sources: list[dict[str, Any]] = []
    for doc in docs:
        meta = doc.metadata or {}
        source = str(meta.get("source") or "unknown")
        page = _normalize_page_number(meta.get("page"))
        key = (source, page)
        if key not in seen:
            seen.add(key)
            sources.append({"source": source, "page": page})
    return sources


def format_docs(docs: list[Document]) -> str:
    """Format retrieved documents with source/page headers for the LLM prompt."""
    if not docs:
        return ""
    formatted_chunks: list[str] = []
    for doc in docs:
        meta = doc.metadata or {}
        source = meta.get("source", "unknown")
        page = _normalize_page_number(meta.get("page"))
        formatted_chunks.append(f"[Source: {source}, Page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted_chunks)


def get_index_stats(vector_store: Chroma | None = None) -> dict[str, Any]:
    """Return indexed filenames and total chunk count from ChromaDB."""
    store = vector_store or get_vector_store()
    data = store.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    indexed_files = sorted(
        {
            str(meta["source"])
            for meta in metadatas
            if isinstance(meta, dict) and meta.get("source")
        }
    )
    return {
        "indexed_files": indexed_files,
        "file_count": len(indexed_files),
        "total_chunks": len(data.get("ids") or []),
    }


def build_rag_chain(
    question: str,
    chat_model: str = DEFAULT_CHAT_MODEL,
    vector_store: Chroma | None = None,
    k: int = RETRIEVER_K,
    mode: str = DEFAULT_ANSWER_MODE,
) -> tuple[Runnable, list[dict[str, Any]]]:
    """Retrieve context once and build a streaming/invokable LCEL RAG chain + citations.

    Args:
        question: User question.
        chat_model: Ollama chat model name.
        vector_store: Optional pre-loaded Chroma vector store.
        k: Number of top similar chunks to retrieve.
        mode: 'strict' (documents only) or 'hybrid' (documents + general knowledge).

    Returns:
        (chain, sources) where:
          - chain accepts {} or any dict (context/question are pre-bound via partial)
            and yields/returns str tokens.
          - sources is a deduplicated list of {"source": filename, "page": page_number}.
    """
    model_name = resolve_chat_model(chat_model)
    answer_mode = resolve_answer_mode(mode)
    retriever = get_retriever(vector_store=vector_store, k=k)
    docs = retriever.invoke(question)
    sources = extract_sources(docs)
    context = format_docs(docs)

    llm = get_chat_llm(chat_model=model_name)
    prompt_template = HYBRID_RAG_PROMPT if answer_mode == "hybrid" else STRICT_RAG_PROMPT
    prompt = prompt_template.partial(context=context, question=question)
    chain: Runnable = prompt | llm | StrOutputParser()
    return chain, sources
