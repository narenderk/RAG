"""Streamlit web UI for the local RAG pipeline with live model switching."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ingest import ingest_pdfs
from rag_core import (
    ANSWER_MODES,
    DEFAULT_ANSWER_MODE,
    DEFAULT_CHAT_MODEL,
    EMBED_MODEL,
    PDF_DIR,
    SUPPORTED_CHAT_MODELS,
    build_rag_chain,
    get_index_stats,
    get_vector_store,
    unload_model,
)

MODEL_LABELS: dict[str, str] = {
    "gemma4:12b": "gemma4:12b (Higher Accuracy)",
    "phi4-mini:latest": "phi4-mini:latest (Faster / Low RAM)",
}

MODE_LABELS: dict[str, str] = {
    "strict": "Strict (Docs Only)",
    "hybrid": "Hybrid (Docs + General Knowledge)",
}

st.set_page_config(page_title="Local PDF RAG", page_icon="📚", layout="wide")


@st.cache_resource
def load_vector_store():
    """Cache the persistent ChromaDB vector store across Streamlit reruns."""
    return get_vector_store()


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_model" not in st.session_state:
        st.session_state.active_model = (
            DEFAULT_CHAT_MODEL
            if DEFAULT_CHAT_MODEL in SUPPORTED_CHAT_MODELS
            else SUPPORTED_CHAT_MODELS[0]
        )
    if "switch_notice" not in st.session_state:
        st.session_state.switch_notice = None
    if "answer_mode" not in st.session_state:
        st.session_state.answer_mode = DEFAULT_ANSWER_MODE


def render_sources(sources: list[dict]) -> None:
    with st.expander("Sources", expanded=False):
        if not sources:
            st.caption("No matching source chunks found.")
            return
        for src in sources:
            st.markdown(f"- `{src['source']}` — page **{src['page']}**")


def main() -> None:
    init_session_state()
    vector_store = load_vector_store()

    # --- Sidebar ---
    with st.sidebar:
        st.header("Model Settings")

        current_index = (
            SUPPORTED_CHAT_MODELS.index(st.session_state.active_model)
            if st.session_state.active_model in SUPPORTED_CHAT_MODELS
            else 0
        )
        selected_model = st.selectbox(
            "Chat Model",
            options=SUPPORTED_CHAT_MODELS,
            index=current_index,
            format_func=lambda m: MODEL_LABELS.get(m, m),
            help="Switching models unloads the previous model immediately to free unified memory.",
        )

        if selected_model != st.session_state.active_model:
            previous_model = st.session_state.active_model
            unloaded = unload_model(previous_model)
            st.session_state.active_model = selected_model
            if unloaded:
                st.session_state.switch_notice = (
                    f"Unloaded `{previous_model}` and switched to `{selected_model}`."
                )
            else:
                st.session_state.switch_notice = (
                    f"Switched to `{selected_model}` (`{previous_model}` was not loaded or could not be unloaded)."
                )

        if st.session_state.switch_notice:
            st.caption(st.session_state.switch_notice)

        st.session_state.answer_mode = st.radio(
            "Answer Mode",
            options=ANSWER_MODES,
            index=ANSWER_MODES.index(st.session_state.answer_mode),
            format_func=lambda m: MODE_LABELS.get(m, m),
            help=(
                "Strict answers only from uploaded documents. "
                "Hybrid uses documents first and falls back to general knowledge."
            ),
        )

        st.divider()
        st.header("Knowledge Base")
        st.caption(f"Embedding model: `{EMBED_MODEL}`")

        try:
            stats = get_index_stats(vector_store)
            col1, col2 = st.columns(2)
            col1.metric("Indexed Files", stats["file_count"])
            col2.metric("Total Chunks", stats["total_chunks"])
        except Exception as exc:
            st.error(f"Could not read ChromaDB stats: {exc}")
            stats = {"indexed_files": [], "file_count": 0, "total_chunks": 0}

        if stats["indexed_files"]:
            with st.expander("View Indexed Documents"):
                for filename in stats["indexed_files"]:
                    st.markdown(f"- `{filename}`")

        uploaded_files = st.file_uploader(
            "Upload documents (PDF, DOCX, PPTX, TXT, CSV)",
            type=["pdf", "docx", "pptx", "txt", "csv"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            pdf_dir = Path(PDF_DIR)
            pdf_dir.mkdir(parents=True, exist_ok=True)
            saved_names: list[str] = []
            for uploaded in uploaded_files:
                dest = pdf_dir / Path(uploaded.name).name
                dest.write_bytes(uploaded.getvalue())
                saved_names.append(dest.name)
            st.success(f"Saved {len(saved_names)} file(s) to `{PDF_DIR}`.")

        btn_col1, btn_col2 = st.columns(2)
        if btn_col1.button("Index New Files", type="primary", use_container_width=True):
            with st.spinner("Incrementally indexing documents..."):
                try:
                    summary = ingest_pdfs(force_rebuild=False)
                    load_vector_store.clear()
                    st.success(
                        f"Done! New: {len(summary['indexed_files'])}, "
                        f"Updated: {len(summary['updated_files'])}, "
                        f"Skipped: {len(summary['skipped_files'])}, "
                        f"Chunks added: {summary['chunks_added']}"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")

        if btn_col2.button("Full Rebuild", use_container_width=True):
            with st.spinner("Rebuilding entire ChromaDB index..."):
                try:
                    summary = ingest_pdfs(force_rebuild=True)
                    load_vector_store.clear()
                    st.success(
                        f"Rebuilt! Indexed: {len(summary['indexed_files'])}, "
                        f"Total chunks: {summary['total_chunks']}"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Rebuild failed: {exc}")

    # --- Main Chat Area ---
    st.title("Local Document RAG Assistant")
    st.caption(
        f"Active chat model: `{st.session_state.active_model}` | "
        f"Mode: `{MODE_LABELS.get(st.session_state.answer_mode, st.session_state.answer_mode)}` | "
        f"Embedding model: `{EMBED_MODEL}`"
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant" and message.get("model"):
                mode_label = MODE_LABELS.get(
                    message.get("mode", DEFAULT_ANSWER_MODE),
                    message.get("mode", DEFAULT_ANSWER_MODE),
                )
                st.caption(f"Model: `{message['model']}` · Mode: `{mode_label}`")
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                render_sources(message["sources"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        active_model = st.session_state.active_model
        active_mode = st.session_state.answer_mode
        active_mode_label = MODE_LABELS.get(active_mode, active_mode)
        with st.chat_message("assistant"):
            st.caption(f"Model: `{active_model}` · Mode: `{active_mode_label}`")
            try:
                vector_store = load_vector_store()
                chain, sources = build_rag_chain(
                    question=prompt,
                    chat_model=active_model,
                    vector_store=vector_store,
                    mode=active_mode,
                )
                response_text = st.write_stream(chain.stream({}))
                render_sources(sources)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_text,
                        "model": active_model,
                        "mode": active_mode,
                        "sources": sources,
                    }
                )
            except Exception as exc:
                error_msg = f"Error generating response: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_msg,
                        "model": active_model,
                        "mode": active_mode,
                        "sources": [],
                    }
                )


if __name__ == "__main__":
    main()
