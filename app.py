"""UI-first multi-tenant RAG platform built with Streamlit, SQLite, ChromaDB, and Ollama."""

from __future__ import annotations

import shutil
from pathlib import Path

import streamlit as st

from ingest import ingest_pdfs
from rag_core import (
    ANSWER_MODES,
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
    sanitize_llm_output,
    unload_model,
)
from tenant_db import (
    MASTER_DB_PATH,
    ORG_STATUS_VALUES,
    create_org,
    delete_org,
    get_org,
    init_db,
    list_orgs,
    update_org,
)

MODEL_LABELS: dict[str, str] = {
    "gemma4:12b": "gemma4:12b (Higher Accuracy)",
    "phi4-mini:latest": "phi4-mini:latest (Faster / Low RAM)",
}

MODE_LABELS: dict[str, str] = {
    "strict": "Strict (Docs Only)",
    "hybrid": "Hybrid (Docs + General Knowledge)",
}

NAV_ORGS = "Organizations"
NAV_CHAT = "Knowledge Base & Chat"

st.set_page_config(page_title="Multi-Tenant RAG Platform", page_icon="🏢", layout="wide")


@st.cache_resource
def load_vector_store(org_id: str):
    """Cache each organization's persistent ChromaDB collection independently."""
    return get_vector_store(org_id=org_id)


def init_session_state() -> None:
    init_db()
    if "nav_page" not in st.session_state:
        has_active_orgs = len(list_orgs(include_disabled=False)) > 0
        st.session_state.nav_page = NAV_CHAT if has_active_orgs else NAV_ORGS
    if "active_org_id" not in st.session_state:
        st.session_state.active_org_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_model" not in st.session_state:
        st.session_state.active_model = (
            DEFAULT_CHAT_MODEL
            if DEFAULT_CHAT_MODEL in SUPPORTED_CHAT_MODELS
            else SUPPORTED_CHAT_MODELS[0]
        )
    if "answer_mode" not in st.session_state:
        st.session_state.answer_mode = DEFAULT_ANSWER_MODE
    if "switch_notice" not in st.session_state:
        st.session_state.switch_notice = None


def _sync_org_defaults(org: dict) -> None:
    """Apply an organization's saved model and answer mode defaults on switch."""
    if org["default_chat_model"] in SUPPORTED_CHAT_MODELS:
        st.session_state.active_model = org["default_chat_model"]
    if org["default_mode"] in ANSWER_MODES:
        st.session_state.answer_mode = org["default_mode"]


def render_sources(sources: list[dict]) -> None:
    with st.expander("Sources", expanded=False):
        if not sources:
            st.caption("No matching source chunks found.")
            return
        for src in sources:
            st.markdown(f"- `{src['source']}` — page **{src['page']}**")


def _safe_org_stats(org_id: str) -> dict:
    try:
        return get_index_stats(org_id=org_id, vector_store=load_vector_store(org_id))
    except Exception:
        return {"indexed_files": [], "file_count": 0, "total_chunks": 0}


def render_org_admin_page() -> None:
    st.title("Organizations Admin Console")
    st.caption(
        f"Master config DB: `{MASTER_DB_PATH}` · Each organization has its own "
        "document folder (`./pdfs/<org_id>/`) and dedicated ChromaDB collection (`org_<org_id>`)."
    )

    # --- Create Organization Form ---
    with st.expander("Create New Organization", expanded=len(list_orgs(include_disabled=True)) == 0):
        with st.form("create_org_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            org_id_input = col1.text_input(
                "Organization ID (slug)",
                placeholder="e.g. acme",
                help="Lowercase letters, numbers, hyphens, or underscores.",
            )
            org_name_input = col2.text_input(
                "Organization Name",
                placeholder="e.g. Acme Corp",
            )
            col3, col4 = st.columns(2)
            contact_email_input = col3.text_input(
                "Contact Email (optional)",
                placeholder="admin@acme.com",
            )
            retriever_k_input = col4.number_input(
                "Top-k Chunks (retriever_k)",
                min_value=1,
                max_value=20,
                value=DEFAULT_RETRIEVER_K,
                step=1,
            )
            description_input = st.text_area(
                "Description (optional)",
                placeholder="Internal HR & product documentation knowledge base",
                height=70,
            )
            col5, col6 = st.columns(2)
            default_model_input = col5.selectbox(
                "Default Chat Model",
                options=SUPPORTED_CHAT_MODELS,
                format_func=lambda m: MODEL_LABELS.get(m, m),
            )
            default_mode_input = col6.radio(
                "Default Answer Mode",
                options=ANSWER_MODES,
                format_func=lambda m: MODE_LABELS.get(m, m),
                horizontal=True,
            )

            submitted = st.form_submit_button("Create Organization", type="primary")
            if submitted:
                try:
                    created = create_org(
                        org_id=org_id_input,
                        org_name=org_name_input,
                        description=description_input,
                        contact_email=contact_email_input,
                        default_chat_model=default_model_input,
                        default_mode=default_mode_input,
                        retriever_k=int(retriever_k_input),
                    )
                    st.success(
                        f"Created organization **{created['org_name']}** (`{created['org_id']}`). "
                        f"Folder: `{created['storage_path']}` · Collection: `{created['collection_name']}`"
                    )
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    st.divider()
    st.subheader("Configured Organizations")

    orgs = list_orgs(include_disabled=True)
    if not orgs:
        st.info("No organizations configured yet. Create your first organization above.")
        return

    for org in orgs:
        oid = org["org_id"]
        stats = _safe_org_stats(oid)
        status_badge = "🟢 Active" if org["status"] == "active" else "⚪ Disabled"

        with st.container(border=True):
            top_col1, top_col2, top_col3, top_col4 = st.columns([3, 2, 1, 1])
            top_col1.markdown(f"### {org['org_name']}  \n`{oid}` · {status_badge}")
            if org.get("description"):
                top_col1.caption(org["description"])
            if org.get("contact_email"):
                top_col1.caption(f"Contact: {org['contact_email']}")

            top_col2.caption(
                f"Model: `{org['default_chat_model']}`  \n"
                f"Mode: `{MODE_LABELS.get(org['default_mode'], org['default_mode'])}`  \n"
                f"Top-k: `{org['retriever_k']}`"
            )
            top_col3.metric("Files", stats["file_count"])
            top_col4.metric("Chunks", stats["total_chunks"])

            st.caption(
                f"Storage: `{org['storage_path']}` · Collection: `{org['collection_name']}`"
            )

            btn_open, btn_toggle, btn_spacer = st.columns([1.2, 1.4, 3])
            if btn_open.button(
                "Open Chat",
                key=f"open_{oid}",
                type="primary",
                disabled=org["status"] != "active",
                use_container_width=True,
            ):
                if st.session_state.active_org_id != oid:
                    st.session_state.active_org_id = oid
                    st.session_state.messages = []
                    _sync_org_defaults(org)
                st.session_state.nav_page = NAV_CHAT
                st.rerun()

            toggle_label = "Disable" if org["status"] == "active" else "Enable"
            new_status = "disabled" if org["status"] == "active" else "active"
            if btn_toggle.button(toggle_label, key=f"toggle_{oid}", use_container_width=True):
                update_org(oid, status=new_status)
                if new_status == "disabled" and st.session_state.active_org_id == oid:
                    st.session_state.active_org_id = None
                    st.session_state.messages = []
                st.rerun()

            with st.expander(f"Edit or Delete `{oid}`"):
                with st.form(f"edit_form_{oid}"):
                    ec1, ec2 = st.columns(2)
                    edit_name = ec1.text_input("Organization Name", value=org["org_name"])
                    edit_email = ec2.text_input("Contact Email", value=org.get("contact_email", ""))
                    edit_desc = st.text_area("Description", value=org.get("description", ""), height=65)
                    ec3, ec4, ec5 = st.columns(3)
                    edit_model = ec3.selectbox(
                        "Default Chat Model",
                        options=SUPPORTED_CHAT_MODELS,
                        index=(
                            SUPPORTED_CHAT_MODELS.index(org["default_chat_model"])
                            if org["default_chat_model"] in SUPPORTED_CHAT_MODELS
                            else 0
                        ),
                        format_func=lambda m: MODEL_LABELS.get(m, m),
                    )
                    edit_mode = ec4.selectbox(
                        "Default Answer Mode",
                        options=ANSWER_MODES,
                        index=(
                            ANSWER_MODES.index(org["default_mode"])
                            if org["default_mode"] in ANSWER_MODES
                            else 0
                        ),
                        format_func=lambda m: MODE_LABELS.get(m, m),
                    )
                    edit_k = ec5.number_input(
                        "Top-k Chunks",
                        min_value=1,
                        max_value=20,
                        value=int(org["retriever_k"]),
                        step=1,
                    )
                    edit_status = st.selectbox(
                        "Status",
                        options=list(ORG_STATUS_VALUES),
                        index=ORG_STATUS_VALUES.index(org["status"]),
                    )
                    if st.form_submit_button("Save Changes"):
                        try:
                            update_org(
                                oid,
                                org_name=edit_name,
                                contact_email=edit_email,
                                description=edit_desc,
                                default_chat_model=edit_model,
                                default_mode=edit_mode,
                                retriever_k=int(edit_k),
                                status=edit_status,
                            )
                            st.success(f"Updated `{oid}`.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

                st.markdown("---")
                delete_data_flag = st.checkbox(
                    "Also delete documents and ChromaDB vector index",
                    value=False,
                    key=f"del_data_{oid}",
                )
                if st.button(f"Delete Organization `{oid}`", key=f"del_btn_{oid}", type="secondary"):
                    delete_org(oid)
                    if delete_data_flag:
                        delete_org_collection(oid)
                        org_dir = get_org_data_dir(oid)
                        if org_dir.exists():
                            shutil.rmtree(org_dir)
                    load_vector_store.clear()
                    if st.session_state.active_org_id == oid:
                        st.session_state.active_org_id = None
                        st.session_state.messages = []
                    st.success(f"Deleted `{oid}`.")
                    st.rerun()


def render_chat_page() -> None:
    active_orgs = list_orgs(include_disabled=False)
    if not active_orgs:
        st.warning("No active organizations found. Create or enable one in the Organizations console.")
        if st.button("Go to Organizations", type="primary"):
            st.session_state.nav_page = NAV_ORGS
            st.rerun()
        return

    org_ids = [o["org_id"] for o in active_orgs]
    org_map = {o["org_id"]: o for o in active_orgs}

    if st.session_state.active_org_id not in org_map:
        first_org = active_orgs[0]
        st.session_state.active_org_id = first_org["org_id"]
        st.session_state.messages = []
        _sync_org_defaults(first_org)

    # --- Sidebar Controls for Selected Org ---
    with st.sidebar:
        st.divider()
        st.header("Active Organization")
        selected_org_id = st.selectbox(
            "Organization",
            options=org_ids,
            index=org_ids.index(st.session_state.active_org_id),
            format_func=lambda oid: f"{org_map[oid]['org_name']} ({oid})",
        )
        if selected_org_id != st.session_state.active_org_id:
            st.session_state.active_org_id = selected_org_id
            st.session_state.messages = []
            _sync_org_defaults(org_map[selected_org_id])
            st.rerun()

        org = get_org(selected_org_id) or org_map[selected_org_id]
        vector_store = load_vector_store(selected_org_id)

        st.divider()
        st.header("Model Settings")
        current_model_idx = (
            SUPPORTED_CHAT_MODELS.index(st.session_state.active_model)
            if st.session_state.active_model in SUPPORTED_CHAT_MODELS
            else 0
        )
        selected_model = st.selectbox(
            "Chat Model",
            options=SUPPORTED_CHAT_MODELS,
            index=current_model_idx,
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
                    f"Switched to `{selected_model}` "
                    f"(`{previous_model}` was not loaded or could not be unloaded)."
                )

        if st.session_state.switch_notice:
            st.caption(st.session_state.switch_notice)

        st.session_state.answer_mode = st.radio(
            "Answer Mode",
            options=ANSWER_MODES,
            index=ANSWER_MODES.index(st.session_state.answer_mode),
            format_func=lambda m: MODE_LABELS.get(m, m),
            help=(
                "Strict answers only from this org's uploaded documents. "
                "Hybrid uses documents first and falls back to general knowledge."
            ),
        )

        st.divider()
        st.header("Knowledge Base")
        st.caption(f"Collection: `{org['collection_name']}`")
        st.caption(f"Embedding model: `{EMBED_MODEL}`")

        try:
            stats = get_index_stats(org_id=selected_org_id, vector_store=vector_store)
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
            org_dir = get_org_data_dir(selected_org_id)
            org_dir.mkdir(parents=True, exist_ok=True)
            saved_names: list[str] = []
            for uploaded in uploaded_files:
                dest = org_dir / Path(uploaded.name).name
                dest.write_bytes(uploaded.getvalue())
                saved_names.append(dest.name)
            st.success(f"Saved {len(saved_names)} file(s) to `{org_dir}`.")

        btn_col1, btn_col2 = st.columns(2)
        if btn_col1.button("Index New Files", type="primary", use_container_width=True):
            with st.spinner(f"Incrementally indexing documents for `{selected_org_id}`..."):
                try:
                    summary = ingest_pdfs(org_id=selected_org_id, force_rebuild=False)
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
            with st.spinner(f"Rebuilding ChromaDB collection for `{selected_org_id}`..."):
                try:
                    summary = ingest_pdfs(org_id=selected_org_id, force_rebuild=True)
                    load_vector_store.clear()
                    st.success(
                        f"Rebuilt `{selected_org_id}`! Indexed: {len(summary['indexed_files'])}, "
                        f"Total chunks: {summary['total_chunks']}"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Rebuild failed: {exc}")

    # --- Main Chat Area ---
    st.title(f"{org['org_name']} — RAG Assistant")
    st.caption(
        f"Org: `{selected_org_id}` | "
        f"Collection: `{org['collection_name']}` | "
        f"Model: `{st.session_state.active_model}` | "
        f"Mode: `{MODE_LABELS.get(st.session_state.answer_mode, st.session_state.answer_mode)}` | "
        f"Top-k: `{org['retriever_k']}`"
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant" and message.get("model"):
                mode_label = MODE_LABELS.get(
                    message.get("mode", DEFAULT_ANSWER_MODE),
                    message.get("mode", DEFAULT_ANSWER_MODE),
                )
                st.caption(
                    f"Org: `{message.get('org_id', selected_org_id)}` · "
                    f"Model: `{message['model']}` · Mode: `{mode_label}`"
                )
            st.markdown(
                sanitize_llm_output(message["content"])
                if message["role"] == "assistant"
                else message["content"]
            )
            if message["role"] == "assistant" and "sources" in message:
                render_sources(message["sources"])

    if prompt := st.chat_input(
        f"Ask a question about {org['org_name']}'s documents...",
        max_chars=MAX_QUESTION_LENGTH,
    ):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        active_model = st.session_state.active_model
        active_mode = st.session_state.answer_mode
        active_mode_label = MODE_LABELS.get(active_mode, active_mode)
        with st.chat_message("assistant"):
            st.caption(
                f"Org: `{selected_org_id}` · Model: `{active_model}` · Mode: `{active_mode_label}`"
            )
            try:
                vector_store = load_vector_store(selected_org_id)
                chain, sources = build_rag_chain(
                    question=prompt,
                    org_id=selected_org_id,
                    chat_model=active_model,
                    vector_store=vector_store,
                    k=org["retriever_k"],
                    mode=active_mode,
                )
                raw_response_text = st.write_stream(chain.stream({}))
                response_text = sanitize_llm_output(str(raw_response_text))
                render_sources(sources)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_text,
                        "org_id": selected_org_id,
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
                        "org_id": selected_org_id,
                        "model": active_model,
                        "mode": active_mode,
                        "sources": [],
                    }
                )


def main() -> None:
    init_session_state()

    with st.sidebar:
        st.title("Multi-Tenant RAG")
        nav_options = [NAV_ORGS, NAV_CHAT]
        selected_nav = st.radio(
            "Navigation",
            options=nav_options,
            index=nav_options.index(st.session_state.nav_page),
        )
        if selected_nav != st.session_state.nav_page:
            st.session_state.nav_page = selected_nav
            st.rerun()

    if st.session_state.nav_page == NAV_ORGS:
        render_org_admin_page()
    else:
        render_chat_page()


if __name__ == "__main__":
    main()
