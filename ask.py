"""Interactive terminal CLI chat script for the multi-tenant local RAG pipeline."""

from __future__ import annotations

import argparse
import sys

from rag_core import (
    ANSWER_MODES,
    DEFAULT_ORG_ID,
    EMBED_MODEL,
    build_rag_chain,
    get_index_stats,
    get_vector_store,
    validate_org_id,
)
from tenant_db import get_org, init_db


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive CLI chat for an organization's local RAG knowledge base."
    )
    parser.add_argument(
        "--org",
        default=DEFAULT_ORG_ID,
        help=f"Organization ID registered in SQLite master config DB (default: {DEFAULT_ORG_ID}).",
    )
    parser.add_argument(
        "--mode",
        choices=ANSWER_MODES,
        default=None,
        help="Optional override: 'strict' (docs only) or 'hybrid' (docs + general knowledge).",
    )
    args = parser.parse_args()

    init_db()
    try:
        org_id = validate_org_id(args.org)
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    org = get_org(org_id)
    if not org:
        print(
            f"Organization '{org_id}' not found in SQLite master config DB.\n"
            "Create it first in the Streamlit UI (`streamlit run app.py`) or via `POST /orgs`."
        )
        sys.exit(1)
    if org["status"] != "active":
        print(f"Organization '{org_id}' is currently disabled.")
        sys.exit(1)

    active_model = org["default_chat_model"]
    active_mode = args.mode or org["default_mode"]
    top_k = org["retriever_k"]

    print(f"Loading knowledge base for {org['org_name']} ({org_id})...")
    vector_store = get_vector_store(org_id=org_id)
    stats = get_index_stats(org_id=org_id, vector_store=vector_store)
    print(f"Organization    : {org['org_name']} ({org_id})")
    print(f"Collection      : {stats['collection_name']}")
    print(f"Embedding model : {EMBED_MODEL}")
    print(f"Chat model      : {active_model}")
    print(f"Answer mode     : {active_mode}")
    print(f"Top-k retrieval : {top_k}")
    print(f"Indexed KB      : {stats['file_count']} file(s), {stats['total_chunks']} chunk(s)")
    print("Type your question below (type 'exit' or 'quit' to stop).\n")

    if stats["total_chunks"] == 0:
        print(
            f"Warning: Collection '{stats['collection_name']}' is empty. "
            f"Run `python ingest.py --org {org_id}` or upload files in Streamlit first.\n"
        )

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        try:
            chain, sources = build_rag_chain(
                question=question,
                org_id=org_id,
                chat_model=active_model,
                vector_store=vector_store,
                k=top_k,
                mode=active_mode,
            )
            print(f"\nAssistant ({org_id} | {active_model} | {active_mode}): ", end="", flush=True)
            for chunk in chain.stream({}):
                print(chunk, end="", flush=True)
            print("\n")

            if sources:
                print("Sources:")
                for src in sources:
                    print(f"  - {src['source']} (page {src['page']})")
                print()
            else:
                print("Sources: None\n")
        except Exception as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    main()
