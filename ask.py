"""Interactive terminal CLI chat script for the local RAG pipeline."""

from __future__ import annotations

from rag_core import (
    DEFAULT_CHAT_MODEL,
    EMBED_MODEL,
    build_rag_chain,
    get_index_stats,
    get_vector_store,
)


def main() -> None:
    print("Loading local RAG knowledge base...")
    vector_store = get_vector_store()
    stats = get_index_stats(vector_store)
    print(f"Embedding model : {EMBED_MODEL}")
    print(f"Chat model      : {DEFAULT_CHAT_MODEL}")
    print(
        f"Indexed KB      : {stats['file_count']} file(s), {stats['total_chunks']} chunk(s)"
    )
    print("Type your question below (type 'exit' or 'quit' to stop).\n")

    if stats["total_chunks"] == 0:
        print("Warning: ChromaDB is empty. Run `python ingest.py` first to index your PDFs.\n")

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
                chat_model=DEFAULT_CHAT_MODEL,
                vector_store=vector_store,
            )
            print(f"\nAssistant ({DEFAULT_CHAT_MODEL}): ", end="", flush=True)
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
