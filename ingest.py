"""Incremental PDF ingestion into ChromaDB using SHA-256 content-hash deduplication."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_core import CHROMA_DIR, PDF_DIR, get_vector_store

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_pdfs(pdf_dir: Path) -> dict[str, tuple[Path, str]]:
    """Return mapping of normalized relative source path -> (absolute_path, sha256_hash)."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    discovered: dict[str, tuple[Path, str]] = {}
    for path in sorted(pdf_dir.rglob("*.pdf")):
        if not path.is_file():
            continue
        source = path.relative_to(pdf_dir).as_posix()
        discovered[source] = (path, compute_sha256(path))
    return discovered


def _load_existing_index(vector_store) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    """Query ChromaDB metadata to map source -> set(file_hash) and source -> list(chunk_ids)."""
    existing = vector_store.get(include=["metadatas"])
    ids = existing.get("ids") or []
    metadatas = existing.get("metadatas") or []

    source_hashes: dict[str, set[str]] = defaultdict(set)
    source_ids: dict[str, list[str]] = defaultdict(list)

    for chunk_id, meta in zip(ids, metadatas):
        if not isinstance(meta, dict):
            continue
        source = meta.get("source")
        if not source:
            continue
        source_key = str(source)
        source_ids[source_key].append(chunk_id)
        if meta.get("file_hash"):
            source_hashes[source_key].add(str(meta["file_hash"]))

    return source_hashes, source_ids


def _delete_ids_in_batches(vector_store, chunk_ids: list[str], batch_size: int = 500) -> None:
    """Delete chunk IDs from ChromaDB in safe batches."""
    for start in range(0, len(chunk_ids), batch_size):
        vector_store.delete(ids=chunk_ids[start : start + batch_size])


def ingest_pdfs(force_rebuild: bool = False) -> dict[str, Any]:
    """Incrementally index PDFs from PDF_DIR into ChromaDB.

    Returns a summary dict:
        {
            "indexed_files": [...],
            "skipped_files": [...],
            "updated_files": [...],
            "deleted_files": [...],
            "pages_loaded": int,
            "chunks_added": int,
            "total_chunks": int,
        }
    """
    pdf_dir = Path(PDF_DIR)
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    vector_store = get_vector_store()

    discovered = discover_pdfs(pdf_dir)
    source_hashes, source_ids = _load_existing_index(vector_store)

    if force_rebuild:
        all_existing_ids = [cid for ids in source_ids.values() for cid in ids]
        # Also catch any orphan chunks without a source metadata key
        raw_all_ids = (vector_store.get(include=[]) or {}).get("ids") or []
        ids_to_clear = list(dict.fromkeys(all_existing_ids + raw_all_ids))
        if ids_to_clear:
            print(f"Force rebuild: clearing {len(ids_to_clear)} existing chunks from ChromaDB...")
            _delete_ids_in_batches(vector_store, ids_to_clear)
        source_hashes = defaultdict(set)
        source_ids = defaultdict(list)

    indexed_files: list[str] = []
    skipped_files: list[str] = []
    updated_files: list[str] = []
    deleted_files: list[str] = []

    # Remove stale chunks for PDFs that were deleted from ./pdfs
    if not force_rebuild:
        for existing_source in sorted(source_ids.keys()):
            if existing_source not in discovered:
                stale_ids = source_ids[existing_source]
                _delete_ids_in_batches(vector_store, stale_ids)
                deleted_files.append(existing_source)
                print(f"Removed deleted PDF from index ({len(stale_ids)} chunks): {existing_source}")

    files_to_load: list[tuple[str, Path, str]] = []
    for source, (path, file_hash) in discovered.items():
        if source in source_hashes:
            if source_hashes[source] == {file_hash}:
                skipped_files.append(source)
                continue
            # Content changed: remove old chunks before re-indexing
            old_ids = source_ids[source]
            _delete_ids_in_batches(vector_store, old_ids)
            updated_files.append(source)
            files_to_load.append((source, path, file_hash))
        else:
            indexed_files.append(source)
            files_to_load.append((source, path, file_hash))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )

    pages_loaded = 0
    chunks_added = 0

    for source, path, file_hash in files_to_load:
        loader = PyPDFLoader(str(path))
        docs = loader.load()
        pages_loaded += len(docs)

        for doc in docs:
            doc.metadata["source"] = source
            doc.metadata["file_hash"] = file_hash

        chunks = splitter.split_documents(docs)
        if chunks:
            vector_store.add_documents(chunks)
            chunks_added += len(chunks)
            print(f"Indexed {source}: {len(docs)} pages -> {len(chunks)} chunks")
        else:
            print(f"Skipped empty PDF (no extractable text): {source}")

    total_chunks = len((vector_store.get(include=[]) or {}).get("ids") or [])

    summary = {
        "indexed_files": indexed_files,
        "skipped_files": skipped_files,
        "updated_files": updated_files,
        "deleted_files": deleted_files,
        "pages_loaded": pages_loaded,
        "chunks_added": chunks_added,
        "total_chunks": total_chunks,
    }
    print("\n--- Ingestion Summary ---")
    print(f"New indexed : {len(indexed_files)} {indexed_files}")
    print(f"Updated     : {len(updated_files)} {updated_files}")
    print(f"Skipped     : {len(skipped_files)} {skipped_files}")
    print(f"Deleted     : {len(deleted_files)} {deleted_files}")
    print(f"Pages loaded: {pages_loaded}")
    print(f"Chunks added: {chunks_added}")
    print(f"Total chunks: {total_chunks}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Incrementally index PDFs from ./pdfs into local ChromaDB."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear the existing ChromaDB collection and re-index all PDFs from scratch.",
    )
    args = parser.parse_args()
    ingest_pdfs(force_rebuild=args.rebuild)


if __name__ == "__main__":
    main()
