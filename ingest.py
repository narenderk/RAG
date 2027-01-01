"""Incremental org-scoped multi-format document ingestion into ChromaDB.

Supported formats: .pdf, .docx, .pptx, .txt, .csv
Each organization writes to its own folder (./pdfs/<org_id>/) and ChromaDB collection (org_<org_id>).
"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_core import (
    CHROMA_DIR,
    DEFAULT_ORG_ID,
    SUPPORTED_EXTENSIONS,
    get_org_data_dir,
    get_vector_store,
    validate_org_id,
)
from tenant_db import list_orgs

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_pptx(file_path: Path) -> list[Document]:
    """Load a PowerPoint (.pptx) file slide-by-slide including tables."""
    from pptx import Presentation

    presentation = Presentation(str(file_path))
    docs: list[Document] = []

    for slide_idx, slide in enumerate(presentation.slides):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    parts.append(text)
            if shape.has_table:
                for row in shape.table.rows:
                    row_text = " | ".join(
                        cell.text.strip() for cell in row.cells if cell.text.strip()
                    )
                    if row_text:
                        parts.append(row_text)

        if parts:
            docs.append(
                Document(
                    page_content="\n".join(parts),
                    # 0-indexed to stay consistent with PyPDFLoader (rendered 1-indexed)
                    metadata={"page": slide_idx},
                )
            )
    return docs


def load_document(file_path: Path) -> list[Document]:
    """Load a supported document file into LangChain Document objects."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()
    if suffix == ".docx":
        return Docx2txtLoader(str(file_path)).load()
    if suffix == ".pptx":
        return _load_pptx(file_path)
    if suffix == ".txt":
        return TextLoader(
            str(file_path), encoding="utf-8", autodetect_encoding=True
        ).load()
    if suffix == ".csv":
        return CSVLoader(str(file_path), encoding="utf-8").load()
    raise ValueError(
        f"Unsupported file extension '{suffix}'. "
        f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def discover_documents(data_dir: Path) -> dict[str, tuple[Path, str]]:
    """Return mapping of normalized relative source path -> (absolute_path, sha256_hash)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    discovered: dict[str, tuple[Path, str]] = {}
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        source = path.relative_to(data_dir).as_posix()
        discovered[source] = (path, compute_sha256(path))
    return discovered


discover_pdfs = discover_documents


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


def ingest_pdfs(
    org_id: str = DEFAULT_ORG_ID,
    force_rebuild: bool = False,
    persist_directory: str = CHROMA_DIR,
) -> dict[str, Any]:
    """Incrementally index supported documents for a single organization into its ChromaDB collection."""
    tid = validate_org_id(org_id)
    data_dir = get_org_data_dir(tid)
    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    vector_store = get_vector_store(org_id=tid, persist_directory=persist_directory)

    discovered = discover_documents(data_dir)
    source_hashes, source_ids = _load_existing_index(vector_store)

    if force_rebuild:
        all_existing_ids = [cid for ids in source_ids.values() for cid in ids]
        raw_all_ids = (vector_store.get(include=[]) or {}).get("ids") or []
        ids_to_clear = list(dict.fromkeys(all_existing_ids + raw_all_ids))
        if ids_to_clear:
            print(f"[{tid}] Force rebuild: clearing {len(ids_to_clear)} existing chunks...")
            _delete_ids_in_batches(vector_store, ids_to_clear)
        source_hashes = defaultdict(set)
        source_ids = defaultdict(list)

    indexed_files: list[str] = []
    skipped_files: list[str] = []
    updated_files: list[str] = []
    deleted_files: list[str] = []

    if not force_rebuild:
        for existing_source in sorted(source_ids.keys()):
            if existing_source not in discovered:
                stale_ids = source_ids[existing_source]
                _delete_ids_in_batches(vector_store, stale_ids)
                deleted_files.append(existing_source)
                print(
                    f"[{tid}] Removed deleted file from index ({len(stale_ids)} chunks): {existing_source}"
                )

    files_to_load: list[tuple[str, Path, str]] = []
    for source, (path, file_hash) in discovered.items():
        if source in source_hashes:
            if source_hashes[source] == {file_hash}:
                skipped_files.append(source)
                continue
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
        docs = load_document(path)
        pages_loaded += len(docs)

        for doc in docs:
            doc.metadata["org_id"] = tid
            doc.metadata["source"] = source
            doc.metadata["file_hash"] = file_hash
            doc.metadata.setdefault("page", 0)

        chunks = splitter.split_documents(docs)
        if chunks:
            vector_store.add_documents(chunks)
            chunks_added += len(chunks)
            print(f"[{tid}] Indexed {source}: {len(docs)} item(s) -> {len(chunks)} chunks")
        else:
            print(f"[{tid}] Skipped empty file (no extractable text): {source}")

    total_chunks = len((vector_store.get(include=[]) or {}).get("ids") or [])

    summary = {
        "org_id": tid,
        "indexed_files": indexed_files,
        "skipped_files": skipped_files,
        "updated_files": updated_files,
        "deleted_files": deleted_files,
        "pages_loaded": pages_loaded,
        "chunks_added": chunks_added,
        "total_chunks": total_chunks,
    }
    print(f"\n--- Ingestion Summary ({tid}) ---")
    print(f"New indexed : {len(indexed_files)} {indexed_files}")
    print(f"Updated     : {len(updated_files)} {updated_files}")
    print(f"Skipped     : {len(skipped_files)} {skipped_files}")
    print(f"Deleted     : {len(deleted_files)} {deleted_files}")
    print(f"Pages/rows  : {pages_loaded}")
    print(f"Chunks added: {chunks_added}")
    print(f"Total chunks: {total_chunks}")
    return summary


def ingest_all_orgs(force_rebuild: bool = False) -> list[dict[str, Any]]:
    """Batch-ingest all active organizations registered in the SQLite master config DB."""
    orgs = list_orgs(include_disabled=False)
    if not orgs:
        print("No active organizations found in master config DB.")
        return []
    return [ingest_pdfs(org_id=org["org_id"], force_rebuild=force_rebuild) for org in orgs]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Incrementally index supported documents "
            f"({', '.join(SUPPORTED_EXTENSIONS)}) per organization into local ChromaDB."
        )
    )
    parser.add_argument(
        "--org",
        default=None,
        help=f"Organization ID to index (default: {DEFAULT_ORG_ID}).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Index all active organizations registered in SQLite.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear the target organization's ChromaDB collection and re-index from scratch.",
    )
    args = parser.parse_args()

    if args.all:
        ingest_all_orgs(force_rebuild=args.rebuild)
    else:
        ingest_pdfs(org_id=args.org or DEFAULT_ORG_ID, force_rebuild=args.rebuild)


if __name__ == "__main__":
    main()
