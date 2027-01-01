"""SQLite master configuration store for multi-tenant RAG organizations."""

from __future__ import annotations

import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MASTER_DB_PATH = os.getenv("MASTER_DB_PATH", "./data/master_config.db")
PDF_DIR = "./pdfs"
ORG_COLLECTION_PREFIX = "org_"
ORG_STATUS_VALUES = ("active", "disabled")

# Safe for both filesystem directory names and ChromaDB collection names (3-63 chars with prefix)
ORG_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,57}[a-z0-9]?$")

DEFAULT_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "gemma4:12b")
DEFAULT_ANSWER_MODE = "strict"
DEFAULT_RETRIEVER_K = 4


def validate_org_id(org_id: str) -> str:
    """Validate and normalize an organization ID."""
    normalized = (org_id or "").strip().lower()
    if not normalized or not ORG_ID_PATTERN.match(normalized):
        raise ValueError(
            "Invalid org_id. Use 1-59 lowercase letters, numbers, hyphens, or underscores "
            "(must start and end with a letter or number)."
        )
    return normalized


def get_org_collection_name(org_id: str) -> str:
    """Return the dedicated ChromaDB collection name for an organization."""
    return f"{ORG_COLLECTION_PREFIX}{validate_org_id(org_id)}"


def get_org_data_dir(org_id: str, base_dir: str = PDF_DIR) -> Path:
    """Return the isolated document storage path for an organization."""
    return Path(base_dir) / validate_org_id(org_id)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or MASTER_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path | None = None) -> None:
    """Create the SQLite master config database and organizations table if missing."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS organizations (
                org_id TEXT PRIMARY KEY,
                org_name TEXT NOT NULL,
                description TEXT DEFAULT '',
                contact_email TEXT DEFAULT '',
                collection_name TEXT NOT NULL UNIQUE,
                storage_path TEXT NOT NULL,
                default_chat_model TEXT NOT NULL,
                default_mode TEXT NOT NULL,
                retriever_k INTEGER NOT NULL DEFAULT 4,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def create_org(
    org_id: str,
    org_name: str,
    description: str = "",
    contact_email: str = "",
    default_chat_model: str = DEFAULT_CHAT_MODEL,
    default_mode: str = DEFAULT_ANSWER_MODE,
    retriever_k: int = DEFAULT_RETRIEVER_K,
    status: str = "active",
    db_path: str | Path | None = None,
    base_dir: str = PDF_DIR,
) -> dict[str, Any]:
    """Register a new organization in SQLite and create its isolated storage folder."""
    init_db(db_path)
    tid = validate_org_id(org_id)
    name = (org_name or "").strip()
    if not name:
        raise ValueError("org_name cannot be empty.")
    if status not in ORG_STATUS_VALUES:
        raise ValueError(f"status must be one of: {', '.join(ORG_STATUS_VALUES)}")
    if not isinstance(retriever_k, int) or not (1 <= retriever_k <= 20):
        raise ValueError("retriever_k must be an integer between 1 and 20.")

    collection_name = get_org_collection_name(tid)
    storage_dir = get_org_data_dir(tid, base_dir=base_dir)
    now = _utc_now()

    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT org_id FROM organizations WHERE org_id = ?", (tid,)
        ).fetchone()
        if existing:
            raise ValueError(f"Organization '{tid}' already exists.")

        conn.execute(
            """
            INSERT INTO organizations (
                org_id, org_name, description, contact_email,
                collection_name, storage_path,
                default_chat_model, default_mode, retriever_k,
                status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tid,
                name,
                (description or "").strip(),
                (contact_email or "").strip(),
                collection_name,
                str(storage_dir),
                default_chat_model,
                default_mode,
                retriever_k,
                status,
                now,
                now,
            ),
        )
        conn.commit()

    storage_dir.mkdir(parents=True, exist_ok=True)
    return get_org(tid, db_path=db_path)  # type: ignore[return-value]


def get_org(org_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Fetch an organization record by org_id."""
    init_db(db_path)
    tid = validate_org_id(org_id)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM organizations WHERE org_id = ?", (tid,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def list_orgs(
    include_disabled: bool = False,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List organizations from SQLite ordered by creation time."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if include_disabled:
            rows = conn.execute(
                "SELECT * FROM organizations ORDER BY created_at ASC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM organizations WHERE status = 'active' ORDER BY created_at ASC"
            ).fetchall()
    return [_row_to_dict(row) for row in rows]


def update_org(
    org_id: str,
    db_path: str | Path | None = None,
    **updates: Any,
) -> dict[str, Any]:
    """Update allowed fields on an existing organization record."""
    init_db(db_path)
    tid = validate_org_id(org_id)
    if get_org(tid, db_path=db_path) is None:
        raise KeyError(f"Organization '{tid}' not found.")

    allowed = {
        "org_name",
        "description",
        "contact_email",
        "default_chat_model",
        "default_mode",
        "retriever_k",
        "status",
    }
    fields: list[str] = []
    values: list[Any] = []

    for key, value in updates.items():
        if key not in allowed or value is None:
            continue
        if key == "org_name":
            value = str(value).strip()
            if not value:
                raise ValueError("org_name cannot be empty.")
        elif key in {"description", "contact_email"}:
            value = str(value).strip()
        elif key == "status":
            if value not in ORG_STATUS_VALUES:
                raise ValueError(f"status must be one of: {', '.join(ORG_STATUS_VALUES)}")
        elif key == "retriever_k":
            if not isinstance(value, int) or not (1 <= value <= 20):
                raise ValueError("retriever_k must be an integer between 1 and 20.")
        fields.append(f"{key} = ?")
        values.append(value)

    if not fields:
        return get_org(tid, db_path=db_path)  # type: ignore[return-value]

    fields.append("updated_at = ?")
    values.append(_utc_now())
    values.append(tid)

    with _connect(db_path) as conn:
        conn.execute(
            f"UPDATE organizations SET {', '.join(fields)} WHERE org_id = ?",
            tuple(values),
        )
        conn.commit()

    return get_org(tid, db_path=db_path)  # type: ignore[return-value]


def delete_org(org_id: str, db_path: str | Path | None = None) -> bool:
    """Delete an organization record from SQLite. Returns True if a row was deleted."""
    init_db(db_path)
    tid = validate_org_id(org_id)
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM organizations WHERE org_id = ?", (tid,))
        conn.commit()
    return cursor.rowcount > 0
