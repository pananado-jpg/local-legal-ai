"""SQLite-backed persistence for UI sessions, generated Word drafts, and orphan .docx cleanup."""

from __future__ import annotations

import contextlib
import json
import logging
import pathlib
import sqlite3
import threading
from collections.abc import Iterator
from typing import Any

from legal_ai.bff.models import (
    DRAFT_ID_RE,
    SESSION_ID_RE,
    SessionRecord,
    _now_iso,
)
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService

logger = logging.getLogger("legal_ai.bff")


class SessionStore:
    """Thread-safe SQLite store managing sessions, drafts, and crash-orphan .docx cleanup."""

    def __init__(
        self,
        *,
        session_db_path: pathlib.Path,
        drafts_dir: pathlib.Path,
        svc: PublicLegalService,
    ) -> None:
        self.session_db_path = session_db_path
        self.session_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.drafts_dir = drafts_dir
        self.drafts_dir.mkdir(parents=True, exist_ok=True)
        self.svc = svc
        self.sessions: dict[str, SessionRecord] = {}
        self.deleted_sessions: set[str] = set()
        self.draft_records: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.init_and_load()

    @contextlib.contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.session_db_path, timeout=5.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA secure_delete=ON;")
        con.execute("PRAGMA busy_timeout=5000;")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def init_and_load(self) -> None:
        with self.lock, self.connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS ui_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    matter_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    messages_json TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS ui_drafts (
                    draft_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    template_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    docx_filename TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    result_json TEXT NOT NULL
                )
                """
            )
            for drow in con.execute(
                "SELECT draft_id, session_id, template_id, title, docx_filename, created_at, result_json FROM ui_drafts"
            ).fetchall():
                if not DRAFT_ID_RE.fullmatch(drow[0] or ""):
                    continue
                try:
                    parsed_d = json.loads(drow[6]) if drow[6] else {}
                except (json.JSONDecodeError, TypeError):
                    parsed_d = {}
                self.draft_records[drow[0]] = {
                    "draft_id": drow[0],
                    "session_id": drow[1],
                    "template_id": drow[2],
                    "title": drow[3],
                    "docx_filename": drow[4],
                    "created_at": drow[5],
                    "result": parsed_d,
                }
            # Sweep unreferenced .docx / .tmp files left behind by prior crashes
            for fp in self.drafts_dir.iterdir():
                if not fp.is_file():
                    continue
                if fp.name.endswith(".tmp") or (fp.suffix == ".docx" and fp.stem not in self.draft_records):
                    with contextlib.suppress(OSError):
                        fp.unlink()
            for row in con.execute(
                "SELECT session_id, title, matter_id, created_at, updated_at, messages_json FROM ui_sessions"
            ).fetchall():
                if not SESSION_ID_RE.fullmatch(row[0] or ""):
                    continue
                try:
                    msgs = json.loads(row[5]) if row[5] else []
                except (json.JSONDecodeError, TypeError):
                    msgs = []
                if msgs:
                    self.sessions[row[0]] = SessionRecord(
                        session_id=row[0],
                        title=row[1],
                        matter_id=row[2],
                        created_at=row[3],
                        updated_at=row[4],
                        messages=msgs,
                    )

    def persist_session(self, rec: SessionRecord) -> None:
        # N-6: Serialize persist & delete under one lock and re-check deleted_sessions inside the lock
        with self.lock:
            if rec.session_id in self.deleted_sessions or not rec.messages:
                return
            with self.connect() as con:
                con.execute(
                    """
                    INSERT INTO ui_sessions (session_id, title, matter_id, created_at, updated_at, messages_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        title = excluded.title,
                        matter_id = excluded.matter_id,
                        updated_at = excluded.updated_at,
                        messages_json = excluded.messages_json
                    """,
                    (
                        rec.session_id,
                        rec.title,
                        rec.matter_id,
                        rec.created_at,
                        rec.updated_at,
                        json.dumps(rec.messages, ensure_ascii=False),
                    ),
                )

    def persist_draft(
        self,
        draft_id: str,
        session_id: str | None,
        result_dict: dict[str, Any],
    ) -> bool:
        with self.lock:
            if session_id and session_id in self.deleted_sessions:
                fp = (self.drafts_dir / f"{draft_id}.docx").resolve()
                if fp.parent == self.drafts_dir.resolve() and fp.exists():
                    with contextlib.suppress(OSError):
                        fp.unlink()
                return False
            rec_d = {
                "draft_id": draft_id,
                "session_id": session_id,
                "template_id": str(result_dict.get("template_id") or "legal_memo"),
                "title": str(result_dict.get("title") or "Legal Memorandum"),
                "docx_filename": str(result_dict.get("docx_filename") or f"{draft_id}.docx"),
                "created_at": str(result_dict.get("created_at") or _now_iso()),
                "result": result_dict,
            }
            self.draft_records[draft_id] = rec_d
            with self.connect() as con:
                con.execute(
                    """
                    INSERT OR REPLACE INTO ui_drafts
                    (draft_id, session_id, template_id, title, docx_filename, created_at, result_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec_d["draft_id"],
                        rec_d["session_id"],
                        rec_d["template_id"],
                        rec_d["title"],
                        rec_d["docx_filename"],
                        rec_d["created_at"],
                        json.dumps(result_dict, ensure_ascii=False),
                    ),
                )
            return True

    def delete_draft(self, draft_id: str) -> bool:
        """Delete a single draft (.docx + SQLite row). Keeps DB row if file unlink fails so retry is possible."""
        with self.lock:
            if draft_id not in self.draft_records:
                return False
            fp = (self.drafts_dir / f"{draft_id}.docx").resolve()
            if fp.parent == self.drafts_dir.resolve() and fp.exists():
                fp.unlink()
            self.draft_records.pop(draft_id, None)
            with self.connect() as con:
                con.execute("DELETE FROM ui_drafts WHERE draft_id = ?", (draft_id,))
                con.commit()
                con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            return True

    def delete_session(self, session_id: str) -> None:
        with self.lock:
            self.deleted_sessions.add(session_id)
            self.sessions.pop(session_id, None)
            orphan_draft_ids = [did for did, d in list(self.draft_records.items()) if d.get("session_id") == session_id]
            unlinked_draft_ids: list[str] = []
            for did in orphan_draft_ids:
                fp = (self.drafts_dir / f"{did}.docx").resolve()
                unlinked = True
                if fp.parent == self.drafts_dir.resolve() and fp.exists():
                    try:
                        fp.unlink()
                    except OSError as exc:
                        logger.warning("Failed to unlink draft file %s: %s", fp, exc)
                        unlinked = False
                if unlinked:
                    self.draft_records.pop(did, None)
                    unlinked_draft_ids.append(did)
            with self.connect() as con:
                con.execute("DELETE FROM ui_sessions WHERE session_id = ?", (session_id,))
                for did in unlinked_draft_ids:
                    con.execute("DELETE FROM ui_drafts WHERE draft_id = ?", (did,))
                con.commit()
                con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            self.svc.purge_session_audit(session_id)
