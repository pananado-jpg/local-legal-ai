"""FastAPI BFF serving the Antigravity-style 3-pane WebApp/PWA, ADK SSE stream, and real legal DB viewer APIs."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hmac
import json
import logging
import pathlib
import re
import sqlite3
import sys
import threading
import uuid
from collections.abc import AsyncGenerator, Iterator
from typing import Any
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from legal_ai.config import RuntimeConfig, load_config
from legal_ai.harness.agents.writing_pipeline import LegalWriterApp
from legal_ai.harness.model_factory import probe_local_openai_model
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService
from legal_ai.schemas.writing import DocMetaHints, DraftingBundle, MaterialItem

logger = logging.getLogger(__name__)

STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"
SESSION_ID_RE = re.compile(r"^S-[0-9a-f]{8,32}$")
DRAFT_ID_RE = re.compile(r"^D-[0-9a-f]{8,32}$")
_WRITING_INTENT_RE = re.compile(
    r"(?:法務メモ|リーガルメモ|legal\s*memo(?:randum)?|メモ|docx|word(?:文書|ファイル)?|意見書)"
    r"(?:を|に|へ|で)?(?:書い|書け|作成|起案|出力|まとめ|して|作っ|落とし込|化)",
    re.IGNORECASE,
)
_WRITING_SELF_NOTE_RE = re.compile(r"メモ(?:して|を取って)(?:おき|おく|ある|います)")
_WRITING_ONLY_REF_RE = re.compile(r"(?:今の|上記|これ|さっき|この内容|調査結果|これまでの|前の|そのまま)")
_RESEARCH_TOPIC_HINT_RE = re.compile(
    r"(?:調べ|検索|確認|調査|条文|判例|パブコメ|監督指針|Q&A|改正|規制|要件|該当|とは)"
)


def _humanize_gate_error(err: str) -> str:
    """内部向け再執筆指示（ツール名・ターン用語等）をユーザー向けの分かりやすい日本語へ整形する。"""
    s = (err or "").strip()
    m_stat = re.search(r"条文根拠未確認:\s*「([^」]+)」", s)
    if m_stat:
        return f"「{m_stat.group(1)}」は本文中で言及されていますが、条文原文の自動取得・照合が未完了です。"
    m_unfetched = re.search(r"未取得URI引用:\s*`([^`]+)`", s)
    if m_unfetched:
        return f"引用箇所（{m_unfetched.group(1)}）は原文の自動照合ができていません（ID誤記または未取得の可能性があります）。"
    m_missing = re.search(r"URI不実在:\s*`([^`]+)`", s)
    if m_missing:
        return f"引用箇所（{m_missing.group(1)}）は一次資料DB上で実在を確認できませんでした。"
    m_unprov = re.search(r"未提供URI引用:\s*`([^`]+)`", s)
    if m_unprov:
        return f"引用箇所（{m_unprov.group(1)}）は本調査で取得済みの一次資料一覧に含まれていません。"
    # Strip any leaked internal tool / turn instructions as a fallback
    s = re.sub(r"`pub_[a-z0-9_]+`[^\n。]*。?", "", s)
    s = re.sub(r"本ターンのツール検索[^\n。]*。?", "原文の自動照合が未完了です。", s)
    s = re.sub(r"記憶から補完せず[^\n。]*。?", "", s)
    return s.strip() or "一部の引用について原文の自動照合が未完了です。"


def _detect_writing_intent(message: str, has_prior_research: bool) -> str | None:
    """チャット指示から自動起案の意図（'write_only' / 'research_then_write' / None）を判定する。"""
    s = (message or "").strip()
    if not s or _WRITING_SELF_NOTE_RE.search(s):
        return None
    if not _WRITING_INTENT_RE.search(s):
        return None
    if has_prior_research:
        if _WRITING_ONLY_REF_RE.search(s) and not re.search(r"調べ|検索", s):
            return "write_only"
        if len(s) <= 28 and not _RESEARCH_TOPIC_HINT_RE.search(s):
            return "write_only"
    return "research_then_write"


_MUTATING_METHODS = frozenset({"POST", "PUT", "DELETE", "PATCH"})
_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)


class QuickSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    sources: list[str] = Field(
        default_factory=lambda: [
            "law",
            "fsa_gl",
            "fsa_qa",
            "fsa_pc",
            "reg_news",
            "hanrei",
        ]
    )
    category: str | None = None
    outcome_tag: str | None = None
    date_from: str | None = None
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    sort: str = Field(default="relevance")  # relevance | newest | oldest
    session_id: str | None = None


class ChatMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    mode: str = Field(default="direct")  # "direct" | "adk"
    sort: str = Field(default="relevance")  # "relevance" | "newest" | "oldest"
    matter_id: str | None = None
    web_search: bool = Field(default=False)


class SessionRecord(BaseModel):
    session_id: str
    title: str
    matter_id: str | None = None
    created_at: str
    updated_at: str
    messages: list[dict[str, Any]] = Field(default_factory=list)


class SessionDraftRequest(BaseModel):
    instruction: str = Field(default="", max_length=4000)
    template_id: str | None = Field(default=None, max_length=64)
    title: str | None = Field(default=None, max_length=160)
    to: str | None = Field(default=None, max_length=120)
    from_: str | None = Field(default=None, alias="from", max_length=120)
    date: str | None = Field(default=None, max_length=40)
    extra_notes: str = Field(default="", max_length=8000)
    use_llm: bool = Field(default=True)

    model_config = {"populate_by_name": True}


class StandaloneDraftRequest(BaseModel):
    bundle: DraftingBundle
    use_llm: bool = Field(default=True)


def _validate_session_id(session_id: str) -> str:
    if not SESSION_ID_RE.fullmatch(session_id or ""):
        raise HTTPException(status_code=400, detail="invalid_session_id")
    return session_id


def _validate_draft_id(draft_id: str) -> str:
    if not DRAFT_ID_RE.fullmatch(draft_id or ""):
        raise HTTPException(status_code=400, detail="invalid_draft_id")
    return draft_id


def _extract_host_only(host_header: str) -> str:
    h = (host_header or "").strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        return h[: end + 1] if end != -1 else h
    return h.partition(":")[0]


def _is_same_origin(origin: str, host: str) -> bool:
    try:
        parsed = urlsplit(origin)
        origin_netloc = (parsed.netloc or "").lower()
    except ValueError:
        return False
    host_clean = (host or "").strip().lower()
    if not origin_netloc or not host_clean:
        return False
    if origin_netloc == host_clean:
        return True
    o_host, _, o_port = origin_netloc.partition(":")
    h_host, _, h_port = host_clean.partition(":")
    loopbacks = {"localhost", "127.0.0.1", "[::1]"}
    return o_host in loopbacks and h_host in loopbacks and o_port == h_port


def _extract_law_candidates_from_query(query: str, service: PublicLegalService) -> list[dict[str, Any]]:
    """相談文の中から法令名・条番号候補（例: 金商法38条, 銀行法12条の2, 民法709条）を自動検出する。"""
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()
    pat = re.compile(
        r"([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]{1,20}?(?:法|府令|規則|令|憲法))(?:第?([0-9〇○一二三四五六七八九十百千]+(?:の[0-9〇○一二三四五六七八九十百千]+)*)条?(?:の([0-9〇○一二三四五六七八九十百千]+))?)?"
    )
    for m in pat.finditer(query):
        token = m.group(0)
        res = service.egov.resolve(token)
        if res.get("found"):
            key = (res["law_id"], res.get("article"))
            if key not in seen:
                seen.add(key)
                found.append(res)
    for tok in re.split(r"[\s　、。,.?？!！/]+", query):
        if not tok:
            continue
        res = service.egov.resolve(tok)
        if res.get("found"):
            key = (res["law_id"], res.get("article"))
            if key not in seen:
                seen.add(key)
                found.append(res)
    return found[:4]


def create_app(cfg: RuntimeConfig | None = None, service: PublicLegalService | None = None) -> FastAPI:
    runtime_cfg = cfg or load_config()
    svc = service or PublicLegalService(runtime_cfg)
    sessions: dict[str, SessionRecord] = {}
    deleted_sessions: set[str] = set()
    active_jobs: dict[str, set[asyncio.Task[Any]]] = {}
    session_jobs: dict[str, dict[str, Any]] = {}
    session_io_lock = threading.Lock()
    adk_app_holder: dict[str, Any] = {"instance": None, "model_key": None}
    writer_app_holder: dict[str, Any] = {"instance": None, "model_key": None}
    adk_init_lock = asyncio.Lock()
    drafts_dir = runtime_cfg.resolve_path(runtime_cfg.paths.drafts_dir)
    drafts_dir.mkdir(parents=True, exist_ok=True)
    draft_records: dict[str, dict[str, Any]] = {}

    allowed_hosts = {h.strip().lower() for h in runtime_cfg.server.allowed_hosts if h.strip()}
    api_token = runtime_cfg.server.api_token

    session_db_path = runtime_cfg.resolve_path(runtime_cfg.paths.session_db)
    session_db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _connect_session_db() -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(session_db_path, timeout=5.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA secure_delete=ON;")
        con.execute("PRAGMA busy_timeout=5000;")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def _init_session_db() -> None:
        with session_io_lock, _connect_session_db() as con:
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
                draft_records[drow[0]] = {
                    "draft_id": drow[0],
                    "session_id": drow[1],
                    "template_id": drow[2],
                    "title": drow[3],
                    "docx_filename": drow[4],
                    "created_at": drow[5],
                    "result": parsed_d,
                }
            # Sweep unreferenced .docx / .tmp files left behind by prior crashes
            for fp in drafts_dir.iterdir():
                if not fp.is_file():
                    continue
                if fp.name.endswith(".tmp") or (fp.suffix == ".docx" and fp.stem not in draft_records):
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
                    sessions[row[0]] = SessionRecord(
                        session_id=row[0],
                        title=row[1],
                        matter_id=row[2],
                        created_at=row[3],
                        updated_at=row[4],
                        messages=msgs,
                    )

    def _persist_session(rec: SessionRecord) -> None:
        # N-6: Serialize persist & delete under one lock and re-check deleted_sessions inside the lock
        with session_io_lock:
            if rec.session_id in deleted_sessions or not rec.messages:
                return
            with _connect_session_db() as con:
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

    def _persist_draft(
        draft_id: str,
        session_id: str | None,
        result_dict: dict[str, Any],
    ) -> bool:
        with session_io_lock:
            if session_id and session_id in deleted_sessions:
                fp = (drafts_dir / f"{draft_id}.docx").resolve()
                if fp.parent == drafts_dir.resolve() and fp.exists():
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
            draft_records[draft_id] = rec_d
            with _connect_session_db() as con:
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

    def _delete_persisted_draft(draft_id: str) -> bool:
        """Delete a single draft (.docx + SQLite row). Keeps DB row if file unlink fails so retry is possible."""
        with session_io_lock:
            if draft_id not in draft_records:
                return False
            fp = (drafts_dir / f"{draft_id}.docx").resolve()
            if fp.parent == drafts_dir.resolve() and fp.exists():
                fp.unlink()
            draft_records.pop(draft_id, None)
            with _connect_session_db() as con:
                con.execute("DELETE FROM ui_drafts WHERE draft_id = ?", (draft_id,))
                con.commit()
                con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            return True

    def _delete_persisted_session(session_id: str) -> None:
        with session_io_lock:
            deleted_sessions.add(session_id)
            sessions.pop(session_id, None)
            orphan_draft_ids = [did for did, d in list(draft_records.items()) if d.get("session_id") == session_id]
            unlinked_draft_ids: list[str] = []
            for did in orphan_draft_ids:
                fp = (drafts_dir / f"{did}.docx").resolve()
                unlinked = True
                if fp.parent == drafts_dir.resolve() and fp.exists():
                    try:
                        fp.unlink()
                    except OSError as exc:
                        logger.warning("Failed to unlink draft file %s: %s", fp, exc)
                        unlinked = False
                if unlinked:
                    draft_records.pop(did, None)
                    unlinked_draft_ids.append(did)
            with _connect_session_db() as con:
                con.execute("DELETE FROM ui_sessions WHERE session_id = ?", (session_id,))
                for did in unlinked_draft_ids:
                    con.execute("DELETE FROM ui_drafts WHERE draft_id = ?", (did,))
                con.commit()
                con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            svc.purge_session_audit(session_id)

    _init_session_db()

    app = FastAPI(
        title="local-legal-ai 3-Pane Workbench",
        version="0.2.0",
    )

    @app.middleware("http")
    async def security_middleware(request: Request, call_next):
        # N-1: Strict Host allowlist blocks DNS rebinding on ALL HTTP methods
        host_header = request.headers.get("host", "")
        host_only = _extract_host_only(host_header)
        if allowed_hosts and "*" not in allowed_hosts and host_only not in allowed_hosts:
            return JSONResponse({"detail": "untrusted_host"}, status_code=403)

        # Optional Bearer/Header/HttpOnly-Cookie token guard when exposed beyond localhost (H-D)
        if (
            api_token
            and request.url.path.startswith("/api/")
            and request.url.path not in ("/api/auth/login", "/api/auth/logout")
        ):
            auth_hdr = request.headers.get("authorization", "")
            tok_hdr = request.headers.get("x-legal-ai-token", "")
            tok_cookie = request.cookies.get("legal_ai_token", "")
            supplied = (
                auth_hdr[7:].strip()
                if auth_hdr.lower().startswith("bearer ")
                else (tok_hdr.strip() or tok_cookie.strip())
            )
            if not supplied or not hmac.compare_digest(supplied, api_token):
                return JSONResponse({"detail": "unauthorized"}, status_code=401)

        # C-5: Block cross-origin mutating requests
        origin = request.headers.get("origin")
        if origin and request.method in _MUTATING_METHODS and not _is_same_origin(origin, host_header):
            return JSONResponse({"detail": "cross_origin_forbidden"}, status_code=403)

        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store, must-revalidate")
        response.headers.setdefault("Content-Security-Policy", _CSP_HEADER)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    def _now_iso() -> str:
        return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")

    async def _run_quick_search(
        *,
        query: str,
        sources: list[str],
        category: str | None = None,
        outcome_tag: str | None = None,
        date_from: str | None = None,
        limit: int = 20,
        offset: int = 0,
        sort: str = "relevance",
        matter_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """LLMを使わず 0.1秒で実DB（fsa_pc + hanrei + e-Gov API v2）＋シソーラス展開を横断検索する。"""
        raw_q = query.strip()
        syn_res = svc.synonyms.expand_text(raw_q)
        law_refs = _extract_law_candidates_from_query(raw_q, svc)

        # HIGH-5: 1文字クエリ（「株」等）や記号・ワイルドカードのみのクエリで全件走査 (WHERE 1) になる事故を防止
        raw_tokens = [t for t in re.split(r"[\s　、。,.?？!！/・%_＊*「」『』()（）\[\]【】\"'`]+", raw_q) if t]
        long_tokens = [t for t in raw_tokens if len(t) >= 2]
        tokens = long_tokens if long_tokens else raw_tokens
        if len(tokens) == 1 and len(tokens[0]) > 14 and syn_res["hits"]:
            search_words = [h["matched_in_query"] for h in syn_res["hits"]][:3]
        else:
            search_words = tokens[:4]

        primary_law_id = law_refs[0]["law_id"] if law_refs else None
        primary_article = law_refs[0].get("article") if law_refs else None

        # 有効な検索語も法令解決も0件の場合は全件走査せず安全に空結果を返す
        if not search_words and not primary_law_id:
            empty_bucket = {
                "available": True,
                "total": 0,
                "items": [],
                "note": "query_too_short",
            }
            return {
                "query": raw_q,
                "query_too_short": True,
                "synonyms_expanded": syn_res["hits"],
                "laws_resolved": law_refs,
                "egov_errors": [],
                "results": {
                    "law": [],
                    "fsa_gl": dict(empty_bucket),
                    "fsa_qa": dict(empty_bucket),
                    "fsa_pc": dict(empty_bucket),
                    "reg_news": dict(empty_bucket),
                    "hanrei": dict(empty_bucket),
                },
            }

        async def _fsa() -> dict[str, Any]:
            if "fsa_pc" not in sources:
                return {
                    "available": False,
                    "total": 0,
                    "items": [],
                    "note": "source_excluded",
                }
            use_kw = search_words if not (law_refs and len(tokens) <= 1) else None
            try:
                r = await asyncio.to_thread(
                    svc.search_fsa_pc,
                    actor="ui_direct",
                    matter_id=matter_id,
                    session_id=session_id,
                    keywords=use_kw,
                    law_id=primary_law_id if not use_kw else None,
                    article=primary_article if not use_kw else None,
                    category=category,
                    outcome_tag=outcome_tag,
                    date_from=date_from,
                    limit=limit,
                    offset=offset,
                    sort=sort,
                )
                if r.get("available") and r.get("total", 0) == 0 and primary_law_id:
                    r = await asyncio.to_thread(
                        svc.search_fsa_pc,
                        actor="ui_direct",
                        matter_id=matter_id,
                        session_id=session_id,
                        law_id=primary_law_id,
                        article=primary_article,
                        category=category,
                        outcome_tag=outcome_tag,
                        date_from=date_from,
                        limit=limit,
                        offset=offset,
                        sort=sort,
                    )
                return r
            except Exception as exc:  # noqa: BLE001
                return {
                    "available": False,
                    "total": 0,
                    "items": [],
                    "error": f"fsa_pc_error: {type(exc).__name__}",
                    "note": f"DB読込エラー ({type(exc).__name__})",
                }

        async def _hanrei() -> dict[str, Any]:
            if "hanrei" not in sources:
                return {
                    "available": False,
                    "total": 0,
                    "items": [],
                    "note": "source_excluded",
                }
            use_kw = search_words if not (law_refs and len(tokens) <= 1) else None
            try:
                return await asyncio.to_thread(
                    svc.search_hanrei,
                    actor="ui_direct",
                    matter_id=matter_id,
                    session_id=session_id,
                    keywords=use_kw,
                    law_id=primary_law_id if not use_kw else None,
                    article=primary_article if not use_kw else None,
                    date_from=date_from,
                    limit=limit,
                    offset=offset,
                    sort=sort,
                )
            except Exception as exc:  # noqa: BLE001
                return {
                    "available": False,
                    "total": 0,
                    "items": [],
                    "error": f"hanrei_error: {type(exc).__name__}",
                    "note": f"DB読込エラー ({type(exc).__name__})",
                }

        async def _laws() -> tuple[list[dict[str, Any]], list[str]]:
            if "law" not in sources or not law_refs:
                return [], []
            out: list[dict[str, Any]] = []
            egov_errs: list[str] = []
            for lr in law_refs[:3]:
                try:
                    res = await asyncio.to_thread(
                        svc.egov.get_article,
                        law_id=lr["law_id"],
                        article=lr.get("article"),
                        paragraph=lr.get("paragraph"),
                        include_unenforced=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    egov_errs.append(f"e-Gov取得エラー: {lr.get('title') or lr['law_id']} ({type(exc).__name__})")
                    continue
                if res.get("found"):
                    out.append(
                        {
                            "uri": res["uri"],
                            "source_type": "law",
                            "title": f"{res.get('law_title')} {res.get('title') or ''}".strip(),
                            "as_of": res.get("as_of"),
                            "upcoming_count": len(res.get("upcoming_amendments") or []),
                            "snippet": (res.get("full_text") or f"収録条数: {res.get('article_count')}条")[:200],
                        }
                    )
                elif res.get("error_kind") in ("network", "offline"):
                    egov_errs.append(
                        f"e-Gov取得失敗: {lr.get('title') or lr['law_id']} ({res.get('error', 'network')})"
                    )
            return out, egov_errs

        async def _fsa_gl() -> dict[str, Any]:
            if "fsa_gl" not in sources:
                return {
                    "available": False,
                    "total": 0,
                    "items": [],
                    "note": "source_excluded",
                }
            use_kw = search_words if not (law_refs and len(tokens) <= 1) else None
            try:
                r = await asyncio.to_thread(
                    svc.search_fsa_gl,
                    actor="ui_direct",
                    matter_id=matter_id,
                    session_id=session_id,
                    keywords=use_kw,
                    law_id=primary_law_id if not use_kw else None,
                    article=primary_article if not use_kw else None,
                    limit=limit,
                    offset=offset,
                    sort=sort,
                )
                if r.get("available") and r.get("total", 0) == 0 and primary_law_id:
                    r = await asyncio.to_thread(
                        svc.search_fsa_gl,
                        actor="ui_direct",
                        matter_id=matter_id,
                        session_id=session_id,
                        law_id=primary_law_id,
                        article=primary_article,
                        limit=limit,
                        offset=offset,
                        sort=sort,
                    )
                return r
            except Exception as exc:  # noqa: BLE001
                return {
                    "available": False,
                    "total": 0,
                    "items": [],
                    "error": f"fsa_gl_error: {type(exc).__name__}",
                    "note": f"DB読込エラー ({type(exc).__name__})",
                }

        async def _fsa_qa() -> dict[str, Any]:
            if "fsa_qa" not in sources:
                return {
                    "available": False,
                    "total": 0,
                    "items": [],
                    "note": "source_excluded",
                }
            use_kw = search_words if not (law_refs and len(tokens) <= 1) else None
            try:
                r = await asyncio.to_thread(
                    svc.search_fsa_qa,
                    actor="ui_direct",
                    matter_id=matter_id,
                    session_id=session_id,
                    keywords=use_kw,
                    law_id=primary_law_id if not use_kw else None,
                    article=primary_article if not use_kw else None,
                    limit=limit,
                    offset=offset,
                    sort=sort,
                )
                if r.get("available") and r.get("total", 0) == 0 and primary_law_id:
                    r = await asyncio.to_thread(
                        svc.search_fsa_qa,
                        actor="ui_direct",
                        matter_id=matter_id,
                        session_id=session_id,
                        law_id=primary_law_id,
                        article=primary_article,
                        limit=limit,
                        offset=offset,
                        sort=sort,
                    )
                return r
            except Exception as exc:  # noqa: BLE001
                return {
                    "available": False,
                    "total": 0,
                    "items": [],
                    "error": f"fsa_qa_error: {type(exc).__name__}",
                    "note": f"DB読込エラー ({type(exc).__name__})",
                }

        async def _reg_news() -> dict[str, Any]:
            if "reg_news" not in sources:
                return {
                    "available": False,
                    "total": 0,
                    "items": [],
                    "note": "source_excluded",
                }
            use_kw = search_words if search_words else None
            if not use_kw and law_refs:
                use_kw = [law_refs[0]["title"]]
            try:
                return await asyncio.to_thread(
                    svc.search_reg_news,
                    actor="ui_direct",
                    matter_id=matter_id,
                    session_id=session_id,
                    keywords=use_kw,
                    date_from=date_from,
                    limit=limit,
                    offset=offset,
                    sort=sort,
                )
            except Exception as exc:  # noqa: BLE001
                return {
                    "available": False,
                    "total": 0,
                    "items": [],
                    "error": f"reg_news_error: {type(exc).__name__}",
                    "note": f"DB読込エラー ({type(exc).__name__})",
                }

        (
            fsa_res,
            fsa_gl_res,
            fsa_qa_res,
            reg_news_res,
            hanrei_res,
            (law_items, egov_errors),
        ) = await asyncio.gather(_fsa(), _fsa_gl(), _fsa_qa(), _reg_news(), _hanrei(), _laws())
        return {
            "query": raw_q,
            "synonyms_expanded": syn_res["hits"],
            "laws_resolved": law_refs,
            "egov_errors": egov_errors,
            "results": {
                "law": law_items,
                "fsa_gl": fsa_gl_res,
                "fsa_qa": fsa_qa_res,
                "fsa_pc": fsa_res,
                "reg_news": reg_news_res,
                "hanrei": hanrei_res,
            },
        }

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        async def _safe_cov(fn: Any, label: str) -> dict[str, Any]:
            try:
                return await asyncio.to_thread(fn)
            except Exception as exc:  # noqa: BLE001
                return {
                    "available": False,
                    "note": f"{label} 読込エラー ({type(exc).__name__})",
                }

        (
            fsa_cov,
            fsa_gl_cov,
            fsa_qa_cov,
            reg_news_cov,
            hanrei_cov,
            web_cov,
        ) = await asyncio.gather(
            _safe_cov(svc.fsa_pc.coverage, "fsa_pc"),
            _safe_cov(svc.fsa_gl.coverage, "fsa_gl"),
            _safe_cov(svc.fsa_qa.coverage, "fsa_qa"),
            _safe_cov(svc.reg_news.coverage, "reg_news"),
            _safe_cov(svc.hanrei.coverage, "hanrei"),
            _safe_cov(svc.web_search.coverage, "web_search"),
        )
        llm_probe = (
            await asyncio.to_thread(probe_local_openai_model, runtime_cfg.llm.api_base, 0.8)
            if runtime_cfg.llm.provider == "openai" and runtime_cfg.llm.api_base
            else {
                "online": True,
                "model_id": runtime_cfg.llm.model,
                "models": [runtime_cfg.llm.model],
            }
        )
        return {
            "env": runtime_cfg.env,
            "llm": {
                "provider": runtime_cfg.llm.provider,
                "model": runtime_cfg.llm.model,
                "active_model": llm_probe.get("model_id"),
                "online": bool(llm_probe.get("online")),
                "allow_external_llm": runtime_cfg.llm.allow_external_llm,
            },
            "sources": {
                "schemes": sorted(svc.registry.schemes()),
                "fsa_pc": fsa_cov,
                "fsa_gl": fsa_gl_cov,
                "fsa_qa": fsa_qa_cov,
                "reg_news": reg_news_cov,
                "hanrei": hanrei_cov,
                "web_search": web_cov,
                "egov": {
                    "available": len(svc.egov._by_id) > 0,
                    "online": bool(runtime_cfg.egov.allow_network),
                    "laws_master_count": len(svc.egov._by_id),
                    "allow_network": runtime_cfg.egov.allow_network,
                },
                "synonyms_groups": len(svc.synonyms.groups),
            },
        }

    @app.post("/api/auth/login")
    async def auth_login(payload: dict[str, Any] | None = None) -> JSONResponse:
        """H-D: LEGAL_AI_API_TOKEN 有効時に UI から HttpOnly Cookie セッションを発行する。"""
        if not api_token:
            return JSONResponse({"authenticated": True, "token_required": False})
        supplied = str((payload or {}).get("token") or "").strip()
        if not supplied or not hmac.compare_digest(supplied, api_token):
            return JSONResponse({"detail": "invalid_token"}, status_code=401)
        resp = JSONResponse({"authenticated": True, "token_required": True})
        resp.set_cookie(
            key="legal_ai_token",
            value=api_token,
            httponly=True,
            samesite="strict",
            path="/api",
        )
        return resp

    @app.post("/api/auth/logout")
    async def auth_logout() -> JSONResponse:
        resp = JSONResponse({"authenticated": False})
        resp.delete_cookie(key="legal_ai_token", path="/api")
        return resp

    @app.get("/api/sessions")
    async def list_sessions(non_empty: bool = Query(default=False)) -> dict[str, Any]:
        ordered = sorted(sessions.values(), key=lambda s: s.updated_at, reverse=True)
        if non_empty:
            ordered = [s for s in ordered if len(s.messages) > 0]
        return {
            "sessions": [
                {
                    "session_id": s.session_id,
                    "title": s.title,
                    "matter_id": s.matter_id,
                    "updated_at": s.updated_at,
                    "message_count": len(s.messages),
                    "running": bool(session_jobs.get(s.session_id, {}).get("running")),
                }
                for s in ordered
            ]
        }

    @app.post("/api/sessions")
    async def create_session(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        sid = f"S-{uuid.uuid4().hex[:8]}"
        title = str((payload or {}).get("title") or "新規調査")[:40]
        now = _now_iso()
        rec = SessionRecord(
            session_id=sid,
            title=title,
            matter_id=(payload or {}).get("matter_id"),
            created_at=now,
            updated_at=now,
            messages=[],
        )
        with session_io_lock:
            sessions[sid] = rec
            deleted_sessions.discard(sid)
        return rec.model_dump()

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        _validate_session_id(session_id)
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="session_not_found")
        data = sessions[session_id].model_dump()
        data["running"] = bool(session_jobs.get(session_id, {}).get("running"))
        return data

    @app.get("/api/sessions/{session_id}/events")
    async def attach_session_events(session_id: str):
        """実行中セッションのライブSSEストリームへ再接続し、進行中ステップ・推論・生成文を同期配信する。"""
        _validate_session_id(session_id)
        if session_id not in sessions or session_id in deleted_sessions:
            raise HTTPException(status_code=404, detail="session_not_found")
        job = session_jobs.get(session_id)
        sub_q: asyncio.Queue[dict[str, str] | None] = asyncio.Queue()

        def _pack(event: str, payload: dict[str, Any]) -> dict[str, str]:
            return {"event": event, "data": json.dumps(payload, ensure_ascii=False)}

        if not job or not job.get("running"):

            async def _already_done() -> AsyncGenerator[dict[str, str], None]:
                yield _pack("done", {"ok": True, "already_done": True})

            return EventSourceResponse(_already_done())

        job["subscribers"].add(sub_q)
        snap_steps = list(job["steps"].values())
        snap_thought = job["thought_text"]
        snap_answer = job["answer_text"]

        async def _reattach_gen() -> AsyncGenerator[dict[str, str], None]:
            try:
                for st in snap_steps:
                    yield _pack("step_update", st)
                if snap_thought:
                    yield _pack("thought_delta", {"author": "agent", "delta": snap_thought})
                if snap_answer:
                    yield _pack("text_delta", {"author": "agent", "delta": snap_answer})
                while True:
                    item = await sub_q.get()
                    if item is None:
                        break
                    yield item
            finally:
                job["subscribers"].discard(sub_q)

        return EventSourceResponse(
            _reattach_gen(),
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/sessions/{session_id}/cancel")
    async def cancel_session_job(session_id: str) -> dict[str, Any]:
        """実行中の調査ジョブだけを安全に停止する（セッション履歴は消さない）。"""
        _validate_session_id(session_id)
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="session_not_found")
        cancelled = False
        for task in list(active_jobs.pop(session_id, ())):
            task.cancel()
            cancelled = True
        job = session_jobs.pop(session_id, None)
        if job:
            job["cancelled"] = True
            job["running"] = False
            for q in list(job.get("subscribers") or ()):
                q.put_nowait(None)
            cancelled = True
        return {"cancelled": cancelled, "session_id": session_id}

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        _validate_session_id(session_id)
        for task in list(active_jobs.pop(session_id, ())):
            task.cancel()
        job = session_jobs.pop(session_id, None)
        if job:
            job["cancelled"] = True
            job["running"] = False
            for q in list(job.get("subscribers") or ()):
                q.put_nowait(None)
        await asyncio.to_thread(_delete_persisted_session, session_id)
        adk_app = adk_app_holder.get("instance")
        if adk_app is not None:
            await adk_app.delete_session(session_id)
        return {"deleted": True, "session_id": session_id}

    @app.post("/api/search/quick")
    async def quick_search(req: QuickSearchRequest) -> dict[str, Any]:
        sid = _validate_session_id(req.session_id) if req.session_id else None
        return await _run_quick_search(
            query=req.query,
            sources=req.sources,
            category=req.category,
            outcome_tag=req.outcome_tag,
            date_from=req.date_from,
            limit=req.limit,
            offset=req.offset,
            sort=req.sort,
            session_id=sid,
        )

    async def _get_writer_app(use_llm: bool) -> tuple[LegalWriterApp, bool]:
        """LegalWriterApp を取得。ローカルLLM未起動時は安全に決定論フォールバック可否を返す。"""
        effective_llm = use_llm
        active_key = runtime_cfg.llm.model
        if effective_llm and runtime_cfg.llm.provider == "openai":
            probed = await asyncio.to_thread(probe_local_openai_model, runtime_cfg.llm.api_base, 1.2)
            if not probed.get("online"):
                effective_llm = False
            else:
                active_key = str(probed.get("model_id") or active_key)
        async with adk_init_lock:
            if writer_app_holder.get("instance") is None or (
                effective_llm and writer_app_holder.get("model_key") != active_key
            ):
                writer_app_holder["instance"] = LegalWriterApp(runtime_cfg, service=svc)
                writer_app_holder["model_key"] = active_key
            return writer_app_holder["instance"], effective_llm

    @app.get("/api/writing/templates")
    async def list_writing_templates() -> dict[str, Any]:
        writer_app, _ = await _get_writer_app(use_llm=False)
        return {"templates": writer_app.registry.list_templates()}

    @app.post("/api/sessions/{session_id}/draft")
    async def create_session_draft(session_id: str, req: SessionDraftRequest) -> dict[str, Any]:
        """既存セッションの調査結果・一次資料を DraftingBundle へ詰め、書くエージェントで Word (.docx) を生成する。"""
        _validate_session_id(session_id)
        if session_id not in sessions or session_id in deleted_sessions:
            raise HTTPException(status_code=404, detail="session_not_found")
        rec = sessions[session_id]
        if not rec.messages:
            raise HTTPException(status_code=400, detail="session_has_no_messages")

        extra_mats: list[MaterialItem] = []
        if req.extra_notes.strip():
            extra_mats.append(
                MaterialItem(
                    source="user",
                    title="追加前提・補足メモ",
                    text=req.extra_notes.strip(),
                )
            )
        meta_hints = DocMetaHints(
            title=req.title or rec.title,
            to=req.to,
            **({"from": req.from_} if req.from_ else {}),
            date=req.date,
        )
        bundle = DraftingBundle.from_session_messages(
            list(rec.messages),
            instruction=req.instruction,
            template_hint=req.template_id,
            doc_meta=meta_hints,
            extra_materials=extra_mats,
            session_id=session_id,
            matter_id=rec.matter_id,
        )
        writer_app, eff_llm = await _get_writer_app(use_llm=req.use_llm)
        try:
            writer_app.registry.get(req.template_id)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc.args[0])) from exc

        async def _execute_draft() -> tuple[Any, bool]:
            used_llm_local = eff_llm
            try:
                res_obj = await writer_app.draft(bundle, use_llm=eff_llm)
                if eff_llm and not res_obj.docx_path:
                    fb_res = await writer_app.draft(bundle, use_llm=False)
                    fb_res.gate_status = "escalated_to_human"
                    fb_res.gate_errors = list(res_obj.gate_errors) + [
                        e for e in fb_res.gate_errors if e not in res_obj.gate_errors
                    ]
                    fb_res.critic_rounds = res_obj.critic_rounds
                    fb_res.critic_notes = list(res_obj.critic_notes) + [
                        "AI構造化JSONの生成が規定ラウンド内で収束しなかったため、決定論テンプレートへフォールバックしてWord生成しました。"
                    ]
                    return fb_res, False
                return res_obj, used_llm_local
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if eff_llm:
                    logger.exception("Writing LLM pipeline failed; falling back to deterministic renderer")
                    fb_res = await writer_app.draft(bundle, use_llm=False)
                    fb_res.gate_status = "escalated_to_human"
                    fb_res.gate_errors.append(
                        f"AI構造化起案でエラーが発生し決定論フォールバックへ切替えました ({type(exc).__name__}: {str(exc)[:180]})"
                    )
                    return fb_res, False
                raise

        draft_task = asyncio.create_task(_execute_draft())
        active_jobs.setdefault(session_id, set()).add(draft_task)
        try:
            draft_res, used_llm = await draft_task
        except asyncio.CancelledError as exc:
            raise HTTPException(status_code=409, detail="session_deleted") from exc
        finally:
            active_jobs.get(session_id, set()).discard(draft_task)

        res_dict = draft_res.model_dump()
        has_file = bool(res_dict.pop("docx_path", None))
        res_dict["download_url"] = f"/api/drafts/{draft_res.draft_id}/download" if has_file else None
        res_dict["used_llm"] = used_llm
        persisted = await asyncio.to_thread(_persist_draft, draft_res.draft_id, session_id, res_dict)
        if not persisted:
            raise HTTPException(status_code=409, detail="session_deleted")
        return res_dict

    @app.post("/api/writing/draft")
    async def create_standalone_draft(req: StandaloneDraftRequest) -> dict[str, Any]:
        """テンプレート非依存の DraftingBundle を直接受け取り、書くエージェントで Word (.docx) を生成する。"""
        if req.bundle.session_id:
            _validate_session_id(req.bundle.session_id)
            if req.bundle.session_id not in sessions or req.bundle.session_id in deleted_sessions:
                raise HTTPException(status_code=404, detail="session_not_found")
        writer_app, eff_llm = await _get_writer_app(use_llm=req.use_llm)
        try:
            writer_app.registry.get(req.bundle.template_hint)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc.args[0])) from exc

        used_llm = eff_llm
        try:
            draft_res = await writer_app.draft(req.bundle, use_llm=eff_llm)
            if eff_llm and not draft_res.docx_path:
                fb_res = await writer_app.draft(req.bundle, use_llm=False)
                fb_res.gate_status = "escalated_to_human"
                fb_res.gate_errors = list(draft_res.gate_errors) + [
                    e for e in fb_res.gate_errors if e not in draft_res.gate_errors
                ]
                fb_res.critic_rounds = draft_res.critic_rounds
                fb_res.critic_notes = list(draft_res.critic_notes) + [
                    "AI構造化JSONの生成が規定ラウンド内で収束しなかったため、決定論テンプレートへフォールバックしてWord生成しました。"
                ]
                draft_res = fb_res
                used_llm = False
        except Exception as exc:
            if eff_llm:
                logger.exception("Standalone writing LLM pipeline failed; falling back to deterministic renderer")
                fb_res = await writer_app.draft(req.bundle, use_llm=False)
                fb_res.gate_status = "escalated_to_human"
                fb_res.gate_errors.append(
                    f"AI構造化起案でエラーが発生し決定論フォールバックへ切替えました ({type(exc).__name__}: {str(exc)[:180]})"
                )
                draft_res = fb_res
                used_llm = False
            else:
                raise
        res_dict = draft_res.model_dump()
        has_file = bool(res_dict.pop("docx_path", None))
        res_dict["download_url"] = f"/api/drafts/{draft_res.draft_id}/download" if has_file else None
        res_dict["used_llm"] = used_llm
        persisted = await asyncio.to_thread(_persist_draft, draft_res.draft_id, req.bundle.session_id, res_dict)
        if not persisted:
            raise HTTPException(status_code=409, detail="session_deleted")
        return res_dict

    @app.delete("/api/drafts/{draft_id}")
    async def delete_draft(draft_id: str) -> dict[str, Any]:
        """生成済みドラフト（単独起案・セッション紐付け問わず）をファイル＋SQLiteから完全削除する。"""
        _validate_draft_id(draft_id)
        try:
            deleted = await asyncio.to_thread(_delete_persisted_draft, draft_id)
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"draft_file_delete_failed: {type(exc).__name__}",
            ) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="draft_not_found")
        return {"deleted": True, "draft_id": draft_id}

    @app.post("/api/sessions/{session_id}/draft/stream")
    async def stream_session_draft(session_id: str, req: SessionDraftRequest):
        """非ブロッキング SSE でバックグラウンド起案を実行し、進捗配信＋セッション履歴へWordカードを永続化する。"""
        _validate_session_id(session_id)
        if session_id not in sessions or session_id in deleted_sessions:
            raise HTTPException(status_code=404, detail="session_not_found")
        if session_jobs.get(session_id, {}).get("running"):
            raise HTTPException(status_code=409, detail="session_already_running")
        rec = sessions[session_id]
        if not rec.messages:
            raise HTTPException(status_code=400, detail="session_has_no_messages")

        # M4: 最初の await より前に session_jobs を同期予約し、同セッションへの同時二重起案レースを防止する
        queue: asyncio.Queue[dict[str, str] | None] = asyncio.Queue()
        job_state: dict[str, Any] = {
            "running": True,
            "cancelled": False,
            "steps": {},
            "thought_text": "",
            "answer_text": "",
            "subscribers": {queue},
        }
        session_jobs[session_id] = job_state

        try:
            writer_app, eff_llm = await _get_writer_app(use_llm=req.use_llm)
            try:
                writer_app.registry.get(req.template_id)
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc.args[0])) from exc
        except Exception:
            if session_jobs.get(session_id) is job_state:
                session_jobs.pop(session_id, None)
            raise

        extra_mats: list[MaterialItem] = []
        if req.extra_notes.strip():
            extra_mats.append(
                MaterialItem(
                    source="user",
                    title="追加前提・補足メモ",
                    text=req.extra_notes.strip(),
                )
            )
        meta_hints = DocMetaHints(
            title=req.title or rec.title,
            to=req.to,
            **({"from": req.from_} if req.from_ else {}),
            date=req.date,
        )
        bundle = DraftingBundle.from_session_messages(
            list(rec.messages),
            instruction=req.instruction,
            template_hint=req.template_id,
            doc_meta=meta_hints,
            extra_materials=extra_mats,
            session_id=session_id,
            matter_id=rec.matter_id,
        )

        def _pack(event: str, payload: dict[str, Any]) -> dict[str, str]:
            return {"event": event, "data": json.dumps(payload, ensure_ascii=False)}

        async def _emit(event: str, payload: dict[str, Any]) -> None:
            if event == "step_update" and "step" in payload:
                job_state["steps"][payload["step"]] = payload
            packed = _pack(event, payload)
            for sub_q in list(job_state["subscribers"]):
                await sub_q.put(packed)

        async def _on_step(st_id: str, st_state: str, st_lbl: str) -> None:
            await _emit("step_update", {"step": st_id, "status": st_state, "label": st_lbl})

        async def _on_thought(author: str, delta: str) -> None:
            await _emit("thought_delta", {"author": author, "delta": delta})

        async def _run_draft_job() -> None:
            try:
                used_llm = eff_llm
                try:
                    draft_res = await writer_app.draft(
                        bundle,
                        use_llm=eff_llm,
                        on_step=_on_step,
                        on_thought=_on_thought,
                    )
                    if eff_llm and not draft_res.docx_path:
                        fb_res = await writer_app.draft(bundle, use_llm=False, on_step=_on_step)
                        fb_res.gate_status = "escalated_to_human"
                        fb_res.gate_errors = list(draft_res.gate_errors) + [
                            e for e in fb_res.gate_errors if e not in draft_res.gate_errors
                        ]
                        fb_res.critic_rounds = draft_res.critic_rounds
                        fb_res.critic_notes = list(draft_res.critic_notes) + [
                            "AI構造化JSONの生成が規定ラウンド内で収束しなかったため、決定論テンプレートへフォールバックしてWord生成しました。"
                        ]
                        draft_res = fb_res
                        used_llm = False
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if eff_llm:
                        logger.exception(
                            "Streaming writing LLM pipeline failed; falling back to deterministic renderer"
                        )
                        fb_res = await writer_app.draft(bundle, use_llm=False, on_step=_on_step)
                        fb_res.gate_status = "escalated_to_human"
                        fb_res.gate_errors.append(
                            f"AI構造化起案でエラーが発生し決定論フォールバックへ切替えました ({type(exc).__name__}: {str(exc)[:180]})"
                        )
                        draft_res = fb_res
                        used_llm = False
                    else:
                        raise

                if session_id in deleted_sessions or job_state.get("cancelled"):
                    # H5: セッション削除・キャンセル済みならディスク上の孤児 .docx を即座に破棄
                    if draft_res.docx_path:
                        with contextlib.suppress(OSError):
                            pathlib.Path(draft_res.docx_path).unlink(missing_ok=True)
                    return
                res_dict = draft_res.model_dump()
                has_file = bool(res_dict.pop("docx_path", None))
                res_dict["download_url"] = f"/api/drafts/{draft_res.draft_id}/download" if has_file else None
                res_dict["used_llm"] = used_llm
                persisted = await asyncio.to_thread(_persist_draft, draft_res.draft_id, session_id, res_dict)
                if not persisted:
                    return

                assistant_msg = {
                    "role": "assistant",
                    "mode": "writing",
                    "text": f"Legal Memorandum（**{res_dict.get('docx_filename') or 'legal_memo.docx'}**・脚注 {len(res_dict.get('footnotes') or [])}件）を作成しました。",
                    "at": _now_iso(),
                    "citations": [],
                    "gate_status": res_dict.get("gate_status", "passed"),
                    "gate_errors": res_dict.get("gate_errors") or [],
                    "draft": res_dict,
                }
                if session_id not in deleted_sessions:
                    rec.messages.append(assistant_msg)
                    rec.updated_at = _now_iso()
                    await asyncio.to_thread(_persist_session, rec)
                await _emit("assistant_message", assistant_msg)
                await _emit("draft_ready", res_dict)
                await _emit("done", {"ok": True})
            except asyncio.CancelledError:
                job_state["cancelled"] = True
            except Exception as exc:
                logger.exception("Streaming draft background job failed")
                await _emit(
                    "error",
                    {"detail": f"メモ生成中にエラーが発生しました: {type(exc).__name__}"},
                )
            finally:
                job_state["running"] = False
                if session_jobs.get(session_id) is job_state:
                    session_jobs.pop(session_id, None)
                for sub_q in list(job_state["subscribers"]):
                    await sub_q.put(None)

        task = asyncio.create_task(_run_draft_job())
        active_jobs.setdefault(session_id, set()).add(task)
        task.add_done_callback(lambda t: active_jobs.get(session_id, set()).discard(t))

        async def event_gen() -> AsyncGenerator[dict[str, str], None]:
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield item
            finally:
                job_state["subscribers"].discard(queue)

        return EventSourceResponse(
            event_gen(),
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/drafts/{draft_id}/download")
    async def download_draft_docx(draft_id: str):
        """生成済み Word (.docx) 成果物を安全なファイル名・パス検証付きでダウンロード配信する。"""
        _validate_draft_id(draft_id)
        meta = draft_records.get(draft_id)
        if not meta:
            raise HTTPException(status_code=404, detail="draft_not_found")
        file_path = (drafts_dir / f"{draft_id}.docx").resolve()
        if file_path.parent != drafts_dir.resolve() or not file_path.exists():
            raise HTTPException(status_code=404, detail="draft_file_not_found")
        dl_name = str(meta.get("docx_filename") or "legal_memo.docx")
        ascii_fallback = "legal_memo.docx"
        encoded_utf8 = quote(dl_name, safe="")
        return FileResponse(
            path=file_path,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={
                "Content-Disposition": f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded_utf8}",
                "Cache-Control": "no-store, must-revalidate",
            },
        )

    @app.get("/api/viewer/resolve")
    async def viewer_resolve(
        uri: str = Query(
            ...,
            description="Unified URI: fsa_pc:P...#Q... / law:...#... / hanrei:H...#...",
        ),
        context_window: int = Query(default=2, ge=0, le=5),
    ) -> dict[str, Any]:
        """右ペイン証拠ビューワー用：統一URIから本物のDB・e-Gov原文と関連メタデータを返す。"""
        data = await asyncio.to_thread(svc.get_text, uri, context_window)
        if not data.get("found"):
            status_code = 502 if data.get("error_kind") == "network" else 404
            raise HTTPException(status_code=status_code, detail=data.get("error", "uri_not_found"))

        viewer_kind = data.get("source_type") or uri.split(":", 1)[0]
        extra: dict[str, Any] = {}
        if viewer_kind == "hanrei" and ":" in uri:
            hid = uri.split(":", 1)[1].split("#", 1)[0]
            extra["citations"] = await asyncio.to_thread(svc.hanrei.get_citations, hid, 10)
        return {
            "uri": data.get("uri", uri),
            "viewer_kind": viewer_kind,
            "data": data,
            "extra": extra,
        }

    @app.post("/api/sessions/{session_id}/stream")
    async def stream_chat(session_id: str, req: ChatMessageRequest):
        """AG-UI 互換 SSE ストリーム：クライアント切断時もバックグラウンドで調査を完了・保存する (N-5)。"""
        _validate_session_id(session_id)
        if session_id not in sessions or session_id in deleted_sessions:
            raise HTTPException(status_code=404, detail="session_not_found")
        if session_jobs.get(session_id, {}).get("running"):
            raise HTTPException(status_code=409, detail="session_already_running")

        # HIGH-2: 同期的に session_jobs を予約してから await へ進む（並行POSTの競合・取りこぼしcancelを防止）
        queue: asyncio.Queue[dict[str, str] | None] = asyncio.Queue()
        job_state: dict[str, Any] = {
            "running": True,
            "cancelled": False,
            "steps": {},
            "thought_text": "",
            "answer_text": "",
            "subscribers": {queue},
        }
        session_jobs[session_id] = job_state

        rec = sessions[session_id]
        prior_messages = list(rec.messages)
        if not rec.messages:
            rec.title = req.message[:32]
        if req.matter_id:
            rec.matter_id = req.matter_id

        user_msg = {
            "role": "user",
            "text": req.message,
            "at": _now_iso(),
            "mode": req.mode,
        }
        rec.messages.append(user_msg)
        rec.updated_at = _now_iso()
        try:
            await asyncio.to_thread(_persist_session, rec)
        except Exception:
            job_state["running"] = False
            if session_jobs.get(session_id) is job_state:
                session_jobs.pop(session_id, None)
            raise

        if job_state.get("cancelled") or session_id in deleted_sessions:
            job_state["running"] = False
            if session_jobs.get(session_id) is job_state:
                session_jobs.pop(session_id, None)
            raise HTTPException(status_code=409, detail="session_cancelled")

        def _pack(event: str, payload: dict[str, Any]) -> dict[str, str]:
            return {"event": event, "data": json.dumps(payload, ensure_ascii=False)}

        async def _emit(event: str, payload: dict[str, Any]) -> None:
            if event == "step_update" and "step" in payload:
                if payload["step"] != "orchestrator":
                    job_state["steps"].pop("orchestrator", None)
                job_state["steps"][payload["step"]] = payload
            elif event == "thought_delta":
                job_state["thought_text"] += payload.get("delta") or ""
            elif event == "text_delta":
                job_state["answer_text"] += payload.get("delta") or ""
            elif event == "answer_reset":
                job_state["answer_text"] = ""
            packed = _pack(event, payload)
            for sub_q in list(job_state["subscribers"]):
                await sub_q.put(packed)

        async def _run_job() -> None:
            try:
                has_prior_research = any(m.get("role") == "assistant" for m in prior_messages)
                writing_intent = _detect_writing_intent(req.message, has_prior_research) if req.mode == "adk" else None

                async def _auto_chain_write(
                    source_messages: list[dict[str, Any]],
                ) -> None:
                    writer_app, eff_llm = await _get_writer_app(use_llm=True)
                    bundle = DraftingBundle.from_session_messages(
                        source_messages,
                        instruction=req.message,
                        template_hint="legal_memo",
                        doc_meta=DocMetaHints(title=rec.title),
                        session_id=session_id,
                        matter_id=rec.matter_id,
                    )

                    async def _w_step(st_id: str, st_state: str, st_lbl: str) -> None:
                        await _emit(
                            "step_update",
                            {"step": st_id, "status": st_state, "label": st_lbl},
                        )

                    async def _w_thought(author: str, delta: str) -> None:
                        await _emit("thought_delta", {"author": author, "delta": delta})

                    used_llm = eff_llm
                    try:
                        draft_res = await writer_app.draft(
                            bundle,
                            use_llm=eff_llm,
                            on_step=_w_step,
                            on_thought=_w_thought,
                        )
                        if eff_llm and not draft_res.docx_path:
                            fb_res = await writer_app.draft(bundle, use_llm=False, on_step=_w_step)
                            fb_res.gate_status = "escalated_to_human"
                            fb_res.gate_errors = list(draft_res.gate_errors) + [
                                e for e in fb_res.gate_errors if e not in draft_res.gate_errors
                            ]
                            fb_res.critic_rounds = draft_res.critic_rounds
                            fb_res.critic_notes = list(draft_res.critic_notes) + [
                                "AI構造化JSONの生成が規定ラウンド内で収束しなかったため、決定論テンプレートへフォールバックしてWord生成しました。"
                            ]
                            draft_res = fb_res
                            used_llm = False
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        if eff_llm:
                            logger.exception(
                                "Auto-chained writing pipeline failed; falling back to deterministic renderer"
                            )
                            fb_res = await writer_app.draft(bundle, use_llm=False, on_step=_w_step)
                            fb_res.gate_status = "escalated_to_human"
                            fb_res.gate_errors.append(
                                f"AI構造化起案でエラーが発生し決定論フォールバックへ切替えました ({type(exc).__name__}: {str(exc)[:180]})"
                            )
                            draft_res = fb_res
                            used_llm = False
                        else:
                            raise

                    if session_id in deleted_sessions or job_state.get("cancelled"):
                        # H5: セッション削除・キャンセル済みならディスク上の孤児 .docx を即座に破棄
                        if draft_res.docx_path:
                            with contextlib.suppress(OSError):
                                pathlib.Path(draft_res.docx_path).unlink(missing_ok=True)
                        return
                    res_dict = draft_res.model_dump()
                    has_file = bool(res_dict.pop("docx_path", None))
                    res_dict["download_url"] = f"/api/drafts/{draft_res.draft_id}/download" if has_file else None
                    res_dict["used_llm"] = used_llm
                    persisted = await asyncio.to_thread(_persist_draft, draft_res.draft_id, session_id, res_dict)
                    if not persisted:
                        return
                    draft_msg = {
                        "role": "assistant",
                        "mode": "writing",
                        "text": f"Legal Memorandum（**{res_dict.get('docx_filename') or 'legal_memo.docx'}**・脚注 {len(res_dict.get('footnotes') or [])}件）を作成しました。",
                        "at": _now_iso(),
                        "citations": [],
                        "gate_status": res_dict.get("gate_status", "passed"),
                        "gate_errors": res_dict.get("gate_errors") or [],
                        "draft": res_dict,
                    }
                    if session_id not in deleted_sessions:
                        rec.messages.append(draft_msg)
                        rec.updated_at = _now_iso()
                        await asyncio.to_thread(_persist_session, rec)
                    await _emit("assistant_message", draft_msg)
                    await _emit("draft_ready", res_dict)

                if writing_intent == "write_only":
                    await _auto_chain_write(list(rec.messages))
                    await _emit("done", {"ok": True})
                    return

                if req.mode == "adk":
                    adk_completed = False
                    adk_gate_st = "unknown"
                    adk_citations: list[dict[str, Any]] = []
                    await _emit(
                        "step_update",
                        {
                            "step": "orchestrator",
                            "status": "running",
                            "label": "Google ADK 起動中...",
                        },
                    )
                    try:
                        active_key = runtime_cfg.llm.model
                        if runtime_cfg.llm.provider == "openai" and runtime_cfg.llm.model in ("auto", "openai/auto"):
                            probed = await asyncio.to_thread(probe_local_openai_model, runtime_cfg.llm.api_base, 1.5)
                            if not probed.get("online"):
                                raise RuntimeError(f"ローカルLLM未起動 ({runtime_cfg.llm.api_base})")
                            active_key = str(probed.get("model_id"))
                        async with adk_init_lock:
                            if adk_app_holder.get("model_key") != active_key or adk_app_holder["instance"] is None:
                                from legal_ai.harness.app import LegalAiApp

                                adk_app_holder["instance"] = LegalAiApp(runtime_cfg, service=svc)
                                adk_app_holder["model_key"] = active_key
                            adk_app = adk_app_holder["instance"]

                        result: dict[str, Any] = {}
                        thought_buf: list[str] = []
                        text_buf: list[str] = []
                        last_flush = asyncio.get_running_loop().time()

                        async for ev in adk_app.ask_stream(
                            req.message,
                            session_id=session_id,
                            prior_messages=prior_messages,
                            allow_web_search=bool(req.web_search and runtime_cfg.web_search.enabled),
                        ):
                            if session_id in deleted_sessions:
                                return
                            now_t = asyncio.get_running_loop().time()
                            ev_type = ev["type"]
                            if ev_type == "thought_delta":
                                thought_buf.append(ev["delta"])
                                if len("".join(thought_buf)) >= 12 or (now_t - last_flush) >= 0.08:
                                    await _emit(
                                        "thought_delta",
                                        {
                                            "author": ev["author"],
                                            "delta": "".join(thought_buf),
                                        },
                                    )
                                    thought_buf.clear()
                                    last_flush = now_t
                            elif ev_type == "text_delta":
                                if thought_buf:
                                    await _emit(
                                        "thought_delta",
                                        {
                                            "author": ev["author"],
                                            "delta": "".join(thought_buf),
                                        },
                                    )
                                    thought_buf.clear()
                                text_buf.append(ev["delta"])
                                if len("".join(text_buf)) >= 8 or (now_t - last_flush) >= 0.06:
                                    await _emit(
                                        "text_delta",
                                        {
                                            "author": ev["author"],
                                            "delta": "".join(text_buf),
                                        },
                                    )
                                    text_buf.clear()
                                    last_flush = now_t
                            elif ev_type == "step":
                                if thought_buf:
                                    await _emit(
                                        "thought_delta",
                                        {
                                            "author": ev["step"],
                                            "delta": "".join(thought_buf),
                                        },
                                    )
                                    thought_buf.clear()
                                if text_buf:
                                    await _emit(
                                        "text_delta",
                                        {
                                            "author": ev["step"],
                                            "delta": "".join(text_buf),
                                        },
                                    )
                                    text_buf.clear()
                                await _emit(
                                    "step_update",
                                    {
                                        "step": ev["step"],
                                        "status": ev["status"],
                                        "label": ev["label"],
                                    },
                                )
                            elif ev_type == "answer_reset":
                                text_buf.clear()
                                await _emit("answer_reset", {})
                            elif ev_type == "result":
                                if thought_buf:
                                    await _emit(
                                        "thought_delta",
                                        {
                                            "author": "agent",
                                            "delta": "".join(thought_buf),
                                        },
                                    )
                                    thought_buf.clear()
                                if text_buf:
                                    await _emit(
                                        "text_delta",
                                        {"author": "agent", "delta": "".join(text_buf)},
                                    )
                                    text_buf.clear()
                                result = ev["data"]

                        if session_id in deleted_sessions:
                            return
                        pkt = result.get("research_packet") or {}
                        citations = [
                            {
                                "uri": a["uri"],
                                "title": a.get("title", a["uri"]),
                                "source_type": a.get("source_type", "law"),
                            }
                            for a in (pkt.get("authorities") or [])
                        ]
                        gate_st = result.get("gate_status") or "unknown"
                        gate_errors = [
                            _humanize_gate_error(str(e))
                            for e in (pkt.get("missing_or_uncertain") or [])
                            if str(e).strip()
                        ]
                        step_st = "warning" if gate_st in ("escalated_to_human", "verification_unavailable") else "done"
                        gate_label_map = {
                            "passed": f"引用チェック完了（実在確認済 {len(citations)}件）",
                            "clarification": "確認質問を出力",
                            "no_hits": "該当資料なし（確認完了）",
                            "verification_unavailable": "一部引用の照合通信エラー",
                            "escalated_to_human": f"一部引用が未確認（要確認・確認済 {len(citations)}件）",
                        }
                        await _emit(
                            "step_update",
                            {
                                "step": "gate1",
                                "status": step_st,
                                "label": gate_label_map.get(
                                    gate_st,
                                    f"引用チェック: {gate_st}（確認済 {len(citations)}件）",
                                ),
                            },
                        )
                        assistant_msg = {
                            "role": "assistant",
                            "text": result.get("final_text") or "調査が完了しました。",
                            "thought_text": result.get("thought_text") or "",
                            "at": _now_iso(),
                            "mode": "adk",
                            "citations": citations,
                            "gate_status": gate_st,
                            "gate_errors": gate_errors,
                            "research_packet": pkt,
                        }
                        if session_id not in deleted_sessions:
                            rec.messages.append(assistant_msg)
                            rec.updated_at = _now_iso()
                            await asyncio.to_thread(_persist_session, rec)
                        await _emit("assistant_message", assistant_msg)
                        adk_completed = True
                        adk_gate_st = gate_st
                        adk_citations = citations
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:  # noqa: BLE001
                        await _emit(
                            "step_update",
                            {
                                "step": "adk_fallback",
                                "status": "warning",
                                "label": f"ADK LLM接続不可のため高速実データ検索へ自動切替 ({type(e).__name__})",
                            },
                        )

                    # M5: 調査完了後の自動メモ起案は ADK 例外捕捉の外で独立実行し、起案失敗で「LLM接続不可」誤表示を防ぐ
                    if adk_completed:
                        if (
                            writing_intent == "research_then_write"
                            and adk_gate_st != "clarification"
                            and session_id not in deleted_sessions
                        ):
                            # M7: 検証済み一次資料（非Web）が0件のまま未確定/未接続/該当なし/Webのみになった場合は文字数に関わらず自動起案をスキップ
                            has_primary_cites = any(
                                not str(c.get("uri") or "").startswith("web:") for c in adk_citations
                            )
                            if not has_primary_cites and adk_gate_st in (
                                "escalated_to_human",
                                "verification_unavailable",
                                "no_hits",
                                "web_only",
                            ):
                                await _emit(
                                    "step_update",
                                    {
                                        "step": "writing_skipped",
                                        "status": "warning",
                                        "label": "上流調査の一次資料が取得できなかったため、自動Word起案をスキップしました",
                                    },
                                )
                            else:
                                try:
                                    await _auto_chain_write(list(rec.messages))
                                except asyncio.CancelledError:
                                    raise
                                except Exception as w_exc:
                                    logger.exception("Auto-chained Word drafting failed")
                                    w_err = (
                                        f"Wordメモの自動起案に失敗しました ({type(w_exc).__name__}: {str(w_exc)[:180]})"
                                    )
                                    await _emit(
                                        "step_update",
                                        {
                                            "step": "writing_error",
                                            "status": "warning",
                                            "label": w_err,
                                        },
                                    )
                                    await _emit("error", {"message": w_err})
                        elif adk_citations:
                            await _emit("viewer_suggest", {"uri": adk_citations[0]["uri"]})
                        await _emit("done", {"ok": True})
                        return

                # ---- Direct Real-Data Research Flow ----
                await _emit(
                    "step_update",
                    {
                        "step": "query_plan",
                        "status": "running",
                        "label": "Step 1: シソーラス展開 & 法令ID解決...",
                    },
                )
                active_sort = req.sort if req.sort in ("relevance", "newest", "oldest") else "relevance"
                q_res = await _run_quick_search(
                    query=req.message,
                    sources=["law", "fsa_gl", "fsa_qa", "fsa_pc", "reg_news", "hanrei"],
                    limit=15,
                    offset=0,
                    sort=active_sort,
                    matter_id=req.matter_id,
                    session_id=session_id,
                )
                if session_id in deleted_sessions or job_state.get("cancelled"):
                    return
                syn_hits = q_res["synonyms_expanded"]
                law_refs = q_res["laws_resolved"]
                egov_errors: list[str] = q_res.get("egov_errors") or []
                plan_detail = []
                if syn_hits:
                    plan_detail.append(
                        "シソーラス展開: " + ", ".join(f"{h['matched_in_query']}→{h['canonical']}" for h in syn_hits)
                    )
                if law_refs:
                    plan_detail.append("法令解決: " + ", ".join(f"{r['title']}({r['law_id']})" for r in law_refs))
                await _emit(
                    "step_update",
                    {
                        "step": "query_plan",
                        "status": "done",
                        "label": "Step 1 完了" + (f"（{' / '.join(plan_detail)}）" if plan_detail else ""),
                    },
                )

                law_items = q_res["results"]["law"]
                fsa_gl_res = q_res["results"]["fsa_gl"]
                fsa_qa_res = q_res["results"]["fsa_qa"]
                fsa_res = q_res["results"]["fsa_pc"]
                reg_news_res = q_res["results"]["reg_news"]
                hanrei_res = q_res["results"]["hanrei"]
                fsa_gl_avail = bool(fsa_gl_res.get("available"))
                fsa_qa_avail = bool(fsa_qa_res.get("available"))
                fsa_avail = bool(fsa_res.get("available"))
                reg_news_avail = bool(reg_news_res.get("available"))
                hanrei_avail = bool(hanrei_res.get("available"))

                await _emit(
                    "step_update",
                    {
                        "step": "retrieve",
                        "status": "warning" if egov_errors else "done",
                        "label": (
                            f"Step 2 並列検索完了: 条文 {len(law_items)}"
                            + (f"（エラー{len(egov_errors)}）" if egov_errors else "")
                            + f" / 監督指針 {fsa_gl_res.get('total', 0) if fsa_gl_avail else '未接続'}"
                            + f" / 公式Q&A {fsa_qa_res.get('total', 0) if fsa_qa_avail else '未接続'}"
                            + f" / パブコメ {fsa_res.get('total', 0) if fsa_avail else '未接続'}"
                            + f" / 当局新着 {reg_news_res.get('total', 0) if reg_news_avail else '未接続'}"
                            + f" / 判例 {hanrei_res.get('total', 0) if hanrei_avail else '未接続'}"
                        ),
                    },
                )

                citations: list[dict[str, Any]] = []
                lines: list[str] = []
                lines.append(f"### 調査結果サマリ：`{req.message[:120]}`")
                if syn_hits:
                    lines.append(
                        "- **シソーラス自動展開**: "
                        + " / ".join(f"`{h['matched_in_query']}` → **{h['canonical']}**" for h in syn_hits)
                    )

                if law_items:
                    lines.append("\n#### 1. 関連法令（e-Gov 法令API v2）")
                    for it in law_items:
                        citations.append(
                            {
                                "uri": it["uri"],
                                "title": it["title"],
                                "source_type": "law",
                            }
                        )
                        up = f" ※未施行改正 {it['upcoming_count']}件あり" if it.get("upcoming_count") else ""
                        lines.append(f"- **{it['title']}**（施行日: {it.get('as_of') or '?'}{up}） `[{it['uri']}]`")
                elif egov_errors:
                    lines.append("\n#### 1. 関連法令（e-Gov 法令API v2）")
                for egov_err in egov_errors:
                    lines.append(f"- ※取得エラー: {egov_err}")

                fsa_gl_shown = (fsa_gl_res.get("items") or [])[:15]
                if not fsa_gl_avail:
                    lines.append(
                        f"\n#### 2. 監督指針・ガイドライン\n- データベース未接続（{fsa_gl_res.get('note', '未配置')}）"
                    )
                elif fsa_gl_shown:
                    lines.append(
                        f"\n#### 2. 監督指針・ガイドライン（全 {fsa_gl_res['total']} 件ヒット / 1〜{len(fsa_gl_shown)} 件表示）"
                    )
                    for idx, it in enumerate(fsa_gl_shown, 1):
                        citations.append(
                            {
                                "uri": it["uri"],
                                "title": it["title"],
                                "source_type": "fsa_gl",
                            }
                        )
                        lines.append(f"- **{idx}. {it['title']}** `[{it['uri']}]`\n  > {it['snippet'][:180]}…")

                fsa_qa_shown = (fsa_qa_res.get("items") or [])[:15]
                if not fsa_qa_avail:
                    lines.append(
                        f"\n#### 3. 金融庁公式Q&A / FAQ\n- データベース未接続（{fsa_qa_res.get('note', '未配置')}）"
                    )
                elif fsa_qa_shown:
                    lines.append(
                        f"\n#### 3. 金融庁公式Q&A / FAQ（全 {fsa_qa_res['total']} 件ヒット / 1〜{len(fsa_qa_shown)} 件表示）"
                    )
                    for idx, it in enumerate(fsa_qa_shown, 1):
                        citations.append(
                            {
                                "uri": it["uri"],
                                "title": it["title"],
                                "source_type": "fsa_qa",
                            }
                        )
                        lines.append(f"- **{idx}. {it['title']}** `[{it['uri']}]`\n  > {it['snippet'][:180]}…")

                fsa_items_shown = (fsa_res.get("items") or [])[:15]
                if not fsa_avail:
                    lines.append(
                        f"\n#### 4. 金融庁パブコメDB\n- データベース未接続（{fsa_res.get('note', 'unavailable')}）"
                    )
                elif fsa_items_shown:
                    lines.append(
                        f"\n#### 4. 金融庁パブコメ回答（全 {fsa_res['total']} 件ヒット / 1〜{len(fsa_items_shown)} 件表示）"
                    )
                    for idx, it in enumerate(fsa_items_shown, 1):
                        citations.append(
                            {
                                "uri": it["uri"],
                                "title": it["title"],
                                "source_type": "fsa_pc",
                            }
                        )
                        lines.append(
                            f"- **{idx}. [{it.get('outcome_tag', '')}] {it['title']}** `[{it['uri']}]`\n  > {it['snippet']}…"
                        )
                else:
                    lines.append(
                        f"\n#### 4. 金融庁パブコメ回答\n- 該当なし（範囲: {fsa_res.get('coverage_note', '不明')}）"
                    )

                reg_news_shown = (reg_news_res.get("items") or [])[:15]
                if reg_news_avail and reg_news_shown:
                    lines.append(
                        f"\n#### 5. 当局・SRO 新着公表資料（全 {reg_news_res['total']} 件ヒット / 1〜{len(reg_news_shown)} 件表示）"
                    )
                    for idx, it in enumerate(reg_news_shown, 1):
                        citations.append(
                            {
                                "uri": it["uri"],
                                "title": f"{it.get('site_name', '')} {it['title']}".strip(),
                                "source_type": "reg_news",
                            }
                        )
                        lines.append(
                            f"- **{idx}. [{it.get('site_name', '')} / {it.get('date', '')}] {it['title']}** `[{it['uri']}]`\n  > {it['snippet'][:180]}…"
                        )

                hanrei_items_shown = (hanrei_res.get("items") or [])[:15]
                if not hanrei_avail:
                    lines.append(f"\n#### 6. 判例DB\n- データベース未接続（{hanrei_res.get('note', '未配置')}）")
                elif hanrei_items_shown:
                    lines.append(
                        f"\n#### 6. 関連判例（全 {hanrei_res['total']} 件ヒット / 1〜{len(hanrei_items_shown)} 件表示）"
                    )
                    for idx, it in enumerate(hanrei_items_shown, 1):
                        citations.append(
                            {
                                "uri": it["uri"],
                                "title": it["title"],
                                "source_type": "hanrei",
                            }
                        )
                        lines.append(f"- **{idx}. {it['title']}** `[{it['uri']}]`\n  > {it['snippet']}…")

                # HIGH-6 & H-A: DB障害・未接続ソース・未検索を誠実に集計し、未接続があるのに no_hits/passed と誤認させない
                query_too_short = bool(q_res.get("query_too_short"))
                if query_too_short:
                    lines = [
                        f"### 未検索：`{req.message[:120]}`",
                        "- 検索語が記号のみまたは短すぎるため検索を実行しませんでした。具体的なキーワードや法令名を入力してください。",
                    ]

                source_errors: list[str] = list(egov_errors)
                unavailable_notes: list[str] = []
                for label_jp, bucket, avail in (
                    ("監督指針DB", fsa_gl_res, fsa_gl_avail),
                    ("金融庁公式Q&A DB", fsa_qa_res, fsa_qa_avail),
                    ("金融庁パブコメDB", fsa_res, fsa_avail),
                    ("判例DB", hanrei_res, hanrei_avail),
                ):
                    if bucket.get("error"):
                        source_errors.append(f"{label_jp}: {bucket.get('note') or bucket.get('error')}")
                    elif not avail:
                        unavailable_notes.append(f"{label_jp}: 未接続（{bucket.get('note') or '未配置'}）")

                any_local_avail = any(
                    (
                        fsa_gl_avail,
                        fsa_qa_avail,
                        fsa_avail,
                        reg_news_avail,
                        hanrei_avail,
                    )
                )
                if query_too_short:
                    direct_gate_status = "query_too_short"
                elif source_errors or (not any_local_avail and not citations):
                    direct_gate_status = "verification_unavailable"
                elif unavailable_notes:
                    direct_gate_status = "partial"
                elif citations:
                    direct_gate_status = "passed"
                else:
                    direct_gate_status = "no_hits"

                all_direct_warnings = source_errors + unavailable_notes
                step_gate_label = (
                    "検索語不足のため未検索"
                    if query_too_short
                    else (
                        f"一部ソース未接続・エラー（確認済URI {len(citations)}件）"
                        if all_direct_warnings
                        else f"引用チェック完了（実在URI {len(citations)}件）"
                    )
                )
                await _emit(
                    "step_update",
                    {
                        "step": "gate1",
                        "status": "warning" if (all_direct_warnings or query_too_short) else "done",
                        "label": step_gate_label,
                    },
                )

                assistant_msg = {
                    "role": "assistant",
                    "text": "\n".join(lines),
                    "at": _now_iso(),
                    "mode": "direct",
                    "citations": citations,
                    "gate_status": direct_gate_status,
                    "gate_errors": all_direct_warnings,
                    "direct_results": {
                        "query": req.message,
                        "query_too_short": query_too_short,
                        "sort": active_sort,
                        "synonyms_expanded": syn_hits,
                        "law": law_items,
                        "egov_errors": egov_errors,
                        "fsa_gl": fsa_gl_shown,
                        "fsa_qa": fsa_qa_shown,
                        "fsa_pc": fsa_items_shown,
                        "reg_news": reg_news_shown,
                        "hanrei": hanrei_items_shown,
                        "fsa_gl_available": fsa_gl_avail,
                        "fsa_gl_note": fsa_gl_res.get("note", ""),
                        "fsa_qa_available": fsa_qa_avail,
                        "fsa_qa_note": fsa_qa_res.get("note", ""),
                        "fsa_available": fsa_avail,
                        "fsa_note": fsa_res.get("note", ""),
                        "reg_news_available": reg_news_avail,
                        "reg_news_note": reg_news_res.get("note", ""),
                        "hanrei_available": hanrei_avail,
                        "hanrei_note": hanrei_res.get("note", ""),
                    },
                    "search_meta": {
                        "query": req.message,
                        "sort": active_sort,
                        "egov_errors": egov_errors,
                        "fsa_gl_available": fsa_gl_avail,
                        "fsa_gl_note": fsa_gl_res.get("note", ""),
                        "fsa_gl_total": fsa_gl_res.get("total", 0),
                        "fsa_gl_shown": len(fsa_gl_shown),
                        "fsa_qa_available": fsa_qa_avail,
                        "fsa_qa_note": fsa_qa_res.get("note", ""),
                        "fsa_qa_total": fsa_qa_res.get("total", 0),
                        "fsa_qa_shown": len(fsa_qa_shown),
                        "fsa_available": fsa_avail,
                        "fsa_note": fsa_res.get("note", ""),
                        "fsa_total": fsa_res.get("total", 0),
                        "fsa_shown": len(fsa_items_shown),
                        "reg_news_available": reg_news_avail,
                        "reg_news_note": reg_news_res.get("note", ""),
                        "reg_news_total": reg_news_res.get("total", 0),
                        "reg_news_shown": len(reg_news_shown),
                        "hanrei_available": hanrei_avail,
                        "hanrei_note": hanrei_res.get("note", ""),
                        "hanrei_total": hanrei_res.get("total", 0),
                        "hanrei_shown": len(hanrei_items_shown),
                        "law_count": len(law_items),
                        "fsa_gl_coverage": fsa_gl_res.get("coverage_note", ""),
                        "fsa_qa_coverage": fsa_qa_res.get("coverage_note", ""),
                        "fsa_coverage": fsa_res.get("coverage_note", ""),
                        "reg_news_coverage": reg_news_res.get("coverage_note", ""),
                        "hanrei_coverage": hanrei_res.get("coverage_note", ""),
                    },
                }
                if session_id not in deleted_sessions:
                    rec.messages.append(assistant_msg)
                    rec.updated_at = _now_iso()
                    await asyncio.to_thread(_persist_session, rec)
                await _emit("assistant_message", assistant_msg)
                if citations:
                    await _emit("viewer_suggest", {"uri": citations[0]["uri"]})
                await _emit("done", {"ok": True})
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                err_text = f"内部エラーが発生しました ({type(exc).__name__}): {str(exc)[:200]}"
                if session_id not in deleted_sessions:
                    err_msg = {
                        "role": "assistant",
                        "text": err_text,
                        "at": _now_iso(),
                        "mode": req.mode,
                        "citations": [],
                        "gate_status": "verification_unavailable",
                        "gate_errors": [err_text],
                    }
                    rec.messages.append(err_msg)
                    rec.updated_at = _now_iso()
                    try:
                        await asyncio.to_thread(_persist_session, rec)
                    except Exception as persist_exc:  # noqa: BLE001
                        print(
                            f"[bff] failed to persist error message for {session_id}: {persist_exc}",
                            file=sys.stderr,
                        )
                await _emit("error", {"detail": err_text})
                await _emit("done", {"ok": False})
            finally:
                job_state["running"] = False
                for sub_q in list(job_state["subscribers"]):
                    await sub_q.put(None)
                if session_jobs.get(session_id) is job_state:
                    session_jobs.pop(session_id, None)
                cur = asyncio.current_task()
                if cur is not None:
                    tasks = active_jobs.get(session_id)
                    if tasks is not None:
                        tasks.discard(cur)
                        if not tasks:
                            active_jobs.pop(session_id, None)

        # N-5: Background task runs independently of SSE client disconnect; cancelled ONLY on DELETE /api/sessions/{id}
        job_task = asyncio.create_task(_run_job())
        active_jobs.setdefault(session_id, set()).add(job_task)

        async def _event_gen() -> AsyncGenerator[dict[str, str], None]:
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield item
            finally:
                job_state["subscribers"].discard(queue)

        return EventSourceResponse(
            _event_gen(),
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    # ---- Static PWA Frontend ----
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/manifest.webmanifest")
    async def pwa_manifest() -> JSONResponse:
        return JSONResponse(
            {
                "name": "local-legal-ai Workbench",
                "short_name": "Legal AI",
                "start_url": "/",
                "display": "standalone",
                "background_color": "#0d1117",
                "theme_color": "#0d1117",
                "icons": [
                    {
                        "src": "/static/icon-brand.svg",
                        "sizes": "any",
                        "type": "image/svg+xml",
                        "purpose": "any",
                    }
                ],
                "description": "Local-first Legal AI Agent 3-Pane Workbench (Google ADK + MCP)",
            },
            media_type="application/manifest+json",
        )

    @app.get("/")
    async def index_page():
        index_html = STATIC_DIR / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=503, detail="UI static files not built")
        return FileResponse(index_html)

    return app


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazy `app` accessor so `import legal_ai.bff.main` has zero I/O side effects while `uvicorn legal_ai.bff.main:app` still works."""
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run local-legal-ai 3-Pane WebApp/PWA server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        cfg_check = load_config()
        if not cfg_check.server.api_token:
            print(
                f"[SECURITY WARNING] Binding to non-loopback host {args.host}:{args.port} without LEGAL_AI_API_TOKEN. "
                "Ensure access is restricted at the network layer (e.g. Tailscale ACL / firewall).",
                file=sys.stderr,
            )
    uvicorn.run(
        "legal_ai.bff.main:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
