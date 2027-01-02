"""Pydantic request/response models and shared pure helpers for the BFF layer."""

from __future__ import annotations

import datetime as dt
import logging
import re
from typing import Any
from urllib.parse import urlsplit

from fastapi import HTTPException
from pydantic import BaseModel, Field

from legal_ai.mcp_gateway.public_legal_service import PublicLegalService
from legal_ai.schemas.writing import DraftingBundle

logger = logging.getLogger(__name__)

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
    """内部向け再執筆指示（ツール名・ターン用語・内部ステータス名等）をユーザー向けの分かりやすい日本語へ整形する。"""
    s = (err or "").strip()
    if re.search(r"上流調査\s*#\d+\s*の検証状態が未確定", s):
        if "verification_unavailable" in s:
            return "上流の法務調査で一部ソースの接続・検証が完了していません（原文をご確認ください）。"
        return "上流の法務調査に一部未確認の箇所があります（該当箇所は原文をご確認ください）。"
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


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
