"""FastAPI BFF serving the Antigravity-style 3-pane WebApp/PWA, ADK SSE stream, and real legal DB viewer APIs."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import pathlib
import re
import sqlite3
import uuid
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from legal_ai.config import RuntimeConfig, load_config
from legal_ai.harness.model_factory import probe_local_openai_model
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService

STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"


class QuickSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    sources: list[str] = Field(default_factory=lambda: ["fsa_pc", "law", "hanrei"])
    category: str | None = None
    outcome_tag: str | None = None
    date_from: str | None = None
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    sort: str = Field(default="relevance")  # relevance | newest | oldest


class ChatMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    mode: str = Field(
        default="direct"
    )  # "direct" (instant DB/e-Gov research) | "adk" (full ADK Orchestrator+ResearchPipeline)
    sort: str = Field(default="relevance")  # "relevance" | "newest" | "oldest"
    matter_id: str | None = None


class SessionRecord(BaseModel):
    session_id: str
    title: str
    matter_id: str | None = None
    created_at: str
    updated_at: str
    messages: list[dict[str, Any]] = Field(default_factory=list)


def _extract_law_candidates_from_query(query: str, service: PublicLegalService) -> list[dict[str, Any]]:
    """相談文の中から法令名・条番号候補（例: 金商法38条, 銀行法12条の2, 民法709条）を自動検出する。"""
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()
    # パターン1: 「〇〇法第X条のY」等
    pat = re.compile(
        r"([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]{2,20}?(?:法|府令|規則|令|憲法))(?:第?([0-9〇○一二三四五六七八九十百千]+(?:の[0-9〇○一二三四五六七八九十百千]+)*)条?(?:の([0-9〇○一二三四五六七八九十百千]+))?)?"
    )
    for m in pat.finditer(query):
        token = m.group(0)
        res = service.egov.resolve(token)
        if res.get("found"):
            key = (res["law_id"], res.get("article"))
            if key not in seen:
                seen.add(key)
                found.append(res)
    # パターン2: 単独略称（金商法・銀行法・個情法・犯収法 等）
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
    adk_app_holder: dict[str, Any] = {"instance": None}

    session_db_path = runtime_cfg.resolve_path(runtime_cfg.paths.session_db)
    session_db_path.parent.mkdir(parents=True, exist_ok=True)

    def _init_session_db() -> None:
        with sqlite3.connect(session_db_path) as con:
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
            for row in con.execute(
                "SELECT session_id, title, matter_id, created_at, updated_at, messages_json FROM ui_sessions"
            ).fetchall():
                try:
                    msgs = json.loads(row[5]) if row[5] else []
                except Exception:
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
        if not rec.messages:
            return
        with sqlite3.connect(session_db_path) as con:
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

    def _delete_persisted_session(session_id: str) -> None:
        with sqlite3.connect(session_db_path) as con:
            con.execute("DELETE FROM ui_sessions WHERE session_id = ?", (session_id,))

    _init_session_db()

    app = FastAPI(
        title="local-legal-ai 3-Pane Workbench",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _now_iso() -> str:
        return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")

    def _get_or_create_session(session_id: str, title: str = "新しい調査") -> SessionRecord:
        if session_id not in sessions:
            now = _now_iso()
            sessions[session_id] = SessionRecord(
                session_id=session_id,
                title=title[:40],
                created_at=now,
                updated_at=now,
                messages=[],
            )
        return sessions[session_id]

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        fsa_cov = await asyncio.to_thread(svc.fsa_pc.coverage)
        hanrei_cov = await asyncio.to_thread(svc.hanrei.coverage)
        llm_probe = (
            await asyncio.to_thread(probe_local_openai_model, runtime_cfg.llm.api_base, 0.8)
            if runtime_cfg.llm.provider == "openai" and runtime_cfg.llm.api_base
            else {"online": True, "model_id": runtime_cfg.llm.model, "models": [runtime_cfg.llm.model]}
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
                "fsa_pc": fsa_cov,
                "hanrei": hanrei_cov,
                "egov": {
                    "available": True,
                    "laws_master_count": len(svc.egov._by_id),
                    "allow_network": runtime_cfg.egov.allow_network,
                },
                "synonyms_groups": len(svc.synonyms.groups),
            },
        }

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
                }
                for s in ordered
            ]
        }

    @app.post("/api/sessions")
    async def create_session(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        sid = f"S-{uuid.uuid4().hex[:8]}"
        title = (payload or {}).get("title") or "新規法務調査"
        rec = _get_or_create_session(sid, title=title)
        rec.matter_id = (payload or {}).get("matter_id")
        return rec.model_dump()

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="session_not_found")
        return sessions[session_id].model_dump()

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        sessions.pop(session_id, None)
        await asyncio.to_thread(_delete_persisted_session, session_id)
        return {"deleted": True, "session_id": session_id}

    @app.post("/api/search/quick")
    async def quick_search(req: QuickSearchRequest) -> dict[str, Any]:
        """LLMを使わず 0.1秒で実DB（fsa_pc 34,753 Q&A + hanrei + e-Gov API v2）＋シソーラス展開を横断検索する。"""
        raw_q = req.query.strip()
        syn_res = svc.synonyms.expand_text(raw_q)
        law_refs = _extract_law_candidates_from_query(raw_q, svc)

        # クエリを空白区切りキーワードへ分解（助詞混じり長文でもシソーラス一致語を優先活用）
        tokens = [t for t in re.split(r"[\s　]+", raw_q) if len(t) >= 2]
        if len(tokens) == 1 and len(tokens[0]) > 14 and syn_res["hits"]:
            search_words = [h["matched_in_query"] for h in syn_res["hits"]][:3]
        else:
            search_words = tokens[:4]

        primary_law_id = law_refs[0]["law_id"] if law_refs else None
        primary_article = law_refs[0].get("article") if law_refs else None

        async def _fsa() -> dict[str, Any]:
            if "fsa_pc" not in req.sources:
                return {"available": False, "total": 0, "items": []}
            # 法令名のみのクエリ（例: "銀行法12条の2"）は law_id フィルタを優先
            use_kw = search_words if not (law_refs and len(tokens) <= 1) else None
            r = await asyncio.to_thread(
                svc.fsa_pc.search,
                keywords=use_kw,
                law_id=primary_law_id if not use_kw else None,
                article=primary_article if not use_kw else None,
                category=req.category,
                outcome_tag=req.outcome_tag,
                date_from=req.date_from,
                limit=req.limit,
                offset=req.offset,
                sort=req.sort,
            )
            if r.get("available") and r.get("total", 0) == 0 and primary_law_id:
                r = await asyncio.to_thread(
                    svc.fsa_pc.search,
                    law_id=primary_law_id,
                    article=primary_article,
                    category=req.category,
                    outcome_tag=req.outcome_tag,
                    date_from=req.date_from,
                    limit=req.limit,
                    offset=req.offset,
                    sort=req.sort,
                )
            svc.log_search("ui_direct", "pub:fsa_pc", raw_q, r.get("total", 0))
            return r

        async def _hanrei() -> dict[str, Any]:
            if "hanrei" not in req.sources:
                return {"available": False, "total": 0, "items": []}
            use_kw = search_words if not (law_refs and len(tokens) <= 1) else None
            r = await asyncio.to_thread(
                svc.hanrei.search,
                keywords=use_kw,
                law_id=primary_law_id if not use_kw else None,
                article=primary_article if not use_kw else None,
                date_from=req.date_from,
                limit=req.limit,
                offset=req.offset,
                sort=req.sort,
            )
            svc.log_search("ui_direct", "pub:hanrei", raw_q, r.get("total", 0))
            return r

        async def _laws() -> list[dict[str, Any]]:
            if "law" not in req.sources or not law_refs:
                return []
            out: list[dict[str, Any]] = []
            for lr in law_refs[:3]:
                res = await asyncio.to_thread(
                    svc.egov.get_article,
                    law_id=lr["law_id"],
                    article=lr.get("article"),
                    paragraph=lr.get("paragraph"),
                    include_unenforced=True,
                )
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
            return out

        fsa_res, hanrei_res, law_items = await asyncio.gather(_fsa(), _hanrei(), _laws())
        return {
            "query": raw_q,
            "synonyms_expanded": syn_res["hits"],
            "laws_resolved": law_refs,
            "results": {
                "law": law_items,
                "fsa_pc": fsa_res,
                "hanrei": hanrei_res,
            },
        }

    @app.get("/api/viewer/resolve")
    async def viewer_resolve(
        uri: str = Query(..., description="Unified URI: fsa_pc:P...#Q... / law:...#... / hanrei:H...#..."),
        context_window: int = Query(default=2, ge=0, le=5),
    ) -> dict[str, Any]:
        """右ペイン証拠ビューワー用：統一URIから本物のDB・e-Gov原文と関連メタデータを返す。"""
        data = await asyncio.to_thread(svc.get_text, uri, context_window)
        if not data.get("found"):
            raise HTTPException(status_code=404, detail=data.get("error", "uri_not_found"))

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
        """AG-UI 互換 SSE ストリーム：Direct 実データ調査 または Google ADK パイプライン実行をリアルタイム配信。"""
        rec = _get_or_create_session(session_id, title=req.message[:30])
        if not rec.messages:
            rec.title = req.message[:32]
        if req.matter_id:
            rec.matter_id = req.matter_id

        user_msg = {"role": "user", "text": req.message, "at": _now_iso(), "mode": req.mode}
        rec.messages.append(user_msg)
        rec.updated_at = _now_iso()
        await asyncio.to_thread(_persist_session, rec)

        async def _event_gen() -> AsyncGenerator[dict[str, str], None]:
            def _pack(event: str, payload: dict[str, Any]) -> dict[str, str]:
                return {"event": event, "data": json.dumps(payload, ensure_ascii=False)}

            if req.mode == "adk":
                yield _pack(
                    "step_update",
                    {"step": "orchestrator", "status": "running", "label": "⑤司令塔 (Google ADK) 起動中..."},
                )
                try:
                    active_key = runtime_cfg.llm.model
                    if runtime_cfg.llm.provider == "openai" and runtime_cfg.llm.model in ("auto", "openai/auto"):
                        probed = await asyncio.to_thread(probe_local_openai_model, runtime_cfg.llm.api_base, 1.5)
                        if not probed.get("online"):
                            raise RuntimeError(f"ローカルLLM未起動 ({runtime_cfg.llm.api_base})")
                        active_key = str(probed.get("model_id"))
                    if adk_app_holder.get("model_key") != active_key or adk_app_holder["instance"] is None:
                        from legal_ai.harness.app import LegalAiApp

                        adk_app_holder["instance"] = LegalAiApp(runtime_cfg)
                        adk_app_holder["model_key"] = active_key
                    adk_app = adk_app_holder["instance"]
                    result: dict[str, Any] = {}
                    thought_buf: list[str] = []
                    text_buf: list[str] = []
                    last_flush = asyncio.get_running_loop().time()

                    async for ev in adk_app.ask_stream(req.message, session_id=session_id):
                        now_t = asyncio.get_running_loop().time()
                        ev_type = ev["type"]
                        if ev_type == "thought_delta":
                            thought_buf.append(ev["delta"])
                            if len("".join(thought_buf)) >= 12 or (now_t - last_flush) >= 0.08:
                                yield _pack("thought_delta", {"author": ev["author"], "delta": "".join(thought_buf)})
                                thought_buf.clear()
                                last_flush = now_t
                        elif ev_type == "text_delta":
                            if thought_buf:
                                yield _pack("thought_delta", {"author": ev["author"], "delta": "".join(thought_buf)})
                                thought_buf.clear()
                            text_buf.append(ev["delta"])
                            if len("".join(text_buf)) >= 8 or (now_t - last_flush) >= 0.06:
                                yield _pack("text_delta", {"author": ev["author"], "delta": "".join(text_buf)})
                                text_buf.clear()
                                last_flush = now_t
                        elif ev_type == "step":
                            if thought_buf:
                                yield _pack("thought_delta", {"author": ev["step"], "delta": "".join(thought_buf)})
                                thought_buf.clear()
                            if text_buf:
                                yield _pack("text_delta", {"author": ev["step"], "delta": "".join(text_buf)})
                                text_buf.clear()
                            yield _pack(
                                "step_update",
                                {"step": ev["step"], "status": ev["status"], "label": ev["label"]},
                            )
                        elif ev_type == "result":
                            if thought_buf:
                                yield _pack("thought_delta", {"author": "agent", "delta": "".join(thought_buf)})
                                thought_buf.clear()
                            if text_buf:
                                yield _pack("text_delta", {"author": "agent", "delta": "".join(text_buf)})
                                text_buf.clear()
                            result = ev["data"]
                    pkt = result.get("research_packet") or {}
                    citations = [
                        {"uri": a["uri"], "title": a.get("title", a["uri"]), "source_type": a.get("source_type", "law")}
                        for a in (pkt.get("authorities") or [])
                    ]
                    gate_st = result.get("gate_status") or "unknown"
                    yield _pack(
                        "step_update",
                        {
                            "step": "gate1",
                            "status": "done",
                            "label": f"関所1: {gate_st}（検証済み引用 {len(citations)}件）",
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
                        "research_packet": pkt,
                    }
                    rec.messages.append(assistant_msg)
                    rec.updated_at = _now_iso()
                    await asyncio.to_thread(_persist_session, rec)
                    yield _pack("assistant_message", assistant_msg)
                    if citations:
                        yield _pack("viewer_suggest", {"uri": citations[0]["uri"]})
                    yield _pack("done", {"ok": True})
                    return
                except Exception as e:
                    yield _pack(
                        "step_update",
                        {
                            "step": "adk_fallback",
                            "status": "warning",
                            "label": f"ADK LLM接続不可のためダイレクト実データ検索へ自動切替 ({type(e).__name__})",
                        },
                    )

            # ---- Direct Real-Data Research Flow (0.1s, Zero-Hallucination, Real DBs + e-Gov API v2) ----
            yield _pack(
                "step_update",
                {"step": "query_plan", "status": "running", "label": "Step 1: 法務シソーラス展開 & 法令ID解決..."},
            )
            active_sort = req.sort if req.sort in ("relevance", "newest", "oldest") else "relevance"
            q_res = await quick_search(QuickSearchRequest(query=req.message, limit=20, offset=0, sort=active_sort))
            syn_hits = q_res["synonyms_expanded"]
            law_refs = q_res["laws_resolved"]
            plan_detail = []
            if syn_hits:
                plan_detail.append(
                    "シソーラス展開: " + ", ".join(f"{h['matched_in_query']}→{h['canonical']}" for h in syn_hits)
                )
            if law_refs:
                plan_detail.append("法令解決: " + ", ".join(f"{r['title']}({r['law_id']})" for r in law_refs))
            yield _pack(
                "step_update",
                {
                    "step": "query_plan",
                    "status": "done",
                    "label": "Step 1 完了" + (f"（{' / '.join(plan_detail)}）" if plan_detail else ""),
                },
            )

            law_items = q_res["results"]["law"]
            fsa_res = q_res["results"]["fsa_pc"]
            hanrei_res = q_res["results"]["hanrei"]
            yield _pack(
                "step_update",
                {
                    "step": "retrieve",
                    "status": "done",
                    "label": (
                        f"Step 2 並列検索完了: e-Gov条文 {len(law_items)}件 / "
                        f"金融庁パブコメ {fsa_res.get('total', 0)}件（上位{len(fsa_res.get('items', []))}件表示） / "
                        f"判例 {hanrei_res.get('total', 0)}件"
                    ),
                },
            )

            # 関所1の決定論的実在検証（上位候補すべてが実DBから直接引かれた検証済みURI）
            citations: list[dict[str, Any]] = []
            lines: list[str] = []
            lines.append(f"### 調査結果サマリ：`{req.message}`")
            if syn_hits:
                lines.append(
                    "- **シソーラス自動展開**: "
                    + " / ".join(f"`{h['matched_in_query']}` → **{h['canonical']}**" for h in syn_hits)
                )

            if law_items:
                lines.append("\n#### 1. 関連法令（e-Gov 法令API v2）")
                for it in law_items:
                    citations.append({"uri": it["uri"], "title": it["title"], "source_type": "law"})
                    up = f" ※未施行改正 {it['upcoming_count']}件あり" if it.get("upcoming_count") else ""
                    lines.append(f"- **{it['title']}**（施行日: {it.get('as_of') or '?'}{up}） `[{it['uri']}]`")

            fsa_items_shown = (fsa_res.get("items") or [])[:20]
            if fsa_items_shown:
                lines.append(
                    f"\n#### 2. 金融庁パブコメ回答（全 {fsa_res['total']} 件ヒット / 1〜{len(fsa_items_shown)} 件表示）"
                )
                for idx, it in enumerate(fsa_items_shown, 1):
                    citations.append({"uri": it["uri"], "title": it["title"], "source_type": "fsa_pc"})
                    lines.append(
                        f"- **{idx}. [{it.get('outcome_tag', '')}] {it['title']}** `[{it['uri']}]`\n  > {it['snippet']}…"
                    )
            else:
                lines.append(
                    f"\n#### 2. 金融庁パブコメ回答\n- 該当なし（範囲: {fsa_res.get('coverage_note', '不明')}）"
                )

            hanrei_items_shown = (hanrei_res.get("items") or [])[:15]
            if hanrei_items_shown:
                lines.append(
                    f"\n#### 3. 関連判例（全 {hanrei_res['total']} 件ヒット / 1〜{len(hanrei_items_shown)} 件表示）"
                )
                for idx, it in enumerate(hanrei_items_shown, 1):
                    citations.append({"uri": it["uri"], "title": it["title"], "source_type": "hanrei"})
                    lines.append(f"- **{idx}. {it['title']}** `[{it['uri']}]`\n  > {it['snippet']}…")
            elif not hanrei_res.get("available"):
                lines.append(
                    "\n#### 3. 判例DB\n- 未配置（ローカル高速ディスクに `hanrei.sqlite` ミラー配置で自動有効化）"
                )

            yield _pack(
                "step_update",
                {
                    "step": "gate1",
                    "status": "done",
                    "label": f"関所1 検証済: 引用URI {len(citations)}件（クリックで右ペインに本物の原文を表示）",
                },
            )

            assistant_msg = {
                "role": "assistant",
                "text": "\n".join(lines),
                "at": _now_iso(),
                "mode": "direct",
                "citations": citations,
                "gate_status": "passed",
                "direct_results": {
                    "query": req.message,
                    "sort": active_sort,
                    "synonyms_expanded": syn_hits,
                    "law": law_items,
                    "fsa_pc": fsa_items_shown,
                    "hanrei": hanrei_items_shown,
                },
                "search_meta": {
                    "query": req.message,
                    "sort": active_sort,
                    "fsa_total": fsa_res.get("total", 0),
                    "fsa_shown": len(fsa_items_shown),
                    "hanrei_total": hanrei_res.get("total", 0),
                    "hanrei_shown": len(hanrei_items_shown),
                    "law_count": len(law_items),
                    "fsa_coverage": fsa_res.get("coverage_note", ""),
                    "hanrei_coverage": hanrei_res.get("coverage_note", ""),
                },
            }
            rec.messages.append(assistant_msg)
            rec.updated_at = _now_iso()
            await asyncio.to_thread(_persist_session, rec)
            yield _pack("assistant_message", assistant_msg)
            if citations:
                yield _pack("viewer_suggest", {"uri": citations[0]["uri"]})
            yield _pack("done", {"ok": True})

        return EventSourceResponse(_event_gen())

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


app = create_app()


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run local-legal-ai 3-Pane WebApp/PWA server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()
    uvicorn.run("legal_ai.bff.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
