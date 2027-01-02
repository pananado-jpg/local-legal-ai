"""FastAPI BFF & 3-Pane Responsive Legal Workbench UI (SSE streaming + Real DB Viewer + Unified API).

Modular layout:
  - `legal_ai.bff.models`: Pydantic schemas & request/origin validators
  - `legal_ai.bff.session_store`: SQLite session/draft persistence & orphan cleanup
  - `legal_ai.bff.direct_search`: 0.1s non-LLM cross-DB search
  - `legal_ai.bff.writing_routes`: Word (.docx) drafting & download routes
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import pathlib
import sys
import uuid
from collections.abc import AsyncGenerator
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from legal_ai import __version__ as _PKG_VERSION
from legal_ai.bff.agent_runners import RunnerContext, build_default_registry
from legal_ai.bff.direct_search import run_quick_search
from legal_ai.bff.models import (
    _CSP_HEADER,
    _MUTATING_METHODS,
    DRAFT_ID_RE,
    SESSION_ID_RE,
    ChatMessageRequest,
    QuickSearchRequest,
    SessionDraftRequest,
    SessionRecord,
    StandaloneDraftRequest,
    _detect_writing_intent,
    _extract_host_only,
    _extract_law_candidates_from_query,
    _humanize_gate_error,
    _is_same_origin,
    _now_iso,
    _validate_draft_id,
    _validate_session_id,
)
from legal_ai.bff.session_store import SessionStore
from legal_ai.bff.writing_routes import register_writing_routes
from legal_ai.config import RuntimeConfig, load_config
from legal_ai.harness.agents.orchestrator import (
    LegalOrchestrator,
    SessionWorkspace,
)
from legal_ai.harness.agents.writing_pipeline import LegalWriterApp
from legal_ai.harness.model_factory import probe_local_openai_model
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService

STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"
logger = logging.getLogger("legal_ai.bff")

__all__ = [
    "DRAFT_ID_RE",
    "SESSION_ID_RE",
    "STATIC_DIR",
    "ChatMessageRequest",
    "QuickSearchRequest",
    "SessionDraftRequest",
    "SessionRecord",
    "StandaloneDraftRequest",
    "_detect_writing_intent",
    "_extract_host_only",
    "_extract_law_candidates_from_query",
    "_humanize_gate_error",
    "_is_same_origin",
    "_validate_draft_id",
    "_validate_session_id",
    "create_app",
    "main",
]


def create_app(cfg: RuntimeConfig | None = None, service: PublicLegalService | None = None) -> FastAPI:
    runtime_cfg = cfg or load_config()
    svc = service or PublicLegalService(runtime_cfg)
    store = SessionStore(
        session_db_path=runtime_cfg.resolve_path(runtime_cfg.paths.session_db),
        drafts_dir=runtime_cfg.resolve_path(runtime_cfg.paths.drafts_dir),
        svc=svc,
    )
    sessions = store.sessions
    deleted_sessions = store.deleted_sessions
    session_io_lock = store.lock
    active_jobs: dict[str, set[asyncio.Task[Any]]] = {}
    session_jobs: dict[str, dict[str, Any]] = {}
    adk_app_holder: dict[str, Any] = {"instance": None, "model_key": None}
    writer_app_holder: dict[str, Any] = {"instance": None, "model_key": None}
    adk_init_lock = asyncio.Lock()

    allowed_hosts = {h.strip().lower() for h in runtime_cfg.server.allowed_hosts if h.strip()}
    api_token = runtime_cfg.server.api_token

    app = FastAPI(
        title="local-legal-ai 3-Pane Workbench",
        version=_PKG_VERSION,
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
            if not supplied or not hmac.compare_digest(supplied.encode("utf-8"), api_token.encode("utf-8")):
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
        if not supplied or not hmac.compare_digest(supplied.encode("utf-8"), api_token.encode("utf-8")):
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
        await asyncio.to_thread(store.delete_session, session_id)
        adk_app = adk_app_holder.get("instance")
        if adk_app is not None:
            await adk_app.delete_session(session_id)
        return {"deleted": True, "session_id": session_id}

    @app.post("/api/search/quick")
    async def quick_search(req: QuickSearchRequest) -> dict[str, Any]:
        sid = _validate_session_id(req.session_id) if req.session_id else None
        return await run_quick_search(
            svc,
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

    register_writing_routes(
        app,
        store=store,
        active_jobs=active_jobs,
        session_jobs=session_jobs,
        get_writer_app=_get_writer_app,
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
            await asyncio.to_thread(store.persist_session, rec)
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
            elif event == "assistant_message":
                # R7-L6: Clear live streaming buffers and steps once a finalized message is committed (avoids stale replay on reconnect during chained write)
                job_state["answer_text"] = ""
                job_state["thought_text"] = ""
                job_state["steps"].clear()
            packed = _pack(event, payload)
            for sub_q in list(job_state["subscribers"]):
                await sub_q.put(packed)

        async def _run_job() -> None:
            try:
                if req.mode == "adk":
                    runner_ctx = RunnerContext(
                        runtime_cfg=runtime_cfg,
                        svc=svc,
                        store=store,
                        rec=rec,
                        prior_messages=prior_messages,
                        req=req,
                        session_id=session_id,
                        job_state=job_state,
                        adk_init_lock=adk_init_lock,
                        adk_app_holder=adk_app_holder,
                        get_writer_app=_get_writer_app,
                    )
                    registry = build_default_registry(runner_ctx)
                    ws = SessionWorkspace(
                        session_id=session_id,
                        user_message=req.message,
                        messages=list(prior_messages),
                        matter_id=rec.matter_id,
                        allow_web_search=bool(req.web_search and runtime_cfg.web_search.enabled),
                        documents=list(req.documents or []),
                    )
                    orchestrator = LegalOrchestrator(runtime_cfg, registry)
                    plan = await orchestrator.plan(ws)
                    step_results = await orchestrator.run_turn(ws, _emit, plan_override=plan)

                    if not runner_ctx.fallback_to_direct:
                        # Notify if downstream `write` was intentionally skipped because research found no primary sources
                        if (
                            "write" in plan.steps
                            and step_results
                            and step_results[-1].agent == "research"
                            and step_results[-1].note == "no_primary_citations"
                        ):
                            await _emit(
                                "step_update",
                                {
                                    "step": "writing_skipped",
                                    "status": "warning",
                                    "label": "上流調査の一次資料が取得できなかったため、自動Word起案をスキップしました",
                                },
                            )
                        # Suggest first citation in right viewer when research ran without write
                        elif step_results and step_results[-1].agent == "research" and step_results[-1].citations:
                            await _emit(
                                "viewer_suggest",
                                {"uri": step_results[-1].citations[0]["uri"]},
                            )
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
                q_res = await run_quick_search(
                    svc,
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
                    await asyncio.to_thread(store.persist_session, rec)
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
                        await asyncio.to_thread(store.persist_session, rec)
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
