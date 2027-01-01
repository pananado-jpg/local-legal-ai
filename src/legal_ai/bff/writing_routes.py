"""FastAPI routes for Legal Writing (DraftingBundle -> Word .docx generation & download)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import pathlib
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse

from legal_ai.bff.models import (
    SessionDraftRequest,
    StandaloneDraftRequest,
    _now_iso,
    _validate_draft_id,
    _validate_session_id,
)
from legal_ai.bff.session_store import SessionStore
from legal_ai.harness.agents.writing_pipeline import LegalWriterApp
from legal_ai.schemas.writing import DocMetaHints, DraftingBundle, MaterialItem

logger = logging.getLogger("legal_ai.bff")


def register_writing_routes(
    app: FastAPI,
    *,
    store: SessionStore,
    active_jobs: dict[str, set[asyncio.Task[Any]]],
    session_jobs: dict[str, dict[str, Any]],
    get_writer_app: Callable[[bool], Awaitable[tuple[LegalWriterApp, bool]]],
) -> None:
    """Register all /api/writing/*, /api/sessions/*/draft*, and /api/drafts/* endpoints."""
    sessions = store.sessions
    deleted_sessions = store.deleted_sessions
    draft_records = store.draft_records
    drafts_dir = store.drafts_dir

    @app.get("/api/writing/templates")
    async def list_writing_templates() -> dict[str, Any]:
        writer_app, _ = await get_writer_app(use_llm=False)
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
        writer_app, eff_llm = await get_writer_app(use_llm=req.use_llm)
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
        persisted = await asyncio.to_thread(store.persist_draft, draft_res.draft_id, session_id, res_dict)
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
        writer_app, eff_llm = await get_writer_app(use_llm=req.use_llm)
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
        persisted = await asyncio.to_thread(store.persist_draft, draft_res.draft_id, req.bundle.session_id, res_dict)
        if not persisted:
            raise HTTPException(status_code=409, detail="session_deleted")
        return res_dict

    @app.delete("/api/drafts/{draft_id}")
    async def delete_draft(draft_id: str) -> dict[str, Any]:
        """生成済みドラフト（単独起案・セッション紐付け問わず）をファイル＋SQLiteから完全削除する。"""
        _validate_draft_id(draft_id)
        try:
            deleted = await asyncio.to_thread(store.delete_draft, draft_id)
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
            writer_app, eff_llm = await get_writer_app(use_llm=req.use_llm)
            try:
                writer_app.registry.get(req.template_id)
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc.args[0])) from exc
        except Exception:
            if session_jobs.get(session_id) is job_state:
                session_jobs.pop(session_id, None)
            raise

        # R7-L5: Re-check cancel/delete after await get_writer_app (matches main.py:505)
        if job_state.get("cancelled") or session_id in deleted_sessions:
            job_state["running"] = False
            if session_jobs.get(session_id) is job_state:
                session_jobs.pop(session_id, None)
            raise HTTPException(status_code=409, detail="session_cancelled")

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
                persisted = await asyncio.to_thread(store.persist_draft, draft_res.draft_id, session_id, res_dict)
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
                    await asyncio.to_thread(store.persist_session, rec)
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
