"""Legal Writing (DraftingBundle -> Word .docx) runner for the BFF AgentRegistry."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import pathlib
from typing import TYPE_CHECKING, Any

from legal_ai.bff.models import _now_iso
from legal_ai.harness.agents.orchestrator import AgentResult, SessionWorkspace
from legal_ai.schemas.writing import DocMetaHints, DraftingBundle

if TYPE_CHECKING:
    from legal_ai.bff.agent_runners import RunnerContext

logger = logging.getLogger("legal_ai.bff")


async def _execute_chained_write(
    ctx: RunnerContext,
    source_messages: list[dict[str, Any]],
    emit: Any,
) -> AgentResult:
    writer_app, eff_llm = await ctx.get_writer_app(True)
    # R8-L3: Let DraftingBundle derive title from the substantive query instead of a greeting session title
    chat_user_prefix = (
        str(source_messages[0].get("text") or "").strip()[:32]
        if (
            len(source_messages) >= 2
            and source_messages[0].get("role") == "user"
            and str(source_messages[1].get("gate_status") or "") == "chat"
        )
        else None
    )
    explicit_title = None if (chat_user_prefix and ctx.rec.title == chat_user_prefix) else ctx.rec.title
    bundle = DraftingBundle.from_session_messages(
        source_messages,
        instruction=ctx.req.message,
        template_hint="legal_memo",
        doc_meta=DocMetaHints(title=explicit_title),
        session_id=ctx.session_id,
        matter_id=ctx.rec.matter_id,
    )

    async def _w_step(st_id: str, st_state: str, st_lbl: str) -> None:
        await emit("step_update", {"step": st_id, "status": st_state, "label": st_lbl})

    async def _w_thought(author: str, delta: str) -> None:
        await emit("thought_delta", {"author": author, "delta": delta})

    draft_res, used_llm = await writer_app.draft_with_fallback(
        bundle,
        use_llm=eff_llm,
        on_step=_w_step,
        on_thought=_w_thought,
    )

    if ctx.is_cancelled():
        if draft_res.docx_path:
            with contextlib.suppress(OSError):
                pathlib.Path(draft_res.docx_path).unlink(missing_ok=True)
        return AgentResult(agent="write", status="blocked", skip_remaining=True)

    res_dict = draft_res.model_dump()
    has_file = bool(res_dict.pop("docx_path", None))
    res_dict["download_url"] = f"/api/drafts/{draft_res.draft_id}/download" if has_file else None
    res_dict["used_llm"] = used_llm
    persisted = await asyncio.to_thread(ctx.store.persist_draft, draft_res.draft_id, ctx.session_id, res_dict)
    if not persisted:
        return AgentResult(agent="write", status="blocked", skip_remaining=True)

    draft_msg = {
        "role": "assistant",
        "agent": "writer",
        "mode": "writing",
        "text": f"Legal Memorandum（**{res_dict.get('docx_filename') or 'legal_memo.docx'}**・脚注 {len(res_dict.get('footnotes') or [])}件）を作成しました。",
        "at": _now_iso(),
        "citations": [],
        "gate_status": res_dict.get("gate_status", "passed"),
        "gate_errors": res_dict.get("gate_errors") or [],
        "draft": res_dict,
    }
    if ctx.session_id not in ctx.store.deleted_sessions:
        ctx.rec.messages.append(draft_msg)
        ctx.rec.updated_at = _now_iso()
        await asyncio.to_thread(ctx.store.persist_session, ctx.rec)
    await emit("assistant_message", draft_msg)
    await emit("draft_ready", res_dict)
    return AgentResult(
        agent="write",
        status="completed",
        message=draft_msg,
        draft=res_dict,
        gate_status=str(res_dict.get("gate_status") or "passed"),
    )


async def run_write_agent(
    ctx: RunnerContext,
    ws: SessionWorkspace,
    emit: Any,
) -> AgentResult:
    if ctx.session_id in ctx.store.deleted_sessions:
        return AgentResult(agent="write", status="blocked", skip_remaining=True)
    try:
        res = await _execute_chained_write(ctx, list(ctx.rec.messages), emit)
        ws.messages = list(ctx.rec.messages)
        return res
    except asyncio.CancelledError:
        raise
    except Exception as w_exc:
        logger.exception("Auto-chained Word drafting failed")
        w_err = f"Wordメモの自動起案に失敗しました ({type(w_exc).__name__}: {str(w_exc)[:180]})"
        await emit("step_update", {"step": "writing_error", "status": "warning", "label": w_err})
        err_msg = {
            "role": "assistant",
            "agent": "writer",
            "text": w_err,
            "at": _now_iso(),
            "mode": "writing",
            "citations": [],
            "gate_status": "escalated_to_human",
            "gate_errors": [w_err],
        }
        if ctx.session_id not in ctx.store.deleted_sessions:
            ctx.rec.messages.append(err_msg)
            ws.messages = list(ctx.rec.messages)
            ctx.rec.updated_at = _now_iso()
            await asyncio.to_thread(ctx.store.persist_session, ctx.rec)
        await emit("assistant_message", err_msg)
        await emit("error", {"detail": w_err})
        return AgentResult(agent="write", status="failed", skip_remaining=True, note=w_err)
