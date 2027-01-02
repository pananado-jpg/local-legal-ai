"""Conversational responder runner for the BFF AgentRegistry."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from legal_ai.bff.models import _now_iso
from legal_ai.harness.agents.orchestrator import (
    AgentResult,
    SessionWorkspace,
    _stream_local_chat_sync,
    chat_reply_needs_research_escalation,
)

if TYPE_CHECKING:
    from legal_ai.bff.agent_runners import RunnerContext

logger = logging.getLogger("legal_ai.bff")


async def run_chat_agent(
    ctx: RunnerContext,
    ws: SessionWorkspace,
    emit: Any,
) -> AgentResult:
    await emit(
        "step_update",
        {
            "step": "chat_responder",
            "status": "running",
            "label": "応答を作成中...",
        },
    )
    try:
        reply_text, reasoning = await asyncio.to_thread(_stream_local_chat_sync, ctx.runtime_cfg, ws)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Conversational chat fallback to research: %s", exc)
        return AgentResult(
            agent="chat",
            status="retry_step",
            replace_step=["research"],
            note="chat_llm_error",
        )
    if ctx.is_cancelled():
        return AgentResult(agent="chat", status="blocked", skip_remaining=True)

    # Single thin safety net: if chat accidentally cited statutes/cases from memory, escalate to verified research
    if chat_reply_needs_research_escalation(reply_text):
        await emit("answer_reset", {})
        await emit(
            "step_update",
            {
                "step": "chat_escalate",
                "status": "done",
                "label": "法令・判例確認のため法務調査エージェントへ切替",
            },
        )
        return AgentResult(
            agent="chat",
            status="retry_step",
            replace_step=["research"],
            note="escalated_statute_mention",
        )

    await emit("text_delta", {"author": "chat", "delta": reply_text})
    await emit(
        "step_update",
        {
            "step": "chat_responder",
            "status": "done",
            "label": "対話応答完了",
        },
    )
    chat_msg = {
        "role": "assistant",
        "agent": "chat",
        "text": reply_text,
        "thought_text": reasoning,
        "at": _now_iso(),
        "mode": "adk",
        "citations": [],
        "gate_status": "chat",
        "gate_errors": [],
    }
    if ctx.session_id not in ctx.store.deleted_sessions:
        ctx.rec.messages.append(chat_msg)
        ws.messages = list(ctx.rec.messages)
        ctx.rec.updated_at = _now_iso()
        await asyncio.to_thread(ctx.store.persist_session, ctx.rec)
    await emit("assistant_message", chat_msg)
    return AgentResult(
        agent="chat",
        status="completed",
        message=chat_msg,
        gate_status="chat",
    )
