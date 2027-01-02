"""Autonomous Legal Research runner for the BFF AgentRegistry."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from legal_ai.bff.models import _humanize_gate_error, _now_iso
from legal_ai.harness.agents.orchestrator import AgentResult, SessionWorkspace
from legal_ai.harness.model_factory import probe_local_openai_model

if TYPE_CHECKING:
    from legal_ai.bff.agent_runners import RunnerContext


async def run_research_agent(
    ctx: RunnerContext,
    ws: SessionWorkspace,
    emit: Any,
) -> AgentResult:
    await emit(
        "step_update",
        {
            "step": "orchestrator",
            "status": "running",
            "label": "法務調査エージェントを起動中...",
        },
    )
    try:
        active_key = ctx.runtime_cfg.llm.model
        if ctx.runtime_cfg.llm.provider == "openai" and ctx.runtime_cfg.llm.model in ("auto", "openai/auto"):
            probed = await asyncio.to_thread(
                probe_local_openai_model,
                ctx.runtime_cfg.llm.api_base,
                1.5,
            )
            if not probed.get("online"):
                raise RuntimeError(f"ローカルLLM未起動 ({ctx.runtime_cfg.llm.api_base})")
            active_key = str(probed.get("model_id"))

        async with ctx.adk_init_lock:
            if ctx.adk_app_holder.get("model_key") != active_key or ctx.adk_app_holder["instance"] is None:
                from legal_ai.harness.app import LegalAiApp

                ctx.adk_app_holder["instance"] = LegalAiApp(ctx.runtime_cfg, service=ctx.svc)
                ctx.adk_app_holder["model_key"] = active_key
            adk_app = ctx.adk_app_holder["instance"]

        result: dict[str, Any] = {}
        thought_buf: list[str] = []
        text_buf: list[str] = []
        last_flush = asyncio.get_running_loop().time()

        async for ev in adk_app.ask_stream(
            ctx.req.message,
            session_id=ctx.session_id,
            prior_messages=ctx.prior_messages,
            allow_web_search=bool(ctx.req.web_search and ctx.runtime_cfg.web_search.enabled),
            domain_skill=ws.active_domain_skill,
        ):
            if ctx.session_id in ctx.store.deleted_sessions:
                return AgentResult(agent="research", status="blocked", skip_remaining=True)
            now_t = asyncio.get_running_loop().time()
            ev_type = ev["type"]
            if ev_type == "thought_delta":
                thought_buf.append(ev["delta"])
                if len("".join(thought_buf)) >= 12 or (now_t - last_flush) >= 0.08:
                    await emit("thought_delta", {"author": ev["author"], "delta": "".join(thought_buf)})
                    thought_buf.clear()
                    last_flush = now_t
            elif ev_type == "text_delta":
                if thought_buf:
                    await emit("thought_delta", {"author": ev["author"], "delta": "".join(thought_buf)})
                    thought_buf.clear()
                text_buf.append(ev["delta"])
                if len("".join(text_buf)) >= 8 or (now_t - last_flush) >= 0.06:
                    await emit("text_delta", {"author": ev["author"], "delta": "".join(text_buf)})
                    text_buf.clear()
                    last_flush = now_t
            elif ev_type == "step":
                if thought_buf:
                    await emit("thought_delta", {"author": ev["step"], "delta": "".join(thought_buf)})
                    thought_buf.clear()
                if text_buf:
                    await emit("text_delta", {"author": ev["step"], "delta": "".join(text_buf)})
                    text_buf.clear()
                await emit("step_update", {"step": ev["step"], "status": ev["status"], "label": ev["label"]})
            elif ev_type == "answer_reset":
                text_buf.clear()
                await emit("answer_reset", {})
            elif ev_type == "result":
                if thought_buf:
                    await emit("thought_delta", {"author": "agent", "delta": "".join(thought_buf)})
                    thought_buf.clear()
                if text_buf:
                    await emit("text_delta", {"author": "agent", "delta": "".join(text_buf)})
                    text_buf.clear()
                result = ev["data"]

        if ctx.session_id in ctx.store.deleted_sessions:
            return AgentResult(agent="research", status="blocked", skip_remaining=True)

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
        gate_errors = [_humanize_gate_error(str(e)) for e in (pkt.get("missing_or_uncertain") or []) if str(e).strip()]
        step_st = "warning" if gate_st in ("escalated_to_human", "verification_unavailable", "web_only") else "done"
        gate_label_map = {
            "passed": f"引用チェック完了（実在確認済 {len(citations)}件）",
            "clarification": "確認質問を出力",
            "no_hits": "該当資料なし（確認完了）",
            "web_only": f"Web参考情報のみ確認（一次資料なし・{len(citations)}件）",
            "verification_unavailable": "一部引用の照合通信エラー",
            "escalated_to_human": f"一部引用が未確認（要確認・確認済 {len(citations)}件）",
        }
        await emit(
            "step_update",
            {
                "step": "gate1",
                "status": step_st,
                "label": gate_label_map.get(gate_st, f"引用チェック: {gate_st}（確認済 {len(citations)}件）"),
            },
        )
        assistant_msg = {
            "role": "assistant",
            "agent": "researcher",
            "text": result.get("final_text") or "調査が完了しました。",
            "thought_text": result.get("thought_text") or "",
            "at": _now_iso(),
            "mode": "adk",
            "citations": citations,
            "gate_status": gate_st,
            "gate_errors": gate_errors,
            "research_packet": pkt,
        }
        if ctx.session_id not in ctx.store.deleted_sessions:
            if (
                ctx.prior_messages
                and any(str(m.get("gate_status") or "") == "chat" for m in ctx.prior_messages)
                and all(
                    (m.get("role") == "user") or (str(m.get("gate_status") or "") == "chat") for m in ctx.prior_messages
                )
                and ctx.rec.title == str(ctx.prior_messages[0].get("text") or "").strip()[:32]
            ):
                ctx.rec.title = ctx.req.message[:32]
            ctx.rec.messages.append(assistant_msg)
            ws.messages = list(ctx.rec.messages)
            ctx.rec.updated_at = _now_iso()
            await asyncio.to_thread(ctx.store.persist_session, ctx.rec)
        await emit("assistant_message", assistant_msg)

        has_primary = any(not str(c.get("uri") or "").startswith("web:") for c in citations)
        if gate_st == "clarification":
            return AgentResult(
                agent="research",
                status="needs_input",
                skip_remaining=True,
                message=assistant_msg,
                gate_status=gate_st,
                citations=citations,
            )
        if not has_primary and gate_st in (
            "escalated_to_human",
            "verification_unavailable",
            "no_hits",
            "web_only",
        ):
            return AgentResult(
                agent="research",
                status="blocked",
                skip_remaining=True,
                message=assistant_msg,
                gate_status=gate_st,
                citations=citations,
                note="no_primary_citations",
            )
        return AgentResult(
            agent="research",
            status="completed",
            message=assistant_msg,
            gate_status=gate_st,
            citations=citations,
        )
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        ctx.fallback_to_direct = True
        await emit(
            "step_update",
            {
                "step": "adk_fallback",
                "status": "warning",
                "label": f"ADK LLM接続不可のため高速実データ検索へ自動切替 ({type(e).__name__})",
            },
        )
        return AgentResult(
            agent="research",
            status="failed",
            skip_remaining=True,
            note=f"adk_unavailable:{type(e).__name__}",
        )
