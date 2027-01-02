"""ADK Runner entrypoint & CLI for legal-ai-runtime."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents.run_config import RunConfig, StreamingMode, ToolThreadPoolConfig
from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from legal_ai.config import RuntimeConfig, load_config
from legal_ai.harness.agents.orchestrator import build_orchestrator
from legal_ai.harness.agents.research_pipeline import build_fast_research_workflow
from legal_ai.harness.skill_loader import SkillLoader
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService

TOOL_DISPLAY_NAMES: dict[str, str] = {
    "pub_expand_synonyms": "シソーラス展開",
    "pub_fsa_gl_search": "監督指針・GL検索",
    "pub_fsa_qa_search": "金融庁公式Q&A検索",
    "pub_reg_news_search": "当局・SRO新着DB検索",
    "pub_fsa_search": "金融庁パブコメ検索",
    "pub_hanrei_search": "判例DB検索",
    "pub_hanrei_citations": "判例引用グラフ照会",
    "pub_law_resolve": "法令ID解決",
    "pub_law_get_article": "e-Gov条文取得",
    "pub_law_history": "e-Gov改正履歴取得",
    "pub_law_diff": "e-Gov新旧対照",
    "web_legal_search": "Web検索（抽象化済）",
    "web_fetch_page": "Web記事本文取得",
    "pub_get_text": "一次資料・原文精読",
    "pub_coverage_status": "DB収録範囲確認",
}


def _summarize_tool_response(name: str, resp: Any) -> str:
    label = TOOL_DISPLAY_NAMES.get(name, name)
    if not isinstance(resp, dict):
        return f"{label} 完了"
    if resp.get("blocked"):
        return f"{label}: 上限到達"
    if "total" in resp:
        items_n = len(resp.get("items") or [])
        return f"{label}: {resp.get('total')}件ヒット（上位{items_n}件取得）"
    if name == "web_legal_search":
        if resp.get("disabled"):
            return f"{label}: OFF"
        sq = str(resp.get("screened_query") or "")[:36]
        shown = len(resp.get("items") or [])
        return f"{label}: 「{sq}」→ {shown}件取得"
    if resp.get("source_type") == "law_history" and resp.get("found"):
        return f"{label}: {resp.get('law_title', '')}（全{resp.get('total_revisions', 0)}版・未施行{resp.get('upcoming_count', 0)}件）"
    if resp.get("source_type") == "law_diff" and resp.get("found"):
        art_label = resp.get("title") or resp.get("article") or ""
        state = "差分あり" if resp.get("changed") else "変更なし"
        return f"{label}: {resp.get('law_title', '')} {art_label}（{state}）"
    if resp.get("found") and resp.get("uri"):
        title = str(resp.get("title") or resp.get("uri"))[:36]
        return f"{label}: {title}"
    if "hits" in resp and isinstance(resp["hits"], list):
        return f"{label}: {len(resp['hits'])}語展開"
    return f"{label} 完了"


AGENT_STEP_LABELS: dict[str, str] = {
    "LegalOrchestrator": "司令塔 (意図分類・最終回答統合)",
    "AutonomousLegalResearcher": "自律法務リサーチャー",
    "QueryPlanner": "Step 1a: 法務翻訳・シソーラス展開・法令ID解決",
    "PlanStructurer": "Step 1b: SearchPlan 構造化",
    "MultiSourceRetriever": "Step 2: 公開DB・e-Gov 並列直接検索（非AI）",
    "TriageSelector": "Step 3: 候補トリアージ（精読対象厳選）",
    "DeepReader": "Step 4a: 一次資料の原文精読",
    "PacketSynthesizer": "Step 4a: 一次資料精読 & 要点整理",
    "CitationGate1": "引用チェック",
}


class LegalAiApp:
    def __init__(
        self,
        cfg: RuntimeConfig | None = None,
        override_model: Any = None,
        workflow_mode: str = "auto",
        service: PublicLegalService | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        use_fast = workflow_mode == "fast" or (workflow_mode == "auto" and self.cfg.llm.provider == "openai")
        if use_fast:
            self.service = service or PublicLegalService(self.cfg)
            skill_loader = SkillLoader(self.cfg.resolve_path(self.cfg.paths.skills_dir))
            self.root_agent = build_fast_research_workflow(
                self.cfg,
                service=self.service,
                skill_loader=skill_loader,
                override_model=override_model,
            )
            self._final_authors = {
                "AutonomousLegalResearcher",
                "LegalAnswerSynthesizer",
            }
        else:
            self.root_agent, self.service = build_orchestrator(self.cfg, service=service, override_model=override_model)
            self._final_authors = {self.root_agent.name}
        self.session_service = InMemorySessionService()
        self.runner = Runner(
            agent=self.root_agent,
            app_name="legal-ai-runtime",
            session_service=self.session_service,
        )

    async def delete_session(self, session_id: str, user_id: str = "inhouse-user") -> None:
        """N-7: セッション削除時にADK側セッション状態も連動削除する。"""
        existing = await self.session_service.get_session(
            app_name="legal-ai-runtime", user_id=user_id, session_id=session_id
        )
        if existing is not None:
            await self.session_service.delete_session(
                app_name="legal-ai-runtime", user_id=user_id, session_id=session_id
            )

    async def ask_stream(
        self,
        user_text: str,
        user_id: str = "inhouse-user",
        session_id: str = "default-session",
        prior_messages: list[dict[str, Any]] | None = None,
        allow_web_search: bool = False,
        domain_skill: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        session = await self.session_service.get_session(
            app_name="legal-ai-runtime", user_id=user_id, session_id=session_id
        )
        # R7-H6: When BFF provides `prior_messages` (`rec.messages` as single source of truth),
        # rebuild the ephemeral in-memory ADK session from it so premise facts given in `chat`,
        # `direct`, or `write` turns are ALWAYS visible to the next `research` turn.
        if prior_messages is not None and session is not None:
            await self.session_service.delete_session(
                app_name="legal-ai-runtime", user_id=user_id, session_id=session_id
            )
            session = None

        if session is None:
            session = await self.session_service.create_session(
                app_name="legal-ai-runtime", user_id=user_id, session_id=session_id
            )
            # N-7 & R7-H6: ui_sessions の会話履歴を ADK セッションへ同期し多ターン文脈を一貫維持する
            if prior_messages:
                model_author = next(iter(self._final_authors), "AutonomousLegalResearcher")
                for m in prior_messages[-20:]:
                    role = m.get("role")
                    txt = str(m.get("text") or "").strip()
                    if not txt:
                        continue
                    if role == "user":
                        ev = Event(
                            author="user",
                            content=types.Content(role="user", parts=[types.Part(text=txt[:2000])]),
                        )
                    else:
                        ev = Event(
                            author=model_author,
                            content=types.Content(role="model", parts=[types.Part(text=txt[:2500])]),
                        )
                    await self.session_service.append_event(session, ev)

        # Persist per-turn Web Search toggle and dynamically chosen domain skill into ADK session state
        await self.session_service.append_event(
            session,
            Event(
                author="user",
                actions=EventActions(
                    state_delta={
                        "session:allow_web_search": bool(allow_web_search),
                        "active_domain_skill": domain_skill,
                    }
                ),
            ),
        )

        content = types.Content(role="user", parts=[types.Part(text=user_text)])
        events_trace: list[dict[str, Any]] = []
        final_text = ""
        thought_chunks: list[str] = []
        tool_round = 0

        async for event in self.runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content,
            run_config=RunConfig(
                streaming_mode=StreamingMode.SSE,
                tool_thread_pool_config=ToolThreadPoolConfig(max_workers=8),
            ),
        ):
            author = event.author or "agent"
            is_partial = bool(getattr(event, "partial", False))
            if is_partial:
                if event.content and event.content.parts:
                    for p in event.content.parts:
                        ptxt = getattr(p, "text", None)
                        if not ptxt:
                            continue
                        if getattr(p, "thought", False):
                            thought_chunks.append(ptxt)
                            yield {
                                "type": "thought_delta",
                                "author": author,
                                "delta": ptxt,
                            }
                        elif author in self._final_authors:
                            yield {
                                "type": "text_delta",
                                "author": author,
                                "delta": ptxt,
                            }
                continue

            text_parts = []
            fn_calls = []
            fn_resps = []
            if event.content and event.content.parts:
                for p in event.content.parts:
                    if getattr(p, "thought", False):
                        if getattr(p, "text", None) and not thought_chunks:
                            thought_chunks.append(p.text)
                        continue
                    if getattr(p, "text", None):
                        text_parts.append(p.text)
                    fc = getattr(p, "function_call", None)
                    if fc and getattr(fc, "name", None):
                        fn_calls.append(fc.name)
                    fr = getattr(p, "function_response", None)
                    if fr and getattr(fr, "name", None):
                        fn_resps.append((fr.name, getattr(fr, "response", None)))
            joined = "\n".join(text_parts).strip()
            base_label = AGENT_STEP_LABELS.get(author, author)
            if fn_calls:
                tool_round += 1
                pretty = [TOOL_DISPLAY_NAMES.get(n, n) for n in fn_calls]
                counts: dict[str, int] = {}
                for name in pretty:
                    counts[name] = counts.get(name, 0) + 1
                summary = " / ".join(f"{k}×{v}" if v > 1 else k for k, v in list(counts.items())[:4])
                yield {
                    "type": "step",
                    "step": f"tool_round_{tool_round}",
                    "status": "running",
                    "label": f"調査ラウンド {tool_round} 実行中: {summary}",
                }
            elif fn_resps:
                summaries = [_summarize_tool_response(n, r) for n, r in fn_resps[:3]]
                if len(fn_resps) > 3:
                    summaries.append(f"他{len(fn_resps) - 3}件")
                yield {
                    "type": "step",
                    "step": f"tool_round_{max(tool_round, 1)}",
                    "status": "done",
                    "label": f"調査ラウンド {max(tool_round, 1)} 完了: {' / '.join(summaries)}",
                }
            elif joined:
                events_trace.append({"author": author, "text": joined[:300]})
                if author in self._final_authors:
                    final_text = joined
                short_note = (
                    joined.splitlines()[0][:90]
                    if author
                    in (
                        "AutoQueryPlanner",
                        "MultiSourceRetriever",
                        "EvidenceHydrator",
                        "CitationGate1",
                    )
                    else "ドラフト生成完了"
                )
                step_status = (
                    "warning"
                    if author == "CitationGate1"
                    and ("再執筆" in short_note or "要確認" in short_note or "通信エラー" in short_note)
                    else "done"
                )
                yield {
                    "type": "step",
                    "step": f"{author}_{tool_round}",
                    "status": step_status,
                    "label": f"{base_label}：{short_note}",
                }
                if author == "CitationGate1" and "再執筆" in short_note:
                    yield {"type": "answer_reset"}
            elif author == "CitationGate1":
                s_delta = getattr(getattr(event, "actions", None), "state_delta", None) or {}
                ui_notice = str(s_delta.get("gate:ui_notice") or "").strip()
                if ui_notice:
                    events_trace.append({"author": author, "text": ui_notice[:300]})
                    short_note = ui_notice.splitlines()[0][:90]
                    step_status = (
                        "warning"
                        if ("再執筆" in short_note or "要確認" in short_note or "通信エラー" in short_note)
                        else "done"
                    )
                    yield {
                        "type": "step",
                        "step": f"{author}_{tool_round}",
                        "status": step_status,
                        "label": f"{base_label}：{short_note}",
                    }
                    if "再執筆" in short_note:
                        yield {"type": "answer_reset"}

        updated = await self.session_service.get_session(
            app_name="legal-ai-runtime", user_id=user_id, session_id=session_id
        )
        state = dict(updated.state) if updated else {}
        resolved_final = str(state.get("artifact:final_answer") or "").strip() or final_text
        yield {
            "type": "result",
            "data": {
                "final_text": resolved_final,
                "thought_text": "".join(thought_chunks).strip(),
                "gate_status": state.get("gate:status"),
                "research_packet": state.get("artifact:research_packet"),
                "events": events_trace,
            },
        }

    async def ask(
        self,
        user_text: str,
        user_id: str = "inhouse-user",
        session_id: str = "default-session",
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        async for ev in self.ask_stream(user_text, user_id=user_id, session_id=session_id):
            if ev["type"] == "result":
                result = ev["data"]
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="legal-ai-runtime CLI (Orchestrator + ResearchPipeline)")
    parser.add_argument("query", nargs="?", help="調査・相談内容")
    parser.add_argument("--config", default=None, help="runtime YAML path")
    parser.add_argument("--status", action="store_true", help="公開DB収録状況とe-Gov確認のみ表示")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.status:
        from legal_ai.mcp_gateway.public_legal_service import PublicLegalService

        svc = PublicLegalService(cfg)
        print(
            json.dumps(
                {
                    "env": cfg.env,
                    "llm_model": cfg.llm.model,
                    "allow_external_llm": cfg.llm.allow_external_llm,
                    "hanrei": svc.hanrei.coverage(),
                    "fsa_pc": svc.fsa_pc.coverage(),
                    "synonyms_groups": len(svc.synonyms.groups),
                    "laws_master": len(svc.egov._by_id),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not args.query:
        parser.print_help()
        sys.exit(1)

    app = LegalAiApp(cfg)
    result = asyncio.run(app.ask(args.query))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
