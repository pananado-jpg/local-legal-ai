"""ADK ResearchPipeline & AutonomousLegalResearchWorkflow assembly.

Core citation scanning lives in `legal_ai.harness.citation_scanner`,
verification gates live in `legal_ai.harness.agents.citation_gate`,
and tool definitions live in `legal_ai.harness.agents.research_tools`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types
from pydantic import PrivateAttr

from legal_ai.config import RuntimeConfig
from legal_ai.harness.agents.citation_gate import (
    AnswerCitationGateAgent,
    CitationGateAgent,
)
from legal_ai.harness.agents.research_tools import (
    _session_id_from_tool_context,
    build_autonomous_research_tools,
)
from legal_ai.harness.callbacks.guards import (
    make_after_tool_guard,
    make_before_model_guard,
    make_before_tool_guard,
    reset_turn_handle_map,
)
from legal_ai.harness.citation_scanner import (
    _ANY_ARTICLE_RE,
    _COURT_CASE_RE,
    _FSA_CLAIM_RE,
    _HANDLE_GROUP_RE,
    _IGNORED_SCHEMES,
    _META_STUB_RE,
    _STATUTE_ARTICLE_RE,
    _STRAY_BRACKET_HANDLE_RE,
    _build_packet_dict,
    _expand_citation_handles,
    _extract_verified_law_articles,
    _format_article_display_and_variants,
    _has_legal_conclusion,
    _is_case_verified,
    _is_pure_clarification,
    _is_uri_seen,
    _normalize_for_legal_scan,
    _resolve_law_name_boundary_safe,
    _resolve_statute_mention,
    _scan_statute_article_citations,
)
from legal_ai.harness.model_factory import build_model
from legal_ai.harness.skill_loader import SkillLoader
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService
from legal_ai.schemas.research import (
    CandidateHit,
    ResearchPacket,
    SearchPlan,
    SearchTraceItem,
    TriageList,
)

__all__ = [
    "_ANY_ARTICLE_RE",
    "_COURT_CASE_RE",
    "_FSA_CLAIM_RE",
    "_HANDLE_GROUP_RE",
    "_IGNORED_SCHEMES",
    "_META_STUB_RE",
    "_STATUTE_ARTICLE_RE",
    "_STRAY_BRACKET_HANDLE_RE",
    "AnswerCitationGateAgent",
    "CitationGateAgent",
    "MultiSourceRetrieverAgent",
    "TurnResetAgent",
    "_build_packet_dict",
    "_expand_citation_handles",
    "_extract_verified_law_articles",
    "_format_article_display_and_variants",
    "_has_legal_conclusion",
    "_is_case_verified",
    "_is_pure_clarification",
    "_is_uri_seen",
    "_normalize_for_legal_scan",
    "_resolve_law_name_boundary_safe",
    "_resolve_statute_mention",
    "_scan_statute_article_citations",
    "_session_id_from_tool_context",
    "build_autonomous_research_workflow",
    "build_fast_research_workflow",
    "build_research_pipeline",
]


class MultiSourceRetrieverAgent(BaseAgent):
    """Step 2: LLMを使わず SearchPlan から4経路（判例・パブコメ・e-Gov法令）を並列直接検索する非AIエージェント。"""

    _service: PublicLegalService = PrivateAttr()
    _max_per_source: int = PrivateAttr(default=12)

    def __init__(self, name: str, service: PublicLegalService, max_per_source: int = 12) -> None:
        super().__init__(
            name=name,
            description="SearchPlanに基づき公開知識DB群を並列直接検索する非AIエージェント",
        )
        self._service = service
        self._max_per_source = max_per_source

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        raw_plan = ctx.session.state.get("plan:search_plan")
        if isinstance(raw_plan, str):
            raw_plan = json.loads(raw_plan)
        plan = SearchPlan.model_validate(raw_plan or {"query_summary": "一般調査", "semantic_query": "一般調査"})

        all_keywords = list(dict.fromkeys([k for k in (plan.keywords + plan.expanded_terms) if k]))[:8]
        law_targets = list(plan.law_targets)

        # 未解決の law_id があればローカル名簿で補完
        resolved_targets = []
        for lt in law_targets:
            lid = lt.law_id
            arts = list(lt.articles)
            if not lid and lt.law_name:
                r = self._service.egov.resolve(lt.law_name)
                if r.get("found"):
                    lid = r["law_id"]
                    if r.get("article") and r["article"] not in arts:
                        arts.append(r["article"])
            if lid:
                resolved_targets.append((lid, lt.law_name, arts))

        primary_law_id = resolved_targets[0][0] if resolved_targets else None
        primary_article = resolved_targets[0][2][0] if (resolved_targets and resolved_targets[0][2]) else None

        async def _search_hanrei() -> tuple[list[CandidateHit], SearchTraceItem]:
            res = await asyncio.to_thread(
                self._service.hanrei.search,
                keywords=all_keywords[:4] if all_keywords else None,
                law_id=primary_law_id if not all_keywords else None,
                article=primary_article if not all_keywords else None,
                date_from=plan.date_from,
                limit=self._max_per_source,
            )
            hits = [
                CandidateHit(
                    uri=it["uri"],
                    source_type="hanrei",
                    title=it["title"],
                    date=it.get("date"),
                    meta=f"{it.get('court_level', '')} / {it.get('result') or ''}",
                    snippet=it.get("snippet", "")[:200],
                    score=1.0,
                )
                for it in res.get("items", [])
            ]
            trace = SearchTraceItem(
                source="pub:hanrei",
                queries=all_keywords[:4] or ([f"law:{primary_law_id}"] if primary_law_id else []),
                hits_total=int(res.get("total", 0)),
                coverage_note=res.get("coverage_note", ""),
            )
            return hits, trace

        async def _search_fsa_pc() -> tuple[list[CandidateHit], SearchTraceItem]:
            merged_items: list[dict[str, Any]] = []
            seen_uris: set[str] = set()
            total_hits = 0
            cov_note = ""

            # 1. 条文指定がある場合は、その法令・条文に直結するパブコメを最優先で上位に確保
            if primary_law_id:
                law_res = await asyncio.to_thread(
                    self._service.fsa_pc.search,
                    law_id=primary_law_id,
                    article=primary_article,
                    category=plan.fsa_category,
                    date_from=plan.date_from,
                    limit=min(4, self._max_per_source),
                    sort="newest",
                )
                cov_note = law_res.get("coverage_note", "")
                total_hits += int(law_res.get("total", 0))
                for it in law_res.get("items", []):
                    if it["uri"] not in seen_uris:
                        seen_uris.add(it["uri"])
                        merged_items.append(it)

            # 2. キーワード検索（最新順＋関連度バランス）を合流
            res = await asyncio.to_thread(
                self._service.fsa_pc.search,
                keywords=all_keywords[:3] if all_keywords else None,
                law_id=primary_law_id if not all_keywords else None,
                article=primary_article if not all_keywords else None,
                guideline=plan.guideline_hints[0] if (plan.guideline_hints and not all_keywords) else None,
                category=plan.fsa_category,
                date_from=plan.date_from,
                limit=self._max_per_source,
            )
            if not cov_note:
                cov_note = res.get("coverage_note", "")
            kw_total = int(res.get("total", 0))
            total_hits = max(total_hits, kw_total)
            for it in res.get("items", []):
                if it["uri"] not in seen_uris:
                    seen_uris.add(it["uri"])
                    merged_items.append(it)

            # 3. 複数論点AND検索で0件だった場合は、各キーワード個別検索の結果をマージして網羅確保
            if res.get("available") and kw_total == 0 and len(all_keywords) >= 2:
                per_kw = max(4, self._max_per_source // min(len(all_keywords), 3))
                for kw in all_keywords[:4]:
                    sub = await asyncio.to_thread(
                        self._service.fsa_pc.search,
                        keywords=[kw],
                        category=plan.fsa_category,
                        date_from=plan.date_from,
                        limit=per_kw,
                    )
                    total_hits += int(sub.get("total", 0))
                    for it in sub.get("items", []):
                        if it["uri"] not in seen_uris:
                            seen_uris.add(it["uri"])
                            merged_items.append(it)

            hits = [
                CandidateHit(
                    uri=it["uri"],
                    source_type="fsa_pc",
                    title=it["title"],
                    date=it.get("date"),
                    meta=f"{it.get('category', '')} / {it.get('outcome_tag', '')}",
                    snippet=it.get("snippet", "")[:200],
                    score=1.0,
                )
                for it in merged_items[: self._max_per_source]
            ]
            trace = SearchTraceItem(
                source="pub:fsa_pc",
                queries=(
                    ([f"law:{primary_law_id}#{primary_article or ''}"] if primary_law_id else []) + all_keywords[:4]
                ),
                hits_total=total_hits,
                coverage_note=cov_note,
            )
            return hits, trace

        async def _search_laws() -> tuple[list[CandidateHit], SearchTraceItem]:
            hits: list[CandidateHit] = []
            queried: list[str] = []
            for lid, lname, arts in resolved_targets[:4]:
                target_arts = arts[:3] if arts else [None]
                for art in target_arts:
                    queried.append(f"{lname}({lid}){'#' + art if art else ''}")
                    res = await asyncio.to_thread(
                        self._service.egov.get_article,
                        law_id=lid,
                        article=art,
                        include_unenforced=True,
                    )
                    if res.get("found"):
                        up_cnt = len(res.get("upcoming_amendments") or [])
                        meta = f"施行日:{res.get('as_of') or '?'} / 未施行改正:{up_cnt}件"
                        snip = (res.get("full_text") or f"条数:{res.get('article_count')}")[:200]
                        hits.append(
                            CandidateHit(
                                uri=res["uri"],
                                source_type="law",
                                title=f"{res.get('law_title', lname)} {res.get('title') or ''}".strip(),
                                date=res.get("as_of"),
                                meta=meta,
                                snippet=snip,
                                score=1.0,
                            )
                        )
            trace = SearchTraceItem(
                source="pub:law (e-Gov API v2 + cache)",
                queries=queried,
                hits_total=len(hits),
                coverage_note="e-Gov 法令API v2（law_id指定取得・ローカルキャッシュ）",
            )
            return hits, trace

        async def _search_fsa_gl() -> tuple[list[CandidateHit], SearchTraceItem]:
            res = await asyncio.to_thread(
                self._service.fsa_gl.search,
                keywords=all_keywords[:4] if all_keywords else None,
                law_id=primary_law_id if not all_keywords else None,
                article=primary_article if not all_keywords else None,
                limit=min(8, self._max_per_source),
            )
            hits = [
                CandidateHit(
                    uri=it["uri"],
                    source_type="fsa_gl",
                    title=it["title"],
                    date=it.get("date"),
                    meta=f"{it.get('short_title', '')} / {it.get('node_role', '')}",
                    snippet=it.get("snippet", "")[:200],
                    score=1.0,
                )
                for it in res.get("items", [])
            ]
            trace = SearchTraceItem(
                source="pub:fsa_gl",
                queries=all_keywords[:4] or ([f"law:{primary_law_id}"] if primary_law_id else []),
                hits_total=int(res.get("total", 0)),
                coverage_note=res.get("coverage_note", ""),
            )
            return hits, trace

        async def _search_fsa_qa() -> tuple[list[CandidateHit], SearchTraceItem]:
            res = await asyncio.to_thread(
                self._service.fsa_qa.search,
                keywords=all_keywords[:4] if all_keywords else None,
                law_id=primary_law_id if not all_keywords else None,
                article=primary_article if not all_keywords else None,
                limit=min(8, self._max_per_source),
            )
            hits = [
                CandidateHit(
                    uri=it["uri"],
                    source_type="fsa_qa",
                    title=it["title"],
                    date=it.get("date"),
                    meta=f"{it.get('short_title', '')} / {it.get('sector', '')}",
                    snippet=it.get("snippet", "")[:200],
                    score=1.0,
                )
                for it in res.get("items", [])
            ]
            trace = SearchTraceItem(
                source="pub:fsa_qa",
                queries=all_keywords[:4] or ([f"law:{primary_law_id}"] if primary_law_id else []),
                hits_total=int(res.get("total", 0)),
                coverage_note=res.get("coverage_note", ""),
            )
            return hits, trace

        (
            (h_hits, h_trace),
            (p_hits, p_trace),
            (l_hits, l_trace),
            (g_hits, g_trace),
            (q_hits, q_trace),
        ) = await asyncio.gather(
            _search_hanrei(),
            _search_fsa_pc(),
            _search_laws(),
            _search_fsa_gl(),
            _search_fsa_qa(),
        )

        candidates = [c.model_dump() for c in (l_hits + g_hits + q_hits + p_hits + h_hits)]
        traces = [t.model_dump() for t in (l_trace, g_trace, q_trace, p_trace, h_trace)]

        summary_msg = (
            f"[Step 2 並列検索完了] 法令={len(l_hits)}件 / 監督指針={len(g_hits)}件(総{g_trace.hits_total}) / "
            f"公式Q&A={len(q_hits)}件(総{q_trace.hits_total}) / パブコメ={len(p_hits)}件(総{p_trace.hits_total}) / "
            f"判例={len(h_hits)}件(総{h_trace.hits_total})"
        )
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=summary_msg)]),
            actions=EventActions(
                state_delta={
                    "hits:candidates": candidates,
                    "hits:search_trace": traces,
                }
            ),
        )


def build_research_pipeline(
    cfg: RuntimeConfig,
    service: PublicLegalService,
    skill_loader: SkillLoader,
    override_model: Any = None,
) -> SequentialAgent:
    """仕様5の ①調査パイプライン（SequentialAgent）を組み立てる。"""
    model = build_model(cfg, override_model=override_model, reasoning_effort=cfg.llm.research_reasoning_effort)
    before_model = make_before_model_guard(cfg)
    before_tool = make_before_tool_guard(cfg)
    after_tool = make_after_tool_guard(cfg)

    # MCP相当のローカルツール関数（同一プロセス内高速呼び出し・MCP Gatewayと完全同契約）
    def pub_expand_synonyms(query_text: str) -> dict[str, Any]:
        """金融・法務の実務俗語（例: アマ成り）を synonyms.yaml で正式表記へ展開する。"""
        return service.synonyms.expand_text(query_text)

    def pub_law_resolve(name_or_id: str) -> dict[str, Any]:
        """法令名・略称（例: 金商法38条, 銀行法12条の2）をローカル名簿から e-Gov law_id へ解決する。"""
        return service.egov.resolve(name_or_id)

    def pub_get_text(uri: str, context_window: int = 1) -> dict[str, Any]:
        """統一URI（hanrei:H...#24 / fsa_pc:P...#Q001 / law:323AC...#38）の原文全文を取得する。"""
        return service.get_text(uri, context_window=context_window)

    def pub_hanrei_citations(hanrei_id: str) -> dict[str, Any]:
        """判例の引用グラフ（先例・後続の最高裁判例・原審リンク）を取得する。"""
        return service.hanrei.get_citations(hanrei_id)

    def pub_law_get_article(law_id: str, article: str | None = None, as_of: str | None = None) -> dict[str, Any]:
        """e-Gov 法令API v2（ローカルキャッシュ）から law_id 指定で条文本文と未施行改正一覧を取得する。"""
        return service.egov.get_article(law_id=law_id, article=article, as_of=as_of, include_unenforced=True)

    def pub_coverage_status() -> dict[str, Any]:
        """判例DB・金融庁パブコメDBの収録件数・期間を返す。"""
        return {
            "hanrei": service.hanrei.coverage(),
            "fsa_pc": service.fsa_pc.coverage(),
        }

    # Step 1a: QueryPlanner（ツール有り：俗語展開＋法令ID解決）
    query_planner = LlmAgent(
        name="QueryPlanner",
        model=model,
        instruction=skill_loader.make_instruction_provider(
            base_skill_id="core/01_research_base",
            role_appendix=(
                "## あなたの担当：Step 1a QueryPlanner（法務翻訳・調査計画の下書き）\n"
                "1. ユーザーの相談文に対し、必ず `pub_expand_synonyms` で実務俗語を展開すること。\n"
                "2. 関係する法令候補ごとに `pub_law_resolve` で e-Gov `law_id` と条番号を解決すること。\n"
                "3. 案件の具体的な事実関係を削らずに、検索キーワード・展開語・自然文クエリ・対象法令・監督指針ヒントを整理して出力すること。"
            ),
        ),
        tools=[pub_expand_synonyms, pub_law_resolve],
        output_key="plan:raw_notes",
        before_model_callback=before_model,
        before_tool_callback=before_tool,
        after_tool_callback=after_tool,
    )

    # Step 1b: PlanStructurer（ツール無し・Pydantic SearchPlan 強制出力）
    plan_structurer = LlmAgent(
        name="PlanStructurer",
        model=model,
        instruction=skill_loader.make_instruction_provider(
            base_skill_id=None,
            role_appendix=(
                "Step 1a の調査メモ（下の `plan:raw_notes`）のみを入力とし、"
                "厳密に SearchPlan JSON スキーマへ整形して出力せよ。ツールは使わず、推測で存在しない law_id を作らないこと。"
            ),
            state_injections=[("Step 1a 調査メモ", "plan:raw_notes")],
        ),
        output_schema=SearchPlan,
        output_key="plan:search_plan",
        before_model_callback=before_model,
    )

    # Step 2: MultiSourceRetriever（非AI 並列直接検索）
    multi_retriever = MultiSourceRetrieverAgent(
        name="MultiSourceRetriever",
        service=service,
        max_per_source=12,
    )

    # Step 3: TriageSelector（ツール無し・上位Reranker・Pydantic TriageList 強制出力）
    triage_selector = LlmAgent(
        name="TriageSelector",
        model=model,
        instruction=skill_loader.make_instruction_provider(
            base_skill_id="core/01_research_base",
            role_appendix=(
                f"## あなたの担当：Step 3 TriageSelector（2段階トリアージ）\n"
                f"下の `hits:candidates` に並んだ見出し・要旨一覧を俯瞰し、"
                f"本当に原文を精読すべき **上位最大 {cfg.guards.max_triage_items} 件の統一URI** を厳選せよ。\n"
                "選定基準：①権威・新しさ（最高裁・最新改正パブコメ・現行条文優先）、②論点網羅バランス、③重複除去。\n"
                "必ず `hits:candidates` に実在する uri のみをそのまま一字一句違わず選ぶこと。"
            ),
            state_injections=[("Step 2 並列検索候補一覧", "hits:candidates")],
        ),
        output_schema=TriageList,
        output_key="triage:list",
        before_model_callback=before_model,
    )

    # Step 4a: DeepReader（ツール有り：選定5〜8件のみ原文精読＋判例引用グラフ1ホップ）
    deep_reader = LlmAgent(
        name="DeepReader",
        model=model,
        instruction=skill_loader.make_instruction_provider(
            base_skill_id="core/01_research_base",
            role_appendix=(
                "## あなたの担当：Step 4a DeepReader（原文精読係）\n"
                "1. 下の `triage:list` で選ばれた URI のみ `pub_get_text` で原文を取得して精読する。\n"
                "2. 重要な判例があれば `pub_hanrei_citations` を1ホップ辿り、後続の最高裁判例による変更・限定がないか確認する。\n"
                "3. もし関所1からの差し戻し指摘があれば、そのURI・抜粋を `pub_get_text` で再取得して正確に確認する。\n"
                "4. 各URIについて「正確な原文からの連続抜粋（コピペ、改変禁止）」と「本件への関連性」を簡潔にメモして出力せよ。"
            ),
            inject_gate_errors=True,
            state_injections=[("Step 3 厳選URIリスト", "triage:list")],
        ),
        tools=[
            pub_get_text,
            pub_hanrei_citations,
            pub_law_get_article,
            pub_coverage_status,
        ],
        output_key="evidence:deep_notes",
        before_model_callback=before_model,
        before_tool_callback=before_tool,
        after_tool_callback=after_tool,
    )

    # Step 4b: PacketSynthesizer（ツール無し・軽量インデックス ResearchPacket 強制出力）
    packet_synthesizer = LlmAgent(
        name="PacketSynthesizer",
        model=model,
        instruction=skill_loader.make_instruction_provider(
            base_skill_id="core/01_research_base",
            role_appendix=(
                "## あなたの担当：Step 4b PacketSynthesizer（検証用インデックス清書係）\n"
                "ツールは使わない。下の `evidence:deep_notes` と `hits:search_trace` のみを根拠に、"
                "ResearchPacket JSON を出力せよ。\n"
                "- `full_text` は null のままでよい（直後の関所1がDBから原文全文を自動添付する）。\n"
                "- `excerpt` は必ず原文の正確な連続部分文字列をそのまま抜き出すこと（要約・言い換え・記号改変厳禁）。"
            ),
            inject_gate_errors=True,
            state_injections=[
                ("Step 4a 精読メモ", "evidence:deep_notes"),
                ("Step 2 検索証跡", "hits:search_trace"),
            ],
        ),
        output_schema=ResearchPacket,
        output_key="artifact:research_packet_raw",
        before_model_callback=before_model,
    )

    # Step 4c: CitationGateAgent（関所1：非AI実在検証＋原文自動添付）
    citation_gate = CitationGateAgent(
        name="CitationGate1",
        service=service,
        max_iterations=cfg.guards.max_verify_iterations,
    )

    verify_loop = LoopAgent(
        name="DeepReadAndVerifyLoop",
        sub_agents=[deep_reader, packet_synthesizer, citation_gate],
        max_iterations=cfg.guards.max_verify_iterations,
    )

    return SequentialAgent(
        name="ResearchPipeline",
        description="①汎用法務調査パイプライン（法令・金融庁パブコメ・判例を検索→精読→関所1検証＆原文自動添付）",
        sub_agents=[
            query_planner,
            plan_structurer,
            multi_retriever,
            triage_selector,
            verify_loop,
        ],
    )


class TurnResetAgent(BaseAgent):
    """各ターンの開始時にツール呼び出し回数・成果物・検証状態を完全リセットする非AIエージェント（H-2）。"""

    def __init__(self, name: str = "TurnReset") -> None:
        super().__init__(name=name, description="ターン状態リセット")

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        reset_turn_handle_map(str(getattr(ctx.session, "id", "") or ""))
        old_scope = str(ctx.session.state.get("_handle_scope_id") or "")
        if old_scope:
            reset_turn_handle_map(old_scope)
        yield Event(
            author=self.name,
            actions=EventActions(
                state_delta={
                    "_handle_scope_id": "",
                    "research:tool_calls": 0,
                    "research:called_sigs": [],
                    "research:used_tools": False,
                    "research:search_executed": False,
                    "research:unavailable_sources": [],
                    "research:seen_uris": [],
                    "research:deep_uris": [],
                    "research:handle_to_uri": {},
                    "research:uri_to_handle": {},
                    "research:any_hits": False,
                    "research:search_traces": [],
                    "gate:attempt": 0,
                    "gate:errors": [],
                    "gate:status": "pending",
                    "gate:ui_notice": "",
                    "gate:first_draft": "",
                    "gate:first_authorities": [],
                    "gate:first_errors": [],
                    "artifact:final_answer_draft": "",
                    "artifact:final_answer": "",
                    "artifact:research_packet": None,
                    "artifact:research_packet_raw": None,
                    "plan:raw_notes": "",
                    "plan:search_plan": None,
                    "hits:candidates": [],
                    "hits:search_trace": [],
                    "triage:list": None,
                    "evidence:deep_notes": "",
                    "evidence:hydrated_authorities": [],
                }
            ),
        )


def build_autonomous_research_workflow(
    cfg: RuntimeConfig,
    service: PublicLegalService,
    skill_loader: SkillLoader,
    override_model: Any = None,
) -> SequentialAgent:
    """自律法務リサーチャー（1体）＋ 非AI 関所1 ループ（Google ADK）。
    ① 目的推論（🟢明確 / 🟡とっかかり / 🔴要確認）＆俗語展開
    ② 並列ツール実行ループ（法令・監督指針・公式Q&A・パブコメ・判例DB）＆十分性判断＆関連性リランキング
    ③ レポート執筆（MD・表・数式・Mermaid図）
    🛡 引用チェック（非AI）：全引用URIの取得実績・実在・条文根拠を機械検算
    """
    model = build_model(cfg, override_model=override_model, reasoning_effort=cfg.llm.research_reasoning_effort)
    before_model = make_before_model_guard(cfg)
    before_tool = make_before_tool_guard(cfg, max_tool_calls=18, retry_bonus_calls=6)
    after_tool = make_after_tool_guard(cfg)

    tools = build_autonomous_research_tools(cfg, service)

    researcher = LlmAgent(
        name="AutonomousLegalResearcher",
        model=model,
        description="企業法務・金融機関インハウス向け自律法務リサーチャー",
        instruction=skill_loader.make_instruction_provider(
            base_skill_id=None,
            role_appendix=(
                "## あなたの役割：企業法務・金融機関インハウス向け 自律法務リサーチャー\n"
                "ユーザーの**問いの核心（何を知りたいか：変更点か・制度の全体像か・要件判断か・判例動向か）**を常に軸に据え、以下の3原則で自律的に調査・執筆せよ。\n\n"
                "### ① 問いの見極め（3段階トリアージ）\n"
                "- **🟢 明確（前提あり）**：聞き返さず即座に調査へ進む。\n"
                "- **🟡 制度概要・一般論・比較・改正まとめ**：聞き返さずにまず全体像と核心を一次資料付きで回答し、末尾に「個別案件へ当てはめる際の確認ポイント」を簡潔に添える。\n"
                "- **🔴 前提欠如の個別違法性判断（『自社サービスは違法か』等で業態・スキーム次第で結論が真逆になる場合のみ）**：ツールを呼ばず、確認したい2〜3問だけ質問して終了する。\n\n"
                "### ② 効率的な自律調査（全体像 → 一次資料の裏取り・並列実行）\n"
                "- 検索語は1〜2語の短い名詞で並列検索し（俗語があれば `pub_expand_synonyms` を併用）、不要な長文フレーズを避ける。\n"
                "- 利用可能なツール群（法令条文・改正履歴・新旧対照 `pub_law_diff`・監督指針・公式Q&A・パブコメ・当局新着・判例・Web検索）から、問いの核心に最短で迫れる組み合わせを自律的に選べ。\n"
                "- Web検索が有効な場合、全体像や最新実務の把握には `web_legal_search`＋`web_fetch_page`（公的解説・法律事務所解説等の信頼できる上位1〜2件）で論点マップを掴み、残りの精読枠は必ず一次資料（`pub_law_diff`・`pub_law_get_article`・`pub_get_text` による条文・新旧対照・Q&A・パブコメ・監督指針・判例）の裏取りに充て、Web由来は「Web参考情報」と区別して明記せよ（OFF応答時はローカルDBとe-Govのみで完結）。\n"
                "- 同じ資料を重複取得せず、全体像と一次資料の裏取りが揃い次第、執筆へ移ること。\n\n"
                "### ③ レポート執筆（実務に使える充実度・厳格な根拠・自然な文体）\n"
                "- チャットの短い一言要約で済ませず、そのまま社内法務メモの一次素材として使える充実した法務調査レポートを執筆せよ（冒頭に「おはよう」等の挨拶文は入れない）。\n"
                "- 問いの核心に沿って自然な章立てを設計し、主要論点ごとに①結論・全体像と制度趣旨、②改正前後や制度間の具体的な差異（数値・閾値・対象範囲・手続）、③例外・適用除外の具体的な要件、④実務上の影響と未確認事項を、取得した一次資料・Web解説の具体情報を落とさず網羅的に整理せよ（比較や変更点が中心なら新旧・比較表を積極活用）。\n"
                "- 根拠には必ずツール戻り値の短い参照番号（`[S1]`, `[S2]`）または統一URIを併記せよ（範囲表記 `#Q014-15` 等は自作せず個別に並べる）。\n"
                "- システム内部の呼称（引用ゲート・関所・ResearchPacket・ツール名・メタ応答等）は一切書かず、未確認領域は推測せず正直に「未確認」と記載せよ。"
            ),
            inject_gate_errors=True,
        ),
        tools=tools,
        output_key="artifact:final_answer_draft",
        before_model_callback=before_model,
        before_tool_callback=before_tool,
        after_tool_callback=after_tool,
    )

    answer_gate = AnswerCitationGateAgent(
        name="CitationGate1",
        service=service,
        max_iterations=cfg.guards.max_verify_iterations,
        cfg=cfg,
    )

    verify_loop = LoopAgent(
        name="AutonomousResearchAndVerifyLoop",
        sub_agents=[researcher, answer_gate],
        max_iterations=cfg.guards.max_verify_iterations,
    )

    return SequentialAgent(
        name="AutonomousLegalResearchWorkflow",
        description="自律法務リサーチャー（目的推論→並列調査ループ＆リランク→執筆）＋ 非AI関所1",
        sub_agents=[TurnResetAgent(), verify_loop],
    )


# 後方互換エイリアス
build_fast_research_workflow = build_autonomous_research_workflow
