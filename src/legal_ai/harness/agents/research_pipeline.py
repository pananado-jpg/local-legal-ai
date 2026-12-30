"""ADK ResearchPipeline (Step 1 QueryPlanner -> Step 2 non-AI MultiSourceRetriever -> Step 3 Triage -> Step 4 Loop + Gate 1)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types
from pydantic import PrivateAttr, ValidationError

from legal_ai.config import RuntimeConfig
from legal_ai.harness.callbacks.guards import (
    make_after_tool_guard,
    make_before_model_guard,
    make_before_tool_guard,
)
from legal_ai.harness.model_factory import build_model
from legal_ai.harness.skill_loader import SkillLoader
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService
from legal_ai.schemas.research import CandidateHit, ResearchPacket, SearchPlan, SearchTraceItem, TriageList


class MultiSourceRetrieverAgent(BaseAgent):
    """Step 2: LLMを使わず SearchPlan から4経路（判例・パブコメ・e-Gov法令）を並列直接検索する非AIエージェント。"""

    _service: PublicLegalService = PrivateAttr()
    _max_per_source: int = PrivateAttr(default=12)

    def __init__(self, name: str, service: PublicLegalService, max_per_source: int = 12) -> None:
        super().__init__(name=name, description="SearchPlanに基づき公開知識DB群を並列直接検索する非AIエージェント")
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
            # 複数論点AND検索で0件だった場合は、各キーワード個別検索の結果をマージして網羅確保
            merged_items = list(res.get("items", []))
            total_hits = int(res.get("total", 0))
            if res.get("available") and total_hits == 0 and len(all_keywords) >= 2:
                seen_uris: set[str] = set()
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
            # それでも0件なら law_id のみでフォールバック検索
            if res.get("available") and not merged_items and primary_law_id:
                res = await asyncio.to_thread(
                    self._service.fsa_pc.search,
                    law_id=primary_law_id,
                    article=primary_article,
                    date_from=plan.date_from,
                    limit=self._max_per_source,
                )
                merged_items = list(res.get("items", []))
                total_hits = int(res.get("total", 0))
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
                queries=all_keywords[:4] or ([f"law:{primary_law_id}"] if primary_law_id else []),
                hits_total=total_hits,
                coverage_note=res.get("coverage_note", ""),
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

        (h_hits, h_trace), (p_hits, p_trace), (l_hits, l_trace) = await asyncio.gather(
            _search_hanrei(), _search_fsa_pc(), _search_laws()
        )

        candidates = [c.model_dump() for c in (l_hits + p_hits + h_hits)]
        traces = [t.model_dump() for t in (l_trace, p_trace, h_trace)]

        summary_msg = (
            f"[Step 2 並列検索完了] 法令={len(l_hits)}件 / パブコメ={len(p_hits)}件(総ヒット{p_trace.hits_total}) / "
            f"判例={len(h_hits)}件(総ヒット{h_trace.hits_total})"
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


class CitationGateAgent(BaseAgent):
    """Step 4c: 関所1（完全非AI）。ResearchPacket の全URI実在＆抜粋一致を検証し、DBから原文全文(full_text)を自動添付する。"""

    _service: PublicLegalService = PrivateAttr()
    _max_iterations: int = PrivateAttr(default=2)

    def __init__(self, name: str, service: PublicLegalService, max_iterations: int = 2) -> None:
        super().__init__(name=name, description="関所1: 引用URI実在検証＋原文全文(full_text)無改変自動添付")
        self._service = service
        self._max_iterations = max_iterations

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        attempt = int(ctx.session.state.get("gate:attempt") or 0) + 1

        raw = ctx.session.state.get("artifact:research_packet_raw")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as e:
                raw = None
                parse_err = f"ResearchPacket JSONパース失敗: {e}"
            else:
                parse_err = None
        else:
            parse_err = None

        if not isinstance(raw, dict):
            errors = [parse_err or "artifact:research_packet_raw が空または不正です。"]
            status = "escalated_to_human" if attempt >= self._max_iterations else "retry_needed"
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=f"[関所1 NG (試行{attempt})] {errors}")]),
                actions=EventActions(
                    state_delta={"gate:attempt": attempt, "gate:errors": errors, "gate:status": status}
                ),
            )
            return

        # Step 2 の確定 search_trace を補完（LLMの書き忘れを防止しつつ証跡を維持）
        if not raw.get("search_trace") and ctx.session.state.get("hits:search_trace"):
            raw = dict(raw)
            raw["search_trace"] = ctx.session.state["hits:search_trace"]

        try:
            packet = ResearchPacket.model_validate(raw)
        except ValidationError as e:
            errors = [f"ResearchPacket スキーマ違反: {e}"]
            status = "escalated_to_human" if attempt >= self._max_iterations else "retry_needed"
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=f"[関所1 NG (試行{attempt})] {errors}")]),
                actions=EventActions(
                    state_delta={"gate:attempt": attempt, "gate:errors": errors, "gate:status": status}
                ),
            )
            return

        ok, errors, hydrated = await asyncio.to_thread(self._service.verify_and_hydrate_packet, packet)

        if ok:
            msg = (
                f"[関所1 合格 (試行{attempt})] 全 {len(hydrated.authorities)} 件の引用URI実在＆原文一致を確認し、"
                f"DBから原文全文(full_text)を自動添付しました。"
            )
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=msg)]),
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": [],
                        "gate:status": "passed",
                        "artifact:research_packet": hydrated.model_dump(),
                    },
                ),
            )
            return

        if attempt >= self._max_iterations:
            status = "escalated_to_human"
            msg = f"[関所1 上限到達・人確認待ち (試行{attempt}/{self._max_iterations})] エラー: " + " / ".join(errors)
        else:
            status = "retry_needed"
            msg = f"[関所1 差し戻し (試行{attempt}/{self._max_iterations})] エラー: " + " / ".join(errors)

        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=msg)]),
            actions=EventActions(state_delta={"gate:attempt": attempt, "gate:errors": errors, "gate:status": status}),
        )


def build_research_pipeline(
    cfg: RuntimeConfig,
    service: PublicLegalService,
    skill_loader: SkillLoader,
    override_model: Any = None,
) -> SequentialAgent:
    """仕様5の ①調査パイプライン（SequentialAgent）を組み立てる。"""
    model = build_model(cfg, override_model=override_model)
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
        return {"hanrei": service.hanrei.coverage(), "fsa_pc": service.fsa_pc.coverage()}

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
        tools=[pub_get_text, pub_hanrei_citations, pub_law_get_article, pub_coverage_status],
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
        sub_agents=[query_planner, plan_structurer, multi_retriever, triage_selector, verify_loop],
    )
