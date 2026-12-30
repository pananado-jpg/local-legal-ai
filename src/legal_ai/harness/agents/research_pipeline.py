"""ADK ResearchPipeline (Step 1 QueryPlanner -> Step 2 non-AI MultiSourceRetriever -> Step 3 Triage -> Step 4 Loop + Gate 1)."""

from __future__ import annotations

import asyncio
import json
import re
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
from legal_ai.schemas.research import CandidateHit, LawTarget, ResearchPacket, SearchPlan, SearchTraceItem, TriageList


class AutoQueryPlannerAgent(BaseAgent):
    """Step 1 (高速ローカル推論向け非AI版): 俗語展開・法令ID解決・領域Skill判定を0.01秒で決定論的に実行する。"""

    _service: PublicLegalService = PrivateAttr()

    def __init__(self, name: str, service: PublicLegalService) -> None:
        super().__init__(name=name, description="シソーラス展開と法令ID解決を決定論的に行う非AIプランナー")
        self._service = service

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        user_text = ""
        if ctx.user_content and ctx.user_content.parts:
            user_text = "".join(getattr(p, "text", "") or "" for p in ctx.user_content.parts).strip()

        syn = self._service.synonyms.expand_text(user_text)
        expanded_terms: list[str] = []
        matched_slang: list[str] = []
        for h in syn.get("hits") or []:
            matched_slang.append(h["matched_in_query"])
            if h.get("canonical"):
                expanded_terms.append(h["canonical"])

        # 法令名・条番号の自動抽出（ローカル法令名簿9,594本で解決）
        law_targets: list[LawTarget] = []
        seen_laws: set[tuple[str, str | None]] = set()
        law_pat = re.compile(
            r"([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]{2,20}?(?:法|府令|規則|令|憲法))(?:第?([0-9〇○一二三四五六七八九十百千]+(?:の[0-9〇○一二三四五六七八九十百千]+)*)条?(?:の([0-9〇○一二三四五六七八九十百千]+))?)?"
        )
        for m in law_pat.finditer(user_text):
            r = self._service.egov.resolve(m.group(0))
            if r.get("found"):
                key = (r["law_id"], r.get("article"))
                if key not in seen_laws:
                    seen_laws.add(key)
                    law_targets.append(
                        LawTarget(
                            law_name=r.get("title") or m.group(1),
                            law_id=r["law_id"],
                            articles=[r["article"]] if r.get("article") else [],
                        )
                    )

        # 自然文から日本語実務キーワードを抽出（法令名や助詞ノイズを除去）
        cleaned = law_pat.sub(" ", user_text)
        cleaned = re.sub(
            r"(について|に関する|に関して|の要点|を調べて|調べて|教えて|要約して|確認したい|どうなっている|関連条文|金融庁|パブコメ|判例|条文|と|や|の|を|に|は|が|で|から|まで|、|。|「|」|『|』|\s)+",
            " ",
            cleaned,
        )
        keywords = [t.strip() for t in cleaned.split() if len(t.strip()) >= 2]
        for s in matched_slang:
            if s not in keywords:
                keywords.append(s)
        keywords = list(dict.fromkeys(keywords))[:6]

        # 領域Skill判定（金融規制 vs 民事判例）
        is_civil = any(
            k in user_text for k in ("民法", "損害賠償", "不法行為", "契約解除", "債務不履行", "判例")
        ) and not any(
            k in user_text
            for k in ("金融庁", "パブコメ", "銀行法", "金商法", "監督指針", "保険業法", "資金決済法", "犯収法")
        )
        domain_skill = "domain/research/civil_precedent" if is_civil else "domain/research/fsa_regulation"

        plan = SearchPlan(
            query_summary=user_text[:200],
            keywords=keywords,
            expanded_terms=list(dict.fromkeys(expanded_terms))[:6],
            semantic_query=user_text[:300],
            law_targets=law_targets[:4],
        )
        summary = (
            f"[Step 1 計画完了] キーワード={plan.keywords} / 展開語={plan.expanded_terms} / "
            f"法令={[f'{lt.law_name}({lt.law_id})' for lt in plan.law_targets]}"
        )
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=summary)]),
            actions=EventActions(
                state_delta={
                    "active_domain_skill": domain_skill,
                    "plan:search_plan": plan.model_dump(),
                    "gate:attempt": 0,
                    "gate:errors": [],
                    "gate:status": "pending",
                }
            ),
        )


class EvidenceHydratorAgent(BaseAgent):
    """Step 3 (高速ローカル推論向け非AI版): 候補から権威・関連度上位を厳選し、一次資料原文を直接精読束へ格納する。"""

    _service: PublicLegalService = PrivateAttr()
    _max_items: int = PrivateAttr(default=6)

    def __init__(self, name: str, service: PublicLegalService, max_items: int = 6) -> None:
        super().__init__(
            name=name, description="上位一次資料の原文をDB/e-Govから直接取得してLLM精読束を構築する非AIエージェント"
        )
        self._service = service
        self._max_items = max_items

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        candidates = ctx.session.state.get("hits:candidates") or []
        laws = [c for c in candidates if c.get("source_type") == "law"][:2]
        fsas = [c for c in candidates if c.get("source_type") == "fsa_pc"][:4]
        hanreis = [c for c in candidates if c.get("source_type") == "hanrei"][:2]
        selected = (laws + fsas + hanreis)[: self._max_items]

        blocks: list[str] = []
        selected_uris: list[str] = []
        hydrated_authorities: list[dict[str, Any]] = []
        for c in selected:
            uri = c["uri"]
            doc = await asyncio.to_thread(self._service.get_text, uri, 1)
            if not doc.get("found"):
                continue
            selected_uris.append(uri)
            full_t = doc.get("full_text") or ""
            if doc.get("source_type") == "fsa_pc":
                c_txt = (doc.get("comment_text") or "").strip()
                a_txt = (doc.get("answer_text") or "").strip()
                c_clip = c_txt[:350] + ("…" if len(c_txt) > 350 else "")
                a_clip = a_txt[:900] + ("…" if len(a_txt) > 900 else "")
                clip_t = (
                    f"区分: {doc.get('outcome_tag') or '?'}\n【コメントの概要】\n{c_clip}\n【金融庁の考え方】\n{a_clip}"
                )
            else:
                clip_t = full_t[:1200] + ("…" if len(full_t) > 1200 else "")
            up_list = doc.get("upcoming_amendments") or []
            up_line = ""
            if up_list:
                up_items = "; ".join(
                    f"施行予定{u.get('scheduled_enforcement_date') or '?'}: {u.get('amendment_law_title') or ''}"
                    for u in up_list[:3]
                )
                up_line = f"\n- 公布済み未施行改正({len(up_list)}件): {up_items}"
            elif doc.get("source_type") == "law":
                up_line = "\n- 公布済み未施行改正: なし（e-Gov API v2確認済）"
            blocks.append(
                f"### [{uri}] {doc.get('title') or c.get('title')}（基準日: {doc.get('as_of') or '?'}）{up_line}\n{clip_t}"
            )
            hydrated_authorities.append(
                {
                    "uri": uri,
                    "source_type": doc.get("source_type") or c.get("source_type") or "law",
                    "title": doc.get("title") or c.get("title") or uri,
                    "as_of": doc.get("as_of"),
                    "page_ref": doc.get("page_ref"),
                    "excerpt": full_t[:140],
                    "full_text": full_t,
                    "relevance": "一次資料としてDB/e-Govから直接取得・実在検証済",
                    "stance": "neutral",
                }
            )

        bundle = "\n\n---\n\n".join(blocks) if blocks else "該当する一次資料が見つかりませんでした。"
        summary = f"[Step 3 原文取得完了] 精読対象 {len(selected_uris)}件（法令={len(laws)} / パブコメ={len(fsas)} / 判例={len(hanreis)}）"
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=summary)]),
            actions=EventActions(
                state_delta={
                    "triage:list": {"selected_uris": selected_uris, "selection_reason": "権威・関連度上位の自動厳選"},
                    "evidence:deep_notes": bundle,
                    "evidence:hydrated_authorities": hydrated_authorities,
                }
            ),
        )


class AnswerCitationGateAgent(BaseAgent):
    """関所1（最終回答検証版・完全非AI）：最終回答内の全統一URI実在を機械検証し、捏造URIがあれば差し戻す。"""

    _service: PublicLegalService = PrivateAttr()
    _max_iterations: int = PrivateAttr(default=2)

    def __init__(self, name: str, service: PublicLegalService, max_iterations: int = 2) -> None:
        super().__init__(name=name, description="関所1: 最終回答内の全引用URI実在検証＋確定ResearchPacket格納")
        self._service = service
        self._max_iterations = max_iterations

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        attempt = int(ctx.session.state.get("gate:attempt") or 0) + 1
        answer_text = str(ctx.session.state.get("artifact:final_answer_draft") or "").strip()
        used_tools = bool(ctx.session.state.get("research:used_tools"))
        hydrated_auths: list[dict[str, Any]] = list(ctx.session.state.get("evidence:hydrated_authorities") or [])
        allowed_map = {a["uri"]: a for a in hydrated_auths}
        traces = list(ctx.session.state.get("hits:search_trace") or [])
        plan = ctx.session.state.get("plan:search_plan") or {}

        errors: list[str] = []
        if not answer_text:
            errors.append("回答本文が空です。一次資料に基づき日本語で回答を作成してください。")

        cited_uris = list(dict.fromkeys(re.findall(r"(?:law|fsa_pc|hanrei):[^\]\s`\)）」>]+", answer_text)))

        # 🔴 要確認（聞き返し応答）：ツール未使用かつURI引用なしの場合は正常な確認質問として素通し
        if answer_text and not used_tools and not hydrated_auths and not cited_uris:
            yield Event(
                author=self.name,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="[関所1 確認質問モード] 前提確認のためユーザーへ質問を返します。")],
                ),
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": [],
                        "gate:status": "clarification",
                        "artifact:research_packet": {
                            "query_summary": "",
                            "search_trace": [],
                            "authorities": [],
                            "missing_or_uncertain": [],
                            "hydrated": True,
                        },
                    },
                ),
            )
            return

        verified_auths: list[dict[str, Any]] = []
        for uri in cited_uris:
            if uri in allowed_map:
                verified_auths.append(allowed_map[uri])
            else:
                # 実DB/e-Govに問い合わせて実在確認（存在すれば許容＆原文添付、不実在なら即ブロック）
                doc = await asyncio.to_thread(self._service.get_text, uri, 1)
                if doc.get("found"):
                    verified_auths.append(
                        {
                            "uri": doc.get("uri", uri),
                            "source_type": doc.get("source_type", uri.split(":", 1)[0]),
                            "title": doc.get("title", uri),
                            "as_of": doc.get("as_of"),
                            "page_ref": doc.get("page_ref"),
                            "excerpt": (doc.get("full_text") or "")[:140],
                            "full_text": doc.get("full_text") or "",
                            "relevance": "実DBで実在確認・原文添付済",
                            "stance": "neutral",
                        }
                    )
                else:
                    errors.append(
                        f"URI不実在（捏造疑い）: `{uri}` はDBに存在しません。ツールで取得した実在URIのみ引用してください。"
                    )

        if hydrated_auths and not verified_auths:
            errors.append(
                "一次資料が取得されているにもかかわらず統一URI引用が1件もありません。"
                f"必ず `[uri]` 形式で引用を明記してください（候補: {', '.join(list(allowed_map.keys())[:4])}）。"
            )

        if not errors:
            packet = {
                "query_summary": plan.get("query_summary") or "",
                "search_trace": traces,
                "authorities": verified_auths or hydrated_auths,
                "missing_or_uncertain": [],
                "hydrated": True,
            }
            msg = (
                f"[関所1 合格 (試行{attempt})] 回答内の全引用URI {len(verified_auths)}件の実在を機械検証し、"
                "DBから本物の原文全文を紐付けました。"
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
                        "artifact:research_packet": packet,
                    },
                ),
            )
            return

        status = "escalated_to_human" if attempt >= self._max_iterations else "retry_needed"
        label = "上限到達・人確認待ち" if attempt >= self._max_iterations else "差し戻し"
        msg = f"[関所1 {label} (試行{attempt}/{self._max_iterations})] " + " / ".join(errors)
        packet_fallback = {
            "query_summary": plan.get("query_summary") or "",
            "search_trace": traces,
            "authorities": hydrated_auths,
            "missing_or_uncertain": errors,
            "hydrated": True,
        }
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=msg)]),
            actions=EventActions(
                state_delta={
                    "gate:attempt": attempt,
                    "gate:errors": errors,
                    "gate:status": status,
                    "artifact:research_packet": packet_fallback,
                }
            ),
        )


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


class TurnResetAgent(BaseAgent):
    """各ターンの開始時にツール呼び出し回数と関所1状態をリセットする軽量非AIエージェント。"""

    def __init__(self, name: str = "TurnReset") -> None:
        super().__init__(name=name, description="ターン状態リセット")

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        yield Event(
            author=self.name,
            actions=EventActions(
                state_delta={
                    "research:tool_calls": 0,
                    "research:used_tools": False,
                    "gate:attempt": 0,
                    "gate:errors": [],
                    "gate:status": "pending",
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
    ② 並列ツール実行ループ（法令・金融庁パブコメ・判例DB）＆十分性判断＆関連性リランキング
    ③ レポート執筆（MD・表・数式・Mermaid図）
    🛡 関所1（非AI）：全引用URIの実在を100%機械検算・捏造ブロック・原本自動紐付け
    """
    model = build_model(cfg, override_model=override_model)
    before_model = make_before_model_guard(cfg)
    before_tool = make_before_tool_guard(cfg, max_tool_calls=14)
    after_tool = make_after_tool_guard(cfg)

    def pub_expand_synonyms(query_text: str) -> dict[str, Any]:
        """金融・法務の実務俗語（例: アマ成り, 5%ルール, 銀証ファイアウォール）を synonyms.yaml で正式表記へ展開する。"""
        return service.synonyms.expand_text(query_text)

    def pub_fsa_search(
        keywords: list[str] | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
    ) -> dict[str, Any]:
        """金融庁パブコメDB（1,394案件 / 34,753 Q&A）を検索する。
        戻り値の `related_laws` にヒット群が参照する頻出法令・条文ヒントが付くため、必要に応じ pub_law_get_article で条文確認せよ。
        """
        return service.fsa_pc.search(
            keywords=keywords,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_hanrei_search(
        keywords: list[str] | None = None,
        court: str | None = None,
        division: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
    ) -> dict[str, Any]:
        """判例DB（最高裁・高裁・地裁等 68,000件超）を検索する。
        division: '民事' / '刑事' / '行政' / 'その他'。court: '最高裁' 等。
        戻り値の `related_laws` に頻出参照条文ヒントが付く。
        """
        return service.hanrei.search(
            keywords=keywords,
            court=court,
            division=division,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_hanrei_citations(hanrei_id: str) -> dict[str, Any]:
        """判例（例: 'H0000001'）の引用グラフ（先例・後続の最高裁判例・原審リンク）を取得する。"""
        return service.hanrei.get_citations(hanrei_id, max_items=10)

    def pub_law_resolve(name_or_id: str) -> dict[str, Any]:
        """法令名・略称（例: 金商法38条, 銀行法12条の2, 金商業等府令123条, 民法709条）をローカル名簿から e-Gov law_id へ解決する。"""
        return service.egov.resolve(name_or_id)

    def pub_law_get_article(law_id: str, article: str | None = None) -> dict[str, Any]:
        """e-Gov 法令API v2（ローカルキャッシュ）から law_id 指定で現行条文全文と公布済み未施行改正一覧を取得する。"""
        return service.egov.get_article(law_id=law_id, article=article, include_unenforced=True)

    def pub_get_text(uri: str, context_window: int = 1) -> dict[str, Any]:
        """統一URI（law:... / fsa_pc:... / hanrei:...）の完全な原文を取得する。重要な資料は必ず精読すること。"""
        return service.get_text(uri, context_window=context_window)

    def pub_coverage_status() -> dict[str, Any]:
        """判例DB・金融庁パブコメDBの収録状況（件数・期間・利用可否）を返す。"""
        return {"hanrei": service.hanrei.coverage(), "fsa_pc": service.fsa_pc.coverage()}

    researcher = LlmAgent(
        name="AutonomousLegalResearcher",
        model=model,
        description="企業法務・金融機関インハウス向け自律法務リサーチャー",
        instruction=skill_loader.make_instruction_provider(
            base_skill_id="core/01_research_base",
            role_appendix=(
                "## あなたの役割：企業法務・金融機関インハウス向け 自律法務リサーチャー\n"
                "以下の3ステップを自律的に実行せよ（思考は簡潔・的確に保ち、ツールは積極的に並列呼び出しすること）。\n\n"
                "### ① 目的推論 ＆ 俗語展開（3段階トリアージ）\n"
                "- **🟢 明確（目的・前提あり）**：聞き返さず即座に調査へ進む。\n"
                "- **🟡 とっかかり系（一般論・制度概要・用語の違い等）**：聞き返さずにまず全体像を一次資料付きで分かりやすく回答し、末尾に「さらに深掘りする場合の確認ポイント（業態・取引類型等）」を2〜3行添える。\n"
                "- **🔴 要確認（『自社サービスが違法か』『この契約を解除できるか』等、業態やスキームの前提次第で結論が180度変わる案件判断で前提が全く不明な場合）**：ツールを呼ばず、調査前に確認したい2〜3問だけ簡潔に質問して終了する。\n"
                "- 🟢/🟡 で調査に進む場合、実務俗語が含まれそうなら `pub_expand_synonyms` を他検索と並列で実行せよ。\n\n"
                "### ② 並列ツール実行ループ（最大2〜3ラウンド）＆ 関連性リランキング\n"
                "- 法令（`pub_law_resolve` / `pub_law_get_article`）・金融庁パブコメ（`pub_fsa_search`）・判例DB（`pub_hanrei_search`）から必要な道具を**並列に**呼び出す。\n"
                "- `pub_fsa_search` や `pub_hanrei_search` の戻り値に含まれる **`related_laws`（頻出参照条文ヒント）** を確認し、法令条文の原典確認が有益と判断すれば自律的に `pub_law_get_article` で現行条文と未施行改正を確認せよ。\n"
                "- 重要なパブコメ・判例は `pub_get_text` で原文全文を精読し、重要判例は必要に応じて `pub_hanrei_citations` で後続の最高裁判例を確認せよ。\n"
                "- 十分な一次資料が揃ったか自ら判断し、揃ったら**ユーザーの目的に対する関連性・権威（最高裁・現行条文・最新パブコメ）・新しさ**でリランキングして核となる資料（3〜8件）を厳選する。\n\n"
                "### ③ レポート執筆（厳格な一次資料根拠）\n"
                "- 構成：①結論・要点、②根拠法令・金融庁パブコメ・判例の整理（比較表やMermaid図・数式が有効な場面では積極活用）、③実務上の留意点・検索範囲と未確認事項。\n"
                "- 根拠となる一次資料には必ずツールで取得した統一URIをそのまま `[law:...]` `[fsa_pc:...]` `[hanrei:...]` 形式で併記せよ（存在しないURIを書くと直後の非AI関所1で差し戻される）。\n"
                "- DBが未配置（available=false）または検索していない領域を「該当なし」と断定せず、「未確認・要別途確認」と正直に記載せよ。"
            ),
            inject_gate_errors=True,
        ),
        tools=[
            pub_expand_synonyms,
            pub_fsa_search,
            pub_hanrei_search,
            pub_hanrei_citations,
            pub_law_resolve,
            pub_law_get_article,
            pub_get_text,
            pub_coverage_status,
        ],
        output_key="artifact:final_answer_draft",
        before_model_callback=before_model,
        before_tool_callback=before_tool,
        after_tool_callback=after_tool,
    )

    answer_gate = AnswerCitationGateAgent(
        name="CitationGate1",
        service=service,
        max_iterations=cfg.guards.max_verify_iterations,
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
