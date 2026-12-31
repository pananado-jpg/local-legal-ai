"""ADK ResearchPipeline (Step 1 QueryPlanner -> Step 2 non-AI MultiSourceRetriever -> Step 3 Triage -> Step 4 Loop + Gate 1)."""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.tools.tool_context import ToolContext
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
from legal_ai.mcp_gateway.uri import extract_uri_candidates, parse_unified_uri
from legal_ai.schemas.research import (
    AuthorityItem,
    CandidateHit,
    ResearchPacket,
    SearchPlan,
    SearchTraceItem,
    TriageList,
)

# N-3 (HIGH-1): NFKC正規化＋空白/装飾/括弧書き除去後の検査パターン
_STATUTE_ARTICLE_RE = re.compile(
    r"([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]{1,24}?(?:法|府令|規則|令|憲法))"
    r"第?([0-9〇○一二三四五六七八九十百千]+(?:の[0-9〇○一二三四五六七八九十百千]+)*)条"
    r"(?:の([0-9〇○一二三四五六七八九十百千]+))?"
)
_COURT_CASE_RE = re.compile(
    r"(?:最高裁判所|最高裁|最大判|最大決|最判|最決)(?:(?:昭和|平成|令和)[0-9〇○一二三四五六七八九十]+年|第[一二三123]小法廷)"
    r"|第[一二三123]小法廷(?:昭和|平成|令和)[0-9〇○一二三四五六七八九十]+年"
)
_FSA_CLAIM_RE = re.compile(r"金融庁(?:の考え方|パブコメ)では")
_IGNORED_SCHEMES = frozenset({"http", "https", "mailto", "tel", "ftp", "data"})


def _normalize_for_legal_scan(text: str) -> str:
    """NFKC正規化・Markdown装飾除去・法令番号の括弧書き除去・空白除去で言い回し揺れを吸収する。"""
    s = unicodedata.normalize("NFKC", text or "")
    s = re.sub(r"[*_`]+", "", s)
    s = re.sub(r"\([^)]{1,48}\)", "", s)
    s = re.sub(r"[ \t\u3000]+", "", s)
    return s


def _int_to_kanji_simple(n: int) -> str:
    if n <= 0 or n >= 1000:
        return str(n)
    digits = "〇一二三四五六七八九"
    out: list[str] = []
    h, rem = divmod(n, 100)
    t, u = divmod(rem, 10)
    if h:
        out.append(("" if h == 1 else digits[h]) + "百")
    if t:
        out.append(("" if t == 1 else digits[t]) + "十")
    if u:
        out.append(digits[u])
    return "".join(out)


def _format_article_display_and_variants(art_jp: str) -> tuple[str, list[str]]:
    """'40の2' -> ('第40条の2', ['第40条の2', '40条の2', '第四十条の二', '四十条の二']) のように正しい日本語表記と照合候補を返す。"""
    parts = [p for p in str(art_jp).split("の") if p]
    if not parts:
        return f"第{art_jp}条", [f"第{art_jp}条", f"{art_jp}条"]
    main = parts[0]
    branches = parts[1:]
    suffix = "".join(f"の{b}" for b in branches)
    display = f"第{main}条{suffix}"
    variants = [display, f"{main}条{suffix}"]
    if main.isdigit():
        k_main = _int_to_kanji_simple(int(main))
        k_suffix = "".join(f"の{_int_to_kanji_simple(int(b)) if b.isdigit() else b}" for b in branches)
        variants.extend([f"第{k_main}条{k_suffix}", f"{k_main}条{k_suffix}"])
    return display, list(dict.fromkeys(variants))


_META_STUB_RE = re.compile(r"(?:了解しました|承知しました|撤回します|修正します|引用ブロックはデータとして)")


def _resolve_statute_mention(service: PublicLegalService, raw_prefix: str, art_jp: str) -> dict[str, Any] | None:
    """「したがって銀行法」のように前置語がくっついた場合も先頭を1文字ずつ削って法令名簿と照合する。"""
    art_disp, _ = _format_article_display_and_variants(art_jp)
    for i in range(len(raw_prefix)):
        cand = raw_prefix[i:]
        if len(cand) < 2:
            break
        res = service.egov.resolve(f"{cand}{art_disp}")
        if res.get("found") and res.get("article"):
            return res
    return None


def _session_id_from_tool_context(tool_context: ToolContext | None) -> str | None:
    if tool_context is None:
        return None
    sess = getattr(tool_context, "session", None)
    if sess is not None and getattr(sess, "id", None):
        return str(sess.id)
    inv = getattr(tool_context, "_invocation_context", None)
    if inv is not None and getattr(getattr(inv, "session", None), "id", None):
        return str(inv.session.id)
    return None


def _build_packet_dict(
    *,
    query_summary: str,
    gate_status: str,
    traces: list[dict[str, Any]],
    authorities: list[dict[str, Any]],
    missing_or_uncertain: list[str],
    hydrated: bool,
) -> dict[str, Any]:
    """必ず Pydantic ResearchPacket スキーマに準拠した辞書を返す (S-3)。"""
    trace_models: list[SearchTraceItem] = []
    for t in traces:
        if isinstance(t, SearchTraceItem):
            trace_models.append(t)
        elif isinstance(t, dict):
            try:
                trace_models.append(SearchTraceItem.model_validate(t))
            except ValidationError:
                pass
    auth_models: list[AuthorityItem] = []
    for a in authorities:
        if isinstance(a, AuthorityItem):
            auth_models.append(a)
        elif isinstance(a, dict):
            try:
                auth_models.append(
                    AuthorityItem(
                        uri=str(a.get("uri") or ""),
                        source_type=str(a.get("source_type") or "law"),
                        title=str(a.get("title") or a.get("uri") or ""),
                        as_of=a.get("as_of"),
                        law_revision_id=a.get("law_revision_id"),
                        page_ref=a.get("page_ref"),
                        excerpt=str(a.get("excerpt") or ""),
                        relevance=str(a.get("relevance") or "実DBで実在確認・原文添付済"),
                        full_text=a.get("full_text"),
                    )
                )
            except ValidationError:
                pass
    pkt = ResearchPacket(
        packet_id=f"PKT-{uuid.uuid4().hex[:8]}",
        query_summary=query_summary[:300],
        gate_status=gate_status,
        search_trace=trace_models,
        authorities=auth_models,
        missing_or_uncertain=missing_or_uncertain,
        hydrated=hydrated,
    )
    return pkt.model_dump()


class AnswerCitationGateAgent(BaseAgent):
    """関所1（最終回答検証版・完全非AI）：全引用URIの実在・未知スキーム・無引用・通信障害を厳格に機械検証する。"""

    _service: PublicLegalService = PrivateAttr()
    _max_iterations: int = PrivateAttr(default=2)

    def __init__(self, name: str, service: PublicLegalService, max_iterations: int = 2) -> None:
        super().__init__(
            name=name,
            description="関所1: 最終回答内の全引用URI実在検証＋確定ResearchPacket格納",
        )
        self._service = service
        self._max_iterations = max_iterations

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        attempt = int(ctx.session.state.get("gate:attempt") or 0) + 1
        answer_text = str(ctx.session.state.get("artifact:final_answer_draft") or "").strip()
        used_tools = bool(ctx.session.state.get("research:used_tools"))
        any_hits = bool(ctx.session.state.get("research:any_hits"))
        seen_uris: list[str] = list(ctx.session.state.get("research:seen_uris") or [])
        hydrated_auths: list[dict[str, Any]] = list(ctx.session.state.get("evidence:hydrated_authorities") or [])
        allowed_map = {a["uri"]: a for a in hydrated_auths}
        traces = list(
            ctx.session.state.get("hits:search_trace") or ctx.session.state.get("research:search_traces") or []
        )
        plan = ctx.session.state.get("plan:search_plan") or {}
        query_summary = str(plan.get("query_summary") or "")
        if not query_summary and ctx.user_content and ctx.user_content.parts:
            query_summary = "".join(getattr(p, "text", "") or "" for p in ctx.user_content.parts).strip()[:200]

        errors: list[str] = []
        network_errors: list[str] = []
        prev_draft = str(ctx.session.state.get("gate:first_draft") or "")
        if not answer_text:
            errors.append("回答本文が空です。一次資料に基づき日本語で完全な調査レポートを作成してください。")
        elif (
            attempt >= 2
            and prev_draft
            and len(answer_text) < 450
            and len(answer_text) < len(prev_draft) * 0.45
            and _META_STUB_RE.search(answer_text)
        ):
            # 2周目で「了解しました・撤回します・修正します」だけのメタ謝罪メモを出力して1周目レポートを潰す事故を防ぐ
            errors.append(
                "修正報告や撤回メモだけが出力されています。ユーザーに見える最終回答はこの1通のみのため、前回の調査内容を踏まえた完全な最終レポート全文を最初から最後まで清書して出力してください。"
            )

        # N-3: 括弧種別 ([...], 【...】)・大文字小文字を問わず未知スキームURIをすべて検出
        supported_schemes = self._service.registry.schemes()
        all_candidates = extract_uri_candidates(answer_text)

        cited_uris: list[str] = []
        for tok in all_candidates:
            scheme = tok.split(":", 1)[0].lower()
            if scheme in _IGNORED_SCHEMES:
                continue
            if scheme not in supported_schemes:
                errors.append(
                    f"未対応・不実在スキームURI: `[{tok}]` は接続済みソース（{', '.join(sorted(supported_schemes))}）に存在しません。実在する取得済みURIのみ引用してください。"
                )
            else:
                cited_uris.append(tok)

        norm_answer = _normalize_for_legal_scan(answer_text)
        makes_legal_claim = bool(
            _STATUTE_ARTICLE_RE.search(norm_answer)
            or _COURT_CASE_RE.search(norm_answer)
            or _FSA_CLAIM_RE.search(norm_answer)
        )

        # 🔴 要確認（聞き返し応答）：ツール未使用かつURI引用なしの場合
        if answer_text and not errors and not used_tools and not hydrated_auths and not cited_uris:
            has_question = (
                ("？" in answer_text)
                or ("?" in answer_text)
                or ("確認" in answer_text)
                or ("教えてください" in answer_text)
            )
            if has_question and not makes_legal_claim:
                pkt = _build_packet_dict(
                    query_summary=query_summary,
                    gate_status="clarification",
                    traces=traces,
                    authorities=[],
                    missing_or_uncertain=[],
                    hydrated=True,
                )
                yield Event(
                    author=self.name,
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text="前提確認のため確認質問を返します。")],
                    ),
                    actions=EventActions(
                        escalate=True,
                        state_delta={
                            "gate:attempt": attempt,
                            "gate:errors": [],
                            "gate:status": "clarification",
                            "artifact:research_packet": pkt,
                        },
                    ),
                )
                return
            errors.append(
                "ツール検索を行わずに法的回答が生成されています。必ず一次資料ツール（pub_law_get_article / pub_fsa_search / pub_hanrei_search）で根拠を確認し、統一URIを併記してください。"
            )

        verified_auths: list[dict[str, Any]] = []
        for uri in cited_uris:
            if uri in allowed_map:
                verified_auths.append(allowed_map[uri])
                continue
            doc = await asyncio.to_thread(self._service.get_text, uri, 1)
            if doc.get("found"):
                verified_auths.append(
                    {
                        "uri": doc.get("uri", uri),
                        "source_type": doc.get("source_type", uri.split(":", 1)[0]),
                        "title": doc.get("title", uri),
                        "as_of": doc.get("as_of"),
                        "law_revision_id": doc.get("law_revision_id"),
                        "page_ref": doc.get("page_ref"),
                        "excerpt": (doc.get("full_text") or "")[:140],
                        "full_text": doc.get("full_text") or "",
                        "relevance": "実DBで実在確認・原文添付済",
                    }
                )
            elif doc.get("error_kind") == "network":
                network_errors.append(f"検証通信エラー: `{uri}` ({doc.get('error', 'network_error')})")
            else:
                errors.append(
                    f"URI不実在（捏造疑い）: `{uri}` はDBに存在しません。ツールで取得した実在URIのみ引用してください。"
                )

        # ツールで一次資料がヒットしているのに引用URIが0件なら即ブロック (C-4)
        if (hydrated_auths or any_hits or seen_uris) and not verified_auths and not network_errors:
            sample_uris = (list(allowed_map.keys()) or seen_uris)[:4]
            errors.append(
                "一次資料が取得されているにもかかわらず統一URI引用が1件もありません。"
                f"必ず `[uri]` 形式で引用を明記してください（取得済み候補: {', '.join(sample_uris)}）。"
            )

        # N-3: ツール実行0件ヒット応答でも、未検証の法令条文・最高裁判例等を断定していたら即ブロック
        if not verified_auths and not network_errors and makes_legal_claim:
            errors.append(
                "検証済みURIが0件のまま法令条文・判例・金融庁見解に言及しています。根拠URIを取得して併記するか、該当なしである旨のみ回答してください。"
            )

        # N-3 (HIGH-1): 本文で具体的な「〇〇法第X条」や最高裁判例に言及している場合、対応URIまたは検証済み一次資料内での言及を要求
        if verified_auths and not network_errors:
            verified_law_articles: set[tuple[str, str]] = set()
            has_verified_hanrei = False
            verified_text_blob = _normalize_for_legal_scan(
                "\n".join(str(a.get("full_text") or "") for a in verified_auths)
            )
            for a in verified_auths:
                p_uri = parse_unified_uri(str(a.get("uri") or ""), allowed_schemes=supported_schemes)
                if p_uri.get("scheme") == "law" and p_uri.get("law_id") and p_uri.get("article"):
                    verified_law_articles.add((p_uri["law_id"], str(p_uri["article"]).replace("_", "-")))
                elif p_uri.get("scheme") == "hanrei":
                    has_verified_hanrei = True

            checked_mentions: set[tuple[str, str]] = set()
            for m in _STATUTE_ARTICLE_RE.finditer(norm_answer):
                art_jp = m.group(2) + (f"の{m.group(3)}" if m.group(3) else "")
                resolved = _resolve_statute_mention(self._service, m.group(1), art_jp)
                if not resolved:
                    continue
                lid = str(resolved["law_id"])
                art_norm = str(resolved["article"]).replace("_", "-")
                if (lid, art_norm) in checked_mentions:
                    continue
                checked_mentions.add((lid, art_norm))
                if (lid, art_norm) in verified_law_articles:
                    continue
                art_disp, art_variants = _format_article_display_and_variants(art_jp)
                if any(v in verified_text_blob for v in art_variants):
                    continue
                errors.append(
                    f"条文根拠未確認: 「{resolved.get('title') or m.group(1)}{art_disp}」に言及していますが、"
                    f"該当条文URI (`[law:{lid}#{art_norm}]`) の実在が検証されていません。`pub_law_get_article` で実条文を取得して引用してください。"
                )

            if not has_verified_hanrei:
                for cm in _COURT_CASE_RE.finditer(norm_answer):
                    case_ref = cm.group(0)
                    if case_ref not in verified_text_blob:
                        errors.append(
                            f"判例根拠未確認: 「{case_ref}」に言及していますが、該当判例の統一URI (`[hanrei:...]`) の実在が検証されていません。`pub_hanrei_search` で確認してください。"
                        )
                        break

        # 捏造エラーは無いが、外部API通信障害等で検証不能なURIがある場合は `verification_unavailable` と明示
        if not errors and network_errors:
            pkt = _build_packet_dict(
                query_summary=query_summary,
                gate_status="verification_unavailable",
                traces=traces,
                authorities=verified_auths or hydrated_auths,
                missing_or_uncertain=network_errors,
                hydrated=False,
            )
            msg = "通信エラーのため一部引用URIの実在検証が完了できませんでした: " + " / ".join(network_errors)
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=msg)]),
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": network_errors,
                        "gate:status": "verification_unavailable",
                        "artifact:research_packet": pkt,
                    },
                ),
            )
            return

        if not errors:
            # ツール実行したが全DBで0件ヒットだった場合（正常な該当なし応答）
            gate_st = "passed" if verified_auths else "no_hits"
            pkt = _build_packet_dict(
                query_summary=query_summary,
                gate_status=gate_st,
                traces=traces,
                authorities=verified_auths or hydrated_auths,
                missing_or_uncertain=[] if verified_auths else ["ローカルDB・e-Gov検索で該当資料なし"],
                hydrated=True,
            )
            msg = (
                f"全引用URI {len(verified_auths)}件の実在・原文照合を完了しました。"
                if verified_auths
                else "該当資料なし（未確認引用なし）を確認しました。"
            )
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=msg)]),
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": [],
                        "gate:status": gate_st,
                        "artifact:research_packet": pkt,
                    },
                ),
            )
            return

        all_errs = errors + network_errors
        status = "escalated_to_human" if attempt >= self._max_iterations else "retry_needed"
        label = "要確認" if attempt >= self._max_iterations else "追加確認・再執筆"
        msg = f"引用チェック（{label} {attempt}/{self._max_iterations}）: " + " / ".join(all_errs)
        pkt_fallback = _build_packet_dict(
            query_summary=query_summary,
            gate_status=status,
            traces=traces,
            authorities=verified_auths or hydrated_auths,
            missing_or_uncertain=all_errs,
            hydrated=False,
        )
        delta: dict[str, Any] = {
            "gate:attempt": attempt,
            "gate:errors": all_errs,
            "gate:status": status,
            "artifact:research_packet": pkt_fallback,
        }
        if attempt == 1 and answer_text:
            delta["gate:first_draft"] = answer_text
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=msg)]),
            actions=EventActions(state_delta=delta),
        )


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


class CitationGateAgent(BaseAgent):
    """Step 4c: 関所1（完全非AI）。ResearchPacket の全URI実在＆抜粋一致を検証し、DBから原文全文(full_text)を自動添付する。"""

    _service: PublicLegalService = PrivateAttr()
    _max_iterations: int = PrivateAttr(default=2)

    def __init__(self, name: str, service: PublicLegalService, max_iterations: int = 2) -> None:
        super().__init__(
            name=name,
            description="関所1: 引用URI実在検証＋原文全文(full_text)無改変自動添付",
        )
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
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=f"[関所1 NG (試行{attempt})] {errors}")],
                ),
                actions=EventActions(
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": errors,
                        "gate:status": status,
                    }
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
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=f"[関所1 NG (試行{attempt})] {errors}")],
                ),
                actions=EventActions(
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": errors,
                        "gate:status": status,
                    }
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
            actions=EventActions(
                state_delta={
                    "gate:attempt": attempt,
                    "gate:errors": errors,
                    "gate:status": status,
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
                    "research:seen_uris": [],
                    "research:any_hits": False,
                    "research:search_traces": [],
                    "gate:attempt": 0,
                    "gate:errors": [],
                    "gate:status": "pending",
                    "gate:first_draft": "",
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
    before_tool = make_before_tool_guard(cfg, max_tool_calls=20, retry_bonus_calls=6)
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
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融庁パブコメDB（1,394案件 / 34,753 Q&A）を検索する。
        戻り値の `related_laws` にヒット群が参照する頻出法令・条文ヒントが付くため、必要に応じ pub_law_get_article で条文確認せよ。
        """
        return service.search_fsa_pc(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_fsa_gl_search(
        keywords: list[str] | None = None,
        doc_slug: str | None = None,
        sector: str | None = None,
        node_role: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融庁監督指針・事務ガイドライン・開示ガイドラインDB（57文書 / 5,376セクション）を検索する。
        node_role: 'checkpoints'(主な着眼点) / 'supervision_method'(監督手法) / 'significance'(意義) / 'notes'(留意事項) 等で絞込可。
        """
        return service.search_fsa_gl(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            doc_slug=doc_slug,
            sector=sector,
            node_role=node_role,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_fsa_qa_search(
        keywords: list[str] | None = None,
        doc_slug: str | None = None,
        sector: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融庁公式Q&A/FAQ DB（30文書 / 1,414問：TOB・大量保有・バーゼル自己資本/流動性/TLAC・AML/CFT・eKYC・個人情報・投資信託・貸金/立替・企業価値担保権等）を検索する。"""
        return service.search_fsa_qa(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            doc_slug=doc_slug,
            sector=sector,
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
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """判例DB（最高裁・高裁・地裁等 68,000件超）を検索する。
        division: '民事' / '刑事' / '行政' / 'その他'。court: '最高裁' 等。
        戻り値の `related_laws` に頻出参照条文ヒントが付く。
        """
        return service.search_hanrei(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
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
        """統一URI（law:... / fsa_gl:... / fsa_qa:... / fsa_pc:... / hanrei:...）の完全な原文を取得する。重要な資料は必ず精読すること。"""
        return service.get_text(uri, context_window=context_window)

    def pub_coverage_status() -> dict[str, Any]:
        """判例DB・金融庁パブコメDB・監督指針DB・公式Q&A DBの収録状況（件数・期間・利用可否）を返す。"""
        return {
            "hanrei": service.hanrei.coverage(),
            "fsa_pc": service.fsa_pc.coverage(),
            "fsa_gl": service.fsa_gl.coverage(),
            "fsa_qa": service.fsa_qa.coverage(),
        }

    researcher = LlmAgent(
        name="AutonomousLegalResearcher",
        model=model,
        description="企業法務・金融機関インハウス向け自律法務リサーチャー",
        instruction=skill_loader.make_instruction_provider(
            base_skill_id=None,
            role_appendix=(
                "## あなたの役割：企業法務・金融機関インハウス向け 自律法務リサーチャー\n"
                "以下の3ステップを自律的に実行せよ（思考は簡潔・的確に保ち、ツールは積極的に並列呼び出しすること）。\n\n"
                "### ① 目的推論 ＆ 俗語展開（3段階トリアージ）\n"
                "- **🟢 明確（目的・前提あり）**：聞き返さず即座に調査へ進む。\n"
                "- **🟡 とっかかり系（一般論・制度概要・用語の違い等）**：聞き返さずにまず全体像を一次資料付きで分かりやすく回答し、末尾に「さらに深掘りする場合の確認ポイント（業態・取引類型等）」を2〜3行添える。\n"
                "- **🔴 要確認（『自社サービスが違法か』『この契約を解除できるか』等、業態やスキームの前提次第で結論が180度変わる案件判断で前提が全く不明な場合）**：ツールを呼ばず、調査前に確認したい2〜3問だけ簡潔に質問して終了する。\n"
                "- 🟢/🟡 で調査に進む場合、実務俗語が含まれそうなら `pub_expand_synonyms` を他検索と並列で実行せよ。\n\n"
                "### ② 並列ツール実行ループ（最大2〜3ラウンド）＆ 関連性リランキング\n"
                "- 法令（`pub_law_resolve` / `pub_law_get_article`）・金融庁監督指針・ガイドライン（`pub_fsa_gl_search`）・金融庁公式Q&A/FAQ（`pub_fsa_qa_search`）・金融庁パブコメ（`pub_fsa_search`）・判例DB（`pub_hanrei_search`）から必要な道具を**並列に**呼び出す。\n"
                '- **検索キーワードのコツ**：1〜2語の短い名詞（例：`["最良執行"]`, `["適合性原則"]`, `["外部委託"]`）で検索し、長文フレーズや余分な助詞を詰め込まないこと。\n'
                "- 金融機関の態勢整備・業規制・開示・AML・バーゼル・TOB・大量保有等の論点では、法令だけでなく **監督指針（`pub_fsa_gl_search`）と公式Q&A（`pub_fsa_qa_search`）** も積極的に並列検索せよ。\n"
                "- 検索ツールの戻り値に含まれる **`related_laws`（頻出参照条文ヒント）** を確認し、法令条文の原典確認が有益と判断すれば自律的に `pub_law_get_article` で現行条文と未施行改正を確認せよ。\n"
                "- 重要な資料は上位3〜5件に絞って `pub_get_text` で原文全文を精読し、重要判例は必要に応じて `pub_hanrei_citations` で後続の最高裁判例を確認せよ。\n"
                "- 十分な一次資料が揃ったら**関連性・権威（最高裁・現行条文・監督指針・公式Q&A・最新パブコメ）・新しさ**で厳選（3〜8件）して執筆へ移る。\n\n"
                "### ③ レポート執筆（厳格な一次資料根拠・自然な法務文書）\n"
                "- 構成：①結論・要点、②根拠法令・監督指針・公式Q&A・パブコメ・判例の整理（比較表やMermaid図・数式が有効な場面では積極活用）、③実務上の留意点・未確認事項。\n"
                "- 根拠となる一次資料には必ずツールで取得した統一URIをそのまま `[law:...]` `[fsa_gl:...]` `[fsa_qa:...]` `[fsa_pc:...]` `[hanrei:...]` 形式で併記せよ。\n"
                "- **内部用語の禁止**：ユーザー向け回答には「引用ゲート」「関所」「ResearchPacket」「引用ブロック」「ツール呼び出し上限」「了解しました」等のシステム内部の仕組み・ツール名・メタ応答を**絶対に書かないこと**。法務調査レポート本体のみを自然な日本語で出力せよ。\n"
                "- DBが未配置（available=false）または検索していない領域を「該当なし」と断定せず、「未確認・要別途確認」と正直に記載せよ。"
            ),
            inject_gate_errors=True,
        ),
        tools=[
            pub_expand_synonyms,
            pub_fsa_gl_search,
            pub_fsa_qa_search,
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
