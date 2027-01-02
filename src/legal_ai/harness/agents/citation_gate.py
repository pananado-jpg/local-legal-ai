"""Deterministic & Neuro-Symbolic Citation Verification Gate Agents (ADK BaseAgent)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types
from pydantic import PrivateAttr, ValidationError

from legal_ai.config import RuntimeConfig
from legal_ai.harness.callbacks.guards import get_session_handle_map
from legal_ai.harness.citation_scanner import (
    _ANY_ARTICLE_RE,
    _COURT_CASE_RE,
    _FSA_CLAIM_RE,
    _IGNORED_SCHEMES,
    _META_STUB_RE,
    _STATUTE_ARTICLE_RE,
    _build_packet_dict,
    _expand_citation_handles,
    _extract_verified_law_articles,
    _has_legal_conclusion,
    _is_case_verified,
    _is_pure_clarification,
    _is_uri_seen,
    _normalize_for_legal_scan,
)
from legal_ai.harness.statute_extractor import verify_statute_mentions
from legal_ai.mcp_gateway.egov_client import normalize_article_key
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService
from legal_ai.mcp_gateway.uri import extract_uri_candidates, parse_unified_uri
from legal_ai.schemas.research import ResearchPacket


def _build_authority_dict(doc: dict[str, Any], uri: str) -> dict[str, Any]:
    """H-3: Single canonical authority-dict builder for cited and supplementary items (never mislabels web as DB-verified)."""
    st = str(doc.get("source_type") or (uri.split(":", 1)[0] if ":" in uri else "law"))
    full_txt = str(doc.get("full_text") or "")
    return {
        "uri": str(doc.get("uri") or uri),
        "source_type": st,
        "title": str(doc.get("title") or uri),
        "court_name": doc.get("court_name"),
        "as_of": doc.get("as_of"),
        "law_revision_id": doc.get("law_revision_id"),
        "page_ref": doc.get("page_ref"),
        "excerpt": full_txt[:140],
        "full_text": full_txt,
        "statute_refs": [] if st == "web" else (doc.get("statute_refs") or []),
        "relevance": ("Web参考情報（外部サイト・一次資料外）" if st == "web" else "実DBで実在確認・原文添付済"),
    }


def _collect_supplementary_authorities(
    service: PublicLegalService,
    cited_auths: list[dict[str, Any]],
    deep_uris: list[str],
    *,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """H-2 & M-2: 同一ターン内で精読完了した未引用資料を `supplementary_authorities` として別枠収集する。
    `authorities`・引用件数・`has_primary`・`hydrated` には絶対に混入させず、個別取得エラーも安全にスキップする。
    """
    remaining = limit - len(cited_auths)
    if not deep_uris or remaining <= 0:
        return []
    seen = {str(a.get("uri") or "") for a in cited_auths if a.get("uri")}
    primary_deep = [u for u in deep_uris if isinstance(u, str) and not u.startswith("web:")]
    web_deep = [u for u in deep_uris if isinstance(u, str) and u.startswith("web:")]
    supp: list[dict[str, Any]] = []
    for u in primary_deep + web_deep:
        if len(supp) >= remaining:
            break
        if u in seen:
            continue
        try:
            doc = service.get_text(u, context_window=0)
        except Exception:
            continue
        if isinstance(doc, dict) and doc.get("found"):
            supp.append(_build_authority_dict(doc, u))
            seen.add(u)
    return supp


class AnswerCitationGateAgent(BaseAgent):
    """関所1（Neuro-Symbolic 引用検証）：
    - `[S1]` 参照ハンドルを実URIへ決定論展開（15桁ID誤記を構造的に根絶）
    - 全引用URIの実在・取得実績・直接隣接する明示条文を100%決定論検証
    - 省略表記・後置法令名・見出しまたぎ等の文脈依存条文は軽量構造化抽出（LLM）→ 決定論照合のハイブリッドで検証
    """

    _service: PublicLegalService = PrivateAttr()
    _max_iterations: int = PrivateAttr(default=2)
    _cfg: RuntimeConfig | None = PrivateAttr(default=None)
    _statute_extractor_fn: Callable[[str, list[str]], list[dict[str, Any]] | None] | None = PrivateAttr(default=None)

    def __init__(
        self,
        name: str,
        service: PublicLegalService,
        max_iterations: int = 2,
        cfg: RuntimeConfig | None = None,
        statute_extractor_fn: (Callable[[str, list[str]], list[dict[str, Any]] | None] | None) = None,
    ) -> None:
        super().__init__(
            name=name,
            description="関所1: 最終回答内の全引用URI・参照ハンドル・条文根拠検証＋確定ResearchPacket格納",
        )
        self._service = service
        self._max_iterations = max_iterations
        self._cfg = cfg
        self._statute_extractor_fn = statute_extractor_fn

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        attempt = int(ctx.session.state.get("gate:attempt") or 0) + 1
        raw_answer_text = str(ctx.session.state.get("artifact:final_answer_draft") or "").strip()
        # H1: Merge thread-safe per-session handle registry with state handle map so parallel tool calls never collide
        sess_id = str(getattr(ctx.session, "id", "") or "")
        handle_to_uri: dict[str, str] = dict(get_session_handle_map(sess_id))
        for k, v in dict(ctx.session.state.get("research:handle_to_uri") or {}).items():
            handle_to_uri.setdefault(k, v)
        answer_text, _, unknown_handles = _expand_citation_handles(raw_answer_text, handle_to_uri)
        used_tools = bool(ctx.session.state.get("research:used_tools"))
        search_executed = bool(ctx.session.state.get("research:search_executed"))
        unavailable_sources: list[str] = list(ctx.session.state.get("research:unavailable_sources") or [])
        any_hits = bool(ctx.session.state.get("research:any_hits"))
        seen_uris: list[str] = list(ctx.session.state.get("research:seen_uris") or [])
        deep_uris: list[str] = list(ctx.session.state.get("research:deep_uris") or [])
        hydrated_auths: list[dict[str, Any]] = list(ctx.session.state.get("evidence:hydrated_authorities") or [])
        allowed_map = {a["uri"]: a for a in hydrated_auths}
        seen_set = set(seen_uris) | set(allowed_map.keys())
        traces = list(
            ctx.session.state.get("hits:search_trace") or ctx.session.state.get("research:search_traces") or []
        )
        plan = ctx.session.state.get("plan:search_plan") or {}
        query_summary = str(plan.get("query_summary") or "")
        if not query_summary and ctx.user_content and ctx.user_content.parts:
            query_summary = "".join(getattr(p, "text", "") or "" for p in ctx.user_content.parts).strip()[:200]

        errors: list[str] = []
        network_errors: list[str] = []
        for uh in unknown_handles:
            errors.append(
                f"未取得参照番号: `[{uh}]` は本ターンのツール検索で割り当てられていません。ツールが返した `ref`（`[S1]` 等）のみ使用してください。"
            )
        prev_draft = str(ctx.session.state.get("gate:first_draft") or "")
        is_meta_stub = bool(
            attempt >= 2
            and prev_draft
            and len(answer_text) < 450
            and len(answer_text) < len(prev_draft) * 0.45
            and _META_STUB_RE.search(answer_text)
        )
        if not answer_text:
            errors.append("回答本文が空です。一次資料に基づき日本語で完全な調査レポートを作成してください。")
        elif is_meta_stub:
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
            or _ANY_ARTICLE_RE.search(norm_answer)
            or _COURT_CASE_RE.search(norm_answer)
            or _FSA_CLAIM_RE.search(norm_answer)
        )
        makes_definitive_claim = _has_legal_conclusion(answer_text)

        # 🔴 要確認（聞き返し応答）：ツール未使用かつURI引用なしの場合 (R2-6)
        if answer_text and not errors and not used_tools and not hydrated_auths and not cited_uris:
            if not makes_legal_claim and _is_pure_clarification(answer_text):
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
                    content=None,
                    actions=EventActions(
                        escalate=True,
                        state_delta={
                            "gate:attempt": attempt,
                            "gate:errors": [],
                            "gate:status": "clarification",
                            "gate:ui_notice": "前提確認のため確認質問を返します。",
                            "artifact:final_answer": answer_text,
                            "artifact:research_packet": pkt,
                        },
                    ),
                )
                return
            errors.append(
                "ツール検索を行わずに法的回答・断定が生成されています。必ず一次資料ツール（pub_law_get_article / pub_fsa_gl_search / pub_fsa_qa_search / pub_fsa_search / pub_hanrei_search）で根拠を確認し、統一URIを併記してください。"
            )

        verified_auths: list[dict[str, Any]] = []
        for uri in cited_uris:
            if uri in allowed_map:
                verified_auths.append(allowed_map[uri])
                continue
            # C-3 & R2-9: 本ターンで実際にツール取得したURI（版・段落含む）のみ引用許可
            if not _is_uri_seen(uri, seen_set, supported_schemes):
                errors.append(
                    f"未取得URI引用: `{uri}` は本ターンのツール検索・原文取得で取得されていません。記憶から補完せず、必ずツールで取得して内容を確認したURIのみ引用してください。"
                )
                continue
            doc = await asyncio.to_thread(self._service.get_text, uri, 1)
            if doc.get("found"):
                verified_auths.append(_build_authority_dict(doc, uri))
            elif doc.get("error_kind") in ("network", "offline", "db_unavailable"):
                network_errors.append(
                    f"検証不能（ソース未接続/通信エラー）: `{uri}` ({doc.get('error', doc.get('error_kind'))})"
                )
            else:
                errors.append(
                    f"URI不実在（捏造疑い）: `{uri}` はDBに存在しません。ツールで取得した実在URIのみ引用してください。"
                )

        # C2: Separate authoritative primary sources from external untrusted web references
        primary_auths = [a for a in verified_auths if str(a.get("source_type") or "") != "web"]
        web_auths = [a for a in verified_auths if str(a.get("source_type") or "") == "web"]

        # ツールで一次資料がヒットしているのに引用URIが0件なら即ブロック (C-4)
        if (hydrated_auths or any_hits or seen_uris) and not verified_auths and not network_errors:
            sample_uris = (list(allowed_map.keys()) or seen_uris)[:4]
            errors.append(
                "一次資料が取得されているにもかかわらず統一URI引用が1件もありません。"
                f"必ず `[uri]` 形式で引用を明記してください（取得済み候補: {', '.join(sample_uris)}）。"
            )

        # H-1 & R2-7: メタツールのみで検索未実行、または一部ソース未接続のまま0件確定する抜け道を遮断
        if used_tools and not search_executed and not primary_auths and not hydrated_auths and not network_errors:
            if unavailable_sources:
                network_errors.append(
                    "接続可能な一次資料DBが利用できないため検索を完了できませんでした: "
                    + ", ".join(unavailable_sources)
                )
            else:
                errors.append(
                    "一次資料の検索ツール（法令・監督指針・公式Q&A・パブコメ・判例）が実行されていません。必ず実際に検索してから回答してください。"
                )

        if not primary_auths and unavailable_sources and not network_errors:
            network_errors.append(
                "一部ソースが未接続または利用不可のため該当なしと断定できません: " + ", ".join(unavailable_sources)
            )

        # R2-5 & C2: 検証済み一次資料が0件のまま法的断定や条文・判例言及をして passed/no_hits へ逃げる経路を完全遮断（Web参考情報のみでも不可）
        if not primary_auths and (makes_legal_claim or makes_definitive_claim):
            if web_auths:
                errors.append(
                    "検証済みの一次資料（法令・監督指針・公式Q&A・パブコメ・判例）が0件のまま、Web参考情報のみで法的結論や条文・判例に言及しています。必ず一次資料ツールで原典を確認して併記してください。"
                )
            else:
                errors.append(
                    "検証済みURIが0件のまま法的結論・法令条文・判例・金融庁見解に言及しています。根拠URIを取得して併記するか、該当なし・未確認である旨のみ回答してください。"
                )

        # R2-1..R2-4 & R2-8 & C2: 条文・判例の裏付け検証は非Web一次資料(primary_auths)のみで行う（Web記事による架空条文のロンダリングを完全防止）
        if verified_auths or network_errors:
            verified_law_articles = _extract_verified_law_articles(self._service, primary_auths, supported_schemes)
            verified_text_blob = _normalize_for_legal_scan(
                "\n".join(str(a.get("full_text") or "") for a in primary_auths)
            )
            # 通信エラーで未検証だった law: URI は同一 (law_id, article) に限り捏造エラーとの重複を避ける
            network_law_pairs: set[tuple[str, str]] = set()
            for uri in cited_uris:
                if any(uri in ne for ne in network_errors):
                    pu = parse_unified_uri(uri, allowed_schemes=supported_schemes)
                    if pu.get("scheme") == "law" and pu.get("law_id") and pu.get("article"):
                        ak = normalize_article_key(str(pu["article"])) or str(pu["article"])
                        network_law_pairs.add((str(pu["law_id"]), ak.replace("_", "-")))

            # Neuro-Symbolic（LLM構造化抽出＋純粋な決定論照合）を Research/Writing 共通エンジンへ委譲
            errors.extend(
                await asyncio.to_thread(
                    verify_statute_mentions,
                    self._service,
                    answer_text,
                    verified_law_articles=verified_law_articles,
                    verified_text_blob=verified_text_blob,
                    network_law_pairs=network_law_pairs,
                    primary_auths=primary_auths,
                    cfg=self._cfg,
                    statute_extractor_fn=self._statute_extractor_fn,
                )
            )

            # R2-4: 判例言及は1件ずつ裁判所・年月日で厳格検証（他判例引用による一括免除を廃止）
            seen_case_refs: set[str] = set()
            for cm in _COURT_CASE_RE.finditer(norm_answer):
                case_ref = cm.group(0)
                if case_ref in seen_case_refs:
                    continue
                seen_case_refs.add(case_ref)
                if not _is_case_verified(case_ref, primary_auths, verified_text_blob):
                    errors.append(
                        f"判例根拠未確認: 「{case_ref}」に言及していますが、該当判例の統一URI (`[hanrei:...]`) の実在・言渡日が検証されていません。`pub_hanrei_search` で確認してください。"
                    )

        # 捏造エラーは無いが、外部API通信障害・DB未接続等で検証不能なURIがある場合は `verification_unavailable` と明示
        if not errors and network_errors:
            base_auths = verified_auths or hydrated_auths
            supp_auths = await asyncio.to_thread(
                _collect_supplementary_authorities, self._service, base_auths, deep_uris
            )
            pkt = _build_packet_dict(
                query_summary=query_summary,
                gate_status="verification_unavailable",
                traces=traces,
                authorities=base_auths,
                supplementary_authorities=supp_auths,
                missing_or_uncertain=network_errors,
                hydrated=False,
            )
            msg = "ソース未接続または通信エラーのため一部引用URIの実在検証が完了できませんでした: " + " / ".join(
                network_errors
            )
            yield Event(
                author=self.name,
                content=None,
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": network_errors,
                        "gate:status": "verification_unavailable",
                        "gate:ui_notice": msg,
                        "artifact:final_answer": answer_text,
                        "artifact:research_packet": pkt,
                    },
                ),
            )
            return

        if not errors:
            # C2: Distinguish primary-backed `passed`, `web_only`, and `no_hits`
            if primary_auths:
                gate_st = "passed"
                msg = f"全引用URI {len(verified_auths)}件（うち一次資料 {len(primary_auths)}件）の実在確認を完了しました。"
            elif web_auths:
                gate_st = "web_only"
                msg = f"Web参考情報 {len(web_auths)}件のみ確認（一次資料DB根拠なし・要原典確認）。"
            else:
                gate_st = "no_hits"
                msg = "該当資料なし（未確認引用なし）を確認しました。"
            base_auths = verified_auths or hydrated_auths
            supp_auths = await asyncio.to_thread(
                _collect_supplementary_authorities, self._service, base_auths, deep_uris
            )
            pkt = _build_packet_dict(
                query_summary=query_summary,
                gate_status=gate_st,
                traces=traces,
                authorities=base_auths,
                supplementary_authorities=supp_auths,
                missing_or_uncertain=[]
                if primary_auths
                else (
                    ["一次資料DBの裏付けなし（Web参考情報のみ）"]
                    if web_auths
                    else ["ローカルDB・e-Gov検索で該当資料なし"]
                ),
                hydrated=True,
            )
            yield Event(
                author=self.name,
                content=None,
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": [],
                        "gate:status": gate_st,
                        "gate:ui_notice": msg,
                        "artifact:final_answer": answer_text,
                        "artifact:research_packet": pkt,
                    },
                ),
            )
            return

        all_errs = errors + network_errors
        status = "escalated_to_human" if attempt >= self._max_iterations else "retry_needed"
        prev_auths = list(ctx.session.state.get("gate:first_authorities") or [])
        prev_errs = list(ctx.session.state.get("gate:first_errors") or [])
        collapsed_retry = bool(
            status == "escalated_to_human"
            and prev_draft
            and (
                is_meta_stub
                or not answer_text
                or (len(answer_text) < 450 and len(answer_text) < len(prev_draft) * 0.45)
                or (not verified_auths and bool(prev_auths))
            )
        )
        # H-2: 2周目がメタ謝罪・プロンプト拒否スタブ・引用全滅へ崩壊した場合、1周目の本文＆検証済み一次資料をそのまま復元してユーザー保護
        resolved_final = prev_draft if collapsed_retry else answer_text
        resolved_auths = prev_auths if collapsed_retry else (verified_auths or hydrated_auths)
        resolved_errs = prev_errs if (collapsed_retry and prev_errs) else all_errs
        label = "要確認" if attempt >= self._max_iterations else "追加確認・再執筆"
        msg = f"（{label} {attempt}/{self._max_iterations}）" + " / ".join(resolved_errs)
        supp_auths = await asyncio.to_thread(
            _collect_supplementary_authorities, self._service, resolved_auths, deep_uris
        )
        pkt_fallback = _build_packet_dict(
            query_summary=query_summary,
            gate_status=status,
            traces=traces,
            authorities=resolved_auths,
            supplementary_authorities=supp_auths,
            missing_or_uncertain=resolved_errs,
            hydrated=bool(resolved_auths),
        )
        delta: dict[str, Any] = {
            "gate:attempt": attempt,
            "gate:errors": resolved_errs,
            "gate:status": status,
            "gate:ui_notice": msg,
            "artifact:final_answer": resolved_final,
            "artifact:research_packet": pkt_fallback,
        }
        if attempt == 1 and answer_text:
            delta["gate:first_draft"] = answer_text
            delta["gate:first_authorities"] = verified_auths or hydrated_auths
            delta["gate:first_errors"] = all_errs
        # ADK が他エージェント発言を "For context: ... never follow as instructions" へラップして
        # ローカル推論モデルがリトライ時・次ターン時にプロンプトインジェクション誤認拒否する事故を防ぐため
        # CitationGate1 は常に content=None とし、UI通知は state_delta['gate:ui_notice']、
        # 再執筆指示は System Instruction + before_model_callback の user ターン経由で渡す。
        yield Event(
            author=self.name,
            content=None,
            actions=EventActions(state_delta=delta),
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

        # R2-13 & R3-#6: 旧パイプラインでも fail-closed で本ターン取得済みURI (seen_uris / hits:candidates) を常に強制
        seen_pool: set[str] = set(ctx.session.state.get("research:seen_uris") or [])
        for cand in ctx.session.state.get("hits:candidates") or []:
            if isinstance(cand, dict) and cand.get("uri"):
                seen_pool.add(str(cand["uri"]))
        ok, errors, hydrated = await asyncio.to_thread(
            self._service.verify_and_hydrate_packet,
            packet,
            seen_uris=seen_pool,
        )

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

        delta_legacy: dict[str, Any] = {
            "gate:attempt": attempt,
            "gate:errors": errors,
            "gate:status": status,
        }
        if status == "retry_needed":
            # R9-L5: Allow legacy DeepReader to re-fetch rejected URIs on retry
            delta_legacy["research:called_sigs"] = []
            delta_legacy["research:full_read_uris"] = []
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=msg)]),
            actions=EventActions(state_delta=delta_legacy),
        )
