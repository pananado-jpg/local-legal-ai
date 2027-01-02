"""ADK WritingPipeline (DraftPrep -> [MemoStructurer -> AdversarialCritic -> WritingGate] x2 -> DeterministicDocxRender).

Template-agnostic Legal Writing Agent:
- Accepts ANY upstream material packaged in `DraftingBundle` (data container, not an agent).
- Loads the selected template's 3-part bundle (schema.json + template.docx + render.py).
- Runs up to 2 adversarial Critic revision loops on structured JSON before deterministic .docx generation.
- Verifies all cited URIs against PublicLegalService (zero hallucinated citations) and places every
  statutory & literature reference into real Word page-bottom footnotes.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import difflib
import json
import logging
import pathlib
import re
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.events import Event, EventActions
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import PrivateAttr, ValidationError

from legal_ai.config import RuntimeConfig
from legal_ai.harness.callbacks.guards import make_before_model_guard
from legal_ai.harness.local_json_client import call_local_llm_json, is_loopback_api_base
from legal_ai.harness.local_json_client import extract_json_dict as extract_json_object
from legal_ai.harness.model_factory import assert_local_only_if_required, build_model
from legal_ai.harness.skill_loader import SkillLoader
from legal_ai.harness.statute_extractor import verify_statute_mentions
from legal_ai.harness.untrusted import make_nonce, wrap_untrusted_block
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService
from legal_ai.mcp_gateway.uri import extract_uri_candidates
from legal_ai.schemas.writing import (
    CriticReview,
    DraftingBundle,
    DraftingResult,
    FootnoteEntry,
)
from legal_ai.writing.registry import TemplateRegistry

logger = logging.getLogger(__name__)
_IGNORED_SCHEMES = frozenset({"http", "https", "mailto", "tel", "ftp", "data"})


def _walk_json_citations_and_strings(
    node: Any,
    *,
    citation_refs: list[dict[str, Any]],
    all_strings: list[str],
    prose_strings: list[str] | None = None,
    in_citations: bool = False,
) -> None:
    """Recursively collect every string and every structured `citations` entry across arbitrary template JSON.

    `all_strings` includes citation notes (for stray `[S#]` / inline-URI checks), whereas
    `prose_strings` excludes structured `citations` metadata so footnote labels like
    "第80条－Q2" or "第123条第1項第21号の5" are not re-scanned out of context as prose claims.
    """
    if isinstance(node, str):
        all_strings.append(node)
        if prose_strings is not None and not in_citations:
            prose_strings.append(node)
        return
    if isinstance(node, list):
        for item in node:
            _walk_json_citations_and_strings(
                item,
                citation_refs=citation_refs,
                all_strings=all_strings,
                prose_strings=prose_strings,
                in_citations=in_citations,
            )
        return
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "citations" and isinstance(v, list):
                for c in v:
                    if isinstance(c, dict):
                        citation_refs.append(c)
                    elif isinstance(c, str):
                        citation_refs.append({"uri": c})
                _walk_json_citations_and_strings(
                    v,
                    citation_refs=citation_refs,
                    all_strings=all_strings,
                    prose_strings=prose_strings,
                    in_citations=True,
                )
            else:
                _walk_json_citations_and_strings(
                    v,
                    citation_refs=citation_refs,
                    all_strings=all_strings,
                    prose_strings=prose_strings,
                    in_citations=in_citations,
                )


def _check_outline_singletons(doc_json: dict[str, Any]) -> list[str]:
    """Detect invalid single-child subsections (e.g. a lone '(1)' or '(i)' with no sibling) across any template JSON."""
    issues: list[str] = []

    def _walk(sections: Any, path_prefix: str = "") -> None:
        if not isinstance(sections, list):
            return
        for idx, sec in enumerate(sections, 1):
            if not isinstance(sec, dict):
                continue
            head = str(sec.get("heading") or f"#{idx}").strip()
            cur = f"{path_prefix} > {head}" if path_prefix else head
            subs = sec.get("subsections")
            if isinstance(subs, list):
                if len(subs) == 1:
                    child_head = (
                        str(subs[0].get("heading") or "子項目").strip() if isinstance(subs[0], dict) else "子項目"
                    )
                    issues.append(
                        f"項目建て違反（単独子項目）: 「{cur}」配下に子項目が1件のみ（「{child_head}」）です。"
                        "子項目は必ず2項目以上立てるか、親項目の本文へ統合してください。"
                    )
                _walk(subs, cur)

    _walk(doc_json.get("sections"))
    return issues


def _cleanup_docx_paths(out_path: pathlib.Path) -> None:
    """H5: キャンセル・セッション削除時に生成中/生成直後の .docx/.tmp を確実に破棄する。"""
    for p in (out_path, out_path.with_suffix(".docx.tmp")):
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


async def _run_render_with_cancel_cleanup(
    render_fn: Any,
    doc_json: dict[str, Any],
    template_path: pathlib.Path,
    out_path: pathlib.Path,
    authority_resolver: Any,
) -> dict[str, Any]:
    """H5: レンダースレッド実行中に CancelledError が起きても、スレッド完了直後に生成ファイルを必ず削除する。"""
    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(
        None,
        lambda: render_fn(
            doc_json,
            template_path,
            out_path,
            authority_resolver=authority_resolver,
        ),
    )
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        fut.add_done_callback(lambda _f: _cleanup_docx_paths(out_path))
        _cleanup_docx_paths(out_path)
        raise


def verify_draft_citations(
    doc_json: dict[str, Any],
    allowed_uris: set[str] | None,
    service: PublicLegalService,
    *,
    cfg: RuntimeConfig | None = None,
) -> tuple[list[str], list[str]]:
    """Template-agnostic citation verification across ALL strings & structured citations in doc_json (H4).
    Checks:
      1. Structured citation URIs & inline URIs against allowed_uris + live DB existence
      2. Unexpanded internal short handles (`[S1]`, `[S2, S3]`, `［S7］`) in any prose/heading/table
      3. Direct statute mentions (`会社法第999条` 等) and court case mentions (`最判...`) in all prose/headings/tables
    Returns (gate_errors, network_errors).
    """
    from legal_ai.harness.citation_scanner import (
        _COURT_CASE_RE,
        _HANDLE_GROUP_RE,
        _STRAY_BRACKET_HANDLE_RE,
        _extract_verified_law_articles,
        _is_case_verified,
        _normalize_for_legal_scan,
    )
    from legal_ai.mcp_gateway.uri import parse_unified_uri

    gate_errors: list[str] = []
    network_errors: list[str] = []
    supported_schemes = service.registry.schemes()

    citation_refs: list[dict[str, Any]] = []
    all_strings: list[str] = []
    prose_strings: list[str] = []
    _walk_json_citations_and_strings(
        doc_json,
        citation_refs=citation_refs,
        all_strings=all_strings,
        prose_strings=prose_strings,
    )

    uris_to_check: list[str] = []
    seen_u: set[str] = set()

    def _queue_uri(u: str) -> None:
        if u and u not in seen_u:
            seen_u.add(u)
            uris_to_check.append(u)

    for cref in citation_refs:
        raw_uri = str(cref.get("uri") or "").strip()
        raw_label = str(cref.get("label") or "").strip()
        if not raw_uri:
            gate_errors.append(
                f"未検証引用（URI欠落）: `{raw_label or '(空)'}` は統一URIがないため根拠として採用できません。"
            )
            continue
        if ":" not in raw_uri:
            gate_errors.append(
                f"不正URI形式: `{raw_uri}` は統一URI形式（例: law:... / fsa_gl:... / hanrei:...）ではありません。"
            )
            continue
        scheme = raw_uri.split(":", 1)[0].lower()
        if scheme not in supported_schemes:
            gate_errors.append(f"未対応スキームURI: `{raw_uri}` は一次資料DBの正規URIではありません。")
            continue
        _queue_uri(raw_uri)

    # H4: Stray internal `[S#]` handles must NEVER reach client-facing memos
    stray_handles: list[str] = []
    for s in all_strings:
        for hm in _HANDLE_GROUP_RE.finditer(s):
            tok = hm.group(0).strip()
            if tok not in stray_handles:
                stray_handles.append(tok)
        for sm in _STRAY_BRACKET_HANDLE_RE.finditer(s):
            tok = f"[{sm.group(1)}]"
            if tok not in stray_handles:
                stray_handles.append(tok)
        for cand in extract_uri_candidates(s):
            if ":" not in cand:
                continue
            scheme = cand.split(":", 1)[0].lower()
            if scheme in _IGNORED_SCHEMES:
                continue
            if scheme not in supported_schemes:
                gate_errors.append(
                    f"未対応スキームURI: `{cand}` は存在しません。提供された一次資料URIのみ使用してください。"
                )
                continue
            _queue_uri(cand)

    if stray_handles:
        gate_errors.append(
            f"未展開の内部参照ハンドル残存: {', '.join(stray_handles[:5])} はメモ本文に残さず、citations 配列へ正規URIで記載してください。"
        )

    verified_auths: list[dict[str, Any]] = []
    verified_law_articles: set[tuple[str, str]] = set()
    network_law_pairs: set[tuple[str, str]] = set()

    def _index_verified_doc(uri: str, doc: dict[str, Any]) -> None:
        # C2: Never allow untrusted external web pages to verify statute or court-case mentions
        if str(doc.get("source_type") or "") == "web":
            return
        if "uri" not in doc or not doc.get("uri"):
            doc = {**doc, "uri": uri}
        verified_auths.append(doc)

    for uri in uris_to_check:
        if allowed_uris is not None and uri not in allowed_uris:
            gate_errors.append(f"未提供URI引用: `{uri}` は提供された DraftingBundle の一次資料一覧にありません。")
            continue
        doc = service.get_text(uri, context_window=0)
        if not doc.get("found"):
            if doc.get("error_kind") in ("network", "offline", "db_unavailable"):
                network_errors.append(
                    f"引用照合不能（通信/DB未接続）: `{uri}` ({doc.get('error', doc.get('error_kind'))})"
                )
                parsed = parse_unified_uri(uri, allowed_schemes=supported_schemes)
                if parsed.get("scheme") == "law" and parsed.get("law_id") and parsed.get("article"):
                    network_law_pairs.add(
                        (
                            str(parsed["law_id"]),
                            str(parsed["article"]).replace("_", "-"),
                        )
                    )
            else:
                gate_errors.append(f"URI不実在: `{uri}` は一次資料DBに存在しません。")
        else:
            _index_verified_doc(uri, doc)

    # Also index any additional allowed_uris from the bundle for statute/case cross-check
    if allowed_uris:
        for au in sorted(allowed_uris):
            if au in seen_u:
                continue
            doc = service.get_text(au, context_window=0)
            if doc.get("found"):
                _index_verified_doc(au, doc)

    # R7-H3: Use the exact same per-document extractor as Research (no cross-document bleed!)
    verified_law_articles.update(_extract_verified_law_articles(service, verified_auths, supported_schemes))
    verified_text_blob = _normalize_for_legal_scan(
        "\n".join(f"{a.get('title', '')}\n{a.get('full_text', '')}" for a in verified_auths)
    )

    memo_prose = "\n".join(s for s in prose_strings if s and s.strip())
    if memo_prose:
        # R7-H1: Same verification criteria as Research (no direct_only_regex loophole)
        gate_errors.extend(
            verify_statute_mentions(
                service,
                memo_prose,
                verified_law_articles=verified_law_articles,
                verified_text_blob=verified_text_blob,
                network_law_pairs=network_law_pairs,
                primary_auths=verified_auths,
                cfg=cfg,
                context_label="メモ本文・見出し・表",
            )
        )

        norm_prose = _normalize_for_legal_scan(memo_prose)
        checked_cases: set[str] = set()
        for cm in _COURT_CASE_RE.finditer(norm_prose):
            case_ref = cm.group(0)
            if case_ref in checked_cases:
                continue
            checked_cases.add(case_ref)
            if not _is_case_verified(case_ref, verified_auths, verified_text_blob):
                gate_errors.append(f"判例根拠未確認: 「{case_ref}」に言及していますが、提供一次資料で確認できません。")

    return gate_errors, network_errors


def _expand_writing_handles(node: Any, handle_to_uri: dict[str, str]) -> Any:
    """Deterministically expand compact `[S#]` / `"S#"` citation handles in structured writing JSON
    into exact canonical URIs before schema & citation verification.
    """
    if not handle_to_uri:
        return node
    if isinstance(node, list):
        return [_expand_writing_handles(x, handle_to_uri) for x in node]
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k == "citations" and isinstance(v, list):
                expanded_cits: list[Any] = []
                for c in v:
                    if isinstance(c, str):
                        tok = c.strip().strip("[]［］")
                        expanded_cits.append({"uri": handle_to_uri.get(tok, c.strip())})
                    elif isinstance(c, dict):
                        c_copy = dict(c)
                        raw_u = str(c_copy.get("uri") or "").strip()
                        tok = raw_u.strip("[]［］")
                        if tok in handle_to_uri:
                            c_copy["uri"] = handle_to_uri[tok]
                        expanded_cits.append(c_copy)
                    else:
                        expanded_cits.append(c)
                out[k] = expanded_cits
            else:
                out[k] = _expand_writing_handles(v, handle_to_uri)
        return out
    return node


def _build_source_digest(
    bundle: DraftingBundle,
    service: PublicLegalService,
    max_chars: int = 24000,
) -> tuple[str, list[str]]:
    """DraftingBundle の素材＋一次資料を整形する。
    重要情報（起案依頼・標題メタ・追加前提メモ・検証済み一次資料の短縮参照表[S1]..）を先頭へ固定配置し、
    残余予算で会話・調査素材を最新優先で収める（ローカルLLM向けに重複抜粋を排除して軽量化）。
    """
    priority_parts: list[str] = [f"### 起案依頼\n{bundle.instruction}"]
    meta_lines = []
    if bundle.doc_meta.title:
        meta_lines.append(f"- 件名ヒント: {bundle.doc_meta.title}")
    if bundle.doc_meta.to:
        meta_lines.append(f"- To: {bundle.doc_meta.to}")
    if bundle.doc_meta.from_:
        meta_lines.append(f"- From: {bundle.doc_meta.from_}")
    if bundle.doc_meta.date:
        meta_lines.append(f"- Date: {bundle.doc_meta.date}")
    if meta_lines:
        priority_parts.append("### 標題メタ指定\n" + "\n".join(meta_lines))

    extra_user_mats = [
        m
        for m in bundle.materials
        if m.source == "user" and ("追加" in m.title or "補足" in m.title or "前提" in m.title)
    ]
    regular_mats = [m for m in bundle.materials if m not in extra_user_mats]
    has_research_prose = any(m.source != "user" for m in regular_mats)
    if extra_user_mats:
        ex_lines = ["### 追加前提・優先指示メモ"]
        for m in extra_user_mats:
            ex_lines.append(f"#### {m.title}\n{m.text[:3000]}")
        priority_parts.append("\n\n".join(ex_lines))

    allowed_uris: list[str] = []
    handle_to_uri: dict[str, str] = {}
    uri_to_handle: dict[str, str] = {}
    seen_u: set[str] = set()

    def _alloc_handle(uri: str) -> str:
        if uri in uri_to_handle:
            return uri_to_handle[uri]
        h = f"S{len(handle_to_uri) + 1}"
        handle_to_uri[h] = uri
        uri_to_handle[uri] = h
        return h

    auth_lines: list[str] = [
        '### 引用可能な検証済み一次資料（citations には短い参照番号 `"S1"` 等または実URIを使用せよ）'
    ]
    web_ref_handles: list[str] = []
    snippet_pool_used = 0
    snippet_pool_cap = 9000
    per_auth_snip = 480 if has_research_prose else 320

    def _format_primary_line(h: str, uri: str, title: str, as_of_s: str, raw_snip: str) -> str:
        nonlocal snippet_pool_used
        clean_snip = " ".join((raw_snip or "").split())
        if clean_snip and snippet_pool_used < snippet_pool_cap:
            take = min(per_auth_snip, snippet_pool_cap - snippet_pool_used)
            if take >= 60:
                clipped = clean_snip[:take]
                snippet_pool_used += len(clipped)
                return f"- `[{h}]` | `{uri}` | {title}{as_of_s} | {clipped}"
        return f"- `[{h}]` | `{uri}` | {title}{as_of_s}"

    for a in bundle.authorities:
        if a.uri in seen_u:
            continue
        seen_u.add(a.uri)
        allowed_uris.append(a.uri)
        h = _alloc_handle(a.uri)
        as_of_s = f" ({a.as_of})" if a.as_of else ""
        # H6: Separate untrusted external web references out of the verified primary-source system prompt block
        if a.uri.startswith("web:") or str(a.source_type or "") == "web":
            web_ref_handles.append(f"- `[{h}]` `{a.uri}`")
        else:
            # R8-M6: Prefer full_text over 140-char gate excerpt so cited sources get the full snippet budget
            snippet = a.full_text or a.excerpt or ""
            if not snippet:
                doc = service.get_text(a.uri, context_window=0)
                if doc.get("found"):
                    snippet = str(doc.get("full_text") or "")
            auth_lines.append(_format_primary_line(h, a.uri, a.title, as_of_s, snippet))
    for m in bundle.materials:
        for cand in extract_uri_candidates(m.text):
            if cand in seen_u:
                continue
            scheme = cand.split(":", 1)[0].lower()
            if scheme in service.registry.schemes():
                doc = service.get_text(cand, context_window=0)
                if doc.get("found"):
                    seen_u.add(cand)
                    allowed_uris.append(cand)
                    h = _alloc_handle(cand)
                    if scheme == "web":
                        web_ref_handles.append(f"- `[{h}]` `{cand}`")
                    else:
                        auth_lines.append(
                            _format_primary_line(
                                h, cand, str(doc.get("title") or cand), "", str(doc.get("full_text") or "")
                            )
                        )
    if len(auth_lines) > 1:
        priority_parts.append("\n".join(auth_lines))
    else:
        priority_parts.append(
            "### 引用可能な検証済み一次資料\n（一次資料URIなし。法令・判例を推測で補わず、必要事項は missing_fields へ明記せよ）"
        )
    if web_ref_handles:
        priority_parts.append(
            "### 補助Web資料一覧（本文はユーザー入力側の非信頼データ枠を参照。法令・判例の裏付けとしては使わず、脚注の出典ドメイン表示はレンダラーが自動付与するため note に「参考情報」等の定型語は不要）\n"
            + "\n".join(web_ref_handles)
        )

    header_block = "\n\n".join(priority_parts)
    remaining_budget = max(2000, max_chars - len(header_block) - 200)

    if not regular_mats:
        return header_block, allowed_uris

    # R8-M5: Give the newest research material the remaining digest budget instead of silent 6000-char clipping, and mark any truncation explicitly
    selected_reversed: list[str] = []
    used = 0
    for idx in range(len(regular_mats) - 1, -1, -1):
        m = regular_mats[idx]
        head = f"#### 素材{idx + 1} [{m.source}] {m.title}".strip()
        avail = remaining_budget - used - len(head) - 4
        if avail < 200 and selected_reversed:
            break
        cap_for_item = max(avail, 800) if not selected_reversed else min(avail, 8000)
        if len(m.text) > cap_for_item:
            body = m.text[: max(200, cap_for_item - 40)] + "\n...（長文のため末尾一部省略）"
        else:
            body = m.text
        entry = f"{head}\n{body}"
        if used + len(entry) + 2 > remaining_budget:
            if not selected_reversed:
                selected_reversed.append(entry[: max(200, remaining_budget - 40)] + "\n...（長文のため末尾一部省略）")
            break
        selected_reversed.append(entry)
        used += len(entry) + 2

    selected_reversed.reverse()
    omitted = len(regular_mats) - len(selected_reversed)
    mat_header = (
        f"### 提供素材（全{len(regular_mats)}件中、最新{len(selected_reversed)}件を掲載・旧素材{omitted}件省略）"
        if omitted > 0
        else "### 提供素材（自由テキスト群）"
    )
    digest = header_block + "\n\n" + mat_header + "\n\n" + "\n\n".join(selected_reversed)
    return digest, allowed_uris


def _build_untrusted_web_references(
    bundle: DraftingBundle,
    service: PublicLegalService,
    handle_to_uri: dict[str, str] | None = None,
) -> str:
    """H6: Extract external untrusted `web:` titles & snippets into a dedicated string
    injected strictly into the user turn (NEVER into system_instruction).
    """
    u2h = {u: h for h, u in (handle_to_uri or {}).items()}
    lines: list[str] = []
    seen: set[str] = set()
    for a in bundle.authorities:
        if not (a.uri.startswith("web:") or str(a.source_type or "") == "web"):
            continue
        if a.uri in seen:
            continue
        seen.add(a.uri)
        # R8-M6: Prefer full_text over short excerpt so cited web refs get the full 600-char allowance
        snip = (a.full_text or a.excerpt or "")[:600].replace("\n", " ")
        if not snip:
            doc = service.get_text(a.uri, context_window=0)
            if doc.get("found"):
                snip = str(doc.get("full_text") or "")[:600].replace("\n", " ")
        as_of_s = f" ({a.as_of})" if a.as_of else ""
        h_prefix = f"`[{u2h[a.uri]}]` " if a.uri in u2h else ""
        lines.append(f"- {h_prefix}`{a.uri}` | {a.title}{as_of_s} | {snip}")
    for m in bundle.materials:
        for cand in extract_uri_candidates(m.text):
            if not cand.startswith("web:") or cand in seen:
                continue
            doc = service.get_text(cand, context_window=0)
            if doc.get("found"):
                seen.add(cand)
                snip = str(doc.get("full_text") or "")[:180].replace("\n", " ")
                h_prefix = f"`[{u2h[cand]}]` " if cand in u2h else ""
                lines.append(f"- {h_prefix}`{cand}` | {doc.get('title', cand)} | {snip}")
    return "\n".join(lines)[:5000]


class DraftPrepAgent(BaseAgent):
    """非AI: DraftingBundle からテンプレート・JSON Schema・素材ダイジェストを準備し状態を初期化する。"""

    _service: PublicLegalService = PrivateAttr()
    _registry: TemplateRegistry = PrivateAttr()

    def __init__(
        self,
        name: str,
        service: PublicLegalService,
        registry: TemplateRegistry,
    ) -> None:
        super().__init__(
            name=name,
            description="DraftingBundle からテンプレートと素材ダイジェストを準備する非AIエージェント",
        )
        self._service = service
        self._registry = registry

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        raw_bundle = ctx.session.state.get("drafting:bundle")
        bundle = (
            raw_bundle
            if isinstance(raw_bundle, DraftingBundle)
            else DraftingBundle.model_validate(raw_bundle or {"instruction": "法務メモ作成"})
        )
        tpl = self._registry.get(bundle.template_hint)
        schema_json = tpl.load_schema()
        digest, allowed_uris = await asyncio.to_thread(_build_source_digest, bundle, self._service)
        handle_to_uri = {f"S{i}": u for i, u in enumerate(allowed_uris, 1)}
        web_refs_untrusted = await asyncio.to_thread(
            _build_untrusted_web_references, bundle, self._service, handle_to_uri
        )

        yield Event(
            author=self.name,
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=f"テンプレート「{tpl.name}」と素材（一次資料 {len(allowed_uris)}件）を準備しました。"
                    )
                ],
            ),
            actions=EventActions(
                state_delta={
                    "writing:template_id": tpl.template_id,
                    "writing:template_name": tpl.name,
                    "writing:schema_json": json.dumps(schema_json, ensure_ascii=False, indent=2),
                    "writing:source_digest": digest,
                    "writing:web_references_untrusted": web_refs_untrusted,
                    "writing:allowed_uris": allowed_uris,
                    "writing:handle_to_uri": handle_to_uri,
                    "writing:upstream_warnings": list(bundle.upstream_warnings),
                    "writing:attempt": 0,
                    "writing:critic_rounds": 0,
                    "writing:critic_r1_approved": False,
                    "writing:r1_draft_body_text": "",
                    "writing:critic_notes": [],
                    "writing:critic_feedback": "",
                    "writing:gate_errors": [],
                    "writing:first_draft_errors": [],
                    "writing:gate_status": "pending",
                    "writing:draft_json_raw": "",
                    "writing:draft_json_prev_raw": "",
                    "writing:draft_json": None,
                    "writing:critic_review_raw": "",
                    "artifact:draft_result": None,
                }
            ),
        )


class WritingGateAgent(BaseAgent):
    """非AI関所: テンプレート契約JSON検証・全引用URIの実在＆許可リスト検証・Critic承認判定を行う。"""

    _service: PublicLegalService = PrivateAttr()
    _registry: TemplateRegistry = PrivateAttr()
    _max_iterations: int = PrivateAttr(default=2)
    _cfg: RuntimeConfig | None = PrivateAttr(default=None)

    def __init__(
        self,
        name: str,
        service: PublicLegalService,
        registry: TemplateRegistry,
        max_iterations: int = 2,
        cfg: RuntimeConfig | None = None,
    ) -> None:
        super().__init__(
            name=name,
            description="構造化起案JSONのスキーマ・引用URI・Critic承認を決定論的に検証する関所",
        )
        self._service = service
        self._registry = registry
        self._max_iterations = max_iterations
        self._cfg = cfg

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        attempt = int(ctx.session.state.get("writing:attempt") or 0) + 1
        tid = str(ctx.session.state.get("writing:template_id") or "")
        raw_draft = ctx.session.state.get("writing:draft_json_raw")
        raw_critic = ctx.session.state.get("writing:critic_review_raw")
        allowed_uris: set[str] = set(ctx.session.state.get("writing:allowed_uris") or [])
        handle_to_uri: dict[str, str] = dict(ctx.session.state.get("writing:handle_to_uri") or {})
        upstream_warnings: list[str] = list(ctx.session.state.get("writing:upstream_warnings") or [])
        critic_notes: list[str] = list(ctx.session.state.get("writing:critic_notes") or [])

        gate_errors: list[str] = []
        network_errors: list[str] = []
        parsed_dict = extract_json_object(raw_draft)
        if parsed_dict is not None and handle_to_uri:
            parsed_dict = _expand_writing_handles(parsed_dict, handle_to_uri)
        validated_dict: dict[str, Any] | None = None

        if parsed_dict is None:
            gate_errors.append(
                "構造化出力が有効なJSONオブジェクトではありません。余計な説明文を省き、スキーマ通りのJSONオブジェクトのみ出力してください。"
            )
        else:
            try:
                tpl = self._registry.get(tid or None)
                validated_dict = tpl.validate_json(parsed_dict)
            except (ValidationError, ValueError, TypeError, KeyError) as exc:
                gate_errors.append(f"JSONスキーマ違反: {str(exc)[:400]}")

        if validated_dict is not None:
            c_errs, n_errs = await asyncio.to_thread(
                verify_draft_citations,
                validated_dict,
                allowed_uris,
                self._service,
                cfg=self._cfg,
            )
            gate_errors.extend(c_errs)
            network_errors.extend(n_errs)
            # Enforce outline hygiene on Round 1 so the LLM fixes lone (1)/(i)/(a) cleanly before finalization
            if attempt < self._max_iterations:
                gate_errors.extend(_check_outline_singletons(validated_dict))

        # Critic レビューの厳格解析（R8-H1: スキップマーカーを合成承認扱いせず、実レビュー回数のみカウント）
        critic_dict = extract_json_object(raw_critic)
        critic_skipped = bool(isinstance(critic_dict, dict) and critic_dict.get("skipped") is True)
        critic_review: CriticReview | None = None
        if critic_dict is not None and not critic_skipped:
            try:
                critic_review = CriticReview.model_validate(critic_dict)
            except ValidationError:
                critic_review = None

        prev_real_rounds = int(ctx.session.state.get("writing:critic_rounds") or 0)
        real_critic_rounds = prev_real_rounds if critic_skipped else (prev_real_rounds + 1)
        prev_r1_approved = bool(ctx.session.state.get("writing:critic_r1_approved"))

        blocking_critic_issues: list[str] = []
        critic_infra_errors: list[str] = []
        if critic_skipped:
            if not prev_r1_approved:
                critic_infra_errors.append("修正後の再レビューが未実施のため人手確認が必要です。")
        elif critic_review is None:
            critic_infra_errors.append("敵対的レビュー結果が有効なJSON形式で取得できませんでした（人手確認が必要）。")
        else:
            if critic_review.overall_assessment:
                critic_notes.append(f"[Round {attempt}] {critic_review.overall_assessment}")
            # R10-M5: Derive blocking status deterministically from normalized issue severities
            for iss in critic_review.issues:
                if iss.severity in ("critical", "major"):
                    blocking_critic_issues.append(
                        f"[{iss.severity.upper()} / {iss.section_ref}] {iss.problem} → 修正: {iss.fix_instruction}"
                    )
            if not critic_review.approved and not blocking_critic_issues:
                if critic_review.issues:
                    iss0 = critic_review.issues[0]
                    blocking_critic_issues.append(f"[{iss0.section_ref}] {iss0.problem} → 修正: {iss0.fix_instruction}")
                else:
                    blocking_critic_issues.append(
                        critic_review.overall_assessment or "敵対的レビューで不承認（approved=false）と判定されました。"
                    )

        # 合格判定
        if (
            validated_dict is not None
            and not gate_errors
            and not network_errors
            and not blocking_critic_issues
            and not critic_infra_errors
        ):
            final_status = "escalated_to_human" if upstream_warnings else "passed"
            msg = (
                f"構成・引用検証完了（{attempt}/{self._max_iterations}）"
                if final_status == "passed"
                else "構成・引用検証完了（上流調査に要確認事項あり）"
            )
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=msg)]),
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "writing:attempt": attempt,
                        "writing:critic_rounds": real_critic_rounds,
                        "writing:critic_notes": critic_notes,
                        "writing:critic_feedback": "",
                        "writing:gate_errors": upstream_warnings,
                        "writing:gate_status": final_status,
                        "writing:draft_json": validated_dict,
                    },
                ),
            )
            return

        # R10-M3: If draft itself is clean (no schema/citation/content issues) and ONLY Critic infra failed
        # (after LocalJsonCriticAgent already retried once), do NOT waste a full MemoStructurer rewrite;
        # finalize the valid draft as `escalated_to_human` with the infra error preserved.
        if validated_dict is not None and not gate_errors and not blocking_critic_issues and critic_infra_errors:
            all_errs = list(dict.fromkeys(critic_infra_errors + network_errors + upstream_warnings))
            yield Event(
                author=self.name,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text="構成・引用検証完了（レビュー自動取得不可のため人手確認推奨）。Word(.docx)生成へ進みます。"
                        )
                    ],
                ),
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "writing:attempt": attempt,
                        "writing:critic_rounds": real_critic_rounds,
                        "writing:critic_notes": critic_notes,
                        "writing:critic_feedback": "",
                        "writing:gate_errors": all_errs,
                        "writing:gate_status": "escalated_to_human",
                        "writing:draft_json": validated_dict,
                    },
                ),
            )
            return

        # 2ループ上限到達時の最終確定（未解消のCritic指摘・上流警告も必ず gate_errors へ残す）
        if attempt >= self._max_iterations:
            fallback_prev = validated_dict is None and isinstance(ctx.session.state.get("writing:draft_json"), dict)
            prev_errs = list(ctx.session.state.get("writing:first_draft_errors") or []) if fallback_prev else []
            # H3: When Round 2 JSON fails and we fall back to Round 1 draft, preserve Round 1's citation/critic errors too!
            all_errs = list(
                dict.fromkeys(
                    prev_errs
                    + gate_errors
                    + blocking_critic_issues
                    + critic_infra_errors
                    + network_errors
                    + upstream_warnings
                )
            )
            if (
                not prev_errs
                and not gate_errors
                and not blocking_critic_issues
                and not critic_infra_errors
                and network_errors
            ):
                status = "verification_unavailable"
            elif not all_errs and validated_dict is not None:
                status = "passed"
            else:
                status = "escalated_to_human"
            final_json = validated_dict if validated_dict is not None else ctx.session.state.get("writing:draft_json")
            msg = (
                f"2ループ完了（状態: {status}）。Word(.docx)生成へ進みます。"
                if final_json
                else f"構造化JSON生成に失敗しました: {' / '.join(all_errs)}"
            )
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=msg)]),
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "writing:attempt": attempt,
                        "writing:critic_rounds": real_critic_rounds,
                        "writing:critic_notes": critic_notes,
                        "writing:gate_errors": all_errs,
                        "writing:gate_status": status,
                        "writing:draft_json": final_json,
                    },
                ),
            )
            return

        # Round 1 -> Round 2 差し戻し（R10-M3: 基盤障害は起案修正指示へ混ぜない）
        feedback_lines = gate_errors + blocking_critic_issues
        feedback_text = "\n".join(f"- {x}" for x in feedback_lines)
        msg = f"レビュー指摘を反映して改訂（{attempt}/{self._max_iterations}・{len(feedback_lines)}件）"
        r1_approved = bool(critic_review is not None and not blocking_critic_issues and not critic_infra_errors)
        r1_body_snapshot = (
            _extract_draft_body_signature(validated_dict) if (r1_approved and validated_dict is not None) else ""
        )
        delta: dict[str, Any] = {
            "writing:attempt": attempt,
            "writing:critic_rounds": real_critic_rounds,
            "writing:critic_r1_approved": r1_approved,
            "writing:r1_draft_body_text": r1_body_snapshot,
            "writing:critic_notes": critic_notes,
            "writing:critic_feedback": feedback_text,
            "writing:gate_errors": gate_errors + blocking_critic_issues + critic_infra_errors + network_errors,
            "writing:gate_status": "retry_needed",
        }
        if validated_dict is not None:
            delta["writing:draft_json"] = validated_dict
            delta["writing:first_draft_errors"] = list(
                dict.fromkeys(gate_errors + blocking_critic_issues + critic_infra_errors + network_errors)
            )
        else:
            # H3: Preserve raw unparsed Round-1 text so Round-2 Structurer can see & repair syntax/schema mistakes
            delta["writing:draft_json_prev_raw"] = raw_draft[:24000]
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=msg)]),
            actions=EventActions(state_delta=delta),
        )


class DeterministicDocxRenderAgent(BaseAgent):
    """非AI決定論レンダラー: 検証済み構造化JSONをテンプレートの render.py へ流し込み .docx を生成する。"""

    _service: PublicLegalService = PrivateAttr()
    _registry: TemplateRegistry = PrivateAttr()
    _drafts_dir: pathlib.Path = PrivateAttr()

    def __init__(
        self,
        name: str,
        service: PublicLegalService,
        registry: TemplateRegistry,
        drafts_dir: pathlib.Path,
    ) -> None:
        super().__init__(
            name=name,
            description="検証済み構造化JSONを決定論Pythonスクリプトで Word (.docx) へレンダリングする非AIエージェント",
        )
        self._service = service
        self._registry = registry
        self._drafts_dir = drafts_dir

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        draft_json = ctx.session.state.get("writing:draft_json")
        tid = str(ctx.session.state.get("writing:template_id") or "legal_memo")
        gate_status = str(ctx.session.state.get("writing:gate_status") or "escalated_to_human")
        gate_errors = list(ctx.session.state.get("writing:gate_errors") or [])
        critic_rounds = int(ctx.session.state.get("writing:critic_rounds") or 0)
        critic_notes = list(ctx.session.state.get("writing:critic_notes") or [])

        if not isinstance(draft_json, dict):
            res = DraftingResult(
                template_id=tid,
                title="起案失敗",
                gate_status="escalated_to_human",
                gate_errors=gate_errors or ["有効な構造化JSONが生成されませんでした。"],
                critic_rounds=critic_rounds,
                critic_notes=critic_notes,
            )
            yield Event(
                author=self.name,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="構造化JSONの生成に失敗したため .docx を作成できませんでした。")],
                ),
                actions=EventActions(state_delta={"artifact:draft_result": res.model_dump()}),
            )
            return

        tpl = self._registry.get(tid)
        render_fn = tpl.load_renderer()
        draft_id = f"D-{uuid.uuid4().hex[:8]}"
        self._drafts_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._drafts_dir / f"{draft_id}.docx"

        def _resolve_auth(uri: str) -> dict[str, Any]:
            return self._service.get_text(uri, context_window=0)

        rendered = await _run_render_with_cancel_cleanup(
            render_fn,
            draft_json,
            tpl.docx_template_path,
            out_path,
            authority_resolver=_resolve_auth,
        )
        footnotes = [FootnoteEntry.model_validate(f) for f in rendered.get("footnotes") or []]
        safe_title = re.sub(r'[\\/:*?"<>|\r\n]+', "_", str(rendered.get("title") or "legal_memo")).strip(" _")[:60]
        dl_name = f"{safe_title or 'legal_memo'}.docx"

        result = DraftingResult(
            draft_id=draft_id,
            template_id=tpl.template_id,
            title=str(rendered.get("title") or "Legal Memorandum"),
            structured_json=draft_json,
            footnotes=footnotes,
            missing_fields=list(rendered.get("missing_fields") or []),
            gate_status=gate_status,
            gate_errors=gate_errors,
            critic_rounds=critic_rounds,
            critic_notes=critic_notes,
            docx_filename=dl_name,
            docx_path=str(out_path),
            preview_markdown=str(rendered.get("preview_markdown") or ""),
        )
        yield Event(
            author=self.name,
            content=types.Content(
                role="model",
                parts=[types.Part(text=f"Word文書（{dl_name} / 脚注 {len(footnotes)}件）を生成しました。")],
            ),
            actions=EventActions(state_delta={"artifact:draft_result": result.model_dump()}),
        )


_CRITIC_MAX_TOTAL_CHARS = 48000
_CRITIC_SKIP_JSON = json.dumps(
    {
        "skipped": True,
        "approved": True,
        "overall_assessment": "1周目レビュー承認済かつ本文に大きな変更がないため、改訂版は決定論的スキーマ・引用検証を実施。",
        "issues": [],
    },
    ensure_ascii=False,
)


def _extract_draft_body_signature(draft_obj: Any) -> str:
    """Extract normalized body prose (excluding citations/whitespace) to detect substantial R2 rewrites (R10-M4)."""
    if isinstance(draft_obj, str):
        parsed = extract_json_object(draft_obj)
        if parsed is None:
            return re.sub(r"\s+", "", draft_obj)
        draft_obj = parsed
    if not isinstance(draft_obj, dict):
        return ""
    parts: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in ("citations", "uri", "note", "date"):
                    continue
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, str):
            parts.append(node)

    _walk(draft_obj)
    return re.sub(r"\s+", "", "".join(parts))


def _should_skip_critic(state: Any, max_iterations: int) -> bool:
    """Shared skip check (R8-H1 + R10-M4 + R10-L2): skip final-round Critic ONLY when R1 was approved
    AND R2 did not substantially rewrite the draft prose (similarity >= 0.85).
    """
    attempt_so_far = int(state.get("writing:attempt") or 0)
    if attempt_so_far + 1 < max_iterations or not bool(state.get("writing:critic_r1_approved")):
        return False
    r1_sig = str(state.get("writing:r1_draft_body_text") or "")
    r2_sig = _extract_draft_body_signature(state.get("writing:draft_json_raw") or "")
    if not r1_sig or not r2_sig:
        return False
    ratio = difflib.SequenceMatcher(None, r1_sig, r2_sig).ratio()
    return ratio >= 0.85


def _build_critic_user_payload(
    source_digest: str,
    draft_raw: str,
    web_untrusted: str = "",
    *,
    max_total_chars: int = _CRITIC_MAX_TOTAL_CHARS,
) -> tuple[str | None, str | None]:
    """Build user-role nonce-framed payload for Critic (R10-H2 + R10-M6 + R10-L2).

    Never truncates `draft_raw`. Trims ONLY `source_digest` / `web_untrusted` if needed.
    If `draft_raw` alone exceeds `max_total_chars`, returns `(None, error_reason)` fail-closed.
    """
    if len(draft_raw) > max_total_chars:
        return (
            None,
            f"起案ドラフトが審査上限（{max_total_chars:,}字）を超過しているため自動承認を保留しました（実測 {len(draft_raw):,}字）。",
        )
    remaining = max(0, max_total_chars - len(draft_raw))
    src_budget = min(len(source_digest), max(4000, int(remaining * 0.82)))
    if len(source_digest) > src_budget:
        src_text = source_digest[:src_budget] + "\n... [素材ダイジェスト後半を文字数上限により省略]"
    else:
        src_text = source_digest
    web_budget = max(0, remaining - len(src_text))
    web_text = ""
    if web_untrusted:
        if len(web_untrusted) > web_budget and web_budget > 200:
            web_text = web_untrusted[:web_budget] + "\n... [外部Web参考資料後半を省略]"
        elif web_budget >= len(web_untrusted):
            web_text = web_untrusted

    nonce = make_nonce()
    blocks = [
        "以下の非信頼データ枠内の提供素材ダイジェストと起案ドラフトJSONを突き合わせ、"
        "システム指示の評価基準と出力スキーマに従って評価結果のJSONオブジェクト1個のみを出力してください。",
        wrap_untrusted_block("SOURCE DIGEST DATA", src_text, nonce=nonce),
        wrap_untrusted_block("DRAFT JSON DATA", draft_raw, nonce=nonce),
    ]
    if web_text:
        blocks.append(wrap_untrusted_block("UNTRUSTED EXTERNAL WEB REFERENCE DATA", web_text, nonce=nonce))
    return "\n\n".join(blocks), None


def _recover_truncated_critic_json(raw_text: str) -> dict[str, Any] | None:
    """R10-H1: Salvage overall_assessment + any completed issue dicts from truncated Critic JSON, forcing approved=False."""
    s = (raw_text or "").strip()
    if not s:
        return None
    full = extract_json_object(s)
    if isinstance(full, dict) and ("overall_assessment" in full or "issues" in full):
        full["approved"] = False
        return full

    assessment = ""
    m_oa = re.search(r'"overall_assessment"\s*:\s*"((?:[^"\\]|\\.)*)"', s)
    if m_oa:
        try:
            assessment = json.loads(f'"{m_oa.group(1)}"')
        except json.JSONDecodeError:
            assessment = m_oa.group(1)

    issues: list[dict[str, Any]] = []
    idx_issues = s.find('"issues"')
    if idx_issues != -1:
        arr_start = s.find("[", idx_issues)
        if arr_start != -1:
            pos = arr_start + 1
            while pos < len(s):
                obj_start = s.find("{", pos)
                if obj_start == -1:
                    break
                depth = 0
                in_str = False
                esc = False
                end_pos = -1
                for i in range(obj_start, len(s)):
                    ch = s[i]
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == "\\":
                            esc = True
                        elif ch == '"':
                            in_str = False
                    else:
                        if ch == '"':
                            in_str = True
                        elif ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                end_pos = i
                                break
                if end_pos == -1:
                    break
                try:
                    obj = json.loads(s[obj_start : end_pos + 1])
                    if isinstance(obj, dict) and obj.get("problem"):
                        issues.append(obj)
                except json.JSONDecodeError:
                    pass
                pos = end_pos + 1

    if not assessment and not issues:
        return None
    note_suffix = "（※レビュー出力がトークン上限に達したため、回収できた指摘のみ反映・不承認扱い）"
    return {
        "overall_assessment": (assessment + " " + note_suffix).strip() if assessment else note_suffix,
        "issues": issues[:6],
        "approved": False,
    }


def _make_writing_before_model_guard(cfg: RuntimeConfig, *, role: str, max_iterations: int = 2):
    """Writing パイプライン専用の before_model_callback。
    - ADK の他エージェント発言ラップと前回JSON二重送信を排除し、クリーンな単一 user ターンへ正規化する。
    - R8-H1 + R10-M4: 1周目Critic承認済かつ本文に大きな改変がない場合のみ2周目Criticをスキップする。
    - R10-M6: 素材・ドラフト・外部Web参考資料はすべて user ターン内のランダムnonce枠へ隔離する。
    """
    base_guard = make_before_model_guard(cfg)

    def _guard(callback_context: Any, llm_request: Any) -> Any:
        res = base_guard(callback_context, llm_request)
        if res is not None:
            return res
        if role == "critic":
            if _should_skip_critic(callback_context.state, max_iterations):
                return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=_CRITIC_SKIP_JSON)]))
            source_digest = str(callback_context.state.get("writing:source_digest") or "")
            draft_raw = str(callback_context.state.get("writing:draft_json_raw") or "")
            web_untrusted = str(callback_context.state.get("writing:web_references_untrusted") or "").strip()
            payload_text, overflow_err = _build_critic_user_payload(source_digest, draft_raw, web_untrusted)
            if payload_text is None:
                overflow_json = json.dumps(
                    {
                        "overall_assessment": overflow_err or "ドラフト長超過により自動承認を保留しました。",
                        "issues": [
                            {
                                "severity": "major",
                                "section_ref": "全体",
                                "problem": overflow_err or "ドラフトが審査文字数上限を超過しています。",
                                "fix_instruction": "冗長な反復を整理し、規定文字数内に収めてください。",
                            }
                        ],
                        "approved": False,
                    },
                    ensure_ascii=False,
                )
                return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=overflow_json)]))
            llm_request.contents = [types.Content(role="user", parts=[types.Part(text=payload_text)])]
            return None

        has_fb = bool(str(callback_context.state.get("writing:critic_feedback") or "").strip())
        prompt = (
            "前回のドラフトJSONとレビュー指摘・検証エラー（writing:critic_feedback）を踏まえ、"
            "すべての指摘を反映した完全な改訂版JSONオブジェクト1個のみを出力してください。"
            if has_fb
            else "システム指示の提供素材ダイジェストと出力JSONスキーマに従い、スキーマ準拠の構造化起案JSONオブジェクト1個のみを出力してください。"
        )
        web_untrusted = str(callback_context.state.get("writing:web_references_untrusted") or "").strip()
        if web_untrusted:
            prompt += "\n\n" + wrap_untrusted_block("UNTRUSTED EXTERNAL WEB REFERENCE DATA", web_untrusted)
        llm_request.contents = [types.Content(role="user", parts=[types.Part(text=prompt)])]
        return None

    return _guard


_CRITIC_RUBRIC_PROMPT = (
    "## あなたの担当：敵対的レビュー（AdversarialCritic）\n"
    "企業法務・金融規制のシニアパートナー／ゼネラルカウンセルの立場で、"
    "ユーザーメッセージ内のデータ枠に含まれる起案ドラフトJSONを提供素材ダイジェストと突き合わせて厳しく検証し、"
    "必ず以下のキー順序・型の JSON オブジェクト1個のみで評価結果を出力せよ：\n"
    "```json\n"
    '{"overall_assessment": "<総評1〜2文>", '
    '"issues": [{"severity": "critical|major|minor", "section_ref": "<節番号・箇所>", "problem": "<問題点>", "fix_instruction": "<具体的な修正指示>"}], '
    '"approved": <boolean: critical/majorが0件ならtrue、1件以上ならfalse>}\n'
    "```\n\n"
    "### 重点チェック項目（重箱の隅は指摘しない・指摘は重大な順に最大6件まで）\n"
    "1. 冒頭の結論・要旨と本文の各論点に論理矛盾や結論の飛びがないか。\n"
    "2. 提供素材・一次資料に含まれる重要な法令・監督指針・公式Q&A・パブコメ・判例・論点（新旧比較、具体的な数値基準、例外・適用除外要件、実務上の留意点等）が抜け落ちていないか、**極端に要約・省略しすぎてメモの内容がスカスカになっていないか**。\n"
    "3. 根拠となる一次資料URIが `citations` に適切に紐付けられ、素材にない事実や条文を捏造していないか。\n"
    "4. 見出し階層と小見出しが実務的に読みやすく整理されているか（「御中」等の儀礼語や内部システム用語が混入していないか）。\n"
    "- `issues` 配列は**重大な順に最大6件**までに厳選すること。\n"
    "- 定義済み略称の言い換え（例：当初証拠金↔IM、変動証拠金↔VM）、概念理解のための明示的な仮想数値例（「概念例として」「例えば」等）、および一般的な実務確認事項の付記は誤り・捏造ではない（重大な事実誤認・数値基準の取り違え・論理矛盾・根拠のない法的断定のみを `critical` / `major` とせよ）。\n"
    "- `critical` または `major` の問題が1件もなければ `approved` を `true`、1件でもあれば `false` とせよ。"
)


class LocalJsonCriticAgent(BaseAgent):
    """ローカル OpenAI 互換モデル専用の敵対的レビューエージェント（Assessment-First Assistant Prefill）。
    - ローカル推論モデルが Critic で長考して JSON 途中切れを起こす事故を構造的に解消し、~15-20秒で厳格JSON評価を返す。
    - `overall_assessment` → `issues` → `approved` の順に生成させることで、結論先走りを防ぐ。
    - ドラフト全文を無言カットせず、全非信頼データを user 側ランダムnonce枠へ隔離し、途中切れ時も完結指摘を fail-closed 回収する。
    """

    _cfg: RuntimeConfig = PrivateAttr()
    _skill_loader: SkillLoader = PrivateAttr()
    _max_iterations: int = PrivateAttr(default=2)
    _llm_caller: Callable[..., dict[str, Any] | None] = PrivateAttr()

    def __init__(
        self,
        name: str,
        cfg: RuntimeConfig,
        skill_loader: SkillLoader,
        max_iterations: int = 2,
        llm_caller: Callable[..., dict[str, Any] | None] | None = None,
    ) -> None:
        super().__init__(
            name=name,
            description="起案された構造化JSONをシニアパートナー視点で敵対的レビューするローカルJSONエージェント",
        )
        self._cfg = cfg
        self._skill_loader = skill_loader
        self._max_iterations = max_iterations
        self._llm_caller = llm_caller or call_local_llm_json

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        assert_local_only_if_required(self._cfg)
        if _should_skip_critic(ctx.session.state, self._max_iterations):
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=_CRITIC_SKIP_JSON)]),
                actions=EventActions(state_delta={"writing:critic_review_raw": _CRITIC_SKIP_JSON}),
            )
            return

        source_digest = str(ctx.session.state.get("writing:source_digest") or "")
        draft_raw = str(ctx.session.state.get("writing:draft_json_raw") or "")
        web_untrusted = str(ctx.session.state.get("writing:web_references_untrusted") or "").strip()

        user_prompt, overflow_err = _build_critic_user_payload(source_digest, draft_raw, web_untrusted)
        if user_prompt is None:
            overflow_payload = {
                "overall_assessment": overflow_err or "ドラフト長超過により自動承認を保留しました。",
                "issues": [
                    {
                        "severity": "major",
                        "section_ref": "全体",
                        "problem": overflow_err or "ドラフトが審査文字数上限を超過しています。",
                        "fix_instruction": "冗長な反復を整理し、規定文字数内に収めてください。",
                    }
                ],
                "approved": False,
            }
            out_txt = json.dumps(overflow_payload, ensure_ascii=False)
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=out_txt)]),
                actions=EventActions(state_delta={"writing:critic_review_raw": out_txt}),
            )
            return

        sys_prompt = self._skill_loader.compose(
            base_skill_id=None,
            role_appendix=_CRITIC_RUBRIC_PROMPT,
        )

        # R10-M3: Retry Critic once on transient parse/infra failure before returning unavailable
        parsed: dict[str, Any] | None = None
        for _retry in range(2):
            raw_res = await asyncio.to_thread(
                self._llm_caller,
                self._cfg,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                prefill='{"overall_assessment": "',
                max_tokens=4096,
                timeout_sec=90.0,
                allow_plain_retry_on_400=True,
                allow_truncated=True,
            )
            if isinstance(raw_res, dict) and raw_res.get("_truncated"):
                salvaged = _recover_truncated_critic_json(str(raw_res.get("_raw") or ""))
                if salvaged is not None:
                    parsed = salvaged
                    break
            elif isinstance(raw_res, dict):
                parsed = raw_res
                break

        if isinstance(parsed, dict):
            # R10-M5: Enforce code-side approval consistency with normalized issues
            raw_issues = parsed.get("issues")
            if isinstance(raw_issues, list):
                parsed["issues"] = raw_issues[:6]
                has_blocking = any(
                    str((it or {}).get("severity") or "major").strip().lower()
                    in ("critical", "major", "high", "blocker", "error")
                    for it in parsed["issues"]
                    if isinstance(it, dict)
                )
                if has_blocking:
                    parsed["approved"] = False
            out_txt = json.dumps(parsed, ensure_ascii=False)
        else:
            out_txt = ""
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=out_txt or "(critic_json_unavailable)")]),
            actions=EventActions(state_delta={"writing:critic_review_raw": out_txt}),
        )


def build_writing_workflow(
    cfg: RuntimeConfig,
    service: PublicLegalService,
    skill_loader: SkillLoader,
    registry: TemplateRegistry,
    override_model: Any = None,
) -> SequentialAgent:
    """汎用書くエージェント（DraftPrep -> [Structurer -> Critic -> Gate] x2 -> DeterministicDocxRender）。"""
    # R8-L2: Respect cfg.llm.writing_reasoning_effort (None inherits cfg.llm.reasoning_effort; "" omits parameter completely)
    w_effort = cfg.llm.writing_reasoning_effort
    structurer_model = build_model(cfg, override_model=override_model, reasoning_effort=w_effort)
    structurer_guard = _make_writing_before_model_guard(cfg, role="structurer", max_iterations=2)

    prep = DraftPrepAgent(
        name="DraftPrep",
        service=service,
        registry=registry,
    )

    structurer = LlmAgent(
        name="MemoStructurer",
        model=structurer_model,
        description="DraftingBundle を読み込み、選択テンプレートのJSONスキーマへ構造化起案するエージェント",
        instruction=skill_loader.make_instruction_provider(
            base_skill_id="core/02_writing_base",
            role_appendix=(
                "## あなたの担当：構造化起案（MemoStructurer）\n"
                "下の素材ダイジェスト（`writing:source_digest`）と出力JSONスキーマ（`writing:schema_json`）を読み、"
                "**厳密にスキーマ準拠のJSONオブジェクト1個だけ**を出力せよ（前置き・解説文・Markdown装飾は不要）。\n\n"
                "### 必須ルール\n"
                "1. 標題は `title` / `to`（御中不要） / `from` / `date` を設定する。\n"
                "2. `sections` は `1. -> (1) -> (i) -> (a)` の4階層（必要な深さまで）で構成し、各階層に分かりやすい小見出し（`heading`）を付ける（先頭に `1.` や `(1)` の番号文字は書かないこと。レンダラーが自動採番する）。\n"
                "3. **章立て・見出し名と記述の充実度**：冒頭に結論・要旨（Conclusion First）を置くのを基本としつつ、それ以降の章構成や見出し文言はテーマ・素材に最も自然な構成（3〜6章程度、必要に応じて `(1)(2)...` の小見出し・比較表を活用）を自律的に設計せよ。**「簡潔」とは冗長な前置きを省くことであり、法的な中身を削ることではない**。提供素材・一次資料（およびWeb参考資料）に含まれる主要論点、改正前後の対比、具体的な数値・閾値、例外・適用除外の各要件、手続変更及び実務上の留意点を省略せず、法務担当者・経営層がそのまま実務判断に使える十分な情報量で展開すること。\n"
                '4. **引用文献・条文引用はすべて脚注へ（端正に）**：本文 `text` に生URIを羅列せず、`citations` 配列に参照番号（例：`["S1", "S2"]`、項号や論点のピンポイント補足が要る場合のみ `{"uri": "S1", "note": "第5項：除外要件"}`）を格納せよ。「参考情報」「金融商品取引法」等の意味のない定型ラベルを `note` に付けず、同一節内で同じ資料を毎行重複引用しないこと。\n'
                "5. 素材にない前提・事実は捏造せず、本文には `[[要確認: ...]]` 等のプレースホルダー記号を残さず自然な日本語（「個別取引の適用可否は取引類型・保有割合等を確認して判断する必要がある」等）で表現したうえで、確認が必要な項目を `missing_fields` へ列挙せよ。\n"
                "6. もし下の「前回の敵対的レビュー指摘（`writing:critic_feedback`）」がある場合は、全指摘を反映した完全な改訂版JSON全文を出力せよ。"
            ),
            state_injections=[
                ("出力JSONスキーマ", "writing:schema_json"),
                ("提供素材・一次資料ダイジェスト", "writing:source_digest"),
                ("前回ドラフトJSON", "writing:draft_json"),
                (
                    "前回ドラフト生出力（パース失敗時の修復用）",
                    "writing:draft_json_prev_raw",
                ),
                ("前回の敵対的レビュー指摘・検証エラー", "writing:critic_feedback"),
            ],
            max_injection_chars=36000,
        ),
        output_key="writing:draft_json_raw",
        before_model_callback=structurer_guard,
    )

    critic: BaseAgent
    # R10-H3: Use LocalJsonCriticAgent ONLY for local loopback OpenAI-compatible servers;
    # external/LAN OpenAI-compatible or Gemini models use standard ADK LlmAgent.
    if override_model is None and cfg.llm.provider == "openai" and is_loopback_api_base(cfg.llm.api_base):
        critic = LocalJsonCriticAgent(
            name="AdversarialCritic",
            cfg=cfg,
            skill_loader=skill_loader,
            max_iterations=2,
        )
    else:
        critic_model = build_model(
            cfg,
            override_model=override_model,
            reasoning_effort=w_effort,
            max_tokens_override=4096,
        )
        critic_guard = _make_writing_before_model_guard(cfg, role="critic", max_iterations=2)
        critic = LlmAgent(
            name="AdversarialCritic",
            model=critic_model,
            description="起案された構造化JSONをシニアパートナー視点で敵対的レビューするエージェント",
            instruction=skill_loader.make_instruction_provider(
                base_skill_id=None,
                role_appendix=_CRITIC_RUBRIC_PROMPT,
            ),
            output_key="writing:critic_review_raw",
            before_model_callback=critic_guard,
        )

    gate = WritingGateAgent(
        name="WritingGate",
        service=service,
        registry=registry,
        max_iterations=2,
        cfg=cfg,
    )

    critic_loop = LoopAgent(
        name="WritingCriticLoop",
        sub_agents=[structurer, critic, gate],
        max_iterations=2,
    )

    renderer = DeterministicDocxRenderAgent(
        name="DeterministicDocxRender",
        service=service,
        registry=registry,
        drafts_dir=cfg.resolve_path(cfg.paths.drafts_dir),
    )

    return SequentialAgent(
        name="LegalWritingWorkflow",
        description="汎用リーガルライティング・パイプライン（素材準備→構造化起案＆敵対的Critic 2ループ→決定論Docx生成）",
        sub_agents=[prep, critic_loop, renderer],
    )


def build_fallback_memo_json(bundle: DraftingBundle) -> dict[str, Any]:
    """LLM未起動時でも決定論的に LegalMemoDocument JSON を組み立てるフォールバック。
    追加前提メモは必ず含め、調査結果は最新優先で収録し、省略が発生した場合は missing_fields へ明示する。
    """
    now_jst = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    date_str = bundle.doc_meta.date or f"{now_jst.year}年{now_jst.month}月{now_jst.day}日"
    title = bundle.doc_meta.title or bundle.instruction[:48] or "法務調査メモ"
    to_val = bundle.doc_meta.to or "関係者各位"
    from_val = bundle.doc_meta.from_ or "法務部"

    missing_notes: list[str] = []
    extra_user_mats = [
        m
        for m in bundle.materials
        if m.source == "user" and ("追加" in m.title or "補足" in m.title or "前提" in m.title)
    ]
    normal_user_mats = [m for m in bundle.materials if m.source == "user" and m not in extra_user_mats]
    research_mats = [m for m in bundle.materials if m.source != "user"]

    cite_refs = [{"uri": a.uri, "note": (a.relevance or None)} for a in bundle.authorities[:20]]
    if len(bundle.authorities) > 20:
        missing_notes.append(f"関連一次資料のうち上位20件を掲載（残余{len(bundle.authorities) - 20}件は省略）")

    sections: list[dict[str, Any]] = [
        {
            "heading": "本メモの目的・結論概要",
            "paragraphs": [
                {
                    "text": bundle.instruction,
                    "citations": cite_refs[:3],
                }
            ],
            "bullets": [],
            "subsections": [],
        }
    ]

    kept_users = normal_user_mats[-3:] + extra_user_mats
    if len(normal_user_mats) > 3:
        missing_notes.append(
            f"相談・質問履歴のうち最新3件＋追加前提を掲載（旧相談{len(normal_user_mats) - 3}件は省略）"
        )
    if kept_users:
        user_paras: list[dict[str, Any]] = []
        for um in kept_users:
            txt = um.text
            if len(txt) > 2500:
                txt = txt[:2500] + "…"
                missing_notes.append(f"素材「{um.title or '相談事項'}」は長文のため2500字で省略")
            user_paras.append({"text": txt, "citations": []})
        sections.append(
            {
                "heading": "前提事実・相談事項",
                "paragraphs": user_paras,
                "bullets": [],
                "subsections": [],
            }
        )

    if research_mats or bundle.authorities:
        sub_secs: list[dict[str, Any]] = []
        kept_research = research_mats[-4:]
        if len(research_mats) > 4:
            missing_notes.append(f"調査結果のうち最新4件を掲載（旧調査{len(research_mats) - 4}件は省略）")
        for idx, rm in enumerate(kept_research, 1):
            all_blocks = [blk.strip() for blk in re.split(r"\n{2,}", rm.text) if blk.strip()]
            if len(all_blocks) > 12:
                missing_notes.append(
                    f"調査結果「{rm.title or idx}」は段落数が多いため12段落で省略（全{len(all_blocks)}段落）"
                )
            paras = []
            for blk in all_blocks[:12]:
                if len(blk) > 1800:
                    blk = blk[:1800] + "…"
                paras.append({"text": blk, "citations": []})
            if paras:
                sub_secs.append(
                    {
                        "heading": rm.title
                        or (f"調査内容の整理（{idx}）" if len(kept_research) > 1 else "調査結果の整理"),
                        "paragraphs": paras,
                        "bullets": [],
                        "subsections": [],
                    }
                )
        if bundle.authorities:
            auth_bullets = [
                {
                    "text": f"{a.title}：{(a.excerpt or a.relevance or '一次資料を確認')[:160]}",
                    "citations": [{"uri": a.uri, "note": a.relevance or None}],
                }
                for a in bundle.authorities[:20]
            ]
            sub_secs.append(
                {
                    "heading": "関連一次資料・根拠条文",
                    "paragraphs": [],
                    "bullets": auth_bullets,
                    "subsections": [],
                }
            )
        sections.append(
            {
                "heading": "法的検討・調査結果",
                "paragraphs": [],
                "bullets": [],
                "subsections": sub_secs,
            }
        )

    return {
        "title": title,
        "to": to_val,
        "from": from_val,
        "date": date_str,
        "sections": sections,
        "missing_fields": missing_notes,
    }


class LegalWriterApp:
    """書くエージェント（LegalWritingWorkflow）の実行ファサード。単独起動・BFF・オーケストレーターから共通利用。"""

    def __init__(
        self,
        cfg: RuntimeConfig,
        service: PublicLegalService | None = None,
        override_model: Any = None,
    ) -> None:
        self.cfg = cfg
        self.service = service or PublicLegalService(cfg)
        self.registry = TemplateRegistry(cfg.resolve_path(cfg.paths.templates_dir))
        self.skill_loader = SkillLoader(cfg.resolve_path(cfg.paths.skills_dir))
        self.drafts_dir = cfg.resolve_path(cfg.paths.drafts_dir)
        self._override_model = override_model
        self._workflow: SequentialAgent | None = None
        self._session_service = InMemorySessionService()
        self._runner: Runner | None = None

    def _ensure_runner(self) -> Runner:
        if self._runner is None:
            self._workflow = build_writing_workflow(
                self.cfg,
                service=self.service,
                skill_loader=self.skill_loader,
                registry=self.registry,
                override_model=self._override_model,
            )
            self._runner = Runner(
                agent=self._workflow,
                app_name="legal-ai-writer",
                session_service=self._session_service,
            )
        return self._runner

    async def draft(
        self,
        bundle: DraftingBundle,
        *,
        use_llm: bool = True,
        user_id: str = "inhouse-user",
        on_step: Callable[[str, str, str], Awaitable[None]] | None = None,
        on_thought: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> DraftingResult:
        """DraftingBundle を受け取り、構造化起案（＋Critic 2ループ）→ 決定論 Docx を返す。"""
        tpl = self.registry.get(bundle.template_hint)
        if not use_llm:
            if on_step:
                await on_step(
                    "writing_render",
                    "running",
                    "決定論テンプレートで Word (.docx) を生成中...",
                )
            fb_builder = tpl.load_fallback_builder() or build_fallback_memo_json
            _, allowed_uris = await asyncio.to_thread(_build_source_digest, bundle, self.service)
            res = await self.render_deterministic(
                fb_builder(bundle),
                template_id=tpl.template_id,
                allowed_uris=set(allowed_uris),
                upstream_warnings=list(bundle.upstream_warnings),
            )
            if on_step:
                await on_step(
                    "writing_render",
                    "done",
                    f"Word文書（{res.docx_filename} / 脚注 {len(res.footnotes)}件）を生成しました",
                )
            return res

        runner = self._ensure_runner()
        run_sid = f"W-{uuid.uuid4().hex[:8]}"
        await self._session_service.create_session(
            app_name="legal-ai-writer",
            user_id=user_id,
            session_id=run_sid,
            state={"drafting:bundle": bundle.model_dump(by_alias=True)},
        )
        if on_step:
            await on_step(
                "writing_prep",
                "running",
                f"テンプレート「{tpl.name}」・素材を準備中...",
            )
        step_map = {
            "DraftPrep": ("writing_prep", "done", "素材準備完了"),
            "MemoStructurer": ("writing_draft", "done", "起案ドラフト作成完了"),
            "AdversarialCritic": ("writing_critic", "done", "内容レビュー完了"),
            "WritingGate": ("writing_gate", "done", "構成・引用検証完了"),
            "DeterministicDocxRender": (
                "writing_render",
                "done",
                "Word (.docx) 生成完了",
            ),
        }
        next_running = {
            "DraftPrep": ("writing_draft", "running", "文書を構成・起案中..."),
            "MemoStructurer": ("writing_critic", "running", "内容をレビュー中..."),
            "AdversarialCritic": ("writing_gate", "running", "構成・引用を検証中..."),
        }
        try:
            run_cfg = RunConfig(streaming_mode=StreamingMode.SSE) if on_thought is not None else RunConfig()
            async for ev in runner.run_async(
                user_id=user_id,
                session_id=run_sid,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part(text=bundle.instruction)],
                ),
                run_config=run_cfg,
            ):
                is_partial = bool(getattr(ev, "partial", False))
                if on_thought and is_partial and ev.content and ev.content.parts:
                    for p in ev.content.parts:
                        if getattr(p, "thought", False) and getattr(p, "text", None):
                            await on_thought(ev.author or "writer", str(p.text))
                if is_partial:
                    continue
                if on_step and ev.author in step_map:
                    st_id, st_state, st_lbl = step_map[ev.author]
                    ev_txt = ""
                    if ev.content and ev.content.parts:
                        ev_txt = "".join(p.text or "" for p in ev.content.parts if getattr(p, "text", None)).strip()
                    if ev.author in ("DraftPrep", "WritingGate", "DeterministicDocxRender") and ev_txt:
                        st_lbl = ev_txt[:90]
                    await on_step(st_id, st_state, st_lbl)
                    if ev.author in next_running:
                        n_id, n_st, n_lbl = next_running[ev.author]
                        await on_step(n_id, n_st, n_lbl)
                    elif ev.author == "WritingGate":
                        if "改訂" in ev_txt or "差し戻し" in ev_txt:
                            await on_step(
                                "writing_draft",
                                "running",
                                "レビュー指摘を反映して改訂中...",
                            )
                        else:
                            await on_step(
                                "writing_render",
                                "running",
                                "Word (.docx) を生成中...",
                            )
            updated = await self._session_service.get_session(
                app_name="legal-ai-writer", user_id=user_id, session_id=run_sid
            )
            raw_res = (updated.state or {}).get("artifact:draft_result") if updated else None
            if isinstance(raw_res, dict):
                return DraftingResult.model_validate(raw_res)
            raise RuntimeError("LegalWritingWorkflow did not produce artifact:draft_result")
        finally:
            await self._session_service.delete_session(app_name="legal-ai-writer", user_id=user_id, session_id=run_sid)

    async def draft_with_fallback(
        self,
        bundle: DraftingBundle,
        *,
        use_llm: bool = True,
        user_id: str = "inhouse-user",
        on_step: Callable[[str, str, str], Awaitable[None]] | None = None,
        on_thought: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> tuple[DraftingResult, bool]:
        """R10-M8: Unified drafting entrypoint with automatic deterministic fallback on LLM failure.

        Returns `(result, actually_used_llm)`.
        """
        try:
            draft_res = await self.draft(
                bundle,
                use_llm=use_llm,
                user_id=user_id,
                on_step=on_step,
                on_thought=on_thought,
            )
            if use_llm and not draft_res.docx_path:
                fb_res = await self.draft(bundle, use_llm=False, user_id=user_id, on_step=on_step)
                fb_res.gate_status = "escalated_to_human"
                fb_res.gate_errors = list(draft_res.gate_errors) + [
                    e for e in fb_res.gate_errors if e not in draft_res.gate_errors
                ]
                fb_res.critic_rounds = draft_res.critic_rounds
                fb_res.critic_notes = list(draft_res.critic_notes) + [
                    "AI構造化JSONの生成が規定ラウンド内で収束しなかったため、決定論テンプレートへフォールバックしてWord生成しました。"
                ]
                return fb_res, False
            return draft_res, use_llm
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not use_llm:
                raise
            logger.exception("Writing LLM pipeline failed; falling back to deterministic renderer")
            fb_res = await self.draft(bundle, use_llm=False, user_id=user_id, on_step=on_step)
            fb_res.gate_status = "escalated_to_human"
            fb_res.gate_errors.append(
                f"AI構造化起案でエラーが発生し決定論フォールバックへ切替えました ({type(exc).__name__}: {str(exc)[:180]})"
            )
            return fb_res, False

    async def render_deterministic(
        self,
        doc_json: dict[str, Any],
        *,
        template_id: str | None = None,
        allowed_uris: set[str] | None = None,
        upstream_warnings: list[str] | None = None,
    ) -> DraftingResult:
        """構造化JSONから非AI決定論で引用検証＋.docx生成を行う（オフライン・高速フォールバック・単体検証用）。"""
        tpl = self.registry.get(template_id)
        validated_json = tpl.validate_json(doc_json)
        gate_errs, net_errs = await asyncio.to_thread(
            verify_draft_citations,
            validated_json,
            allowed_uris,
            self.service,
            cfg=self.cfg,
        )
        up_warns = list(upstream_warnings or [])
        all_errs = gate_errs + net_errs + up_warns
        if not gate_errs and not up_warns and net_errs:
            gate_status = "verification_unavailable"
        elif all_errs:
            gate_status = "escalated_to_human"
        else:
            gate_status = "passed"

        render_fn = tpl.load_renderer()
        draft_id = f"D-{uuid.uuid4().hex[:8]}"
        self.drafts_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.drafts_dir / f"{draft_id}.docx"

        def _resolve_auth(uri: str) -> dict[str, Any]:
            return self.service.get_text(uri, context_window=0)

        rendered = await _run_render_with_cancel_cleanup(
            render_fn,
            validated_json,
            tpl.docx_template_path,
            out_path,
            authority_resolver=_resolve_auth,
        )
        footnotes = [FootnoteEntry.model_validate(f) for f in rendered.get("footnotes") or []]
        safe_title = re.sub(r'[\\/:*?"<>|\r\n]+', "_", str(rendered.get("title") or "legal_memo")).strip(" _")[:60]
        dl_name = f"{safe_title or 'legal_memo'}.docx"
        return DraftingResult(
            draft_id=draft_id,
            template_id=tpl.template_id,
            title=str(rendered.get("title") or "Legal Memorandum"),
            structured_json=validated_json,
            footnotes=footnotes,
            missing_fields=list(rendered.get("missing_fields") or []),
            gate_status=gate_status,
            gate_errors=all_errs,
            critic_rounds=0,
            critic_notes=["非AI決定論モードで引用検証・Word生成"],
            docx_filename=dl_name,
            docx_path=str(out_path),
            preview_markdown=str(rendered.get("preview_markdown") or ""),
        )
