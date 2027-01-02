"""ADK Callbacks (non-AI deterministic guards) for model safety, privacy, and KV-cache protection."""

from __future__ import annotations

import json
import threading
import uuid
from collections import OrderedDict
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from legal_ai.config import RuntimeConfig
from legal_ai.harness.model_factory import assert_local_only_if_required

_RETRY_USER_PROMPT = (
    "前回の調査ドラフトに対する引用確認の指摘事項（システム指示の『引用検証からの再執筆指示』）をすべて解消してください。"
    "不足条文や根拠資料がある場合は追加のツール呼び出しで取得し、前回の調査内容を活かした完全な最終法務調査レポート全文を最初から最後まで清書して出力してください。"
)

# H1: Process-wide thread-safe monotonic handle registry per session_id to prevent parallel tool-call [S#] collisions
_HANDLE_LOCK = threading.Lock()
_SESSION_HANDLES: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_TRACKED_SESSIONS = 256


def _get_session_id(tool_context: ToolContext) -> str:
    inv = getattr(tool_context, "_invocation_context", None)
    sess = getattr(inv, "session", None)
    sid = str(getattr(sess, "id", "") or "")
    if sid:
        return sid
    # Use a unique scope token inside state (never id(state), which CPython reuses after GC)
    scope_id = str(tool_context.state.get("_handle_scope_id") or "")
    if not scope_id:
        scope_id = f"tmp-{uuid.uuid4().hex}"
        tool_context.state["_handle_scope_id"] = scope_id
    return scope_id


def reset_turn_handle_map(session_id: str) -> None:
    """Clear per-turn handle bindings on TurnReset while preserving monotonic next_num across turns (H1/H2)."""
    if not session_id:
        return
    with _HANDLE_LOCK:
        entry = _SESSION_HANDLES.get(session_id)
        if entry is not None:
            entry["handle_to_uri"] = {}
            entry["uri_to_handle"] = {}


def get_session_handle_map(session_id: str) -> dict[str, str]:
    """Return a snapshot copy of the thread-safe handle->URI map for the current turn (H1)."""
    if not session_id:
        return {}
    with _HANDLE_LOCK:
        entry = _SESSION_HANDLES.get(session_id)
        return dict(entry["handle_to_uri"]) if entry else {}


def _allocate_session_handles(
    session_id: str,
    uris: list[str],
    existing_h2u: dict[str, str] | None = None,
    min_next_num: int = 1,
) -> tuple[dict[str, str], dict[str, str], int]:
    """Atomically assign non-colliding monotonic `[S#]` handles across parallel tool threads (H1)."""
    with _HANDLE_LOCK:
        entry = _SESSION_HANDLES.get(session_id)
        if entry is None:
            entry = {
                "next_num": max(1, int(min_next_num or 1)),
                "handle_to_uri": {},
                "uri_to_handle": {},
            }
            _SESSION_HANDLES[session_id] = entry
            while len(_SESSION_HANDLES) > _MAX_TRACKED_SESSIONS:
                _SESSION_HANDLES.popitem(last=False)
        else:
            _SESSION_HANDLES.move_to_end(session_id)
            if min_next_num and min_next_num > entry["next_num"]:
                entry["next_num"] = int(min_next_num)

        h2u: dict[str, str] = entry["handle_to_uri"]
        u2h: dict[str, str] = entry["uri_to_handle"]
        # Seed from any pre-existing state map without overwriting existing bindings
        if existing_h2u:
            for h, u in existing_h2u.items():
                if h and u and h not in h2u and u not in u2h:
                    h2u[h] = u
                    u2h[u] = h
                    if h.startswith("S") and h[1:].isdigit():
                        entry["next_num"] = max(entry["next_num"], int(h[1:]) + 1)

        for u in uris:
            if not (isinstance(u, str) and ":" in u):
                continue
            if u in u2h or len(h2u) >= 200:
                continue
            while f"S{entry['next_num']}" in h2u:
                entry["next_num"] += 1
            h = f"S{entry['next_num']}"
            entry["next_num"] += 1
            h2u[h] = u
            u2h[u] = h

        return dict(h2u), dict(u2h), int(entry["next_num"])


def _has_retry_prompt(contents: list[types.Content]) -> bool:
    for c in contents:
        if c.role == "user" and c.parts:
            for p in c.parts:
                if getattr(p, "text", None) == _RETRY_USER_PROMPT:
                    return True
    return False


def _is_model_text_only(content: types.Content) -> bool:
    if content.role != "model" or not content.parts:
        return False
    has_fc = any(getattr(p, "function_call", None) is not None for p in content.parts)
    has_txt = any(bool(getattr(p, "text", None)) and not getattr(p, "thought", False) for p in content.parts)
    return has_txt and not has_fc


_SEARCH_LIST_TOOLS = frozenset(
    {
        "pub_fsa_search",
        "pub_fsa_gl_search",
        "pub_fsa_qa_search",
        "pub_reg_news_search",
        "pub_hanrei_search",
        "web_legal_search",
    }
)


def _is_substantive_tool_part(p: types.Part) -> bool:
    """H-5: Exclude stubs (already_fetched/blocked/disabled) and exempt meta tools when finding the latest round."""
    fr = getattr(p, "function_response", None)
    if fr is None:
        return False
    if fr.name in _EXEMPT_META_TOOLS:
        return False
    resp = fr.response
    if isinstance(resp, dict) and (resp.get("already_fetched") or resp.get("blocked") or resp.get("disabled")):
        return False
    return True


def _fold_stale_search_responses(contents: list[types.Content], *, min_total_chars: int = 6000) -> None:
    """Context hygiene for local LLMs (H-5 safe):
    Compact search-hit lists from earlier substantive tool rounds into concise summaries
    (preserving ref, uri, title, date/as_of, and a compact 120-char snippet) ONLY when total
    tool content exceeds `min_total_chars`, while ignoring stub/blocked/meta responses and
    preserving the latest substantive tool turn AND all deep-read full texts verbatim.
    """
    last_fr_idx = -1
    total_tool_chars = 0
    for idx, c in enumerate(contents):
        if not c.parts:
            continue
        has_substantive = False
        for p in c.parts:
            fr = getattr(p, "function_response", None)
            if fr is not None:
                if isinstance(fr.response, dict):
                    total_tool_chars += len(json.dumps(fr.response, ensure_ascii=False))
                if _is_substantive_tool_part(p):
                    has_substantive = True
        if has_substantive:
            last_fr_idx = idx
    if last_fr_idx <= 0 or total_tool_chars < min_total_chars:
        return

    for idx in range(last_fr_idx):
        c = contents[idx]
        if not c.parts:
            continue
        changed = False
        new_parts: list[types.Part] = []
        for p in c.parts:
            fr = getattr(p, "function_response", None)
            if (
                fr is not None
                and fr.name in _SEARCH_LIST_TOOLS
                and isinstance(fr.response, dict)
                and isinstance(fr.response.get("items"), list)
                and len(fr.response["items"]) >= 2
                and not fr.response.get("folded")
            ):
                compact_items = []
                for it in fr.response["items"]:
                    if not isinstance(it, dict):
                        continue
                    ci: dict[str, Any] = {}
                    if it.get("ref"):
                        ci["ref"] = it["ref"]
                    if it.get("uri"):
                        ci["uri"] = it["uri"]
                    if it.get("title"):
                        ci["title"] = str(it["title"])[:80]
                    for dk in ("as_of", "published_date", "date"):
                        if it.get(dk):
                            ci[dk] = it[dk]
                    raw_snip = str(it.get("snippet") or it.get("excerpt") or "").strip()
                    if raw_snip:
                        ci["snippet"] = raw_snip[:120]
                    compact_items.append(ci)
                compact_resp = {
                    "folded": True,
                    "total": fr.response.get("total", len(compact_items)),
                    "items": compact_items,
                }
                new_parts.append(
                    types.Part(function_response=types.FunctionResponse(id=fr.id, name=fr.name, response=compact_resp))
                )
                changed = True
            else:
                new_parts.append(p)
        if changed:
            contents[idx] = types.Content(role=c.role, parts=new_parts)


def make_before_model_guard(cfg: RuntimeConfig):
    """本番ローカルモードで外部LLM通信が設定ミスで発生しないよう呼び出し直前に物理検査する。
    あわせて、(1) 過去ラウンドの検索ヒット一覧を軽量サマリへ畳んでローカルLLMのコンテキスト肥大を防ぎ、
    (2) 引用チェック差し戻し（retry_needed）時に固定位置へ日本語 user ターンを挿入する (M2)。
    """

    def _before_model(callback_context: CallbackContext, llm_request: LlmRequest) -> LlmResponse | None:
        assert_local_only_if_required(cfg)
        if llm_request.contents:
            _fold_stale_search_responses(llm_request.contents)
        if callback_context.state.get("gate:status") == "retry_needed":
            contents = llm_request.contents
            if not _has_retry_prompt(contents):
                retry_msg = types.Content(
                    role="user",
                    parts=[types.Part(text=_RETRY_USER_PROMPT)],
                )
                # M2: Insert right after the rejected Round-1 model text turn so Round-2 tool calls never create consecutive model turns
                insert_idx: int | None = None
                for idx in range(len(contents) - 1, -1, -1):
                    if _is_model_text_only(contents[idx]):
                        insert_idx = idx + 1
                        break
                if insert_idx is not None:
                    contents.insert(insert_idx, retry_msg)
                elif not contents or contents[-1].role != "user":
                    contents.append(retry_msg)
        return None

    return _before_model


_EXEMPT_META_TOOLS = frozenset({"pub_expand_synonyms", "pub_law_resolve", "pub_coverage_status"})
_PRIMARY_RETRIEVAL_TOOLS = frozenset(
    {
        "pub_fsa_search",
        "pub_fsa_gl_search",
        "pub_fsa_qa_search",
        "pub_reg_news_search",
        "pub_hanrei_search",
        "pub_law_get_article",
        "pub_law_history",
        "pub_law_diff",
    }
)
_SEARCH_RETRIEVAL_TOOLS = _PRIMARY_RETRIEVAL_TOOLS | frozenset({"web_legal_search", "web_fetch_page"})
_DEEP_READ_TOOLS = frozenset({"pub_get_text", "pub_law_get_article", "pub_law_diff", "web_fetch_page"})
_DEDUP_ELIGIBLE_TOOLS = _SEARCH_RETRIEVAL_TOOLS | _DEEP_READ_TOOLS


def make_before_tool_guard(cfg: RuntimeConfig, max_tool_calls: int = 12, retry_bonus_calls: int = 5):
    """外部系ツールへの機密固有名詞漏洩ブロック＋ローカルLLM無限ツール呼び出し防止ガード。
    - 軽量メタツール（俗語展開・法令ID解決・収録範囲確認）は上限カウント対象外。
    - Web検索OFF時の web_* 呼び出しは上限・証跡を消費させずに即時 disabled を返す (H4)。
    - 上限到達でブロックした呼び出しはカウントを加算しない (M1)。
    - 差し戻し（gate:attempt >= 1）時はリトライ用追加枠を自動付与しデッドロックを防ぐ。
    """
    blocked = [t for t in cfg.guards.blocked_private_terms if t]

    def _before_tool(tool: BaseTool, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any] | None:
        # H4: When Web search is OFF, short-circuit web_* tools without consuming tool budget or polluting gate state
        if tool.name in ("web_legal_search", "web_fetch_page"):
            allow_ws = bool(cfg.web_search.enabled and tool_context.state.get("session:allow_web_search"))
            if not allow_ws:
                return {
                    "available": False,
                    "disabled": True,
                    "found": False,
                    "total": 0,
                    "items": [],
                    "note": "Web検索は現在OFFです（ローカルDBとe-Govのみで調査を完了してください）。",
                }
        # web_legal_search は内部でローカルLLM抽象化＋機密語除去を行うため事前ブロックせず通過させ、
        # それ以外の未スクリーニング web_* ツールのみ厳格ブロックする
        if tool.name.startswith("web_") and tool.name != "web_legal_search" and blocked:
            blob = json.dumps(args, ensure_ascii=False)
            found = [term for term in blocked if term in blob]
            if found:
                return {
                    "blocked": True,
                    "error": f"[機密語ブロック] 外部検索クエリに機密語 {found} が含まれています。一般論へ置き換えてください。",
                }
        tool_context.state["research:used_tools"] = True
        if tool.name in _EXEMPT_META_TOOLS:
            return None
        attempt = int(tool_context.state.get("gate:attempt") or 0)
        effective_limit = max_tool_calls + (attempt * retry_bonus_calls)
        # M1: Check limit BEFORE dedup & increment so blocked calls never consume Round-2 retry bonus calls
        cur_cnt = int(tool_context.state.get("research:tool_calls") or 0)
        if cur_cnt >= effective_limit:
            return {
                "blocked": True,
                "error": f"ツール呼び出し上限({effective_limit}回)に達しました。これまでに取得した一次資料のみで完全な回答レポートを執筆してください。",
            }
        # Pure cache-dedup (R8-H4 + R9-H1/H2/M1/L4): avoid wasting tool budget re-fetching already-shown full text; charge budget after 5 stubs
        if args and tool.name in _DEDUP_ELIGIBLE_TOOLS:
            sig = _make_tool_sig(tool.name, args)
            called_sigs: list[str] = list(tool_context.state.get("research:called_sigs") or [])
            is_dup = sig in called_sigs
            dup_note = (
                "同一条件で本ターン取得済みです。すでに取得済みの結果を参照して次の調査または執筆へ進んでください。"
            )
            if not is_dup and tool.name in ("pub_get_text", "web_fetch_page"):
                raw_target = str(args.get("uri") or args.get("web_id") or "").strip()
                norm_uri = (
                    raw_target
                    if ":" in raw_target
                    else (f"web:{raw_target}" if tool.name == "web_fetch_page" and raw_target else "")
                )
                if tool.name == "pub_get_text":
                    default_cw = 1 if norm_uri.startswith("hanrei:") else 0
                    try:
                        raw_cw = args.get("context_window")
                        ctx_win = default_cw if (raw_cw is None or raw_cw == "") else int(raw_cw)
                    except (TypeError, ValueError):
                        ctx_win = 1
                        args["context_window"] = 1
                else:
                    ctx_win = 0
                full_read_uris: list[str] = list(tool_context.state.get("research:full_read_uris") or [])
                if norm_uri and ctx_win == 0 and norm_uri in full_read_uris:
                    is_dup = True
                    dup_note = "このURIの本文は本ターンですでに全文取得済みです。未読の一次資料（施行令・府令・パブコメ・Q&A等）の確認または執筆へ進んでください。"
            if is_dup:
                stubs = int(tool_context.state.get("research:dup_stubs") or 0) + 1
                tool_context.state["research:dup_stubs"] = stubs
                if stubs > 5:
                    tool_context.state["research:tool_calls"] = cur_cnt + 1
                return {"already_fetched": True, "note": dup_note}
        tool_context.state["research:tool_calls"] = cur_cnt + 1
        return None

    return _before_tool


def _make_tool_sig(tool_name: str, args: dict[str, Any]) -> str:
    try:
        return f"{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
    except TypeError:
        return f"{tool_name}:{args!r}"


def _record_tool_evidence(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    resp: dict[str, Any],
) -> dict[str, Any] | None:
    """関所1がツール経由で実在URI・ヒット有無・短い参照ハンドル([S1],[S2]...)を判定できるよう session.state へ決定論的に記録する。"""
    if not isinstance(resp, dict):
        return None
    # H4 & R8-H4: Disabled/off-toggle and already_fetched stub responses must never affect search_executed, unavailable_sources, or traces
    if resp.get("disabled") is True or resp.get("already_fetched") is True:
        return None

    # R8-H4: Record dedup signature ONLY after a clean successful execution (never cache network/blocked/warning failures!)
    if (
        args
        and tool.name in _DEDUP_ELIGIBLE_TOOLS
        and not resp.get("blocked")
        and not resp.get("error_kind")
        and not resp.get("fetch_warning")
        and resp.get("available") is not False
    ):
        sig = _make_tool_sig(tool.name, args)
        called_sigs: list[str] = list(tool_context.state.get("research:called_sigs") or [])
        if sig not in called_sigs:
            called_sigs.append(sig)
            tool_context.state["research:called_sigs"] = called_sigs[-60:]

    seen: list[str] = list(tool_context.state.get("research:seen_uris") or [])
    seen_set = set(seen)
    cand_uris: list[str] = []

    def _collect(u: Any) -> None:
        if isinstance(u, str) and ":" in u and u not in cand_uris:
            cand_uris.append(u)

    if resp.get("found") and resp.get("uri"):
        _collect(resp["uri"])
    if resp.get("found"):
        for side_key in ("before", "after"):
            side = resp.get(side_key)
            if isinstance(side, dict) and side.get("uri"):
                _collect(side["uri"])
    items = resp.get("items")
    if isinstance(items, list):
        for it in items:
            if isinstance(it, dict):
                if it.get("uri"):
                    _collect(it["uri"])
                if it.get("doc_uri"):
                    _collect(it["doc_uri"])

    added_any = False
    for u in cand_uris:
        if u not in seen_set:
            seen_set.add(u)
            seen.append(u)
            added_any = True

    sid = _get_session_id(tool_context)
    existing_h2u = dict(tool_context.state.get("research:handle_to_uri") or {})
    min_next = int(tool_context.state.get("session:next_handle_num") or 1)
    handle_to_uri, uri_to_handle, next_num = _allocate_session_handles(
        sid, cand_uris, existing_h2u=existing_h2u, min_next_num=min_next
    )

    enriched: dict[str, Any] | None = None
    if resp.get("found") and resp.get("uri"):
        h = uri_to_handle.get(str(resp["uri"]))
        if h:
            enriched = dict(resp)
            enriched["ref"] = f"[{h}]"
    if resp.get("found"):
        for side_key in ("before", "after"):
            side = resp.get(side_key)
            if isinstance(side, dict) and side.get("uri"):
                h = uri_to_handle.get(str(side["uri"]))
                if h:
                    if enriched is None:
                        enriched = dict(resp)
                    side_copy = dict(side)
                    side_copy["ref"] = f"[{h}]"
                    enriched[side_key] = side_copy
    if isinstance(items, list):
        new_items: list[Any] = []
        items_changed = False
        for it in items:
            if isinstance(it, dict):
                it_copy = dict(it)
                if it.get("uri"):
                    h = uri_to_handle.get(str(it["uri"]))
                    if h:
                        it_copy["ref"] = f"[{h}]"
                        items_changed = True
                new_items.append(it_copy)
            else:
                new_items.append(it)
        if items_changed:
            if enriched is None:
                enriched = dict(resp)
            enriched["items"] = new_items

    if added_any:
        tool_context.state["research:seen_uris"] = seen[:500]
        tool_context.state["research:any_hits"] = True
    if (
        tool.name in _DEEP_READ_TOOLS
        and resp.get("found")
        and not resp.get("fetch_warning")
        and resp.get("body_source") != "snippet_only"
        and cand_uris
    ):
        deep_uris: list[str] = list(tool_context.state.get("research:deep_uris") or [])
        deep_set = set(deep_uris)
        for u in cand_uris:
            if u not in deep_set:
                deep_set.add(u)
                deep_uris.append(u)
        tool_context.state["research:deep_uris"] = deep_uris[:40]
    # R9-H1 & H2: Record `full_read_uris` ONLY when the complete text was actually returned (excludes pub_law_diff unified-only, truncated, and snippet_only)
    if (
        tool.name in {"pub_get_text", "pub_law_get_article", "web_fetch_page"}
        and resp.get("found")
        and resp.get("uri")
        and not resp.get("fetch_warning")
        and not resp.get("truncated")
        and resp.get("body_source") != "snippet_only"
    ):
        full_reads: list[str] = list(tool_context.state.get("research:full_read_uris") or [])
        u_full = str(resp["uri"])
        if u_full not in full_reads:
            tool_context.state["research:full_read_uris"] = (full_reads + [u_full])[-40:]
    if cand_uris:
        tool_context.state["research:handle_to_uri"] = handle_to_uri
        tool_context.state["research:uri_to_handle"] = uri_to_handle
        tool_context.state["session:next_handle_num"] = next_num

    # H-1 / H4: Only successful primary-source searches count toward search_executed; web tools alone never satisfy primary search_executed
    if tool.name in _SEARCH_RETRIEVAL_TOOLS and not resp.get("blocked"):
        err_kind = str(resp.get("error_kind") or "")
        if resp.get("available") is False or err_kind in (
            "offline",
            "network",
            "db_unavailable",
        ):
            if tool.name in _PRIMARY_RETRIEVAL_TOOLS:
                unavail: list[str] = list(tool_context.state.get("research:unavailable_sources") or [])
                tag = f"{tool.name}:{err_kind or 'unavailable'}"
                if tag not in unavail:
                    unavail.append(tag)
                    tool_context.state["research:unavailable_sources"] = unavail
        elif tool.name in _PRIMARY_RETRIEVAL_TOOLS:
            tool_context.state["research:search_executed"] = True

    # 検索証跡を自動蓄積（ResearchPacket.search_trace へ反映するため）
    if tool.name in (
        "pub_fsa_search",
        "pub_fsa_gl_search",
        "pub_fsa_qa_search",
        "pub_reg_news_search",
        "pub_hanrei_search",
        "pub_law_get_article",
        "pub_law_history",
        "pub_law_diff",
        "web_legal_search",
    ):
        traces: list[dict[str, Any]] = list(tool_context.state.get("research:search_traces") or [])
        q_list = [str(v) for k, v in (args or {}).items() if k in ("keywords", "law_id", "article") and v]
        if tool.name == "web_legal_search":
            sq = str(resp.get("screened_query") or "").strip()
            if sq:
                q_list = [sq]
        hits_total = int(resp.get("total", 1 if resp.get("found") else 0))
        traces.append(
            {
                "source": tool.name,
                "queries": q_list[:4] or ["*"],
                "hits_total": hits_total,
                "coverage_note": str(resp.get("coverage_note") or resp.get("as_of") or ""),
            }
        )
        tool_context.state["research:search_traces"] = traces[:30]
    return enriched


def _truncate_response(resp: dict[str, Any], cap: int) -> dict[str, Any]:
    """シリアライズ後文字数が必ず cap 以下になるよう決定論的にトリムする (H-8 / C1)。"""
    trimmed = dict(resp)
    # C1: structured_blocks は右ペインUIビューア専用。LLMへ渡す前に必ず除去して巨大条文(金商法2条等)の膨張を防ぐ
    trimmed.pop("structured_blocks", None)
    if len(json.dumps(trimmed, ensure_ascii=False)) <= cap:
        return trimmed

    # 1. comment_text + answer_text が揃っている場合、重複する full_text を先に落とす
    if trimmed.get("comment_text") and trimmed.get("answer_text") and isinstance(trimmed.get("full_text"), str):
        trimmed.pop("full_text", None)
        trimmed["truncated"] = True
        if len(json.dumps(trimmed, ensure_ascii=False)) <= cap:
            return trimmed

    # 1b. pub_law_diff が大きい場合、差分サマリーを残して before/after の冗長 full_text を先に圧縮
    if trimmed.get("source_type") == "law_diff":
        for side_key in ("before", "after"):
            side = trimmed.get(side_key)
            if isinstance(side, dict) and isinstance(side.get("full_text"), str) and len(side["full_text"]) > 800:
                s_copy = dict(side)
                s_copy["full_text"] = s_copy["full_text"][:800] + "\n…（全文は uri を pub_get_text で取得可）"
                trimmed[side_key] = s_copy
                trimmed["truncated"] = True
        if len(json.dumps(trimmed, ensure_ascii=False)) <= cap:
            return trimmed

    # 2. items リストが大きい場合、スニペットを縮めた上で末尾から件数を削減
    if isinstance(trimmed.get("items"), list) and trimmed["items"]:
        compact_items: list[dict[str, Any]] = []
        for it in trimmed["items"]:
            if isinstance(it, dict):
                c = dict(it)
                for k in ("snippet", "comment_snippet", "answer_snippet"):
                    if isinstance(c.get(k), str) and len(c[k]) > 140:
                        c[k] = c[k][:140] + "…"
                compact_items.append(c)
            else:
                compact_items.append(it)
        trimmed["items"] = compact_items
        while len(trimmed["items"]) > 1 and len(json.dumps(trimmed, ensure_ascii=False)) > cap:
            trimmed["items"].pop()
        trimmed["truncated"] = True
        trimmed["truncated_note"] = "件数上限により一部省略。詳細が必要なURIは pub_get_text で取得してください。"
        if len(json.dumps(trimmed, ensure_ascii=False)) <= cap:
            return trimmed

    # 2b. 補助リスト（upcoming_amendments / revisions / changed_paragraphs 等）が大きければ先に縮める
    for list_key in ("upcoming_amendments", "revisions", "changed_paragraphs"):
        val_l = trimmed.get(list_key)
        if isinstance(val_l, list) and len(val_l) > 3:
            trimmed[list_key] = val_l[:3]
            trimmed["truncated"] = True
            if len(json.dumps(trimmed, ensure_ascii=False)) <= cap:
                return trimmed

    # 3. 大きなテキストフィールドを安全に切り詰め
    for field in ("full_text", "answer_text", "comment_text", "diff_unified"):
        val = trimmed.get(field)
        if isinstance(val, str) and len(val) > 400:
            excess = len(json.dumps(trimmed, ensure_ascii=False)) - cap
            if excess <= 0:
                break
            keep = max(300, len(val) - excess - 120)
            trimmed[field] = val[:keep] + "\n…（長さ上限により省略）"
            trimmed["truncated"] = True

    # 4. 最終防波堤: 必ず進捗を検証し無限ループを物理的に不可能にする (C1)
    for _ in range(64):
        cur_size = len(json.dumps(trimmed, ensure_ascii=False))
        if cur_size <= cap:
            break
        longest_k = max(
            (k for k, v in trimmed.items() if isinstance(v, str) and len(v) > 64),
            key=lambda k: len(trimmed[k]),
            default=None,
        )
        if longest_k is not None:
            new_len = max(63, len(trimmed[longest_k]) // 2)
            trimmed[longest_k] = trimmed[longest_k][: min(new_len, 63)] + "…"
            trimmed["truncated"] = True
        else:
            longest_list_k = max(
                (k for k, v in trimmed.items() if isinstance(v, list) and len(v) > 0),
                key=lambda k: len(json.dumps(trimmed[k], ensure_ascii=False)),
                default=None,
            )
            if longest_list_k is None:
                break
            trimmed[longest_list_k] = trimmed[longest_list_k][:-1]
            trimmed["truncated"] = True
        if len(json.dumps(trimmed, ensure_ascii=False)) >= cur_size:
            break

    return trimmed


def make_after_tool_guard(cfg: RuntimeConfig):
    """KVキャッシュ圧迫防止（ツール種別ごとの適正サイズで先にトリム）→ 表示に残った一次資料URIのみ証跡記録 (C1 / M9)。"""
    base_cap = cfg.guards.max_tool_response_chars
    is_local_openai = cfg.llm.provider == "openai"

    def _effective_cap(tool_name: str) -> int:
        if tool_name in _SEARCH_LIST_TOOLS:
            return min(base_cap, 4500)
        if tool_name == "web_fetch_page":
            return min(base_cap, 3600)
        if is_local_openai and tool_name in ("pub_law_get_article", "pub_get_text"):
            return min(base_cap, 7500)
        return base_cap

    def _after_tool(
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: ToolContext,
        tool_response: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not isinstance(tool_response, dict):
            return None
        cap = _effective_cap(tool.name)
        working = dict(tool_response)
        removed_blocks = working.pop("structured_blocks", None) is not None
        was_truncated = removed_blocks
        # "ref": "[S99]" 追記分の余裕を確保して先にトリム (M9: 表示されないアイテムにハンドルを発行しない)
        n_items = len(working["items"]) if isinstance(working.get("items"), list) else 1
        ref_headroom = min(cap // 3, max(40, n_items * 22))
        trim_cap = max(256, cap - ref_headroom)
        try:
            serialized = json.dumps(working, ensure_ascii=False)
            if len(serialized) > trim_cap:
                working = _truncate_response(working, trim_cap)
                was_truncated = True
        except TypeError:
            pass
        enriched = _record_tool_evidence(tool, args, tool_context, working)
        final_obj = enriched if enriched is not None else working
        # 最終確認: 万一 "ref" 付与後に cap を僅かに超えた場合も厳格に cap 以下へ収める
        try:
            if len(json.dumps(final_obj, ensure_ascii=False)) > cap:
                final_obj = _truncate_response(final_obj, cap)
                was_truncated = True
                return final_obj
        except TypeError:
            pass
        if enriched is not None:
            return enriched
        return working if was_truncated else None

    return _after_tool
