"""ADK Callbacks (non-AI deterministic guards) for model safety, privacy, and KV-cache protection."""

from __future__ import annotations

import json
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


def make_before_model_guard(cfg: RuntimeConfig):
    """本番ローカルモードで外部LLM通信が設定ミスで発生しないよう呼び出し直前に物理検査する。
    あわせて、引用チェック差し戻し（retry_needed）時に ADK 他エージェント発言の抗インジェクション柵を回避しつつ
    Mistral/vLLM 互換の user 末尾ターンを明示付与する。
    """

    def _before_model(callback_context: CallbackContext, llm_request: LlmRequest) -> LlmResponse | None:
        assert_local_only_if_required(cfg)
        if callback_context.state.get("gate:status") == "retry_needed":
            contents = llm_request.contents
            if not contents or contents[-1].role != "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part(text=_RETRY_USER_PROMPT)],
                    )
                )
        return None

    return _before_model


_EXEMPT_META_TOOLS = frozenset({"pub_expand_synonyms", "pub_law_resolve", "pub_coverage_status"})
_SEARCH_RETRIEVAL_TOOLS = frozenset(
    {
        "pub_fsa_search",
        "pub_fsa_gl_search",
        "pub_fsa_qa_search",
        "pub_reg_news_search",
        "pub_hanrei_search",
        "pub_law_get_article",
        "pub_law_history",
        "pub_law_diff",
        "web_legal_search",
        "web_fetch_page",
    }
)


def make_before_tool_guard(cfg: RuntimeConfig, max_tool_calls: int = 12, retry_bonus_calls: int = 5):
    """外部系ツールへの機密固有名詞漏洩ブロック＋ローカルLLM無限ツール呼び出し防止ガード。
    - 軽量メタツール（俗語展開・法令ID解決・収録範囲確認）は上限カウント対象外。
    - 差し戻し（gate:attempt >= 1）時はリトライ用追加枠を自動付与しデッドロックを防ぐ。
    """
    blocked = [t for t in cfg.guards.blocked_private_terms if t]

    def _before_tool(tool: BaseTool, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any] | None:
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
        cnt = int(tool_context.state.get("research:tool_calls") or 0) + 1
        tool_context.state["research:tool_calls"] = cnt
        if cnt > effective_limit:
            return {
                "blocked": True,
                "error": f"ツール呼び出し上限({effective_limit}回)に達しました。これまでに取得した一次資料のみで完全な回答レポートを執筆してください。",
            }
        return None

    return _before_tool


def _record_tool_evidence(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    resp: dict[str, Any],
) -> dict[str, Any] | None:
    """関所1がツール経由で実在URI・ヒット有無・短い参照ハンドル([S1],[S2]...)を判定できるよう session.state へ決定論的に記録する。"""
    if not isinstance(resp, dict):
        return None
    seen: list[str] = list(tool_context.state.get("research:seen_uris") or [])
    seen_set = set(seen)
    handle_to_uri: dict[str, str] = dict(tool_context.state.get("research:handle_to_uri") or {})
    uri_to_handle: dict[str, str] = dict(tool_context.state.get("research:uri_to_handle") or {})
    added_any = False
    assigned_any = False

    def _add(u: Any) -> str | None:
        nonlocal added_any, assigned_any
        if not (isinstance(u, str) and ":" in u):
            return None
        if u not in seen_set:
            seen_set.add(u)
            seen.append(u)
            added_any = True
        h = uri_to_handle.get(u)
        if not h and len(handle_to_uri) < 200:
            next_num = int(tool_context.state.get("session:next_handle_num") or 1)
            h = f"S{next_num}"
            tool_context.state["session:next_handle_num"] = next_num + 1
            handle_to_uri[h] = u
            uri_to_handle[u] = h
            assigned_any = True
        return h

    enriched: dict[str, Any] | None = None
    if resp.get("found") and resp.get("uri"):
        h = _add(resp["uri"])
        if h:
            enriched = dict(resp)
            enriched["ref"] = f"[{h}]"
    if resp.get("found"):
        for side_key in ("before", "after"):
            side = resp.get(side_key)
            if isinstance(side, dict) and side.get("uri"):
                h = _add(side["uri"])
                if h:
                    if enriched is None:
                        enriched = dict(resp)
                    side_copy = dict(side)
                    side_copy["ref"] = f"[{h}]"
                    enriched[side_key] = side_copy
    items = resp.get("items")
    if isinstance(items, list):
        new_items: list[Any] = []
        items_changed = False
        for it in items:
            if isinstance(it, dict):
                it_copy = dict(it)
                if it.get("uri"):
                    h = _add(it["uri"])
                    if h:
                        it_copy["ref"] = f"[{h}]"
                        items_changed = True
                if it.get("doc_uri"):
                    _add(it["doc_uri"])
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
    if assigned_any:
        tool_context.state["research:handle_to_uri"] = handle_to_uri
        tool_context.state["research:uri_to_handle"] = uri_to_handle

    # H-1: 実際の一次資料検索・取得ツールが利用可能ソースに対して実行された場合のみ search_executed=True
    if tool.name in _SEARCH_RETRIEVAL_TOOLS and not resp.get("blocked"):
        err_kind = str(resp.get("error_kind") or "")
        if resp.get("available") is False or err_kind in (
            "offline",
            "network",
            "db_unavailable",
        ):
            unavail: list[str] = list(tool_context.state.get("research:unavailable_sources") or [])
            tag = f"{tool.name}:{err_kind or 'unavailable'}"
            if tag not in unavail:
                unavail.append(tag)
                tool_context.state["research:unavailable_sources"] = unavail
        else:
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
    """KVキャッシュ圧迫防止（先にトリム）→ 表示に残った一次資料URIのみ証跡記録 (C1 / M9)。"""
    cap = cfg.guards.max_tool_response_chars

    def _after_tool(
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: ToolContext,
        tool_response: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not isinstance(tool_response, dict):
            return None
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
