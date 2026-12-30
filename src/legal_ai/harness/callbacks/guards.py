"""ADK Callbacks (non-AI deterministic guards) for model safety, privacy, and KV-cache protection."""

from __future__ import annotations

import json
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from legal_ai.config import RuntimeConfig
from legal_ai.harness.model_factory import assert_local_only_if_required


def make_before_model_guard(cfg: RuntimeConfig):
    """本番ローカルモードで外部LLM通信が設定ミスで発生しないよう呼び出し直前に物理検査する。"""

    def _before_model(callback_context: CallbackContext, llm_request: LlmRequest) -> LlmResponse | None:
        assert_local_only_if_required(cfg)
        return None

    return _before_model


def make_before_tool_guard(cfg: RuntimeConfig, max_tool_calls: int = 14):
    """外部系ツールへの機密固有名詞漏洩ブロック＋ローカルLLM無限ツール呼び出し防止ガード。"""
    blocked = [t for t in cfg.guards.blocked_private_terms if t]

    def _before_tool(tool: BaseTool, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any] | None:
        if tool.name.startswith("web_") and blocked:
            blob = json.dumps(args, ensure_ascii=False)
            found = [term for term in blocked if term in blob]
            if found:
                return {
                    "blocked": True,
                    "error": f"[関所3 固有名詞検出ブロック] 外部検索クエリに機密語 {found} が含まれています。一般論へ置き換えてください。",
                }
        cnt = int(tool_context.state.get("research:tool_calls") or 0) + 1
        tool_context.state["research:tool_calls"] = cnt
        tool_context.state["research:used_tools"] = True
        if cnt > max_tool_calls:
            return {
                "blocked": True,
                "error": f"ツール呼び出し上限({max_tool_calls}回)に達しました。これまでに取得した一次資料のみで回答を執筆してください。",
            }
        return None

    return _before_tool


def make_after_tool_guard(cfg: RuntimeConfig):
    """ツール返却サイズが過大になりローカルMistralのKVキャッシュを圧迫するのを防ぐ。"""
    cap = cfg.guards.max_tool_response_chars

    def _after_tool(
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: ToolContext,
        tool_response: dict[str, Any],
    ) -> dict[str, Any] | None:
        try:
            serialized = json.dumps(tool_response, ensure_ascii=False)
        except TypeError:
            return None
        if len(serialized) <= cap:
            return None
        # 大きな full_text や items があれば安全にトリム
        trimmed = dict(tool_response)
        if isinstance(trimmed.get("full_text"), str) and len(trimmed["full_text"]) > cap - 400:
            trimmed["full_text"] = (
                trimmed["full_text"][: cap - 400]
                + "\n…（長さ上限により省略。必要なら段落・条番号を指定して再取得してください）"
            )
            trimmed["truncated"] = True
            return trimmed
        return None

    return _after_tool
