"""Model factory wrapping LiteLlm (local Mistral) and Gemini (factory bench) with local-only failsafe."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from google.adk.models.lite_llm import LiteLlm

from legal_ai.config import RuntimeConfig

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def assert_local_only_if_required(cfg: RuntimeConfig) -> None:
    """allow_external_llm=False のとき、ローカル(127.0.0.1/localhost)以外へのLLM接続を物理ブロックする。"""
    if cfg.llm.allow_external_llm:
        return
    if cfg.llm.provider != "openai" or not cfg.llm.api_base:
        raise RuntimeError(
            f"[FAILSAFE BLOCK] allow_external_llm=False ではローカル OpenAI互換エンドポイントのみ許可されます "
            f"(provider={cfg.llm.provider}, api_base={cfg.llm.api_base})"
        )
    host = (urlparse(cfg.llm.api_base).hostname or "").lower()
    if host not in LOCAL_HOSTS:
        raise RuntimeError(f"[FAILSAFE BLOCK] 外部ホスト `{host}` へのLLM接続は本番ローカルモードで禁止されています。")


def build_model(cfg: RuntimeConfig, override_model: Any = None) -> Any:
    """ADK LlmAgent に渡すモデルオブジェクトを生成する。"""
    if override_model is not None:
        return override_model
    assert_local_only_if_required(cfg)
    if cfg.llm.provider == "gemini":
        return cfg.llm.model
    return LiteLlm(
        model=cfg.llm.model,
        api_base=cfg.llm.api_base,
        api_key=cfg.llm.api_key or "local-unused",
    )
