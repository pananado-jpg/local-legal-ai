"""Model factory wrapping LiteLlm (local Mistral/Qwen on vLLM/llama.cpp) and Gemini (factory bench) with local-only failsafe."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import httpx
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


def probe_local_openai_model(api_base: str | None, timeout_sec: float = 1.5) -> dict[str, Any]:
    """ローカル OpenAI互換サーバー（vLLM / llama.cpp / Ollama）の /models を照会し稼働モデルIDを返す。"""
    if not api_base:
        return {"online": False, "model_id": None, "models": []}
    host = (urlparse(api_base).hostname or "").lower()
    if host not in LOCAL_HOSTS:
        return {"online": False, "model_id": None, "models": [], "note": "non_local_api_base"}
    url = api_base.rstrip("/") + "/models"
    try:
        r = httpx.get(url, timeout=timeout_sec)
        if r.status_code != 200:
            return {"online": False, "model_id": None, "models": [], "status_code": r.status_code}
        payload = r.json()
        ids = [m.get("id") for m in (payload.get("data") or []) if isinstance(m, dict) and m.get("id")]
        return {"online": bool(ids), "model_id": ids[0] if ids else None, "models": ids}
    except Exception:
        return {"online": False, "model_id": None, "models": []}


def build_model(cfg: RuntimeConfig, override_model: Any = None) -> Any:
    """ADK LlmAgent に渡すモデルオブジェクトを生成する。model='openai/auto' 時はローカル稼働モデルを自動検出。"""
    if override_model is not None:
        return override_model
    assert_local_only_if_required(cfg)
    if cfg.llm.provider == "gemini":
        return cfg.llm.model

    model_name = cfg.llm.model
    if model_name in ("auto", "openai/auto"):
        probed = probe_local_openai_model(cfg.llm.api_base)
        if not probed.get("online") or not probed.get("model_id"):
            raise RuntimeError(
                f"ローカルLLMサーバー ({cfg.llm.api_base}) が応答していません。起動後に再試行してください。"
            )
        model_name = f"openai/{probed['model_id']}"

    return LiteLlm(
        model=model_name,
        api_base=cfg.llm.api_base,
        api_key=cfg.llm.api_key or "local-unused",
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
    )
