"""Model factory wrapping LiteLlm (local Mistral/Qwen on vLLM/llama.cpp) and Gemini (factory bench) with strict local-only failsafe."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

import httpx

from legal_ai.config import RuntimeConfig

# C-8: LiteLLM import前にローカルコストマップ使用と localhost の NO_PROXY 強制を設定
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def ensure_localhost_no_proxy() -> None:
    """HTTP_PROXY環境下でも localhost 宛てのプロンプトがプロキシへ流出するのを防ぐ (C-8)。"""
    required = ("127.0.0.1", "localhost", "::1")
    for env_key in ("NO_PROXY", "no_proxy"):
        cur = [x.strip() for x in os.environ.get(env_key, "").split(",") if x.strip()]
        changed = False
        for host in required:
            if host not in cur:
                cur.append(host)
                changed = True
        if changed or env_key not in os.environ:
            os.environ[env_key] = ",".join(cur)


ensure_localhost_no_proxy()


def assert_local_only_if_required(cfg: RuntimeConfig) -> None:
    """C-1 & C-8: 本番ローカルモードでは localhost OpenAI互換以外を物理ブロック。
    外部LLM許可には YAML `allow_external_llm: true` に加え、環境変数 `LEGAL_AI_ALLOW_EXTERNAL=1` も要求する。
    """
    ensure_localhost_no_proxy()
    if cfg.llm.allow_external_llm:
        if os.environ.get("LEGAL_AI_ALLOW_EXTERNAL") != "1":
            raise RuntimeError(
                "[FAILSAFE BLOCK] 外部LLM接続を有効にするには YAML の allow_external_llm: true に加え、"
                "環境変数 LEGAL_AI_ALLOW_EXTERNAL=1 の明示設定が必要です。"
            )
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
    """ローカル OpenAI互換サーバーの /models を照会（trust_env=False でプロキシを完全バイパス）。"""
    if not api_base:
        return {"online": False, "model_id": None, "models": []}
    host = (urlparse(api_base).hostname or "").lower()
    if host not in LOCAL_HOSTS:
        return {
            "online": False,
            "model_id": None,
            "models": [],
            "note": "non_local_api_base",
        }
    url = api_base.rstrip("/") + "/models"
    try:
        with httpx.Client(timeout=timeout_sec, trust_env=False) as client:
            r = client.get(url)
        if r.status_code != 200:
            return {
                "online": False,
                "model_id": None,
                "models": [],
                "status_code": r.status_code,
            }
        payload = r.json()
        ids = [m.get("id") for m in (payload.get("data") or []) if isinstance(m, dict) and m.get("id")]
        return {"online": bool(ids), "model_id": ids[0] if ids else None, "models": ids}
    except (httpx.HTTPError, ValueError, OSError):
        return {"online": False, "model_id": None, "models": []}


def build_model(
    cfg: RuntimeConfig,
    override_model: Any = None,
    *,
    reasoning_effort: str | None = None,
    max_tokens_override: int | None = None,
) -> Any:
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

    from google.adk.models.lite_llm import LiteLlm

    extra_kwargs: dict[str, Any] = {}
    eff_reasoning = cfg.llm.reasoning_effort if reasoning_effort is None else reasoning_effort
    if eff_reasoning and str(eff_reasoning).strip() and cfg.llm.provider == "openai":
        extra_kwargs["reasoning_effort"] = str(eff_reasoning).strip()

    return LiteLlm(
        model=model_name,
        api_base=cfg.llm.api_base,
        api_key=cfg.llm.api_key or "local-unused",
        temperature=cfg.llm.temperature,
        max_tokens=max_tokens_override or cfg.llm.max_tokens,
        **extra_kwargs,
    )
