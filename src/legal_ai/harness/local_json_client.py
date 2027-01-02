"""Shared lightweight local OpenAI-compatible JSON client (Assistant Prefill).

Single source of truth used by:
  - `statute_extractor.py` (Neuro-Symbolic citation extraction)
  - `web_query_screener.py` (privacy-preserving query abstraction)
  - `orchestrator.py` (execution sequence planning)

Always communicates strictly with the configured local OpenAI-compatible endpoint
(bypassing proxy env vars via ProxyHandler({})) and uses Assistant Prefill so
reasoning-capable local models return compact JSON in ~1-3 seconds.
"""

from __future__ import annotations

import http.client
import json
import logging
import re
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from legal_ai.config import RuntimeConfig
from legal_ai.harness.model_factory import LOCAL_HOSTS, probe_local_openai_model

logger = logging.getLogger(__name__)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

# Direct opener that ignores HTTP(S)_PROXY so localhost calls never leak to a corporate proxy
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_loopback_api_base(api_base: str | None) -> bool:
    """Return True iff api_base points to a local loopback host (127.0.0.1 / localhost / ::1)."""
    if not api_base:
        return False
    host = (urlparse(api_base).hostname or "").lower()
    return host in LOCAL_HOSTS


def extract_json_dict(raw: Any) -> dict[str, Any] | None:
    """Extract the first balanced JSON object from raw LLM text (plain, ```json```, or prose-wrapped)."""
    if isinstance(raw, dict):
        return raw
    s = str(raw or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for m in _FENCED_JSON_RE.finditer(s):
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    start = s.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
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
                    try:
                        obj = json.loads(s[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        return None
    return None


def call_local_llm_json(
    cfg: RuntimeConfig,
    *,
    system_prompt: str,
    user_prompt: str,
    prefill: str,
    max_tokens: int = 256,
    timeout_sec: float = 12.0,
    allow_plain_retry_on_400: bool = False,
    allow_truncated: bool = False,
) -> dict[str, Any] | None:
    """Call the local OpenAI-compatible LLM with Assistant Prefill and parse a single JSON dict.

    Returns None if the local LLM is offline, unreachable, or returns invalid JSON.
    When ``allow_truncated=True`` and the server hits ``finish_reason == "length"``,
    returns ``{"_truncated": True, "_raw": combined_text}`` so callers (e.g. Critic)
    can salvage completed items fail-closed instead of discarding the entire output.
    """
    if cfg.llm.provider != "openai" or not cfg.llm.api_base or not is_loopback_api_base(cfg.llm.api_base):
        return None
    probed = probe_local_openai_model(cfg.llm.api_base, timeout_sec=1.2)
    if not probed.get("online"):
        return None

    # R10-H3: Prefer explicitly configured model (e.g. multi-model Ollama); fall back to auto-detected /models[0]
    configured_id = str(cfg.llm.model or "").removeprefix("openai/").strip()
    probed_models = [str(m) for m in (probed.get("models") or []) if m]
    if configured_id and configured_id != "auto" and (not probed_models or configured_id in probed_models):
        model_id = configured_id
    else:
        model_id = str(probed.get("model_id") or configured_id)
    url = cfg.llm.api_base.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.llm.api_key or 'local-unused'}",
    }

    prefill_payload: dict[str, Any] = {
        "model": model_id,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": prefill},
        ],
        "continue_final_message": True,
        "add_generation_prompt": False,
    }

    def _post(body_dict: dict[str, Any]) -> Any:
        req = urllib.request.Request(
            url,
            data=json.dumps(body_dict, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with _NO_PROXY_OPENER.open(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    _NET_ERRS = (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        ValueError,
        OSError,
    )
    used_prefill = True
    try:
        raw_body = _post(prefill_payload)
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and allow_plain_retry_on_400:
            used_prefill = False
            plain_payload: dict[str, Any] = {
                "model": model_id,
                "temperature": 0.0,
                "max_tokens": max(max_tokens, 512),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            try:
                raw_body = _post(plain_payload)
            except _NET_ERRS as exc2:
                logger.debug("Local LLM JSON plain fallback failed: %s", exc2)
                return None
        else:
            logger.debug("Local LLM JSON HTTP %s: %s", exc.code, exc)
            return None
    except _NET_ERRS as exc:
        logger.debug("Local LLM JSON call unavailable: %s", exc)
        return None

    if not isinstance(raw_body, dict):
        return None
    choices = raw_body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return None
    content = str(msg.get("content") or "").strip()
    combined = (prefill + content) if (used_prefill and content and not content.startswith(prefill)) else content
    if choices[0].get("finish_reason") == "length":
        logger.debug("Local LLM JSON truncated at max_tokens=%s", max_tokens)
        if allow_truncated and combined:
            return {"_truncated": True, "_raw": combined}
        return None
    if used_prefill and content and not content.startswith(prefill):
        joined = extract_json_dict(combined)
        if joined is not None:
            return joined
    return extract_json_dict(content)
