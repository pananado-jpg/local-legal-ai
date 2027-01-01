"""Local-LLM Query Screener & Abstractor for privacy-preserving Web Search.

Runs strictly against the local OpenAI-compatible LLM (e.g., on-prem vLLM on EdgeXpert)
so screening itself NEVER leaks confidential case facts externally.
Transforms raw case-specific queries into clean, general statutory / regulatory / legal
search keywords before hitting SearXNG or any external search engine.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
import urllib.error
import urllib.request
from typing import Any

from legal_ai.config import RuntimeConfig
from legal_ai.harness.model_factory import probe_local_openai_model

logger = logging.getLogger(__name__)

_SCREENER_SYSTEM_PROMPT = (
    "あなたは企業法務・金融法務向けの「Web検索クエリ抽象化・匿名化フィルタ」である。\n"
    "入力された検索クエリから、クライアント名・個別企業名・人名・案件コード・具体的金額・口座番号・メールアドレス・内部事情などの機密固有名詞を完全に除去し、"
    "「法令名・条番号・制度名・規制トピック・改正年・一般法務用語」のみで構成された安全な一般検索クエリ（2〜6語程度）へ変換してJSON 1個のみを出力せよ。\n"
    '出力形式: {"safe_query": "一般化された検索語句", "redacted": ["除去した語句"]}\n\n'
    "ルール：\n"
    "1. 公的機関名（金融庁、日証協、JPX等）、法律名（金商法、銀行法、会社法等）、条番号、法務一般用語（公開買付、30%ルール、分別管理、AML等）、改正年（令和6年、2026年等）は残してよい。\n"
    "2. 個別の民間会社名（〇〇株式会社、△△銀行、A社等）、個人名、取引金額、プロジェクト名、内部メモ固有の事実は必ず除去または一般概念（例: 上場会社、第一種金商業）へ置換せよ。\n"
    "3. 入力が既に一般的な法務用語のみであれば、そのまま簡潔な検索クエリとして返してよい（過剰に削らないこと）。\n"
    "4. JSON以外の前置き・解説・Markdown記法は一切出力しないこと。"
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# C1: Use (?<!\d)...(?!\d) instead of \b so Japanese text adjacent to digits (電話03-1234-5678へ / 口座1234567に) is caught
_PHONE_OR_ACCT_RE = re.compile(r"(?:(?<!\d)\d{2,4}[-ー－]\d{2,4}[-ー－]\d{3,4}(?!\d)|(?<!\d)\d{7,}(?!\d))")
# C1: Strip specific corporate names without eating legal terms like 「会社法 株式会社の機関設計」
_CORP_SUFFIX_RE = re.compile(
    r"[^\s、。・「」『』（）()\[\],，:：/／はがをにでとやもへ]{1,20}"
    r"(?:ホールディングス株式会社|株式会社|有限会社|合同会社|合資会社)"
)
_CORP_PREFIX_RE = re.compile(
    r"(?:株式会社|有限会社|合同会社|合資会社)"
    r"(?!(?:の|に|を|が|と|へ|で|は|制度|設立|機関|法))"
    r"[^\s、。・「」『』（）()\[\],，:：/／はがをにでとやもへ]{1,20}"
)


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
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


def _deterministic_sanitize(query: str, blocked_terms: list[str]) -> tuple[str, list[str]]:
    """Defense-in-depth deterministic sanitizer: NFKC-normalizes and strips registered private terms, emails, phone/account numbers, and explicit company names."""
    redacted: list[str] = []
    q = unicodedata.normalize("NFKC", (query or "").strip())
    for term in blocked_terms:
        t = unicodedata.normalize("NFKC", (term or "").strip())
        if t and t in q:
            q = q.replace(t, " ")
            redacted.append(t)
    for rx in (_EMAIL_RE, _PHONE_OR_ACCT_RE, _CORP_SUFFIX_RE, _CORP_PREFIX_RE):
        for m in rx.findall(q):
            if m and m not in redacted:
                redacted.append(m)
        q = rx.sub(" ", q)
    q = re.sub(r"\s+", " ", q).strip()[:160]
    return q, redacted


def screen_web_query_via_local_llm(
    cfg: RuntimeConfig,
    raw_query: str,
    *,
    timeout_sec: float = 12.0,
    allow_deterministic_fallback: bool = False,
) -> dict[str, Any]:
    """Screen & abstract a raw query using the local LLM (FAIL-CLOSED by default, C1).

    Returns:
      {
        "ok": bool,
        "original_query": str,
        "safe_query": str,
        "redacted": list[str],
        "method": "local_llm" | "deterministic_fallback" | "blocked_fail_closed",
        "error": str | None,
      }
    """
    orig = (raw_query or "").strip()
    blocked = [t for t in cfg.guards.blocked_private_terms if t]
    if not orig:
        return {
            "ok": False,
            "original_query": "",
            "safe_query": "",
            "redacted": [],
            "method": "blocked_fail_closed",
            "error": "empty_query",
        }

    llm_safe: str | None = None
    llm_redacted: list[str] = []

    if cfg.llm.provider == "openai" and cfg.llm.api_base:
        probed = probe_local_openai_model(cfg.llm.api_base, timeout_sec=1.0)
        if probed.get("online"):
            model_id = str(probed.get("model_id") or cfg.llm.model).removeprefix("openai/")
            url = cfg.llm.api_base.rstrip("/") + "/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg.llm.api_key or 'local-unused'}",
            }
            prefix = '{"safe_query": "'
            payload: dict[str, Any] = {
                "model": model_id,
                "temperature": 0.0,
                "max_tokens": 256,
                "messages": [
                    {"role": "system", "content": _SCREENER_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"以下のクエリを安全な一般法務検索語句へ抽象化せよ：\n{orig[:600]}",
                    },
                    {"role": "assistant", "content": prefix},
                ],
                "continue_final_message": True,
                "add_generation_prompt": False,
            }
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                msg = ((body.get("choices") or [{}])[0]).get("message") or {}
                content = str(msg.get("content") or "")
                if content and not content.lstrip().startswith("{"):
                    content = prefix + content
                parsed = _extract_json_dict(content)
                if isinstance(parsed, dict) and isinstance(parsed.get("safe_query"), str):
                    cand = parsed["safe_query"].strip()
                    if cand:
                        llm_safe = cand
                        if isinstance(parsed.get("redacted"), list):
                            llm_redacted = [str(x).strip() for x in parsed["redacted"] if str(x).strip()]
            except (
                urllib.error.URLError,
                TimeoutError,
                json.JSONDecodeError,
                OSError,
            ) as exc:
                logger.debug("Local web query screener error: %s", exc)

    if llm_safe is not None:
        norm_safe = unicodedata.normalize("NFKC", llm_safe)
        # C1: Fail closed if any term the LLM itself marked as redacted still leaks into safe_query
        leaked_terms = [
            rt
            for rt in llm_redacted
            if len(unicodedata.normalize("NFKC", rt)) >= 2
            and unicodedata.normalize("NFKC", rt).lower() in norm_safe.lower()
        ]
        if leaked_terms:
            return {
                "ok": False,
                "original_query": orig,
                "safe_query": "",
                "redacted": list(dict.fromkeys(llm_redacted)),
                "method": "blocked_fail_closed",
                "error": "screener_redaction_leak",
            }
        final_q, det_redacted = _deterministic_sanitize(llm_safe, blocked)
        all_redacted = list(dict.fromkeys(llm_redacted + det_redacted))
        if not final_q:
            return {
                "ok": False,
                "original_query": orig,
                "safe_query": "",
                "redacted": all_redacted,
                "method": "blocked_fail_closed",
                "error": "empty_after_sanitize",
            }
        return {
            "ok": True,
            "original_query": orig,
            "safe_query": final_q,
            "redacted": all_redacted,
            "method": "local_llm",
            "error": None,
        }

    # C1: Fail-closed by default when local LLM screener is unavailable
    if not allow_deterministic_fallback:
        return {
            "ok": False,
            "original_query": orig,
            "safe_query": "",
            "redacted": [],
            "method": "blocked_fail_closed",
            "error": "local_screener_unavailable",
        }

    final_q, det_redacted = _deterministic_sanitize(orig, blocked)
    return {
        "ok": bool(final_q),
        "original_query": orig,
        "safe_query": final_q,
        "redacted": det_redacted,
        "method": "deterministic_fallback",
        "error": None if final_q else "empty_after_sanitize",
    }
