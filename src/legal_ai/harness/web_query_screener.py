"""Local-LLM Query Screener & Abstractor for privacy-preserving Web Search.

Runs strictly against the local OpenAI-compatible LLM (fail-closed by default)
so screening itself NEVER leaks confidential case facts externally.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from legal_ai.config import RuntimeConfig
from legal_ai.harness.local_json_client import call_local_llm_json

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
_PHONE_OR_ACCT_RE = re.compile(r"(?:(?<!\d)\d{2,4}[-ー－]\d{2,4}[-ー－]\d{3,4}(?!\d)|(?<!\d)\d{7,}(?!\d))")
_CORP_SUFFIX_RE = re.compile(
    r"[^\s、。・「」『』（）()\[\],，:：/／はがをにでとやもへ]{1,20}"
    r"(?:ホールディングス株式会社|株式会社|有限会社|合同会社|合資会社)"
)
_CORP_PREFIX_RE = re.compile(
    r"(?:株式会社|有限会社|合同会社|合資会社)"
    r"(?!(?:の|に|を|が|と|へ|で|は|制度|設立|機関|法))"
    r"[^\s、。・「」『』（）()\[\],，:：/／はがをにでとやもへ]{1,20}"
)


def _deterministic_sanitize(query: str, blocked_terms: list[str]) -> tuple[str, list[str]]:
    """Defense-in-depth sanitizer: NFKC-normalizes and strips registered private terms, emails, phone/account numbers, and explicit company names."""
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
    """Screen & abstract a raw query using the local LLM (FAIL-CLOSED by default, C1)."""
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

    parsed = call_local_llm_json(
        cfg,
        system_prompt=_SCREENER_SYSTEM_PROMPT,
        user_prompt=f"以下のクエリを安全な一般法務検索語句へ抽象化せよ：\n{orig[:600]}",
        prefill='{"safe_query": "',
        max_tokens=256,
        timeout_sec=timeout_sec,
    )

    if isinstance(parsed, dict) and isinstance(parsed.get("safe_query"), str):
        llm_safe = parsed["safe_query"].strip()
        llm_redacted = (
            [str(x).strip() for x in parsed["redacted"] if str(x).strip()]
            if isinstance(parsed.get("redacted"), list)
            else []
        )
        if llm_safe:
            norm_safe = unicodedata.normalize("NFKC", llm_safe)
            # C1: Fail closed if any term the LLM marked as redacted still leaks into safe_query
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
