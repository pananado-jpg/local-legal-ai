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
_AMOUNT_RE = re.compile(r"(?<!\d)\d+(?:,\d{3})*(?:\.\d+)?(?:兆円|億円|万円|千円|円|ドル|USD|JPY)")
_CORP_SUFFIX_RE = re.compile(
    r"[^\s、。・「」『』（）()\[\],，:：/／はがをにでとやもへ]{1,20}"
    r"(?:ホールディングス株式会社|株式会社|有限会社|合同会社|合資会社)"
)
_CORP_PREFIX_RE = re.compile(
    r"(?:株式会社|有限会社|合同会社|合資会社)"
    r"(?!(?:の|に|を|が|と|へ|で|は|制度|設立|機関|法))"
    r"[^\s、。・「」『』（）()\[\],，:：/／はがをにでとやもへ]{1,20}"
)
_REDACT_STEM_STRIP_RE = re.compile(
    r"(?:ホールディングス株式会社|株式会社|有限会社|合同会社|合資会社|ホールディングス|銀行|証券|信託|生命|損保|社|様|氏|さん)"
)


def _extract_leak_stems(term: str) -> list[str]:
    """Extract normalized full term and stripped core entity stem (e.g. '株式会社アルファ' -> ['株式会社アルファ', 'アルファ'])."""
    norm = unicodedata.normalize("NFKC", term or "").strip()
    out: list[str] = []
    if len(norm) >= 2:
        out.append(norm.casefold())
    stem = _REDACT_STEM_STRIP_RE.sub("", norm).strip(" ・　-_()（）「」『』")
    if len(stem) >= 2 and stem.casefold() not in out:
        out.append(stem.casefold())
    return out


def _deterministic_sanitize(query: str, blocked_terms: list[str]) -> tuple[str, list[str]]:
    """Defense-in-depth sanitizer: NFKC + case-insensitive blocked terms, emails, phone/account numbers, amounts, and explicit company names."""
    redacted: list[str] = []
    q = unicodedata.normalize("NFKC", (query or "").strip())
    for term in blocked_terms:
        t = unicodedata.normalize("NFKC", (term or "").strip())
        if not t:
            continue
        rx_t = re.compile(re.escape(t), re.IGNORECASE)
        if rx_t.search(q):
            q = rx_t.sub(" ", q)
            redacted.append(t)
    for rx in (
        _EMAIL_RE,
        _PHONE_OR_ACCT_RE,
        _AMOUNT_RE,
        _CORP_SUFFIX_RE,
        _CORP_PREFIX_RE,
    ):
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
    """Screen & abstract a raw query using the local LLM (FAIL-CLOSED by default, C1 & R7-H5)."""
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
        # R7-H5: Fail closed if `redacted` key is missing or malformed (never trust partial/malformed LLM schema)
        if not isinstance(parsed.get("redacted"), list):
            return {
                "ok": False,
                "original_query": orig,
                "safe_query": "",
                "redacted": [],
                "method": "blocked_fail_closed",
                "error": "screener_invalid_schema",
            }
        llm_safe = parsed["safe_query"].strip()
        llm_redacted = [str(x).strip() for x in parsed["redacted"] if str(x).strip()]
        if llm_safe:
            norm_safe_cf = unicodedata.normalize("NFKC", llm_safe).casefold()
            # C1 & R7-H5: Fail closed if any redacted term OR its stripped entity stem (e.g. 'アルファ' from '株式会社アルファ') still leaks
            leaked_terms = [rt for rt in llm_redacted if any(stem in norm_safe_cf for stem in _extract_leak_stems(rt))]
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
