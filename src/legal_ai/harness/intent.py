"""Lightweight heuristic intent helpers for offline fallback routing.

Lives in `legal_ai.harness` so lower-layer orchestration never imports upper-layer `bff`.
"""

from __future__ import annotations

import re

_WRITING_INTENT_RE = re.compile(
    r"(?:法務メモ|リーガルメモ|legal\s*memo(?:randum)?|メモ|docx|word(?:文書|ファイル)?|意見書)"
    r"(?:を|に|へ|で)?(?:書い|書け|作成|起案|出力|まとめ|して|作っ|落とし込|化)",
    re.IGNORECASE,
)
_WRITING_SELF_NOTE_RE = re.compile(r"メモ(?:して|を取って)(?:おき|おく|ある|います)")
_WRITING_ONLY_REF_RE = re.compile(r"(?:今の|上記|これ|さっき|この内容|調査結果|これまでの|前の|そのまま)")
_RESEARCH_TOPIC_HINT_RE = re.compile(
    r"(?:調べ|検索|確認|調査|条文|判例|パブコメ|監督指針|Q&A|改正|規制|要件|該当|とは)"
)
_REVIEW_INTENT_RE = re.compile(
    r"(?:契約書?|規程|約款|ドラフト|文案).{0,12}(?:レビュー|審査|チェック|赤入れ|修正案|リスク確認)"
    r"|(?:レビュー|審査|赤入れ)(?:して|お願い|してほしい)",
    re.IGNORECASE,
)


def detect_writing_intent(message: str, has_prior_research: bool) -> str | None:
    """Detect fallback drafting intent ('write_only' / 'research_then_write' / None)."""
    s = (message or "").strip()
    if not s or _WRITING_SELF_NOTE_RE.search(s):
        return None
    if not _WRITING_INTENT_RE.search(s):
        return None
    if has_prior_research:
        if _WRITING_ONLY_REF_RE.search(s) and not re.search(r"調べ|検索", s):
            return "write_only"
        if len(s) <= 28 and not _RESEARCH_TOPIC_HINT_RE.search(s):
            return "write_only"
    return "research_then_write"


def detect_review_intent(message: str, has_documents: bool) -> bool:
    """Detect fallback contract/document review intent when a Reviewer agent is registered."""
    s = (message or "").strip()
    if not s:
        return False
    return bool(has_documents and _REVIEW_INTENT_RE.search(s))
