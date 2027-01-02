"""Shared safe query normalization, SQLite closing context, and URL sanitization for MCP adapters."""

from __future__ import annotations

import contextlib
import pathlib
import re
import sqlite3
import unicodedata
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

_CONTROL_AND_SURROGATE_RE = re.compile(r"[\x00-\x1f\x7f\ud800-\udfff]")


def sanitize_text_input(text: Any) -> str:
    """Strip NULL bytes, control chars, and lone surrogates that break SQLite/FTS5."""
    if text is None:
        return ""
    s = str(text)
    s = _CONTROL_AND_SURROGATE_RE.sub(" ", s)
    return s.strip()


def squash(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", sanitize_text_input(s)))


def normalize_keywords(keywords: Any) -> list[str]:
    """Coerce string/list/mixed input into clean token list safely (H-4)."""
    if keywords is None:
        return []
    if isinstance(keywords, str):
        raw_list = [keywords]
    elif isinstance(keywords, (list, tuple, set)):
        raw_list = list(keywords)
    else:
        raw_list = [str(keywords)]
    out: list[str] = []
    for item in raw_list:
        clean = sanitize_text_input(item)
        if not clean:
            continue
        for tok in re.split(r"[\s　]+", clean):
            if tok:
                out.append(tok)
    return out


_KANJI_DIGITS = {c: i for i, c in enumerate("〇一二三四五六七八九")}
_KANJI_DIGITS["○"] = 0


def _knum_str(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    if not s or s.isdigit():
        return s
    try:
        if not re.search("[十百千]", s):
            return str(int("".join(str(_KANJI_DIGITS[c]) for c in s)))
        tot = cur = 0
        for c in s:
            if c in "十百千":
                tot += (cur or 1) * {"十": 10, "百": 100, "千": 1000}[c]
                cur = 0
            else:
                cur = _KANJI_DIGITS[c]
        return str(tot + cur)
    except (KeyError, ValueError):
        return s


def normalize_article_filter(article: str | None) -> str | None:
    """Normalize '第38条の2' / '第三十八条の二' / '38-2' / '38_2' / '38条' -> '38の2' (H-5)."""
    if not article:
        return None
    s = squash(article)
    s = re.sub(r"^第", "", s)
    s = re.sub(r"条の", "の", s)
    s = re.sub(r"条$", "", s)
    s = re.sub(r"[_\-－ー]", "の", s)
    parts = [_knum_str(p) for p in s.split("の") if p]
    return "の".join(parts) if parts else None


def expand_word_variants(word: str, synonyms: Any | None = None, use_synonyms: bool = True) -> list[str]:
    """Expand a single keyword via synonyms + 「の」 particle variation."""
    ex = synonyms.expand_term(word)["expanded"] if (use_synonyms and synonyms is not None) else [word]
    variants: list[str] = []
    for x in ex:
        sq = squash(x)
        if not sq:
            continue
        variants.append(sq)
        if "の" in sq and len(sq) >= 4:
            no_no = sq.replace("の", "")
            if len(no_no) >= 3:
                variants.append(no_no)
    return list(dict.fromkeys(variants))


def escape_like(s: str) -> str:
    """Escape SQLite LIKE wildcards (%, _, \\) for use with ESCAPE '\\'."""
    return sanitize_text_input(s).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def safe_external_url(url: str | None) -> str | None:
    """Allow only valid https:// external URLs (prevents javascript:/data:, backslash host spoofing, whitespace, and userinfo)."""
    if not url:
        return None
    u = sanitize_text_input(url)
    if not u or "\\" in u or re.search(r"\s", u):
        return None
    try:
        parsed = urlsplit(u)
    except ValueError:
        return None
    if parsed.scheme.lower() != "https" or not parsed.netloc or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return None
    return u


@contextlib.contextmanager
def open_ro_sqlite(db_path: pathlib.Path) -> Iterator[sqlite3.Connection]:
    """Deterministic closing read-only SQLite connection context manager (M-3)."""
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5.0)
    con.row_factory = sqlite3.Row
    try:
        yield con
    finally:
        con.close()
