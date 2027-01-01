"""Single source of truth for Unified Legal URI formatting & parsing (Spec 3 / C-3 / S-1 / N-3 / N-8).

URI grammar:
  law:<law_id>[@YYYY-MM-DD][#<article>[:p<paragraph>]]
    - Branch article uses `-` (e.g. law:356AC0000000059#12-2 = 第12条の2)
    - Paragraph uses `:p<N>` (e.g. law:356AC0000000059#13:p2 = 第13条第2項; never collides with #13-2)
    - Historical point-in-time preserves `@YYYY-MM-DD` (e.g. law:356AC0000000059@2025-01-01#12-2:p2)
  fsa_pc:P0000001#Q001
  fsa_gl:city#III-1-2
  fsa_qa:tob_qa#Q001
  reg_news:fsa#N1a2b3c4d
  web:W1a2b3c4d
  hanrei:H0000001[#24]
"""

from __future__ import annotations

import re
from typing import Any

KNOWN_SCHEMES: frozenset[str] = frozenset({"law", "fsa_pc", "fsa_gl", "fsa_qa", "reg_news", "web", "hanrei"})

# Bracketed URI pattern: supports [...], 【...】, case-insensitive schemes, and commas/spaces separating multiple URIs
ANY_BRACKET_URI_RE = re.compile(r"[\[\【]\s*([A-Za-z][A-Za-z0-9_]{1,15}:[^\]\】\s,`」>]+)\s*[\]\】]")
# Bare known-scheme URI pattern: stops cleanly before punctuation, commas, and Japanese particles (H-3)
KNOWN_URI_RE = re.compile(r"(?i)(?:law|fsa_pc|fsa_gl|fsa_qa|reg_news|web|hanrei):[A-Za-z0-9_@.#:\-~の]+")
_MERMAID_FENCE_RE = re.compile(r"```(?:mermaid|mmd)[^\n]*\n[\s\S]*?```", re.IGNORECASE)


def _strip_trailing_japanese_no(tok: str) -> str:
    """Bare URI の末尾に助詞「の」が付いた場合（例: fsa_gl:city#III-1-2の規定）を安全に削る。"""
    # Keep internal `の` like `kaiji_gl#23の10-1`, strip ONLY trailing bare `の`
    return tok.rstrip(".,、。の")


def extract_uri_candidates(text: str) -> list[str]:
    """Extract both bracketed (any scheme, any bracket/case) and bare known-scheme URI candidates.
    R2-10: Exclude ONLY Mermaid fenced blocks from unknown-scheme bracket matching (so `A[SPC:発行体]` does not false-positive),
    while ALWAYS scanning general code blocks AND known-scheme URIs everywhere (including inside Mermaid blocks).
    """
    raw_src = text or ""
    without_mermaid = _MERMAID_FENCE_RE.sub(" ", raw_src)
    out: list[str] = []
    seen: set[str] = set()
    for raw in ANY_BRACKET_URI_RE.findall(without_mermaid):
        cleaned = _strip_trailing_japanese_no(raw.strip())
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    for raw in KNOWN_URI_RE.findall(raw_src):
        cleaned = _strip_trailing_japanese_no(raw.strip())
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def format_law_uri(
    law_id: str,
    article: str | None = None,
    paragraph: str | None = None,
    as_of: str | None = None,
) -> str:
    """Format an unambiguous canonical law URI."""
    base = f"law:{law_id}"
    if as_of:
        base += f"@{as_of}"
    if article:
        art_norm = str(article).replace("_", "-")
        base += f"#{art_norm}"
        if paragraph:
            base += f":p{paragraph}"
    return base


def parse_unified_uri(uri: str, allowed_schemes: frozenset[str] | set[str] | None = None) -> dict[str, Any]:
    """Parse any Unified Legal URI into structured components. Unknown or malformed URIs return supported=False."""
    u = (uri or "").strip()
    if ":" not in u:
        return {"scheme": "invalid", "supported": False, "raw": u}
    scheme_raw, rest = u.split(":", 1)
    scheme = scheme_raw.lower()
    schemes = allowed_schemes if allowed_schemes is not None else KNOWN_SCHEMES

    if scheme not in schemes:
        return {"scheme": scheme, "supported": False, "raw": u}

    if scheme == "hanrei":
        m = re.fullmatch(r"(H\d{7})(?:#(\d+))?", rest)
        if not m:
            return {"scheme": "invalid", "supported": False, "raw": u}
        return {
            "scheme": "hanrei",
            "supported": True,
            "hanrei_id": m.group(1),
            "para_seq": int(m.group(2)) if m.group(2) else None,
        }

    if scheme == "fsa_pc":
        m = re.fullmatch(r"(P\d{7}#Q\d+)", rest)
        if not m:
            return {"scheme": "invalid", "supported": False, "raw": u}
        return {"scheme": "fsa_pc", "supported": True, "qa_id": m.group(1)}

    if scheme == "fsa_gl":
        m = re.fullmatch(r"([a-z0-9_]+)#([A-Za-z0-9_.\-~の]+)", rest)
        if not m:
            return {"scheme": "invalid", "supported": False, "raw": u}
        return {
            "scheme": "fsa_gl",
            "supported": True,
            "section_uid": rest,
            "doc_slug": m.group(1),
            "section_norm": m.group(2),
        }

    if scheme == "fsa_qa":
        m = re.fullmatch(r"([a-z0-9_]+)#(Q\d+)", rest)
        if not m:
            return {"scheme": "invalid", "supported": False, "raw": u}
        return {
            "scheme": "fsa_qa",
            "supported": True,
            "qa_uid": rest,
            "doc_slug": m.group(1),
            "qa_no": m.group(2),
        }

    if scheme == "reg_news":
        m = re.fullmatch(r"([a-z0-9_]+)#([A-Za-z0-9_]+)", rest)
        if not m:
            return {"scheme": "invalid", "supported": False, "raw": u}
        return {
            "scheme": "reg_news",
            "supported": True,
            "item_uid": rest,
            "site_id": m.group(1),
            "item_key": m.group(2),
        }

    if scheme == "web":
        m = re.fullmatch(r"(W[0-9a-f]{8}(?:[0-9a-f]{8})?)", rest)
        if not m:
            return {"scheme": "invalid", "supported": False, "raw": u}
        return {
            "scheme": "web",
            "supported": True,
            "web_id": m.group(1),
        }

    if scheme == "law":
        m = re.fullmatch(
            r"([A-Za-z0-9_]+)(?:@(\d{4}-\d{2}-\d{2}))?(?:#([0-9_の\-]+)(?::p(\d+))?)?",
            rest,
        )
        if not m:
            return {"scheme": "invalid", "supported": False, "raw": u}
        return {
            "scheme": "law",
            "supported": True,
            "law_id": m.group(1),
            "as_of": m.group(2),
            "article": m.group(3),
            "paragraph": m.group(4),
        }

    return {"scheme": scheme, "supported": True, "rest": rest, "raw": u}
