"""e-Gov Law API v2 client with local SQLite cache and offline law_id resolution.

Security guarantee:
  External API calls ONLY ever transmit public law_id / law_revision_id identifiers,
  never free-text case facts or user queries.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import difflib
import json
import pathlib
import re
import sqlite3
import unicodedata
from typing import Any

import httpx

from .uri import format_law_uri

# Cache parser version: bump whenever MainProvision/SupplProvision/indent parsing changes
PARSER_VERSION = "v3_structured_indent"

# 金融インハウス実務で頻出する法令略称（法令名簿の略称と衝突・不足するものを補強）
FSA_LAW_ALIASES: dict[str, str] = {
    "憲法": "日本国憲法",
    "金商法": "金融商品取引法",
    "証取法": "金融商品取引法",
    "金商法施行令": "金融商品取引法施行令",
    "金商業等府令": "金融商品取引業等に関する内閣府令",
    "業府令": "金融商品取引業等に関する内閣府令",
    "開示府令": "企業内容等の開示に関する内閣府令",
    "銀行法施行規則": "銀行法施行規則",
    "保険業法施行規則": "保険業法施行規則",
    "資金決済法": "資金決済に関する法律",
    "犯収法": "犯罪による収益の移転防止に関する法律",
    "投信法": "投資信託及び投資法人に関する法律",
    "外為法": "外国為替及び外国貿易法",
    "個情法": "個人情報の保護に関する法律",
    "個人情報保護法": "個人情報の保護に関する法律",
    "独禁法": "私的独占の禁止及び公正取引の確保に関する法律",
    "消契法": "消費者契約法",
    "特商法": "特定商取引に関する法律",
    "民訴法": "民事訴訟法",
    "刑訴法": "刑事訴訟法",
    "行訴法": "行政事件訴訟法",
    "労基法": "労働基準法",
    "会社法": "会社法",
    "民法": "民法",
    "銀行法": "銀行法",
    "保険業法": "保険業法",
    "貸金業法": "貸金業法",
    "信託業法": "信託業法",
    "金融サービス提供法": "金融サービスの提供及び利用環境の整備等に関する法律",
    "下請法": "製造委託等に係る中小受託事業者に対する代金の支払の遅延等の防止に関する法律",
    "下請代金支払遅延等防止法": "製造委託等に係る中小受託事業者に対する代金の支払の遅延等の防止に関する法律",
    "フリーランス法": "特定受託事業者に係る取引の適正化等に関する法律",
    "フリーランス新法": "特定受託事業者に係る取引の適正化等に関する法律",
}

_ERA_PAREN_TITLE_RE = re.compile(r"^(?:明治|大正|昭和|平成|令和)[^（）()]{1,24}号[（(]([^）)]+)[）)]$")

KANJI_DIGITS = {c: i for i, c in enumerate("〇一二三四五六七八九")}
KANJI_DIGITS["○"] = 0


def _validate_iso_date(raw: str | None) -> str | None:
    """Strict YYYY-MM-DD calendar date validation (M2). Returns normalized ISO date or None."""
    if not raw:
        return None
    s = raw.strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return None
    try:
        dt.date.fromisoformat(s)
        return s
    except ValueError:
        return None


def _normalize_paragraph_key(paragraph: str | None) -> str | None:
    """'第1項' / '２項' / '2' -> '1' / '2' safely without KeyError (M2)."""
    if not paragraph:
        return None
    s = _squash(paragraph)
    s = re.sub(r"^第", "", s)
    s = re.sub(r"項$", "", s)
    if not s:
        return None
    try:
        n = _knum(s)
        return str(n) if n > 0 else None
    except (KeyError, ValueError):
        return None


def _rev_effective_date(rev: dict[str, Any]) -> str:
    return str(rev.get("amendment_enforcement_date") or rev.get("amendment_scheduled_enforcement_date") or "")


def _format_revision_summary(rev: dict[str, Any]) -> dict[str, Any]:
    return {
        "law_revision_id": rev.get("law_revision_id"),
        "status": rev.get("current_revision_status"),
        "enforcement_date": _rev_effective_date(rev) or None,
        "promulgate_date": rev.get("amendment_promulgate_date"),
        "amendment_law_num": rev.get("amendment_law_num"),
        "amendment_law_title": rev.get("amendment_law_title"),
    }


def _squash(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or ""))


def _knum(s: str) -> int:
    s = unicodedata.normalize("NFKC", s or "")
    if s.isdigit():
        return int(s)
    if not re.search("[十百千]", s):
        return int("".join(str(KANJI_DIGITS[c]) for c in s))
    tot = cur = 0
    for c in s:
        if c in "十百千":
            tot += (cur or 1) * {"十": 10, "百": 100, "千": 1000}[c]
            cur = 0
        else:
            cur = KANJI_DIGITS[c]
    return tot + cur


def normalize_article_key(article: str | None) -> str | None:
    """'第12条の2' / '12の2' / '12-2' / '12_2' -> e-Gov Num format '12_2'."""
    if not article:
        return None
    s = _squash(article)
    s = re.sub(r"^第", "", s)
    s = re.sub(r"条の", "_", s)
    s = re.sub(r"条$", "", s)
    s = re.sub(r"[の\-－ー]", "_", s)
    parts = [p for p in s.split("_") if p]
    out: list[str] = []
    for p in parts:
        try:
            out.append(str(_knum(p)))
        except (KeyError, ValueError):
            out.append(p)
    return "_".join(out) if out else None


def _extract_inline_text(node: Any) -> str:
    """e-Gov API v2 JSON inline node (Sentence / Column / Title) -> clean single-line text without ruby <Rt>."""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(_extract_inline_text(x) for x in node)
    if isinstance(node, dict):
        tag = node.get("tag", "")
        if tag in ("Rt", "Rp"):
            return ""
        children = node.get("children") or []
        if tag == "Column":
            return "".join(_extract_inline_text(c) for c in children).strip()
        if tag in (
            "ParagraphSentence",
            "ItemSentence",
            "Subitem1Sentence",
            "Subitem2Sentence",
            "Subitem3Sentence",
            "Subitem4Sentence",
            "ListSentence",
        ):
            # Column が複数ある条文（例: 定義表・読替規定）は全角スペースで区切る
            col_parts = [
                _extract_inline_text(c).strip() for c in children if isinstance(c, dict) and c.get("tag") == "Column"
            ]
            if col_parts:
                return "　".join(p for p in col_parts if p)
            return "".join(_extract_inline_text(c) for c in children).strip()
        return "".join(_extract_inline_text(c) for c in children)
    return ""


_SUB_TAG_META: dict[str, tuple[str, str, str, int]] = {
    "Item": ("item", "ItemTitle", "ItemSentence", 1),
    "Subitem1": ("subitem1", "Subitem1Title", "Subitem1Sentence", 2),
    "Subitem2": ("subitem2", "Subitem2Title", "Subitem2Sentence", 3),
    "Subitem3": ("subitem3", "Subitem3Title", "Subitem3Sentence", 4),
    "Subitem4": ("subitem4", "Subitem4Title", "Subitem4Sentence", 5),
}


def _collect_structured_blocks(node: dict[str, Any], out: list[dict[str, Any]], parent_depth: int = 0) -> None:
    """e-Gov JSON の Paragraph / Item / Subitem1..4 / List / TableStruct を階層構造ブロック列へ変換する。"""
    tag = node.get("tag", "")
    children = node.get("children") or []

    if tag == "Paragraph":
        num_txt = ""
        sent_parts: list[str] = []
        sub_nodes: list[dict[str, Any]] = []
        for c in children:
            if not isinstance(c, dict):
                continue
            ct = c.get("tag", "")
            if ct == "ParagraphNum":
                num_txt = _extract_inline_text(c).strip()
            elif ct == "ParagraphSentence":
                st = _extract_inline_text(c).strip()
                if st:
                    sent_parts.append(st)
            else:
                sub_nodes.append(c)
        out.append(
            {
                "kind": "paragraph",
                "depth": 0,
                "num": num_txt,
                "text": "".join(sent_parts),
            }
        )
        for sn in sub_nodes:
            _collect_structured_blocks(sn, out, parent_depth=0)
        return

    if tag in _SUB_TAG_META:
        kind, title_tag, sent_tag, depth = _SUB_TAG_META[tag]
        num_txt = ""
        sent_parts = []
        sub_nodes = []
        for c in children:
            if not isinstance(c, dict):
                continue
            ct = c.get("tag", "")
            if ct == title_tag:
                num_txt = _extract_inline_text(c).strip()
            elif ct == sent_tag:
                st = _extract_inline_text(c).strip()
                if st:
                    sent_parts.append(st)
            else:
                sub_nodes.append(c)
        out.append(
            {
                "kind": kind,
                "depth": depth,
                "num": num_txt,
                "text": "".join(sent_parts),
            }
        )
        for sn in sub_nodes:
            _collect_structured_blocks(sn, out, parent_depth=depth)
        return

    if tag == "List":
        sent_parts = []
        sub_nodes = []
        for c in children:
            if not isinstance(c, dict):
                continue
            if c.get("tag") == "ListSentence":
                st = _extract_inline_text(c).strip()
                if st:
                    sent_parts.append(st)
            else:
                sub_nodes.append(c)
        if sent_parts:
            out.append(
                {
                    "kind": "list",
                    "depth": min(parent_depth + 1, 5),
                    "num": "",
                    "text": "".join(sent_parts),
                }
            )
        for sn in sub_nodes:
            _collect_structured_blocks(sn, out, parent_depth=min(parent_depth + 1, 5))
        return

    if tag == "TableStruct":
        rows: list[str] = []

        def _walk_rows(tn: Any) -> None:
            if isinstance(tn, list):
                for x in tn:
                    _walk_rows(x)
            elif isinstance(tn, dict):
                if tn.get("tag") == "TableRow":
                    cells = [
                        _extract_inline_text(cell).strip()
                        for cell in (tn.get("children") or [])
                        if isinstance(cell, dict) and cell.get("tag") == "TableColumn"
                    ]
                    if any(cells):
                        rows.append(" | ".join(cells))
                else:
                    for ch in tn.get("children") or []:
                        _walk_rows(ch)

        _walk_rows(node)
        if rows:
            out.append(
                {
                    "kind": "table",
                    "depth": min(parent_depth + 1, 5),
                    "num": "",
                    "text": "\n".join(rows),
                }
            )
        return

    for c in children:
        if isinstance(c, dict):
            _collect_structured_blocks(c, out, parent_depth=parent_depth)


def _format_blocks_as_text(blocks: list[dict[str, Any]]) -> str:
    """構造化条文ブロック列を全角インデント付きの読みやすいプレーンテキストへ整形する。"""
    lines: list[str] = []
    for blk in blocks:
        depth = int(blk.get("depth") or 0)
        indent = "　" * depth
        num = str(blk.get("num") or "").strip()
        txt = str(blk.get("text") or "").strip()
        if blk.get("kind") == "table":
            for rline in txt.splitlines():
                lines.append(f"{indent}{rline}")
        elif num and txt:
            lines.append(f"{indent}{num}　{txt}")
        elif txt:
            lines.append(f"{indent}{txt}")
        elif num:
            lines.append(f"{indent}{num}")
    return "\n".join(lines).strip()


def _extract_text_from_egov_node(node: Any) -> str:
    """e-Gov API v2 JSON tree -> clean Japanese text (excluding ruby <Rt>)."""
    if isinstance(node, dict) and node.get("tag") == "Paragraph":
        blks: list[dict[str, Any]] = []
        _collect_structured_blocks(node, blks)
        return _format_blocks_as_text(blks)
    return _extract_inline_text(node).strip()


def _walk_articles(
    node: Any,
    main_out: dict[str, dict[str, Any]],
    suppl_out: dict[str, dict[str, Any]] | None = None,
    in_suppl: bool = False,
    suppl_tag: str = "",
) -> None:
    """e-Gov JSONツリーから条文を抽出する。
    C-2修正: 本則(MainProvision)のみ通常キー(例: '1', '38', '12_2')に格納し、
    附則(SupplProvision)が本則の条番号を上書きする事故を物理的に防止する。
    """
    if isinstance(node, list):
        for x in node:
            _walk_articles(x, main_out, suppl_out, in_suppl=in_suppl, suppl_tag=suppl_tag)
    elif isinstance(node, dict):
        tag = node.get("tag")
        if tag == "SupplProvision":
            amend = str((node.get("attr") or {}).get("AmendLawNum") or "orig").strip()
            for c in node.get("children") or []:
                _walk_articles(c, main_out, suppl_out, in_suppl=True, suppl_tag=amend)
            return
        if tag == "MainProvision":
            for c in node.get("children") or []:
                _walk_articles(c, main_out, suppl_out, in_suppl=False, suppl_tag="")
            return
        if tag == "Article":
            num = str((node.get("attr") or {}).get("Num") or "").strip()
            if num:
                caption = ""
                title = ""
                paragraphs: dict[str, str] = {}
                structured_paragraphs: dict[str, list[dict[str, Any]]] = {}
                for c in node.get("children") or []:
                    if not isinstance(c, dict):
                        continue
                    t = c.get("tag")
                    if t == "ArticleCaption":
                        caption = _extract_inline_text(c).strip()
                    elif t == "ArticleTitle":
                        title = _extract_inline_text(c).strip()
                    elif t == "Paragraph":
                        pnum = str((c.get("attr") or {}).get("Num") or "1")
                        p_blocks: list[dict[str, Any]] = []
                        _collect_structured_blocks(c, p_blocks)
                        structured_paragraphs[pnum] = p_blocks
                        paragraphs[pnum] = _format_blocks_as_text(p_blocks)
                header = "　".join(x for x in (caption, title) if x).strip()
                body_parts = [header] if header else []
                body_parts.extend(v for v in paragraphs.values() if v)
                full = "\n".join(body_parts).strip()
                rec = {
                    "num": num,
                    "caption": caption,
                    "title": title,
                    "paragraphs": paragraphs,
                    "structured_paragraphs": structured_paragraphs,
                    "full_text": full,
                }
                if not in_suppl:
                    # 本則のみ通常キーへ（万一重複しても先出の本則を優先）
                    if num not in main_out:
                        main_out[num] = rec
                elif suppl_out is not None:
                    skey = f"suppl:{suppl_tag}:{num}"
                    suppl_out[skey] = rec
            return
        for c in node.get("children") or []:
            _walk_articles(c, main_out, suppl_out, in_suppl=in_suppl, suppl_tag=suppl_tag)


class EgovLawClient:
    def __init__(
        self,
        law_master_json: pathlib.Path,
        cache_db_path: pathlib.Path,
        base_url: str = "https://laws.e-gov.go.jp/api/2",
        cache_ttl_days: int = 7,
        timeout_sec: float = 15.0,
        allow_network: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_ttl_days = cache_ttl_days
        self.timeout_sec = timeout_sec
        self.allow_network = allow_network
        self.cache_db_path = cache_db_path
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_cache_db()
        self._by_id: dict[str, dict[str, str]] = {}
        self._by_name: dict[str, dict[str, str]] = {}
        self._by_last_char: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self._load_master(law_master_json)

    def _init_cache_db(self) -> None:
        with contextlib.closing(sqlite3.connect(self.cache_db_path, timeout=5.0)) as con:
            con.execute("PRAGMA journal_mode=WAL;")
            con.execute("PRAGMA busy_timeout=5000;")
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS law_revisions_cache (
                    law_id TEXT PRIMARY KEY,
                    fetched_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS law_data_cache (
                    law_revision_id TEXT PRIMARY KEY,
                    law_id TEXT NOT NULL,
                    as_of TEXT,
                    fetched_at TEXT NOT NULL,
                    articles_json TEXT NOT NULL,
                    parser_version TEXT
                );
                """
            )
            cols = {r[1] for r in con.execute("PRAGMA table_info(law_data_cache)")}
            if "parser_version" not in cols:
                con.execute("ALTER TABLE law_data_cache ADD COLUMN parser_version TEXT")
            # N-4: Purge legacy SupplProvision-corrupted cache rows so they can never be served even offline
            con.execute(
                "DELETE FROM law_data_cache WHERE parser_version IS NULL OR parser_version != ?",
                (PARSER_VERSION,),
            )
            con.commit()

    def _load_master(self, path: pathlib.Path) -> None:
        if not path.exists():
            return
        raw = json.loads(path.read_text(encoding="utf-8"))
        laws = raw.get("laws", raw) if isinstance(raw, dict) else raw
        for item in laws:
            lid = item.get("law_id")
            title = item.get("title") or ""
            if not lid or not title:
                continue
            rec = {
                "law_id": lid,
                "law_num": item.get("law_num") or "",
                "title": title,
                "abbrev": item.get("abbrev") or "",
            }
            self._by_id[lid] = rec
            t_sq = _squash(title)
            self._by_name[t_sq] = rec
            # R10-H4: Also index inner statutory name for legacy e-Gov titles like "昭和二十二年法律第五十四号（私的独占の禁止…）"
            m_ep = _ERA_PAREN_TITLE_RE.match(t_sq)
            if m_ep:
                inner_sq = _squash(m_ep.group(1))
                if len(inner_sq) >= 2 and inner_sq not in self._by_name:
                    self._by_name[inner_sq] = rec
            for ab in re.split(r"[、,，]", rec["abbrev"]):
                ab_s = _squash(ab)
                if len(ab_s) >= 2 and ab_s not in self._by_name:
                    self._by_name[ab_s] = rec
        # 実務略称を優先上書き
        for alias, target_title in FSA_LAW_ALIASES.items():
            rec = self._by_name.get(_squash(target_title))
            if rec:
                self._by_name[_squash(alias)] = rec
        # R10-H4: Build last-char suffix index sorted longest-first for O(1)-ish longest-match scanning
        buckets: dict[str, list[tuple[str, dict[str, str]]]] = {}
        for key, rec in self._by_name.items():
            if len(key) < 2:
                continue
            buckets.setdefault(key[-1], []).append((key, rec))
        for ch, items in buckets.items():
            items.sort(key=lambda kv: len(kv[0]), reverse=True)
        self._by_last_char = buckets

    def match_law_name_suffix(
        self,
        text_before_article: str,
        boundary_re: re.Pattern[str],
    ) -> tuple[dict[str, Any], str] | None:
        """R10-H4: Longest-match dictionary lookup at the end of `text_before_article`.

        Resolves official statutory titles of arbitrary length (including those containing '、'
        or exceeding 28 chars) without relying on brittle length-capped regexes.
        """
        s = _squash(text_before_article)
        if len(s) < 2 or not self._by_last_char:
            return None
        for key, rec in self._by_last_char.get(s[-1], ()):
            if len(key) > len(s):
                continue
            if s.endswith(key):
                prefix = s[: -len(key)]
                if not prefix or boundary_re.search(prefix):
                    return {"found": True, **rec, "article": None}, key
        return None

    def find_law_mentions_in_text(
        self,
        text: str,
        boundary_re: re.Pattern[str],
    ) -> list[tuple[int, int, dict[str, Any], str]]:
        """R10-H4: Scan `text` (already NFKC + whitespace-stripped) for all non-overlapping
        dictionary-matched law names, returning `[(start, end, resolved_dict, matched_key), ...]`
        ordered by start position (preferring longest matches).
        """
        if not text or not self._by_last_char:
            return []
        raw_hits: list[tuple[int, int, dict[str, Any], str]] = []
        for end_idx, ch in enumerate(text):
            cands = self._by_last_char.get(ch)
            if not cands:
                continue
            end_pos = end_idx + 1
            for key, rec in cands:
                klen = len(key)
                if klen > end_pos:
                    continue
                start_pos = end_pos - klen
                if text.startswith(key, start_pos):
                    if start_pos == 0 or boundary_re.search(text[:start_pos]):
                        raw_hits.append((start_pos, end_pos, {"found": True, **rec, "article": None}, key))
                        break
        if not raw_hits:
            return []
        # Select non-overlapping longest spans (longest first, then earliest)
        raw_hits.sort(key=lambda h: (-(h[1] - h[0]), h[0]))
        chosen: list[tuple[int, int, dict[str, Any], str]] = []
        for hit in raw_hits:
            s, e = hit[0], hit[1]
            if any(not (e <= cs or s >= ce) for cs, ce, _, _ in chosen):
                continue
            chosen.append(hit)
        chosen.sort(key=lambda h: h[0])
        return chosen

    def resolve(self, name_or_id: str) -> dict[str, Any]:
        """完全ローカルで法令名・略称（条番号付き可）→ law_id と条番号を解決する。"""
        q = _squash(name_or_id)
        if q in self._by_id:
            rec = self._by_id[q]
            return {"found": True, **rec, "article": None}

        # 条番号付き（例: 金商法38条の2, 銀行法12の2）を分離して解決
        m = re.fullmatch(
            r"(.+?)(?:第)?([0-9〇○一二三四五六七八九十百千]+(?:の[0-9〇○一二三四五六七八九十百千]+)*)(?:条((?:の[0-9〇○一二三四五六七八九十百千]+)*))?(?:第?([0-9〇○一二三四五六七八九十百千]+)項)?",
            q,
        )
        candidates: list[tuple[str, str | None, str | None]] = [(q, None, None)]
        if m:
            art_raw = m.group(2) + (m.group(3) or "")
            para_raw = m.group(4)
            candidates.append(
                (
                    m.group(1),
                    normalize_article_key(art_raw),
                    str(_knum(para_raw)) if para_raw else None,
                )
            )

        for name_cand, art_key, para_key in candidates:
            if name_cand in self._by_name:
                rec = self._by_name[name_cand]
                return {"found": True, **rec, "article": art_key, "paragraph": para_key}

        # 部分一致候補を最大5件返す
        partials = [rec for key, rec in self._by_name.items() if q and q in key]
        seen: set[str] = set()
        uniq = []
        for r in partials:
            if r["law_id"] not in seen:
                seen.add(r["law_id"])
                uniq.append(r)
            if len(uniq) >= 5:
                break
        return {"found": False, "query": name_or_id, "candidates": uniq}

    def _is_fresh(self, fetched_at_iso: str) -> bool:
        try:
            ts = dt.datetime.fromisoformat(fetched_at_iso)
            now = dt.datetime.now(dt.UTC)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=dt.UTC)
            return (now - ts).days < self.cache_ttl_days
        except ValueError:
            return False

    def get_revisions(self, law_id: str, force_refresh: bool = False) -> dict[str, Any]:
        """law_id 指定で改正履歴（現行施行版＋未施行改正含む）を取得（キャッシュ優先・障害時staleフォールバック）。"""
        if not re.fullmatch(r"[A-Za-z0-9_]+", law_id):
            return {
                "law_id": law_id,
                "revisions": [],
                "error": f"invalid_law_id: {law_id}",
                "error_kind": "not_found",
            }
        # H-8 & R2-12: 法令名簿が未読込・欠損している場合も外部APIへは一切送信しない（機密語流出防止）
        if not self._by_id:
            return {
                "law_id": law_id,
                "revisions": [],
                "error": "law_master_missing_outbound_blocked",
                "error_kind": "db_unavailable",
            }
        if law_id not in self._by_id:
            return {
                "law_id": law_id,
                "revisions": [],
                "error": f"unknown_law_id_not_in_master: {law_id}",
                "error_kind": "not_found",
            }

        cached_payload: dict[str, Any] | None = None
        with contextlib.closing(sqlite3.connect(self.cache_db_path, timeout=5.0)) as con:
            row = con.execute(
                "SELECT fetched_at, payload_json FROM law_revisions_cache WHERE law_id = ?",
                (law_id,),
            ).fetchone()
            if row:
                cached_payload = json.loads(row[1])
                is_fresh = self._is_fresh(row[0])
                if not force_refresh and is_fresh:
                    return cached_payload
                if not self.allow_network:
                    # M3: 期限切れオフラインキャッシュは stale=True を明示する
                    return (
                        cached_payload
                        if is_fresh
                        else {
                            **cached_payload,
                            "stale": True,
                            "warning": "offline_cache_stale",
                        }
                    )

        if not self.allow_network:
            return {
                "law_id": law_id,
                "revisions": [],
                "note": "offline_cache_miss",
                "error_kind": "offline",
            }

        url = f"{self.base_url}/law_revisions/{law_id}"
        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.get(url, headers={"User-Agent": "legal-ai-runtime/0.1"})
                if resp.status_code in (400, 404):
                    return {
                        "law_id": law_id,
                        "revisions": [],
                        "error": f"egov_http_{resp.status_code}",
                        "error_kind": "not_found",
                    }
                resp.raise_for_status()
                payload = resp.json()
        except httpx.HTTPStatusError as e:
            if cached_payload is not None:
                return {
                    **cached_payload,
                    "stale": True,
                    "warning": f"egov_http_{e.response.status_code}",
                }
            return {
                "law_id": law_id,
                "revisions": [],
                "error": f"egov_http_{e.response.status_code}",
                "error_kind": "network",
            }
        except (httpx.HTTPError, OSError, ValueError) as e:
            if cached_payload is not None:
                return {
                    **cached_payload,
                    "stale": True,
                    "warning": f"egov_network_error: {type(e).__name__}",
                }
            return {
                "law_id": law_id,
                "revisions": [],
                "error": f"egov_network_error: {type(e).__name__}",
                "error_kind": "network",
            }

        now_iso = dt.datetime.now(dt.UTC).isoformat()
        with contextlib.closing(sqlite3.connect(self.cache_db_path, timeout=5.0)) as con:
            con.execute(
                "INSERT OR REPLACE INTO law_revisions_cache(law_id, fetched_at, payload_json) VALUES (?, ?, ?)",
                (law_id, now_iso, json.dumps(payload, ensure_ascii=False)),
            )
            con.commit()
        return payload

    def _get_articles_map(
        self, law_id: str, revision_id: str, as_of: str | None
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        if not re.fullmatch(r"[A-Za-z0-9_]+", revision_id):
            return {}, {
                "error": f"invalid_revision_id: {revision_id}",
                "error_kind": "not_found",
            }

        cached_articles: dict[str, dict[str, Any]] | None = None
        with contextlib.closing(sqlite3.connect(self.cache_db_path, timeout=5.0)) as con:
            row = con.execute(
                "SELECT articles_json, parser_version FROM law_data_cache WHERE law_revision_id = ?",
                (revision_id,),
            ).fetchone()
            # N-4: NEVER serve rows whose parser_version does not match PARSER_VERSION (even offline or on stale fallback)
            if row and row[1] == PARSER_VERSION:
                cached_articles = json.loads(row[0])
                return cached_articles, {}

        if not self.allow_network:
            return {}, {"error": "offline_cache_miss", "error_kind": "offline"}

        url = f"{self.base_url}/law_data/{revision_id}"
        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.get(url, headers={"User-Agent": "legal-ai-runtime/0.1"})
                if resp.status_code in (400, 404):
                    return {}, {
                        "error": f"egov_http_{resp.status_code}",
                        "error_kind": "not_found",
                    }
                resp.raise_for_status()
                data = resp.json()
        except (httpx.HTTPError, OSError, ValueError) as e:
            if cached_articles is not None:
                return cached_articles, {
                    "stale": True,
                    "warning": f"egov_network_error: {type(e).__name__}",
                }
            return {}, {
                "error": f"egov_network_error: {type(e).__name__}",
                "error_kind": "network",
            }

        articles: dict[str, dict[str, Any]] = {}
        _walk_articles(data.get("law_full_text"), articles)
        if not articles:
            # M3: 空の条文マップはキャッシュ汚染を防ぐため永続化しない
            return {}, {
                "error": "egov_empty_articles_response",
                "error_kind": "network",
            }

        now_iso = dt.datetime.now(dt.UTC).isoformat()
        with contextlib.closing(sqlite3.connect(self.cache_db_path, timeout=5.0)) as con:
            con.execute(
                "INSERT OR REPLACE INTO law_data_cache(law_revision_id, law_id, as_of, fetched_at, articles_json, parser_version) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    revision_id,
                    law_id,
                    as_of,
                    now_iso,
                    json.dumps(articles, ensure_ascii=False),
                    PARSER_VERSION,
                ),
            )
            con.commit()
        return articles, {}

    def get_article(
        self,
        law_id: str,
        article: str | None = None,
        paragraph: str | None = None,
        as_of: str | None = None,
        include_unenforced: bool = True,
    ) -> dict[str, Any]:
        """law_id 指定で条文本文を取得。現行施行版＋未施行改正一覧を返す。"""
        rev_data = self.get_revisions(law_id)
        revisions: list[dict[str, Any]] = rev_data.get("revisions") or []
        if not revisions:
            return {
                "found": False,
                "law_id": law_id,
                "error": rev_data.get("error") or "no_revisions_found",
                "error_kind": rev_data.get("error_kind") or "not_found",
            }

        upcoming = [
            {
                "law_revision_id": r.get("law_revision_id"),
                "scheduled_enforcement_date": r.get("amendment_scheduled_enforcement_date")
                or r.get("amendment_enforcement_date"),
                "amendment_law_title": r.get("amendment_law_title"),
                "amendment_law_num": r.get("amendment_law_num"),
            }
            for r in revisions
            if r.get("current_revision_status") == "UnEnforced"
        ]

        chosen: dict[str, Any] | None = None
        if as_of is not None:
            as_of_valid = _validate_iso_date(as_of)
            if not as_of_valid:
                return {
                    "found": False,
                    "law_id": law_id,
                    "law_title": self._by_id.get(law_id, {}).get("title", law_id),
                    "requested_as_of": as_of,
                    "error": f"invalid_as_of_date:{as_of}",
                    "error_kind": "not_found",
                }
            as_of = as_of_valid
            enforced_before = [r for r in revisions if _rev_effective_date(r) and _rev_effective_date(r) <= as_of]
            if not enforced_before:
                return {
                    "found": False,
                    "law_id": law_id,
                    "law_title": self._by_id.get(law_id, {}).get("title", law_id),
                    "requested_as_of": as_of,
                    "error": f"no_revision_enforced_on_or_before_{as_of}",
                    "error_kind": "not_found",
                }
            chosen = enforced_before[0]
        else:
            chosen = next(
                (r for r in revisions if r.get("current_revision_status") == "CurrentEnforced"),
                revisions[0],
            )

        rev_id = chosen["law_revision_id"]
        eff_date = _rev_effective_date(chosen) or None
        law_title = chosen.get("law_title") or self._by_id.get(law_id, {}).get("title", law_id)
        articles, fetch_meta = self._get_articles_map(law_id, rev_id, eff_date)
        if not articles and fetch_meta.get("error"):
            return {
                "found": False,
                "law_id": law_id,
                "law_title": law_title,
                "error": fetch_meta["error"],
                "error_kind": fetch_meta.get("error_kind", "network"),
            }

        is_stale = bool(rev_data.get("stale") or fetch_meta.get("stale"))
        art_key = normalize_article_key(article)
        if not art_key:
            return {
                "found": True,
                "uri": format_law_uri(law_id, as_of=as_of),
                "source_type": "law",
                "law_id": law_id,
                "law_title": law_title,
                "law_revision_id": rev_id,
                "as_of": eff_date,
                "stale": is_stale,
                "article_count": len(articles),
                "sample_articles": list(articles.keys())[:20],
                "upcoming_amendments": upcoming if include_unenforced else [],
            }

        art = articles.get(art_key)
        if not art:
            return {
                "found": False,
                "law_id": law_id,
                "law_title": law_title,
                "article": art_key,
                "error": f"article_{art_key}_not_found",
                "error_kind": "not_found",
                "upcoming_amendments": upcoming if include_unenforced else [],
            }

        p_clean: str | None = None
        text = art["full_text"]
        struct_map: dict[str, list[dict[str, Any]]] = art.get("structured_paragraphs") or {}
        structured_blocks: list[dict[str, Any]] = []
        if paragraph:
            p_clean = _normalize_paragraph_key(paragraph)
            if not p_clean:
                return {
                    "found": False,
                    "law_id": law_id,
                    "law_title": law_title,
                    "article": art_key,
                    "paragraph": paragraph,
                    "error": f"invalid_paragraph:{paragraph}",
                    "error_kind": "not_found",
                }
            p_text = (art.get("paragraphs") or {}).get(p_clean)
            if not p_text:
                return {
                    "found": False,
                    "law_id": law_id,
                    "law_title": law_title,
                    "article": art_key,
                    "paragraph": p_clean,
                    "error": f"paragraph_{p_clean}_not_found",
                    "error_kind": "not_found",
                }
            header = "　".join(x for x in (art.get("caption") or "", art.get("title") or "") if x).strip()
            text = f"{header}\n{p_text}".strip() if header else p_text
            structured_blocks = list(struct_map.get(p_clean) or [])
        else:
            for p_blks in struct_map.values():
                structured_blocks.extend(p_blks)

        uri = format_law_uri(law_id, article=art_key, paragraph=p_clean, as_of=as_of)
        return {
            "found": True,
            "uri": uri,
            "source_type": "law",
            "law_id": law_id,
            "law_title": law_title,
            "law_revision_id": rev_id,
            "as_of": eff_date,
            "requested_as_of": as_of,
            "stale": is_stale,
            "article": art_key,
            "paragraph": p_clean,
            "caption": art["caption"],
            "title": art["title"],
            "full_text": text,
            "paragraph_count": len(art.get("paragraphs") or {}),
            "structured_blocks": structured_blocks,
            "upcoming_amendments": upcoming if include_unenforced else [],
        }

    def get_law_history(
        self,
        law_id: str,
        limit: int = 15,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """指定法令の改正履歴一覧（公布済み未施行・現行施行・過去版）を構造化して返す。"""
        rev_data = self.get_revisions(law_id, force_refresh=force_refresh)
        revisions: list[dict[str, Any]] = rev_data.get("revisions") or []
        if not revisions:
            return {
                "found": False,
                "law_id": law_id,
                "error": rev_data.get("error") or "no_revisions_found",
                "error_kind": rev_data.get("error_kind") or "not_found",
            }
        current_rev = next(
            (r for r in revisions if r.get("current_revision_status") == "CurrentEnforced"),
            revisions[0],
        )
        law_title = current_rev.get("law_title") or self._by_id.get(law_id, {}).get("title", law_id)
        cap = max(1, min(int(limit or 15), 50))
        upcoming_count = sum(1 for r in revisions if r.get("current_revision_status") == "UnEnforced")
        return {
            "found": True,
            "source_type": "law_history",
            "law_id": law_id,
            "law_title": law_title,
            "total_revisions": len(revisions),
            "current_enforcement_date": _rev_effective_date(current_rev) or None,
            "upcoming_count": upcoming_count,
            "revisions": [_format_revision_summary(r) for r in revisions[:cap]],
            "stale": bool(rev_data.get("stale")),
        }

    def diff_article(
        self,
        law_id: str,
        article: str,
        *,
        before_as_of: str | None = None,
        after_as_of: str | None = None,
        before_revision_id: str | None = None,
        after_revision_id: str | None = None,
        include_unenforced: bool = False,
        max_walkback: int = 8,
    ) -> dict[str, Any]:
        """指定条文の改正前後（新旧対照）差分を決定論的に取得する。
        - after 未指定時: include_unenforced=False なら現行施行版(CurrentEnforced)、True なら最新未施行版。
        - before 未指定時: after から過去方向へ最大 max_walkback 版さかのぼり、当該条文が実際に変化した直近の改正前後を自動特定する。
        """
        art_key = normalize_article_key(article)
        if not art_key:
            return {
                "found": False,
                "law_id": law_id,
                "error": "article_required",
                "error_kind": "not_found",
            }

        rev_data = self.get_revisions(law_id)
        revisions: list[dict[str, Any]] = rev_data.get("revisions") or []
        if not revisions:
            return {
                "found": False,
                "law_id": law_id,
                "article": art_key,
                "error": rev_data.get("error") or "no_revisions_found",
                "error_kind": rev_data.get("error_kind") or "not_found",
            }

        upcoming = [_format_revision_summary(r) for r in revisions if r.get("current_revision_status") == "UnEnforced"]

        # M2: Strict YYYY-MM-DD validation for before_as_of / after_as_of
        if after_as_of is not None:
            v_after = _validate_iso_date(after_as_of)
            if not v_after:
                return {
                    "found": False,
                    "law_id": law_id,
                    "article": art_key,
                    "error": f"invalid_after_as_of_date:{after_as_of}",
                    "error_kind": "not_found",
                }
            after_as_of = v_after
        if before_as_of is not None:
            v_before = _validate_iso_date(before_as_of)
            if not v_before:
                return {
                    "found": False,
                    "law_id": law_id,
                    "article": art_key,
                    "error": f"invalid_before_as_of_date:{before_as_of}",
                    "error_kind": "not_found",
                }
            before_as_of = v_before

        # 1. Resolve after revision index
        after_idx: int | None = None
        if after_revision_id:
            after_idx = next(
                (i for i, r in enumerate(revisions) if r.get("law_revision_id") == after_revision_id),
                None,
            )
            if after_idx is None:
                return {
                    "found": False,
                    "law_id": law_id,
                    "article": art_key,
                    "error": f"after_revision_not_found:{after_revision_id}",
                    "error_kind": "not_found",
                }
        elif after_as_of:
            after_idx = next(
                (
                    i
                    for i, r in enumerate(revisions)
                    if _rev_effective_date(r) and _rev_effective_date(r) <= after_as_of
                ),
                None,
            )
            if after_idx is None:
                return {
                    "found": False,
                    "law_id": law_id,
                    "article": art_key,
                    "error": f"no_revision_enforced_on_or_before_{after_as_of}",
                    "error_kind": "not_found",
                }
        elif include_unenforced:
            after_idx = 0
        else:
            after_idx = next(
                (i for i, r in enumerate(revisions) if r.get("current_revision_status") == "CurrentEnforced"),
                0,
            )

        after_rev = revisions[after_idx]
        after_rev_id = after_rev["law_revision_id"]
        after_eff = _rev_effective_date(after_rev) or None
        law_title = after_rev.get("law_title") or self._by_id.get(law_id, {}).get("title", law_id)

        after_articles, after_meta = self._get_articles_map(law_id, after_rev_id, after_eff)
        if not after_articles and after_meta.get("error"):
            return {
                "found": False,
                "law_id": law_id,
                "law_title": law_title,
                "article": art_key,
                "error": after_meta["error"],
                "error_kind": after_meta.get("error_kind", "network"),
            }
        after_art = after_articles.get(art_key)
        after_text = (after_art or {}).get("full_text") or ""

        # 2. Resolve before revision index (explicit or auto-walkback to last actual change)
        before_idx: int | None = None
        before_articles: dict[str, dict[str, Any]] = {}
        before_meta: dict[str, Any] = {}
        intro_rev: dict[str, Any] | None = None
        revisions_checked = 1
        walkback_mode = not before_revision_id and not before_as_of
        walkback_incomplete_error: str | None = None
        walkback_incomplete_kind: str | None = None
        walkback_found_change = False

        if before_revision_id:
            before_idx = next(
                (i for i, r in enumerate(revisions) if r.get("law_revision_id") == before_revision_id),
                None,
            )
            if before_idx is None:
                return {
                    "found": False,
                    "law_id": law_id,
                    "law_title": law_title,
                    "article": art_key,
                    "error": f"before_revision_not_found:{before_revision_id}",
                    "error_kind": "not_found",
                }
            intro_rev = after_rev
        elif before_as_of:
            before_idx = next(
                (
                    i
                    for i, r in enumerate(revisions)
                    if _rev_effective_date(r) and _rev_effective_date(r) <= before_as_of
                ),
                None,
            )
            if before_idx is None:
                return {
                    "found": False,
                    "law_id": law_id,
                    "law_title": law_title,
                    "article": art_key,
                    "error": f"no_revision_enforced_on_or_before_{before_as_of}",
                    "error_kind": "not_found",
                }
            intro_rev = after_rev
        else:
            # M1: 同日複数改正がある場合、各施行日の最終累積版（最初に出現する版）だけを比較対象にして URI 曖昧性を防ぐ
            seen_eff_dates: set[str] = {after_eff} if after_eff else set()
            distinct_candidates: list[int] = []
            for idx in range(after_idx + 1, len(revisions)):
                eff_d = _rev_effective_date(revisions[idx])
                if eff_d and eff_d in seen_eff_dates:
                    continue
                if eff_d:
                    seen_eff_dates.add(eff_d)
                distinct_candidates.append(idx)
                if len(distinct_candidates) >= max(1, max_walkback):
                    break

            prev_same_idx = after_idx
            for idx in distinct_candidates:
                cand_rev = revisions[idx]
                cand_articles, cand_meta = self._get_articles_map(
                    law_id,
                    cand_rev["law_revision_id"],
                    _rev_effective_date(cand_rev) or None,
                )
                if not cand_articles and cand_meta.get("error"):
                    if before_idx is None:
                        return {
                            "found": False,
                            "law_id": law_id,
                            "law_title": law_title,
                            "article": art_key,
                            "error": cand_meta["error"],
                            "error_kind": cand_meta.get("error_kind", "network"),
                        }
                    walkback_incomplete_error = str(cand_meta["error"])
                    walkback_incomplete_kind = str(cand_meta.get("error_kind") or "network")
                    break
                revisions_checked += 1
                cand_text = (cand_articles.get(art_key) or {}).get("full_text") or ""
                before_idx = idx
                before_articles = cand_articles
                before_meta = cand_meta
                if cand_text != after_text:
                    intro_rev = revisions[prev_same_idx]
                    walkback_found_change = True
                    break
                prev_same_idx = idx

        if before_idx is None:
            return {
                "found": False,
                "law_id": law_id,
                "law_title": law_title,
                "article": art_key,
                "error": "no_prior_revision_available",
                "error_kind": "not_found",
            }

        before_rev = revisions[before_idx]
        before_rev_id = before_rev["law_revision_id"]
        before_eff = _rev_effective_date(before_rev) or None
        if not before_articles:
            before_articles, before_meta = self._get_articles_map(law_id, before_rev_id, before_eff)
            if not before_articles and before_meta.get("error"):
                return {
                    "found": False,
                    "law_id": law_id,
                    "law_title": law_title,
                    "article": art_key,
                    "error": before_meta["error"],
                    "error_kind": before_meta.get("error_kind", "network"),
                }
            revisions_checked += 1

        before_art = before_articles.get(art_key)
        before_text = (before_art or {}).get("full_text") or ""

        if not before_art and not after_art:
            return {
                "found": False,
                "law_id": law_id,
                "law_title": law_title,
                "article": art_key,
                "error": f"article_{art_key}_not_found_in_either_revision",
                "error_kind": "not_found",
            }

        # H6: 探索打ち切り・途中失敗時は「変更なし」と誤認させない
        complete = True
        status_note: str | None = None
        if before_text == after_text:
            if walkback_mode and walkback_incomplete_error:
                change_type = "incomplete"
                complete = False
                status_note = f"過去版取得中断({walkback_incomplete_error})のため {before_eff or '?'}〜{after_eff or '?'} の範囲のみ確認済み。それ以前の改正は未確認。"
            elif walkback_mode and not walkback_found_change and (before_idx + 1) < len(revisions):
                change_type = "no_change_in_window"
                complete = False
                status_note = f"直近{revisions_checked}版（{before_eff or '?'}〜{after_eff or '?'}）では当該条文の変更なし。さらに古い改正を比較するには before_as_of を明示指定してください。"
            else:
                change_type = "unchanged"
        elif not before_text and after_text:
            change_type = "added"
        elif before_text and not after_text:
            change_type = "repealed"
        else:
            change_type = "modified"

        # Paragraph-level structured diff so large articles remain crisp and readable
        before_paras: dict[str, str] = (before_art or {}).get("paragraphs") or {}
        after_paras: dict[str, str] = (after_art or {}).get("paragraphs") or {}
        seen_p: list[str] = []
        for p in list(before_paras.keys()) + list(after_paras.keys()):
            if p not in seen_p:
                seen_p.append(p)
        changed_paragraphs: list[dict[str, Any]] = []
        for p in seen_p:
            bp = before_paras.get(p) or ""
            ap = after_paras.get(p) or ""
            if bp == ap:
                continue
            p_kind = "added" if not bp else ("repealed" if not ap else "modified")
            changed_paragraphs.append(
                {
                    "paragraph": p,
                    "change_type": p_kind,
                }
            )

        diff_lines = list(
            difflib.unified_diff(
                before_text.splitlines(),
                after_text.splitlines(),
                fromfile=f"改正前({before_eff or before_rev_id})",
                tofile=f"改正後({after_eff or after_rev_id})",
                lineterm="",
                n=1,
            )
        )
        diff_unified = "\n".join(diff_lines[:160])
        if len(diff_lines) > 160:
            diff_unified += f"\n…（差分計{len(diff_lines)}行のうち先頭160行を表示）"

        # Canonical URIs: use bare current URI when after is default CurrentEnforced, else @YYYY-MM-DD
        use_current_after_uri = (
            after_rev.get("current_revision_status") == "CurrentEnforced" and not after_as_of and not after_revision_id
        )
        before_uri = format_law_uri(law_id, article=art_key, as_of=before_eff) if before_art else None
        after_uri = (
            format_law_uri(
                law_id,
                article=art_key,
                as_of=None if use_current_after_uri else after_eff,
            )
            if after_art
            else None
        )

        # Keep before/after compact when diff_unified already captures the full change (avoid double-counting tokens)
        include_side_text = change_type in (
            "unchanged",
            "no_change_in_window",
            "incomplete",
        ) or (len(before_text) + len(after_text) <= 2400)
        is_stale = bool(rev_data.get("stale") or after_meta.get("stale") or before_meta.get("stale"))
        before_side: dict[str, Any] = {
            "uri": before_uri,
            "law_revision_id": before_rev_id,
            "as_of": before_eff,
            "status": before_rev.get("current_revision_status"),
            "amendment_law_title": before_rev.get("amendment_law_title"),
            "exists": bool(before_art),
        }
        after_side: dict[str, Any] = {
            "uri": after_uri,
            "law_revision_id": after_rev_id,
            "as_of": after_eff,
            "status": after_rev.get("current_revision_status"),
            "amendment_law_title": after_rev.get("amendment_law_title"),
            "exists": bool(after_art),
        }
        if include_side_text:
            before_side["full_text"] = before_text
            after_side["full_text"] = after_text

        return {
            "found": True,
            "source_type": "law_diff",
            "law_id": law_id,
            "law_title": law_title,
            "article": art_key,
            "caption": (after_art or before_art or {}).get("caption", ""),
            "title": (after_art or before_art or {}).get("title", ""),
            "changed": change_type in ("modified", "added", "repealed"),
            "change_type": change_type,
            "complete": complete,
            "note": status_note,
            "warning": walkback_incomplete_error,
            "error_kind": walkback_incomplete_kind,
            "amendment": (
                _format_revision_summary(intro_rev)
                if (intro_rev is not None and change_type in ("modified", "added", "repealed"))
                else None
            ),
            "before": before_side,
            "after": after_side,
            "changed_paragraphs": changed_paragraphs[:20],
            "diff_unified": diff_unified,
            "revisions_checked": revisions_checked,
            "stale": is_stale,
            "upcoming_amendments": upcoming,
        }
