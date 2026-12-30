"""e-Gov Law API v2 client with local SQLite cache and offline law_id resolution.

Security guarantee:
  External API calls ONLY ever transmit public law_id / law_revision_id identifiers,
  never free-text case facts or user queries.
"""

from __future__ import annotations

import datetime as dt
import json
import pathlib
import re
import sqlite3
import unicodedata
from typing import Any

import httpx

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
}

KANJI_DIGITS = {c: i for i, c in enumerate("〇一二三四五六七八九")}
KANJI_DIGITS["○"] = 0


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


def _extract_text_from_egov_node(node: Any) -> str:
    """e-Gov API v2 JSON tree -> clean Japanese text (excluding ruby <Rt>)."""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(_extract_text_from_egov_node(x) for x in node)
    if isinstance(node, dict):
        tag = node.get("tag", "")
        if tag in ("Rt", "Rp"):
            return ""
        children = node.get("children") or []
        text = "".join(_extract_text_from_egov_node(c) for c in children)
        if tag in ("Paragraph", "Item", "Subitem1", "Subitem2", "ArticleTitle", "ArticleCaption"):
            return text + "\n"
        return text
    return ""


def _walk_articles(node: Any, out: dict[str, dict[str, Any]]) -> None:
    if isinstance(node, list):
        for x in node:
            _walk_articles(x, out)
    elif isinstance(node, dict):
        if node.get("tag") == "Article":
            num = str((node.get("attr") or {}).get("Num") or "").strip()
            if num:
                caption = ""
                title = ""
                paragraphs: dict[str, str] = {}
                for c in node.get("children") or []:
                    if not isinstance(c, dict):
                        continue
                    t = c.get("tag")
                    if t == "ArticleCaption":
                        caption = _extract_text_from_egov_node(c).strip()
                    elif t == "ArticleTitle":
                        title = _extract_text_from_egov_node(c).strip()
                    elif t == "Paragraph":
                        pnum = str((c.get("attr") or {}).get("Num") or "1")
                        paragraphs[pnum] = _extract_text_from_egov_node(c).strip()
                full = "\n".join(x for x in [caption, title] + list(paragraphs.values()) if x).strip()
                out[num] = {
                    "num": num,
                    "caption": caption,
                    "title": title,
                    "paragraphs": paragraphs,
                    "full_text": full,
                }
            return
        for c in node.get("children") or []:
            _walk_articles(c, out)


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
        self._load_master(law_master_json)

    def _init_cache_db(self) -> None:
        with sqlite3.connect(self.cache_db_path) as con:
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
                    articles_json TEXT NOT NULL
                );
                """
            )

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
            self._by_name[_squash(title)] = rec
            for ab in re.split(r"[、,，]", rec["abbrev"]):
                ab_s = _squash(ab)
                if len(ab_s) >= 2 and ab_s not in self._by_name:
                    self._by_name[ab_s] = rec
        # 実務略称を優先上書き
        for alias, target_title in FSA_LAW_ALIASES.items():
            rec = self._by_name.get(_squash(target_title))
            if rec:
                self._by_name[_squash(alias)] = rec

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
            candidates.append((m.group(1), normalize_article_key(art_raw), str(_knum(para_raw)) if para_raw else None))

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
            now = dt.datetime.now(dt.timezone.utc)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=dt.timezone.utc)
            return (now - ts).days < self.cache_ttl_days
        except ValueError:
            return False

    def get_revisions(self, law_id: str, force_refresh: bool = False) -> dict[str, Any]:
        """law_id 指定で改正履歴（現行施行版＋未施行改正含む）を取得（キャッシュ優先）。"""
        if not re.fullmatch(r"[A-Za-z0-9_]+", law_id):
            raise ValueError(f"Invalid law_id format: {law_id}")

        with sqlite3.connect(self.cache_db_path) as con:
            row = con.execute(
                "SELECT fetched_at, payload_json FROM law_revisions_cache WHERE law_id = ?",
                (law_id,),
            ).fetchone()
            if row and not force_refresh and (self._is_fresh(row[0]) or not self.allow_network):
                return json.loads(row[1])

        if not self.allow_network:
            return {"law_id": law_id, "revisions": [], "note": "offline_cache_miss"}

        url = f"{self.base_url}/law_revisions/{law_id}"
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.get(url, headers={"User-Agent": "legal-ai-runtime/0.1"})
            resp.raise_for_status()
            payload = resp.json()

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with sqlite3.connect(self.cache_db_path) as con:
            con.execute(
                "INSERT OR REPLACE INTO law_revisions_cache(law_id, fetched_at, payload_json) VALUES (?, ?, ?)",
                (law_id, now_iso, json.dumps(payload, ensure_ascii=False)),
            )
        return payload

    def _get_articles_map(self, law_id: str, revision_id: str, as_of: str | None) -> dict[str, dict[str, Any]]:
        if not re.fullmatch(r"[A-Za-z0-9_]+", revision_id):
            raise ValueError(f"Invalid revision_id format: {revision_id}")

        with sqlite3.connect(self.cache_db_path) as con:
            row = con.execute(
                "SELECT articles_json FROM law_data_cache WHERE law_revision_id = ?",
                (revision_id,),
            ).fetchone()
            if row:
                return json.loads(row[0])

        if not self.allow_network:
            return {}

        url = f"{self.base_url}/law_data/{revision_id}"
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.get(url, headers={"User-Agent": "legal-ai-runtime/0.1"})
            resp.raise_for_status()
            data = resp.json()

        articles: dict[str, dict[str, Any]] = {}
        _walk_articles(data.get("law_full_text"), articles)

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with sqlite3.connect(self.cache_db_path) as con:
            con.execute(
                "INSERT OR REPLACE INTO law_data_cache(law_revision_id, law_id, as_of, fetched_at, articles_json) VALUES (?, ?, ?, ?, ?)",
                (revision_id, law_id, as_of, now_iso, json.dumps(articles, ensure_ascii=False)),
            )
        return articles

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
            return {"found": False, "law_id": law_id, "error": "no_revisions_found"}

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
        if as_of:
            # as_of 時点で施行済みの最新改正を選択
            enforced_before = [r for r in revisions if (r.get("amendment_enforcement_date") or "0000-00-00") <= as_of]
            chosen = enforced_before[0] if enforced_before else revisions[-1]
        else:
            chosen = next(
                (r for r in revisions if r.get("current_revision_status") == "CurrentEnforced"),
                revisions[0],
            )

        rev_id = chosen["law_revision_id"]
        eff_date = chosen.get("amendment_enforcement_date")
        law_title = chosen.get("law_title") or self._by_id.get(law_id, {}).get("title", law_id)
        articles = self._get_articles_map(law_id, rev_id, eff_date)

        art_key = normalize_article_key(article)
        if not art_key:
            return {
                "found": True,
                "uri": f"law:{law_id}",
                "law_id": law_id,
                "law_title": law_title,
                "law_revision_id": rev_id,
                "as_of": eff_date,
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
                "upcoming_amendments": upcoming if include_unenforced else [],
            }

        uri_art = art_key.replace("_", "-")
        uri = f"law:{law_id}#{uri_art}"
        text = art["full_text"]
        if paragraph:
            p_clean = str(_knum(paragraph))
            p_text = (art.get("paragraphs") or {}).get(p_clean)
            if p_text:
                uri = f"law:{law_id}#{uri_art}-{p_clean}"
                text = f"{art['caption']} {art['title']}\n{p_text}".strip()

        return {
            "found": True,
            "uri": uri,
            "law_id": law_id,
            "law_title": law_title,
            "law_revision_id": rev_id,
            "as_of": eff_date,
            "article": art_key,
            "caption": art["caption"],
            "title": art["title"],
            "full_text": text,
            "upcoming_amendments": upcoming if include_unenforced else [],
        }
