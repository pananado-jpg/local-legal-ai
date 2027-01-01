"""Read-only adapter for reg_news_DB (26-site Financial & Regulatory News Archive DB)."""

from __future__ import annotations

import pathlib
import re
import sqlite3
from contextlib import AbstractContextManager
from typing import Any

from .query_utils import (
    escape_like,
    expand_word_variants,
    normalize_keywords,
    open_ro_sqlite,
    safe_external_url,
    sanitize_text_input,
)
from .synonyms import SynonymExpander


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


class RegNewsAdapter:
    def __init__(self, db_path: pathlib.Path, synonyms: SynonymExpander | None = None) -> None:
        self.db_path = db_path
        self.synonyms = synonyms or SynonymExpander()

    @property
    def available(self) -> bool:
        return self.db_path.exists() and self.db_path.stat().st_size > 0

    def _connect(self) -> AbstractContextManager[sqlite3.Connection]:
        return open_ro_sqlite(self.db_path)

    def coverage(self) -> dict[str, Any]:
        if not self.available:
            return {
                "available": False,
                "path": str(self.db_path),
                "note": "reg_news.sqlite 未配置",
            }
        with self._connect() as con:
            meta: dict[str, str] = {}
            try:
                meta = dict(con.execute("SELECT key, value FROM build_meta").fetchall())
            except sqlite3.OperationalError:
                pass
            row = con.execute(
                "SELECT count(*) AS total, count(DISTINCT site_id) AS sites, "
                "min(published_date) AS oldest, max(published_date) AS newest, "
                "sum(CASE WHEN body_text != '' THEN 1 ELSE 0 END) AS bodies "
                "FROM news_item"
            ).fetchone()
            return {
                "available": True,
                "build_meta": meta,
                "total": int(row["total"] or 0),
                "sites": int(row["sites"] or 0),
                "hydrated_bodies": int(row["bodies"] or 0),
                "oldest": row["oldest"],
                "newest": row["newest"],
            }

    def list_sites(self) -> list[dict[str, Any]]:
        if not self.available:
            return []
        with self._connect() as con:
            rows = con.execute(
                "SELECT site_id, site_name, site_group, base_url, item_count, "
                "oldest_date, newest_date, last_crawled_at, last_status "
                "FROM site_info ORDER BY item_count DESC, site_id"
            ).fetchall()
            return [dict(r) for r in rows]

    def search(
        self,
        keywords: list[str] | None = None,
        site_id: str | None = None,
        site_group: str | None = None,
        category: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        use_synonyms: bool = True,
        limit: int = 10,
        offset: int = 0,
        sort: str = "relevance",
    ) -> dict[str, Any]:
        if not self.available:
            return {
                "available": False,
                "total": 0,
                "items": [],
                "coverage_note": "reg_news.sqlite 未配置",
            }

        kw_fts_clauses: list[str] = []
        kw_instr_clauses: list[str] = []
        kw_instr_args: list[Any] = []
        filter_where: list[str] = []
        filter_args: list[Any] = []
        expanded_log: dict[str, list[str]] = {}

        raw_words = normalize_keywords(keywords)
        cols = ["n.title_norm", "n.body_norm", "coalesce(n.category,'')"]
        for w in raw_words:
            ex_norm = expand_word_variants(w, self.synonyms, use_synonyms=use_synonyms)
            expanded_log[w] = ex_norm
            long_terms = [x for x in ex_norm if len(x) >= 3]
            short_terms = [x for x in ex_norm if len(x) < 3]
            if long_terms and not short_terms:
                kw_fts_clauses.append("(" + " OR ".join('"' + x.replace('"', '""') + '"' for x in long_terms) + ")")
            elif ex_norm:
                kw_instr_clauses.append("(" + " OR ".join(f"instr({c}, ?)" for _ in ex_norm for c in cols) + ")")
                kw_instr_args.extend(x for x in ex_norm for _ in cols)

        if site_id:
            filter_where.append("n.site_id = ?")
            filter_args.append(sanitize_text_input(site_id))
        if site_group:
            filter_where.append("s.site_group = ?")
            filter_args.append(sanitize_text_input(site_group))
        if category:
            filter_where.append("n.category LIKE ? ESCAPE '\\'")
            filter_args.append(f"%{escape_like(category)}%")
        if date_from:
            filter_where.append("n.published_date >= ?")
            filter_args.append(sanitize_text_input(date_from)[:10])
        if date_to:
            filter_where.append("n.published_date <= ?")
            filter_args.append(sanitize_text_input(date_to)[:10])

        base_frm = "news_item n JOIN site_info s USING (site_id)"
        date_order = "n.published_date ASC, n.rid ASC" if sort == "oldest" else "n.published_date DESC, n.rid DESC"
        if kw_fts_clauses:
            frm = "news_fts JOIN news_item n ON n.rid = news_fts.rowid JOIN site_info s USING (site_id)"
            where = ["news_fts MATCH ?"] + kw_instr_clauses + filter_where
            args: list[Any] = [" AND ".join(kw_fts_clauses)] + kw_instr_args + filter_args
            order = "bm25(news_fts, 4.0, 1.5, 1.0), " + date_order if sort == "relevance" else date_order
        else:
            frm = base_frm
            where = list(kw_instr_clauses) + filter_where
            args = list(kw_instr_args) + filter_args
            order = date_order

        q_from = f" FROM {frm} WHERE " + (" AND ".join(where) or "1")
        match_mode = "and"
        with self._connect() as con:
            total, site_hits = con.execute("SELECT count(*), count(DISTINCT n.site_id)" + q_from, args).fetchone()
            total_kw_groups = len(kw_fts_clauses) + len(kw_instr_clauses)
            if total == 0 and total_kw_groups >= 2:
                if kw_fts_clauses and not kw_instr_clauses:
                    args_or = list(args)
                    args_or[0] = " OR ".join(kw_fts_clauses)
                    t_or, s_or = con.execute("SELECT count(*), count(DISTINCT n.site_id)" + q_from, args_or).fetchone()
                    if t_or > 0:
                        args = args_or
                        total, site_hits = t_or, s_or
                        match_mode = "or_fallback"
                else:
                    or_parts: list[str] = []
                    or_args: list[Any] = []
                    if kw_fts_clauses:
                        or_parts.append("n.rid IN (SELECT rowid FROM news_fts WHERE news_fts MATCH ?)")
                        or_args.append(" OR ".join(kw_fts_clauses))
                    if kw_instr_clauses:
                        or_parts.extend(kw_instr_clauses)
                        or_args.extend(kw_instr_args)
                    where_or = ["(" + " OR ".join(or_parts) + ")"] + filter_where
                    args_or = or_args + filter_args
                    q_from_or = f" FROM {base_frm} WHERE " + " AND ".join(where_or)
                    t_or, s_or = con.execute(
                        "SELECT count(*), count(DISTINCT n.site_id)" + q_from_or,
                        args_or,
                    ).fetchone()
                    if t_or > 0:
                        q_from = q_from_or
                        args = args_or
                        order = date_order
                        total, site_hits = t_or, s_or
                        match_mode = "or_fallback"

            rows = con.execute(
                "SELECT n.item_uid, n.site_id, n.published_date, n.category, n.title, n.url, "
                "n.summary, n.body_text, n.body_source, s.site_name, s.site_group "
                + q_from
                + f" ORDER BY {order} LIMIT ? OFFSET ?",
                args + [limit, offset],
            ).fetchall()

            items: list[dict[str, Any]] = []
            for r in rows:
                body_clip = _norm_ws(r["body_text"] or r["summary"])[:260]
                items.append(
                    {
                        "uri": f"reg_news:{r['item_uid']}",
                        "item_uid": r["item_uid"],
                        "site_id": r["site_id"],
                        "site_name": r["site_name"],
                        "site_group": r["site_group"],
                        "source_type": "reg_news",
                        "title": r["title"],
                        "category": r["category"] or "",
                        "date": r["published_date"],
                        "url": safe_external_url(r["url"]),
                        "has_body": bool(r["body_text"]),
                        "body_source": r["body_source"] or "title_only",
                        "snippet": body_clip or r["title"],
                    }
                )

            cov = self.coverage()
            cov_note = (
                f"reg_news_DB 収録 {cov.get('sites')}機関 / {cov.get('total')}件 "
                f"({cov.get('oldest') or '?'}〜{cov.get('newest') or '?'})"
            )
            return {
                "available": True,
                "total": total,
                "sites": site_hits,
                "offset": offset,
                "limit": limit,
                "has_more": (offset + len(items)) < total,
                "expanded": expanded_log,
                "match_mode": match_mode,
                "items": items,
                "coverage_note": cov_note,
            }

    def get_text(self, item_uid: str) -> dict[str, Any]:
        """item_uid = 'fsa#N1234abcd' の詳細（見出し・公表日・本文・公式URL）を返す。"""
        if not self.available:
            return {
                "found": False,
                "error": "reg_news_db_unavailable",
                "error_kind": "db_unavailable",
            }
        with self._connect() as con:
            r = con.execute(
                "SELECT n.*, s.site_name, s.site_group, s.base_url "
                "FROM news_item n JOIN site_info s USING (site_id) "
                "WHERE n.item_uid = ?",
                (item_uid,),
            ).fetchone()
            if not r:
                return {
                    "found": False,
                    "error": f"item_uid_{item_uid}_not_found",
                    "error_kind": "not_found",
                }

            src_url = safe_external_url(r["url"])
            base_url = safe_external_url(r["base_url"])
            body = (r["body_text"] or "").strip()
            summary = (r["summary"] or "").strip()
            cat_str = f" [{r['category']}]" if r["category"] else ""
            header = f"{r['site_name']}{cat_str} ({r['published_date']}) {r['title']}"
            parts = [header]
            if summary and summary not in body:
                parts.append(f"【概要】\n{summary}")
            if body:
                parts.append(f"【本文抜粋】\n{body}")
            else:
                parts.append("（※見出し・URLのみ収録。詳細は公式ページを参照）")
            if src_url:
                parts.append(f"公式URL: {src_url}")
            full_text = "\n\n".join(parts)

            return {
                "found": True,
                "uri": f"reg_news:{r['item_uid']}",
                "source_type": "reg_news",
                "item_uid": r["item_uid"],
                "site_id": r["site_id"],
                "site_name": r["site_name"],
                "site_group": r["site_group"],
                "title": r["title"],
                "category": r["category"] or "",
                "as_of": r["published_date"],
                "summary": summary,
                "body_text": body,
                "body_source": r["body_source"] or "title_only",
                "source_url": src_url,
                "page_url": base_url,
                "full_text": full_text,
            }
