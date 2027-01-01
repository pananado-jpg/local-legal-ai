"""Read-only adapter for fsa_gl_DB (FSA Supervisory & Administrative Guidelines hierarchical tree DB)."""

from __future__ import annotations

import pathlib
import re
import sqlite3
from contextlib import AbstractContextManager
from typing import Any

from .query_utils import (
    escape_like,
    expand_word_variants,
    normalize_article_filter,
    normalize_keywords,
    open_ro_sqlite,
    safe_external_url,
    sanitize_text_input,
)
from .synonyms import SynonymExpander


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


class FsaGlAdapter:
    def __init__(
        self, db_path: pathlib.Path, synonyms: SynonymExpander | None = None
    ) -> None:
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
                "note": "fsa_gl.sqlite 未配置",
            }
        with self._connect() as con:
            meta = {}
            try:
                meta = dict(con.execute("SELECT key, value FROM build_meta").fetchall())
            except sqlite3.OperationalError:
                pass
            totals = con.execute(
                "SELECT count(*) AS docs, coalesce(sum(section_count), 0) AS sections, "
                "coalesce(sum(pages), 0) AS pages, max(revision_date) AS newest "
                "FROM guideline_doc"
            ).fetchone()
            return {
                "available": True,
                "build_meta": meta,
                "docs": totals["docs"],
                "sections": totals["sections"],
                "pages": totals["pages"],
                "newest": totals["newest"],
            }

    def list_docs(self, category: str | None = None) -> list[dict[str, Any]]:
        if not self.available:
            return []
        with self._connect() as con:
            if category:
                rows = con.execute(
                    "SELECT doc_slug, category, sector, title, short_title, revision_date, pages, section_count "
                    "FROM guideline_doc WHERE category = ? ORDER BY doc_slug",
                    (category,),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT doc_slug, category, sector, title, short_title, revision_date, pages, section_count "
                    "FROM guideline_doc ORDER BY category, doc_slug"
                ).fetchall()
            return [dict(r) for r in rows]

    def search(
        self,
        keywords: list[str] | None = None,
        doc_slug: str | None = None,
        category: str | None = None,
        sector: str | None = None,
        node_role: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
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
                "coverage_note": "fsa_gl.sqlite 未配置",
            }

        kw_fts_clauses: list[str] = []
        kw_instr_clauses: list[str] = []
        kw_instr_args: list[Any] = []
        filter_where: list[str] = []
        filter_args: list[Any] = []
        expanded_log: dict[str, list[str]] = {}

        raw_words = normalize_keywords(keywords)
        cols = ["s.heading", "s.breadcrumb", "s.body_norm", "s.section_raw"]
        for w in raw_words:
            ex_norm = expand_word_variants(w, self.synonyms, use_synonyms=use_synonyms)
            expanded_log[w] = ex_norm
            long_terms = [x for x in ex_norm if len(x) >= 3]
            short_terms = [x for x in ex_norm if len(x) < 3]
            if long_terms and not short_terms:
                kw_fts_clauses.append(
                    "("
                    + " OR ".join('"' + x.replace('"', '""') + '"' for x in long_terms)
                    + ")"
                )
            elif ex_norm:
                kw_instr_clauses.append(
                    "("
                    + " OR ".join(f"instr({c}, ?)" for _ in ex_norm for c in cols)
                    + ")"
                )
                kw_instr_args.extend(x for x in ex_norm for _ in cols)

        if doc_slug:
            filter_where.append("s.doc_slug = ?")
            filter_args.append(sanitize_text_input(doc_slug))
        if category:
            filter_where.append("d.category = ?")
            filter_args.append(sanitize_text_input(category))
        if sector:
            filter_where.append("d.sector LIKE ? ESCAPE '\\'")
            filter_args.append(f"%{escape_like(sector)}%")
        if node_role:
            filter_where.append("s.node_role = ?")
            filter_args.append(sanitize_text_input(node_role))
        if law_id:
            clean_lid = sanitize_text_input(law_id)
            art_jp = normalize_article_filter(article)
            if art_jp:
                filter_where.append(
                    "s.section_uid IN (SELECT section_uid FROM statute_ref WHERE law_id = ? AND (article = ? OR article LIKE ?))"
                )
                filter_args.extend([clean_lid, art_jp, f"{art_jp}の%"])
            else:
                filter_where.append(
                    "s.section_uid IN (SELECT section_uid FROM statute_ref WHERE law_id = ?)"
                )
                filter_args.append(clean_lid)

        base_frm = "section s JOIN guideline_doc d USING (doc_slug)"
        date_order = (
            "coalesce(d.revision_date, '0000-00-00') ASC, s.doc_slug, s.sort_key"
            if sort == "oldest"
            else "coalesce(d.revision_date, '0000-00-00') DESC, s.doc_slug, s.sort_key"
        )
        if kw_fts_clauses:
            frm = "section_fts JOIN section s ON s.rid = section_fts.rowid JOIN guideline_doc d USING (doc_slug)"
            where = ["section_fts MATCH ?"] + kw_instr_clauses + filter_where
            args: list[Any] = (
                [" AND ".join(kw_fts_clauses)] + kw_instr_args + filter_args
            )
            order = (
                "bm25(section_fts, 2.0, 4.0, 2.5, 1.0), " + date_order
                if sort == "relevance"
                else date_order
            )
        else:
            frm = base_frm
            where = list(kw_instr_clauses) + filter_where
            args = list(kw_instr_args) + filter_args
            order = date_order

        q_from = f" FROM {frm} WHERE " + (" AND ".join(where) or "1")
        match_mode = "and"
        with self._connect() as con:
            total, doc_hits = con.execute(
                "SELECT count(*), count(DISTINCT s.doc_slug)" + q_from, args
            ).fetchone()
            # H-6: 複数語AND検索（長語+短語の混在を含む）で0件だった場合、自動でORフォールバック
            total_kw_groups = len(kw_fts_clauses) + len(kw_instr_clauses)
            if total == 0 and total_kw_groups >= 2:
                if kw_fts_clauses and not kw_instr_clauses:
                    args_or = list(args)
                    args_or[0] = " OR ".join(kw_fts_clauses)
                    t_or, d_or = con.execute(
                        "SELECT count(*), count(DISTINCT s.doc_slug)" + q_from, args_or
                    ).fetchone()
                    if t_or > 0:
                        args = args_or
                        total, doc_hits = t_or, d_or
                        match_mode = "or_fallback"
                else:
                    or_parts: list[str] = []
                    or_args: list[Any] = []
                    if kw_fts_clauses:
                        or_parts.append(
                            "s.rid IN (SELECT rowid FROM section_fts WHERE section_fts MATCH ?)"
                        )
                        or_args.append(" OR ".join(kw_fts_clauses))
                    if kw_instr_clauses:
                        or_parts.extend(kw_instr_clauses)
                        or_args.extend(kw_instr_args)
                    where_or = ["(" + " OR ".join(or_parts) + ")"] + filter_where
                    args_or = or_args + filter_args
                    q_from_or = f" FROM {base_frm} WHERE " + " AND ".join(where_or)
                    t_or, d_or = con.execute(
                        "SELECT count(*), count(DISTINCT s.doc_slug)" + q_from_or,
                        args_or,
                    ).fetchone()
                    if t_or > 0:
                        q_from = q_from_or
                        args = args_or
                        order = date_order
                        total, doc_hits = t_or, d_or
                        match_mode = "or_fallback"
            rows = con.execute(
                "SELECT s.section_uid, s.doc_slug, s.section_raw, s.section_norm, s.sort_key, "
                "s.depth, s.node_role, s.heading, s.breadcrumb, s.page_from, s.page_to, s.body_raw, "
                "d.title AS doc_title, d.short_title, d.category, d.sector, d.revision_date "
                + q_from
                + f" ORDER BY {order} LIMIT ? OFFSET ?",
                args + [limit, offset],
            ).fetchall()

            items: list[dict[str, Any]] = []
            for r in rows:
                pg = (
                    f"p{r['page_from']}-{r['page_to']}"
                    if r["page_to"] and r["page_to"] != r["page_from"]
                    else f"p{r['page_from']}"
                )
                body_clip = _norm_ws(r["body_raw"])[:260]
                items.append(
                    {
                        "uri": f"fsa_gl:{r['section_uid']}",
                        "section_uid": r["section_uid"],
                        "doc_slug": r["doc_slug"],
                        "source_type": "fsa_gl",
                        "title": f"{r['short_title']} {r['section_raw']} {r['heading']}".strip(),
                        "doc_title": r["doc_title"],
                        "short_title": r["short_title"],
                        "section_raw": r["section_raw"],
                        "section_norm": r["section_norm"],
                        "node_role": r["node_role"],
                        "category": r["category"],
                        "sector": r["sector"],
                        "breadcrumb": r["breadcrumb"],
                        "date": r["revision_date"],
                        "page_ref": pg,
                        "snippet": body_clip or r["breadcrumb"],
                    }
                )

            related_laws: list[dict[str, Any]] = []
            matched_uids = [it["section_uid"] for it in items[:20]]
            if matched_uids:
                try:
                    ph = ",".join("?" for _ in matched_uids)
                    rl_rows = con.execute(
                        f"SELECT law_id, law_title, article, count(*) AS cnt "
                        f"FROM statute_ref WHERE section_uid IN ({ph}) AND law_id IS NOT NULL "
                        f"GROUP BY law_id, article ORDER BY cnt DESC LIMIT 4",
                        matched_uids,
                    ).fetchall()
                    related_laws = [
                        {
                            "law_id": x["law_id"],
                            "law_title": x["law_title"],
                            "article": x["article"],
                            "count": x["cnt"],
                        }
                        for x in rl_rows
                    ]
                except sqlite3.OperationalError:
                    pass

            cov = self.coverage()
            cov_note = f"fsa_gl_DB 収録 {cov.get('docs')}文書 / {cov.get('sections')}セクション (最新改訂: {cov.get('newest') or '?'})"
            return {
                "available": True,
                "total": total,
                "docs": doc_hits,
                "offset": offset,
                "limit": limit,
                "has_more": (offset + len(items)) < total,
                "expanded": expanded_log,
                "match_mode": match_mode,
                "items": items,
                "related_laws": related_laws,
                "coverage_note": cov_note,
            }

    def get_text(self, section_uid: str, context_window: int = 1) -> dict[str, Any]:
        """section_uid = 'city#III-1-2' の原文全文・階層パンくず・子節一覧・法令参照・公式PDFリンクを返す。"""
        if not self.available:
            return {
                "found": False,
                "error": "fsa_gl_db_unavailable",
                "error_kind": "db_unavailable",
            }
        with self._connect() as con:
            r = con.execute(
                "SELECT s.*, d.title AS doc_title, d.short_title, d.category, d.sector, "
                "d.index_url, d.pdf_url, d.revision_date "
                "FROM section s JOIN guideline_doc d USING (doc_slug) WHERE s.section_uid = ?",
                (section_uid,),
            ).fetchone()
            if not r:
                return {
                    "found": False,
                    "error": f"section_uid_{section_uid}_not_found",
                    "error_kind": "not_found",
                }

            pg = (
                f"p{r['page_from']}-{r['page_to']}"
                if r["page_to"] and r["page_to"] != r["page_from"]
                else f"p{r['page_from']}"
            )
            pdf_url = safe_external_url(r["pdf_url"]) or ""
            source_url = (
                f"{pdf_url}#page={r['page_from']}"
                if pdf_url and r["page_from"] and pdf_url.lower().endswith(".pdf")
                else (pdf_url or None)
            )
            page_url = safe_external_url(r["index_url"])

            children = [
                {
                    "uri": f"fsa_gl:{c['section_uid']}",
                    "section_raw": c["section_raw"],
                    "heading": c["heading"],
                    "node_role": c["node_role"],
                    "page_ref": f"p{c['page_from']}",
                }
                for c in con.execute(
                    "SELECT section_uid, section_raw, heading, node_role, page_from "
                    "FROM section WHERE parent_uid = ? ORDER BY seq LIMIT 20",
                    (section_uid,),
                ).fetchall()
            ]
            statutes = [
                {
                    "law_id": sr["law_id"],
                    "law_title": sr["law_title"],
                    "article": sr["article"],
                    "raw": sr["raw"],
                }
                for sr in con.execute(
                    "SELECT law_id, law_title, article, raw FROM statute_ref WHERE section_uid = ? LIMIT 15",
                    (section_uid,),
                ).fetchall()
            ]

            parts = [
                f"文書: {r['doc_title']}（改訂日: {r['revision_date'] or '不明'} / {pg}）",
                f"階層: {r['breadcrumb']}",
                f"原本項番: {r['section_raw']}（正規化: {r['section_norm']} / ロール: {r['node_role']}）",
            ]
            if r["body_raw"]:
                parts.append(r["body_raw"])
            elif children:
                child_lines = [
                    f"- {c['section_raw']} {c['heading']} [{c['uri']}]"
                    for c in children
                ]
                parts.append("【配下セクション】\n" + "\n".join(child_lines))
            full_text = "\n\n".join(parts)

            return {
                "found": True,
                "uri": f"fsa_gl:{r['section_uid']}",
                "source_type": "fsa_gl",
                "doc_slug": r["doc_slug"],
                "title": f"{r['short_title']} {r['section_raw']} {r['heading']}".strip(),
                "doc_title": r["doc_title"],
                "short_title": r["short_title"],
                "category": r["category"],
                "sector": r["sector"],
                "section_raw": r["section_raw"],
                "section_norm": r["section_norm"],
                "parent_uid": f"fsa_gl:{r['parent_uid']}" if r["parent_uid"] else None,
                "node_role": r["node_role"],
                "heading": r["heading"],
                "breadcrumb": r["breadcrumb"],
                "as_of": r["revision_date"],
                "page_ref": pg,
                "page_url": page_url,
                "source_url": source_url,
                "body_raw": r["body_raw"],
                "children": children,
                "statute_refs": statutes,
                "full_text": full_text,
            }
