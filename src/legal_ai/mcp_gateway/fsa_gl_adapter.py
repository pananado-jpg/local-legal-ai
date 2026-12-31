"""Read-only adapter for fsa_gl_DB (FSA Supervisory & Administrative Guidelines hierarchical tree DB)."""

from __future__ import annotations

import pathlib
import re
import sqlite3
import unicodedata
from typing import Any

from .synonyms import SynonymExpander


def _squash(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or ""))


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


class FsaGlAdapter:
    def __init__(self, db_path: pathlib.Path, synonyms: SynonymExpander | None = None) -> None:
        self.db_path = db_path
        self.synonyms = synonyms or SynonymExpander()

    @property
    def available(self) -> bool:
        return self.db_path.exists() and self.db_path.stat().st_size > 0

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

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

        where: list[str] = []
        args: list[Any] = []
        fts_clauses: list[str] = []
        expanded_log: dict[str, list[str]] = {}

        raw_words = [x for w in (keywords or []) for x in re.split(r"[\s　]+", w.strip()) if x]
        for w in raw_words:
            ex = self.synonyms.expand_term(w)["expanded"] if use_synonyms else [w]
            expanded_variants: list[str] = []
            for x in ex:
                sq = _squash(x)
                if sq:
                    expanded_variants.append(sq)
                    # 例: 「適合性の原則」→「適合性原則」等の助詞「の」揺らぎを吸収
                    if "の" in sq and len(sq) >= 4:
                        no_no = sq.replace("の", "")
                        if len(no_no) >= 3:
                            expanded_variants.append(no_no)
            ex_norm = list(dict.fromkeys(expanded_variants))
            expanded_log[w] = ex_norm
            long_terms = [x for x in ex_norm if len(x) >= 3]
            short_terms = [x for x in ex_norm if len(x) < 3]
            if long_terms and not short_terms:
                fts_clauses.append("(" + " OR ".join('"' + x.replace('"', '""') + '"' for x in long_terms) + ")")
            elif ex_norm:
                cols = ["s.heading", "s.breadcrumb", "s.body_norm", "s.section_raw"]
                where.append("(" + " OR ".join(f"instr({c}, ?)" for _ in ex_norm for c in cols) + ")")
                args.extend(x for x in ex_norm for _ in cols)

        frm = "section s JOIN guideline_doc d USING (doc_slug)"
        date_order = (
            "coalesce(d.revision_date, '0000-00-00') ASC, s.doc_slug, s.sort_key"
            if sort == "oldest"
            else "coalesce(d.revision_date, '0000-00-00') DESC, s.doc_slug, s.sort_key"
        )
        order = date_order
        if fts_clauses:
            frm = "section_fts JOIN section s ON s.rid = section_fts.rowid JOIN guideline_doc d USING (doc_slug)"
            where.insert(0, "section_fts MATCH ?")
            args.insert(0, " AND ".join(fts_clauses))
            if sort == "relevance":
                order = "bm25(section_fts, 2.0, 4.0, 2.5, 1.0), " + date_order

        if doc_slug:
            where.append("s.doc_slug = ?")
            args.append(doc_slug)
        if category:
            where.append("d.category = ?")
            args.append(category)
        if sector:
            where.append("d.sector LIKE ?")
            args.append(f"%{sector}%")
        if node_role:
            where.append("s.node_role = ?")
            args.append(node_role)
        if law_id:
            if article:
                art_jp = article.replace("_", "の").replace("-", "の")
                where.append(
                    "s.section_uid IN (SELECT section_uid FROM statute_ref WHERE law_id = ? AND (article = ? OR article LIKE ?))"
                )
                args.extend([law_id, art_jp, f"{art_jp}%"])
            else:
                where.append("s.section_uid IN (SELECT section_uid FROM statute_ref WHERE law_id = ?)")
                args.append(law_id)

        q_from = f" FROM {frm} WHERE " + (" AND ".join(where) or "1")
        match_mode = "and"
        with self._connect() as con:
            total, doc_hits = con.execute("SELECT count(*), count(DISTINCT s.doc_slug)" + q_from, args).fetchone()
            # 複数語AND検索で0件だった場合、自動でOR検索（BM25順位）へフォールバックし取りこぼしを防ぐ
            if total == 0 and len(fts_clauses) >= 2 and where and where[0] == "section_fts MATCH ?":
                args_or = list(args)
                args_or[0] = " OR ".join(fts_clauses)
                t_or, d_or = con.execute("SELECT count(*), count(DISTINCT s.doc_slug)" + q_from, args_or).fetchone()
                if t_or > 0:
                    args = args_or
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
            return {"found": False, "error": "fsa_gl_db_unavailable"}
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
                }

            pg = (
                f"p{r['page_from']}-{r['page_to']}"
                if r["page_to"] and r["page_to"] != r["page_from"]
                else f"p{r['page_from']}"
            )
            pdf_url = r["pdf_url"] or ""
            source_url = (
                f"{pdf_url}#page={r['page_from']}"
                if pdf_url and r["page_from"] and pdf_url.lower().endswith(".pdf")
                else (pdf_url or None)
            )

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
                child_lines = [f"- {c['section_raw']} {c['heading']} [{c['uri']}]" for c in children]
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
                "page_url": r["index_url"],
                "source_url": source_url,
                "body_raw": r["body_raw"],
                "children": children,
                "statute_refs": statutes,
                "full_text": full_text,
            }
