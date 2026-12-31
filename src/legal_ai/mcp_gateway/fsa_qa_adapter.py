"""Read-only adapter for fsa_qa_DB (FSA Official Q&A / FAQ Series DB)."""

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


class FsaQaAdapter:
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
                "note": "fsa_qa.sqlite 未配置",
            }
        with self._connect() as con:
            meta = {}
            try:
                meta = dict(con.execute("SELECT key, value FROM build_meta").fetchall())
            except sqlite3.OperationalError:
                pass
            totals = con.execute(
                "SELECT count(*) AS docs, coalesce(sum(qa_count), 0) AS qa_total, "
                "max(revision_date) AS newest FROM qa_doc"
            ).fetchone()
            return {
                "available": True,
                "build_meta": meta,
                "docs": totals["docs"],
                "qa_total": totals["qa_total"],
                "newest": totals["newest"],
            }

    def list_docs(self) -> list[dict[str, Any]]:
        if not self.available:
            return []
        with self._connect() as con:
            rows = con.execute(
                "SELECT doc_slug, sector, title, short_title, format, revision_date, qa_count "
                "FROM qa_doc ORDER BY doc_slug"
            ).fetchall()
            return [dict(r) for r in rows]

    def search(
        self,
        keywords: list[str] | None = None,
        doc_slug: str | None = None,
        sector: str | None = None,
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
                "coverage_note": "fsa_qa.sqlite 未配置",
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
                cols = [
                    "q.question_norm",
                    "q.answer_norm",
                    "coalesce(q.section_heading,'')",
                    "coalesce(q.target_ref,'')",
                ]
                where.append("(" + " OR ".join(f"instr({c}, ?)" for _ in ex_norm for c in cols) + ")")
                args.extend(x for x in ex_norm for _ in cols)

        frm = "qa_item q JOIN qa_doc d USING (doc_slug)"
        date_order = (
            "coalesce(d.revision_date, '0000-00-00') ASC, q.doc_slug, q.seq"
            if sort == "oldest"
            else "coalesce(d.revision_date, '0000-00-00') DESC, q.doc_slug, q.seq"
        )
        order = date_order
        if fts_clauses:
            frm = "qa_fts JOIN qa_item q ON q.rid = qa_fts.rowid JOIN qa_doc d USING (doc_slug)"
            where.insert(0, "qa_fts MATCH ?")
            args.insert(0, " AND ".join(fts_clauses))
            if sort == "relevance":
                order = "bm25(qa_fts, 2.0, 2.0, 3.0, 1.0), " + date_order

        if doc_slug:
            where.append("q.doc_slug = ?")
            args.append(doc_slug)
        if sector:
            where.append("d.sector LIKE ?")
            args.append(f"%{sector}%")
        if law_id:
            if article:
                art_jp = article.replace("_", "の").replace("-", "の")
                where.append(
                    "q.qa_uid IN (SELECT qa_uid FROM statute_ref WHERE law_id = ? AND (article = ? OR article LIKE ?))"
                )
                args.extend([law_id, art_jp, f"{art_jp}%"])
            else:
                where.append("q.qa_uid IN (SELECT qa_uid FROM statute_ref WHERE law_id = ?)")
                args.append(law_id)

        q_from = f" FROM {frm} WHERE " + (" AND ".join(where) or "1")
        match_mode = "and"
        with self._connect() as con:
            total, doc_hits = con.execute("SELECT count(*), count(DISTINCT q.doc_slug)" + q_from, args).fetchone()
            if total == 0 and len(fts_clauses) >= 2 and where and where[0] == "qa_fts MATCH ?":
                args_or = list(args)
                args_or[0] = " OR ".join(fts_clauses)
                t_or, d_or = con.execute("SELECT count(*), count(DISTINCT q.doc_slug)" + q_from, args_or).fetchone()
                if t_or > 0:
                    args = args_or
                    total, doc_hits = t_or, d_or
                    match_mode = "or_fallback"
            rows = con.execute(
                "SELECT q.qa_uid, q.doc_slug, q.orig_no, q.section_heading, q.target_ref, "
                "q.question_text, q.answer_text, q.page_from, q.page_to, "
                "d.title AS doc_title, d.short_title, d.sector, d.revision_date, d.format "
                + q_from
                + f" ORDER BY {order} LIMIT ? OFFSET ?",
                args + [limit, offset],
            ).fetchall()

            items: list[dict[str, Any]] = []
            for r in rows:
                pg = (
                    f"row {r['page_from']}"
                    if r["format"] == "xlsx"
                    else (
                        f"p{r['page_from']}-{r['page_to']}"
                        if r["page_to"] and r["page_to"] != r["page_from"]
                        else f"p{r['page_from']}"
                    )
                )
                q_clip = _norm_ws(r["question_text"])[:240]
                a_clip = _norm_ws(r["answer_text"])[:280]
                items.append(
                    {
                        "uri": f"fsa_qa:{r['qa_uid']}",
                        "qa_uid": r["qa_uid"],
                        "doc_slug": r["doc_slug"],
                        "source_type": "fsa_qa",
                        "title": f"{r['short_title']} {r['orig_no']}".strip(),
                        "doc_title": r["doc_title"],
                        "short_title": r["short_title"],
                        "orig_no": r["orig_no"],
                        "section_heading": r["section_heading"] or None,
                        "target_ref": r["target_ref"] or None,
                        "sector": r["sector"],
                        "date": r["revision_date"],
                        "page_ref": pg,
                        "question_snippet": q_clip,
                        "answer_snippet": a_clip,
                        "snippet": a_clip[:180],
                    }
                )

            related_laws: list[dict[str, Any]] = []
            matched_uids = [it["qa_uid"] for it in items[:20]]
            if matched_uids:
                try:
                    ph = ",".join("?" for _ in matched_uids)
                    rl_rows = con.execute(
                        f"SELECT law_id, law_title, article, count(*) AS cnt "
                        f"FROM statute_ref WHERE qa_uid IN ({ph}) AND law_id IS NOT NULL "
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
            cov_note = (
                f"fsa_qa_DB 収録 {cov.get('docs')}文書 / {cov.get('qa_total')}問 (最新改訂: {cov.get('newest') or '?'})"
            )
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

    def get_text(self, qa_uid: str) -> dict[str, Any]:
        """qa_uid = 'tob_qa#Q001' の完全な原文（質問＋回答＋親節＋公式URL）を返す。"""
        if not self.available:
            return {"found": False, "error": "fsa_qa_db_unavailable"}
        with self._connect() as con:
            r = con.execute(
                "SELECT q.*, d.title AS doc_title, d.short_title, d.sector, "
                "d.index_url, d.source_url, d.format, d.revision_date "
                "FROM qa_item q JOIN qa_doc d USING (doc_slug) WHERE q.qa_uid = ?",
                (qa_uid,),
            ).fetchone()
            if not r:
                return {"found": False, "error": f"qa_uid_{qa_uid}_not_found"}

            pg = (
                f"row {r['page_from']}"
                if r["format"] == "xlsx"
                else (
                    f"p{r['page_from']}-{r['page_to']}"
                    if r["page_to"] and r["page_to"] != r["page_from"]
                    else f"p{r['page_from']}"
                )
            )
            src_url = r["source_url"] or ""
            source_url_with_page = (
                f"{src_url}#page={r['page_from']}"
                if src_url and r["page_from"] and src_url.lower().endswith(".pdf")
                else (src_url or None)
            )

            parts = [f"文書: {r['doc_title']}（改訂日: {r['revision_date'] or '不明'} / {r['orig_no']} / {pg}）"]
            if r["section_heading"]:
                parts.append(f"見出し: {r['section_heading']}")
            if r["target_ref"]:
                parts.append(f"関連条項・対象: {r['target_ref']}")
            parts.append(f"【質問】\n{r['question_text']}")
            parts.append(f"【回答】\n{r['answer_text']}")
            full_text = "\n\n".join(parts)

            return {
                "found": True,
                "uri": f"fsa_qa:{r['qa_uid']}",
                "source_type": "fsa_qa",
                "doc_slug": r["doc_slug"],
                "title": f"{r['doc_title']} {r['orig_no']}".strip(),
                "doc_title": r["doc_title"],
                "short_title": r["short_title"],
                "sector": r["sector"],
                "orig_no": r["orig_no"],
                "section_heading": r["section_heading"],
                "target_ref": r["target_ref"],
                "as_of": r["revision_date"],
                "page_ref": pg,
                "format": r["format"],
                "page_url": r["index_url"],
                "source_url": source_url_with_page,
                "question_text": r["question_text"],
                "answer_text": r["answer_text"],
                "full_text": full_text,
            }
