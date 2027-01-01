"""Read-only adapter for fsa_pc_DB (matches actual fsa_pc_DB schema.sql)."""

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
    squash,
)
from .synonyms import SynonymExpander


class FsaPcAdapter:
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
                "note": "fsa_pc.sqlite 未配置",
            }
        with self._connect() as con:
            info = dict(con.execute("SELECT key, value FROM build_info").fetchall())
            totals = con.execute(
                "SELECT count(*) AS cases, sum(qa_count) AS qa_total, min(published_on) AS oldest, max(published_on) AS newest FROM consultation"
            ).fetchone()
            ocr_wait = con.execute(
                "SELECT coalesce(sum(ocr_waiting), 0) FROM coverage"
            ).fetchone()[0]
            return {
                "available": True,
                "build_info": info,
                "cases": totals["cases"],
                "qa_total": totals["qa_total"],
                "oldest": totals["oldest"],
                "newest": totals["newest"],
                "ocr_waiting_files": ocr_wait,
            }

    def search(
        self,
        keywords: list[str] | None = None,
        law_id: str | None = None,
        article: str | None = None,
        guideline: str | None = None,
        category: str | None = None,
        outcome_tag: str | None = None,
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
                "coverage_note": "fsa_pc.sqlite 未配置",
            }

        kw_fts_clauses: list[str] = []
        kw_instr_clauses: list[str] = []
        kw_instr_args: list[Any] = []
        filter_where: list[str] = []
        filter_args: list[Any] = []
        expanded_log: dict[str, list[str]] = {}

        raw_words = normalize_keywords(keywords)
        cols = [
            "q.comment_norm",
            "q.answer_norm",
            "coalesce(q.target_ref,'')",
            "coalesce(q.section_heading,'')",
        ]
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

        if law_id:
            clean_lid = sanitize_text_input(law_id)
            art_jp = normalize_article_filter(article)
            if art_jp:
                filter_where.append(
                    "q.qa_id IN (SELECT qa_id FROM statute_ref WHERE law_id = ? AND (article = ? OR article LIKE ?))"
                )
                filter_args.extend([clean_lid, art_jp, f"{art_jp}の%"])
            else:
                filter_where.append(
                    "q.qa_id IN (SELECT qa_id FROM statute_ref WHERE law_id = ?)"
                )
                filter_args.append(clean_lid)
        if guideline:
            filter_where.append(
                "q.qa_id IN (SELECT qa_id FROM guideline_ref WHERE guideline_name LIKE ? ESCAPE '\\')"
            )
            filter_args.append(f"%{escape_like(squash(guideline))}%")
        if category:
            filter_where.append("c.category = ?")
            filter_args.append(sanitize_text_input(category))
        if outcome_tag:
            filter_where.append("q.outcome_tag = ?")
            filter_args.append(sanitize_text_input(outcome_tag))
        if date_from:
            filter_where.append("c.published_on >= ?")
            filter_args.append(sanitize_text_input(date_from))
        if date_to:
            filter_where.append("c.published_on <= ?")
            filter_args.append(sanitize_text_input(date_to))

        base_frm = "qa_item q JOIN consultation c USING (fsa_pc_id)"
        date_order = (
            "c.published_on ASC, q.seq"
            if sort == "oldest"
            else "c.published_on DESC, q.seq"
        )
        if kw_fts_clauses:
            frm = "qa_fts JOIN qa_item q ON q.rid = qa_fts.rowid JOIN consultation c USING (fsa_pc_id)"
            where = ["qa_fts MATCH ?"] + kw_instr_clauses + filter_where
            args: list[Any] = (
                [" AND ".join(kw_fts_clauses)] + kw_instr_args + filter_args
            )
            order = (
                "bm25(qa_fts, 3.0, 1.0, 1.5), " + date_order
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
            total, cases = con.execute(
                "SELECT count(*), count(DISTINCT q.fsa_pc_id)" + q_from, args
            ).fetchone()
            total_kw_groups = len(kw_fts_clauses) + len(kw_instr_clauses)
            if total == 0 and total_kw_groups >= 2:
                if kw_fts_clauses and not kw_instr_clauses:
                    args_or = list(args)
                    args_or[0] = " OR ".join(kw_fts_clauses)
                    t_or, c_or = con.execute(
                        "SELECT count(*), count(DISTINCT q.fsa_pc_id)" + q_from, args_or
                    ).fetchone()
                    if t_or > 0:
                        args = args_or
                        total, cases = t_or, c_or
                        match_mode = "or_fallback"
                else:
                    or_parts: list[str] = []
                    or_args: list[Any] = []
                    if kw_fts_clauses:
                        or_parts.append(
                            "q.rid IN (SELECT rowid FROM qa_fts WHERE qa_fts MATCH ?)"
                        )
                        or_args.append(" OR ".join(kw_fts_clauses))
                    if kw_instr_clauses:
                        or_parts.extend(kw_instr_clauses)
                        or_args.extend(kw_instr_args)
                    where_or = ["(" + " OR ".join(or_parts) + ")"] + filter_where
                    args_or = or_args + filter_args
                    q_from_or = f" FROM {base_frm} WHERE " + " AND ".join(where_or)
                    t_or, c_or = con.execute(
                        "SELECT count(*), count(DISTINCT q.fsa_pc_id)" + q_from_or,
                        args_or,
                    ).fetchone()
                    if t_or > 0:
                        q_from = q_from_or
                        args = args_or
                        order = date_order
                        total, cases = t_or, c_or
                        match_mode = "or_fallback"
            rows = con.execute(
                "SELECT q.qa_id, q.fsa_pc_id, q.orig_no, q.section_heading, q.target_ref, "
                "q.comment_text, q.answer_text, q.page_from, q.page_to, q.source_pdf, q.outcome_tag, "
                "c.published_on, c.fiscal_year, c.category, c.title "
                + q_from
                + f" ORDER BY {order} LIMIT ? OFFSET ?",
                args + [limit, offset],
            ).fetchall()

            items: list[dict[str, Any]] = []
            for r in rows:
                pg = None
                if r["page_from"]:
                    pg = f"p{r['page_from']}" + (
                        f"-{r['page_to']}"
                        if r["page_to"] and r["page_to"] != r["page_from"]
                        else ""
                    )
                raw_ref = (r["target_ref"] or "").strip()
                raw_head = (r["section_heading"] or "").strip()
                # 古いHTML案件で本文が section_heading に混入している場合は見出しとして扱わない
                clean_head = raw_ref or (
                    raw_head if len(raw_head) <= 50 and "。" not in raw_head else ""
                )
                clean_head = clean_head[:50]
                comment_clip = re.sub(r"\s+", " ", (r["comment_text"] or "")).strip()[
                    :240
                ]
                ans_clip = re.sub(r"\s+", " ", (r["answer_text"] or "")).strip()[:280]
                suffix = (
                    f" ({clean_head})"
                    if clean_head
                    else (f" (No.{r['orig_no']})" if r["orig_no"] else "")
                )
                items.append(
                    {
                        "uri": f"fsa_pc:{r['qa_id']}",
                        "qa_id": r["qa_id"],
                        "source_type": "fsa_pc",
                        "title": f"{r['published_on']} {r['title']}{suffix}".strip(),
                        "case_title": r["title"],
                        "target_ref": clean_head or None,
                        "orig_no": r["orig_no"],
                        "date": r["published_on"],
                        "category": r["category"],
                        "outcome_tag": r["outcome_tag"],
                        "page_ref": pg,
                        "comment_snippet": comment_clip,
                        "answer_snippet": ans_clip,
                        "snippet": ans_clip[:180],
                    }
                )
            # ヒットしたQ&Aに紐づく頻出法令・条文ヒント（AIが自律的にe-Govを確認するか判断するためのメタ情報）
            related_laws: list[dict[str, Any]] = []
            matched_qids = [it["qa_id"] for it in items[:20]]
            if matched_qids:
                try:
                    ph = ",".join("?" for _ in matched_qids)
                    rl_rows = con.execute(
                        f"SELECT s.law_id, coalesce(l.title, s.law_title) AS law_title, s.article, count(*) AS cnt "
                        f"FROM statute_ref s LEFT JOIN law l USING (law_id) "
                        f"WHERE s.qa_id IN ({ph}) AND s.law_id IS NOT NULL "
                        f"GROUP BY s.law_id, s.article ORDER BY cnt DESC LIMIT 4",
                        matched_qids,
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
            cov_note = f"fsa_pc_DB 収録 {cov.get('cases')}案件 / {cov.get('qa_total')}Q&A ({cov.get('oldest')}〜{cov.get('newest')})"
            return {
                "available": True,
                "total": total,
                "cases": cases,
                "offset": offset,
                "limit": limit,
                "has_more": (offset + len(items)) < total,
                "expanded": expanded_log,
                "match_mode": match_mode,
                "items": items,
                "related_laws": related_laws,
                "coverage_note": cov_note,
            }

    def get_text(self, qa_id: str) -> dict[str, Any]:
        """qa_id = 'P0000001#Q001' の完全な原文（該当箇所＋コメント概要＋金融庁の考え方）を返す。"""
        if not self.available:
            return {
                "found": False,
                "error": "fsa_pc_db_unavailable",
                "error_kind": "db_unavailable",
            }
        with self._connect() as con:
            r = con.execute(
                "SELECT q.*, c.published_on, c.fiscal_year, c.category, c.title, c.effective_on, c.page_url "
                "FROM qa_item q JOIN consultation c USING (fsa_pc_id) WHERE q.qa_id = ?",
                (qa_id,),
            ).fetchone()
            if not r:
                # 案件単位IDのヒントを返す
                cons_id = qa_id.split("#", 1)[0]
                cnt = con.execute(
                    "SELECT count(*) FROM qa_item WHERE fsa_pc_id = ?", (cons_id,)
                ).fetchone()[0]
                return {
                    "found": False,
                    "error": f"qa_id_{qa_id}_not_found (case_qa_count={cnt})",
                    "error_kind": "not_found",
                }

            pg = None
            if r["page_from"]:
                pg = f"p{r['page_from']}" + (
                    f"-{r['page_to']}"
                    if r["page_to"] and r["page_to"] != r["page_from"]
                    else ""
                )

            # 原本PDF/HTMLの公式URLを source_file テーブルから解決（存在しない軽量DBでは安全にスキップ）
            source_url: str | None = None
            source_label: str | None = None
            src_name = (r["source_pdf"] or "").strip()
            if src_name:
                try:
                    sf = con.execute(
                        "SELECT url, label FROM source_file "
                        "WHERE fsa_pc_id = ? AND (path LIKE ? OR url LIKE ?) "
                        "ORDER BY CASE WHEN url LIKE '%.pdf' THEN 0 ELSE 1 END LIMIT 1",
                        (r["fsa_pc_id"], f"%{src_name}", f"%{src_name}"),
                    ).fetchone()
                    if sf and sf["url"]:
                        source_url = safe_external_url(sf["url"])
                        source_label = sf["label"] or src_name
                except sqlite3.OperationalError:
                    pass
            if source_url and r["page_from"] and source_url.lower().endswith(".pdf"):
                source_url_with_page = f"{source_url}#page={r['page_from']}"
            else:
                source_url_with_page = source_url
            page_url = safe_external_url(r["page_url"])

            statutes: list[dict[str, Any]] = []
            try:
                statutes = [
                    {
                        "law_id": sr["law_id"],
                        "law_title": sr["law_title"],
                        "article": sr["article"],
                    }
                    for sr in con.execute(
                        "SELECT law_id, law_title, article FROM statute_ref WHERE qa_id = ? AND law_id IS NOT NULL LIMIT 15",
                        (qa_id,),
                    ).fetchall()
                ]
            except sqlite3.OperationalError:
                pass

            parts = [
                f"案件: {r['title']}（公表日: {r['published_on']} / 区分: {r['outcome_tag']}）",
            ]
            if r["section_heading"]:
                parts.append(f"見出し: {r['section_heading']}")
            if r["target_ref"]:
                parts.append(f"該当箇所: {r['target_ref']}")
            if r["orig_no"]:
                parts.append(
                    f"原本項番: {r['orig_no']}（{r['source_pdf']} {pg or ''}）"
                )
            parts.append(f"【コメントの概要】\n{r['comment_text']}")
            parts.append(f"【金融庁の考え方】\n{r['answer_text']}")
            full_text = "\n\n".join(parts)
            return {
                "found": True,
                "uri": f"fsa_pc:{r['qa_id']}",
                "source_type": "fsa_pc",
                "title": f"{r['title']} ({r['target_ref'] or r['qa_id']})",
                "as_of": r["published_on"],
                "page_ref": pg,
                "orig_no": r["orig_no"],
                "target_ref": r["target_ref"],
                "section_heading": r["section_heading"],
                "outcome_tag": r["outcome_tag"],
                "page_url": page_url,
                "source_url": source_url_with_page,
                "source_label": source_label or src_name or None,
                "statute_refs": statutes,
                "comment_text": r["comment_text"],
                "answer_text": r["answer_text"],
                "full_text": full_text,
            }
