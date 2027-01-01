"""Read-only adapter for hanrei_DB (schema.sql v0.1 compatible)."""

from __future__ import annotations

import pathlib
import sqlite3
from contextlib import AbstractContextManager
from typing import Any

from .query_utils import (
    normalize_article_filter,
    normalize_keywords,
    open_ro_sqlite,
    safe_external_url,
    sanitize_text_input,
    squash,
)

DIVISION_LABELS: dict[str, str] = {
    "civil": "民事",
    "criminal": "刑事",
    "admin": "行政",
    "other": "その他",
}


class HanreiAdapter:
    def __init__(self, db_path: pathlib.Path) -> None:
        self.db_path = db_path
        self._has_v03_cols: bool | None = None

    @property
    def available(self) -> bool:
        return self.db_path.exists() and self.db_path.stat().st_size > 0

    def _connect(self) -> AbstractContextManager[sqlite3.Connection]:
        return open_ro_sqlite(self.db_path)

    def _check_v03(self, con: sqlite3.Connection) -> bool:
        if self._has_v03_cols is None:
            cols = {r[1] for r in con.execute("PRAGMA table_info(decision)")}
            self._has_v03_cols = "division" in cols
        return self._has_v03_cols

    def coverage(self) -> dict[str, Any]:
        if not self.available:
            return {
                "available": False,
                "path": str(self.db_path),
                "note": "hanrei.sqlite 未配置（EdgeXpertまたはローカルE:ミラー後に自動有効化）",
            }
        with self._connect() as con:
            info = dict(con.execute("SELECT key, value FROM build_info").fetchall())
            cov = [dict(r) for r in con.execute("SELECT * FROM coverage").fetchall()]
            totals = con.execute(
                "SELECT count(*) AS total, min(NULLIF(decided_on,'')) AS oldest, max(NULLIF(decided_on,'')) AS newest FROM decision"
            ).fetchone()
            return {
                "available": True,
                "build_info": info,
                "total": totals["total"] if totals else 0,
                "oldest": totals["oldest"] if totals else None,
                "newest": totals["newest"] if totals else None,
                "collections": cov,
            }

    def search(
        self,
        keywords: list[str] | None = None,
        court: str | None = None,
        collection: str | None = None,
        division: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 10,
        offset: int = 0,
        sort: str = "relevance",
    ) -> dict[str, Any]:
        if not self.available:
            return {
                "available": False,
                "total": 0,
                "items": [],
                "coverage_note": "hanrei.sqlite 未配置",
            }

        kw_clauses: list[str] = []
        kw_args: list[Any] = []
        filter_where: list[str] = []
        filter_args: list[Any] = []
        clean_words = [squash(w) for w in normalize_keywords(keywords) if squash(w)]

        for w in sorted(clean_words, key=len, reverse=True):
            if len(w) >= 3:
                kw_clauses.append(
                    "d.hanrei_id IN (SELECT hanrei_id FROM paragraph WHERE rowid IN (SELECT rowid FROM paragraph_fts WHERE paragraph_fts MATCH ?))"
                )
                kw_args.append('"' + w.replace('"', '""') + '"')
            else:
                kw_clauses.append(
                    "EXISTS (SELECT 1 FROM paragraph p WHERE p.hanrei_id = d.hanrei_id AND instr(p.text_norm, ?))"
                )
                kw_args.append(w)

        if court:
            clean_court = sanitize_text_input(court)
            filter_where.append('(c.level = ? OR instr(replace(c.name, " ", ""), ?))')
            filter_args.extend([clean_court, squash(clean_court)])
        if collection:
            filter_where.append(
                "d.hanrei_id IN (SELECT hanrei_id FROM collection WHERE name = ?)"
            )
            filter_args.append(sanitize_text_input(collection))
        if law_id:
            clean_lid = sanitize_text_input(law_id)
            art_jp = normalize_article_filter(article)
            if art_jp:
                filter_where.append(
                    "d.hanrei_id IN (SELECT hanrei_id FROM statute_ref WHERE law_id = ? AND (article = ? OR article LIKE ?))"
                )
                filter_args.extend([clean_lid, art_jp, f"{art_jp}の%"])
            else:
                filter_where.append(
                    "d.hanrei_id IN (SELECT hanrei_id FROM statute_ref WHERE law_id = ?)"
                )
                filter_args.append(clean_lid)
        if date_from:
            filter_where.append("d.decided_on >= ?")
            filter_args.append(sanitize_text_input(date_from))
        if date_to:
            filter_where.append("d.decided_on <= ?")
            filter_args.append(sanitize_text_input(date_to))

        order_sql = (
            "d.decided_on ASC"
            if sort == "oldest"
            else (
                "d.decided_on DESC"
                if sort == "newest"
                else '(c.level = "最高裁") DESC, d.decided_on DESC'
            )
        )
        match_mode = "and"
        with self._connect() as con:
            has_v03 = self._check_v03(con)
            if division and has_v03:
                div_map = {
                    "民事": "civil",
                    "刑事": "criminal",
                    "行政": "admin",
                    "その他": "other",
                }
                div_val = div_map.get(division, sanitize_text_input(division))
                filter_where.append("d.division = ?")
                filter_args.append(div_val)

            where = list(kw_clauses) + filter_where
            args: list[Any] = list(kw_args) + filter_args
            q_from = " FROM decision d JOIN court c USING (court_id) WHERE " + (
                " AND ".join(where) or "1"
            )

            sel_extra = ", d.division, d.case_type" if has_v03 else ""
            total = con.execute("SELECT count(*)" + q_from, args).fetchone()[0]
            if total == 0 and len(kw_clauses) >= 2:
                where_or = ["(" + " OR ".join(kw_clauses) + ")"] + filter_where
                args_or = list(kw_args) + filter_args
                q_from_or = (
                    " FROM decision d JOIN court c USING (court_id) WHERE "
                    + " AND ".join(where_or)
                )
                t_or = con.execute("SELECT count(*)" + q_from_or, args_or).fetchone()[0]
                if t_or > 0:
                    q_from = q_from_or
                    args = args_or
                    total = t_or
                    match_mode = "or_fallback"
            rows = con.execute(
                "SELECT d.hanrei_id, d.short_name, c.name AS court_name, c.level, d.decided_on, d.title, d.result, d.text_method"
                + sel_extra
                + q_from
                + f" ORDER BY {order_sql} LIMIT ? OFFSET ?",
                args + [limit, offset],
            ).fetchall()

            items: list[dict[str, Any]] = []
            for r in rows:
                hid = r["hanrei_id"]
                hn = con.execute(
                    "SELECT text FROM headnote WHERE hanrei_id = ? AND type = '判示事項'",
                    (hid,),
                ).fetchone()
                best_para = None
                for w in clean_words:
                    p = con.execute(
                        'SELECT seq, section, page_from, text FROM paragraph WHERE hanrei_id = ? AND instr(text_norm, ?) ORDER BY (section LIKE "理由%") DESC, seq LIMIT 1',
                        (hid, w),
                    ).fetchone()
                    if p:
                        best_para = p
                        break
                if best_para is None:
                    best_para = con.execute(
                        'SELECT seq, section, page_from, text FROM paragraph WHERE hanrei_id = ? ORDER BY (section LIKE "理由%") DESC, seq LIMIT 1',
                        (hid,),
                    ).fetchone()

                best_uri = (
                    f"hanrei:{hid}#{best_para['seq']}" if best_para else f"hanrei:{hid}"
                )
                snippet = (hn["text"][:180] if hn else "") or (
                    best_para["text"][:180] if best_para else ""
                )
                div_code = r["division"] if has_v03 else None
                items.append(
                    {
                        "uri": best_uri,
                        "doc_uri": f"hanrei:{hid}",
                        "hanrei_id": hid,
                        "source_type": "hanrei",
                        "title": f"{r['short_name']} {r['title'] or ''}".strip(),
                        "court_level": r["level"],
                        "division": DIVISION_LABELS.get(div_code, div_code)
                        if div_code
                        else None,
                        "case_type": r["case_type"] if has_v03 else None,
                        "date": r["decided_on"],
                        "result": r["result"],
                        "page_ref": f"p{best_para['page_from']}"
                        if best_para and best_para["page_from"]
                        else None,
                        "snippet": snippet,
                    }
                )

            related_laws: list[dict[str, Any]] = []
            matched_ids = [it["hanrei_id"] for it in items[:15]]
            if matched_ids:
                try:
                    ph = ",".join("?" for _ in matched_ids)
                    rl_rows = con.execute(
                        f"SELECT law_id, law_title, article, count(*) AS cnt FROM statute_ref "
                        f"WHERE hanrei_id IN ({ph}) AND law_id IS NOT NULL "
                        f"GROUP BY law_id, article ORDER BY cnt DESC LIMIT 4",
                        matched_ids,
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

            info = dict(con.execute("SELECT key, value FROM build_info").fetchall())
            cov_note = f"hanrei_DB 収録 {info.get('入れた件数', total)}件（更新: {info.get('作成', '?')}）"
            return {
                "available": True,
                "total": total,
                "offset": offset,
                "limit": limit,
                "has_more": (offset + len(items)) < total,
                "match_mode": match_mode,
                "items": items,
                "related_laws": related_laws,
                "coverage_note": cov_note,
            }

    def _get_doc_meta(
        self, con: sqlite3.Connection, hanrei_id: str, page_from: int | None = None
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        try:
            sf = con.execute(
                "SELECT url, kind FROM source_file WHERE hanrei_id = ? "
                "ORDER BY CASE WHEN url LIKE '%.pdf' THEN 0 ELSE 1 END LIMIT 1",
                (hanrei_id,),
            ).fetchone()
            if sf and sf["url"]:
                url = safe_external_url(sf["url"])
                if url:
                    if page_from and url.lower().endswith(".pdf"):
                        url = f"{url}#page={page_from}"
                    meta["source_url"] = url
        except sqlite3.OperationalError:
            pass
        try:
            cns = [
                r["norm"]
                for r in con.execute(
                    "SELECT norm FROM case_number WHERE hanrei_id = ? ORDER BY seq",
                    (hanrei_id,),
                )
            ]
            if cns:
                meta["case_numbers"] = cns
        except sqlite3.OperationalError:
            pass
        try:
            srs = [
                {
                    "law_id": sr["law_id"],
                    "law_title": sr["law_title"],
                    "article": sr["article"],
                }
                for sr in con.execute(
                    "SELECT law_id, law_title, article FROM statute_ref WHERE hanrei_id = ? AND law_id IS NOT NULL LIMIT 15",
                    (hanrei_id,),
                ).fetchall()
            ]
            if srs:
                meta["statute_refs"] = srs
        except sqlite3.OperationalError:
            pass
        return meta

    def get_text(
        self, hanrei_id: str, para_seq: int | None = None, window: int = 1
    ) -> dict[str, Any]:
        if not self.available:
            return {
                "found": False,
                "error": "hanrei_db_unavailable",
                "error_kind": "db_unavailable",
            }
        with self._connect() as con:
            has_v03 = self._check_v03(con)
            sel_extra = ", d.division, d.case_type" if has_v03 else ""
            d = con.execute(
                "SELECT d.hanrei_id, d.short_name, d.decided_on, d.title, d.result, c.name AS court_name, c.level"
                + sel_extra
                + " FROM decision d JOIN court c USING(court_id) WHERE d.hanrei_id = ?",
                (hanrei_id,),
            ).fetchone()
            if not d:
                return {
                    "found": False,
                    "error": f"hanrei_id_{hanrei_id}_not_found",
                    "error_kind": "not_found",
                }

            div_label = (
                DIVISION_LABELS.get(d["division"], d["division"]) if has_v03 else None
            )
            base_meta = {
                "court_name": d["court_name"],
                "court_level": d["level"],
                "result": d["result"],
                "division": div_label,
                "case_type": d["case_type"] if has_v03 else None,
            }

            if para_seq is None:
                hns = [
                    f"【{r['type']}】\n{r['text']}"
                    for r in con.execute(
                        "SELECT type, text FROM headnote WHERE hanrei_id = ?",
                        (hanrei_id,),
                    )
                ]
                paras = con.execute(
                    "SELECT seq, section, page_from, text FROM paragraph WHERE hanrei_id = ? ORDER BY seq LIMIT 15",
                    (hanrei_id,),
                ).fetchall()
                body = "\n\n".join(
                    hns
                    + [
                        f"[¶{p['seq']} {p['section']} p{p['page_from']}]\n{p['text']}"
                        for p in paras
                    ]
                )
                return {
                    "found": True,
                    "uri": f"hanrei:{hanrei_id}",
                    "source_type": "hanrei",
                    "title": f"{d['short_name']} {d['title'] or ''}".strip(),
                    "as_of": d["decided_on"],
                    "page_ref": "p1",
                    **base_meta,
                    **self._get_doc_meta(con, hanrei_id, 1),
                    "full_text": body,
                }

            target = con.execute(
                "SELECT seq, section, opinion_by, heading, page_from, page_to, text FROM paragraph WHERE hanrei_id = ? AND seq = ?",
                (hanrei_id, para_seq),
            ).fetchone()
            if not target:
                mx = con.execute(
                    "SELECT max(seq) FROM paragraph WHERE hanrei_id = ?", (hanrei_id,)
                ).fetchone()[0]
                return {
                    "found": False,
                    "error": f"paragraph_{para_seq}_not_found (max_seq={mx})",
                }

            ctx = con.execute(
                "SELECT seq, section, page_from, text FROM paragraph WHERE hanrei_id = ? AND seq BETWEEN ? AND ? ORDER BY seq",
                (hanrei_id, max(1, para_seq - window), para_seq + window),
            ).fetchall()
            full_text = "\n\n".join(
                f"[¶{p['seq']} {p['section']} p{p['page_from']}]\n{p['text']}"
                for p in ctx
            )
            p_ref = f"p{target['page_from']}" + (
                f"-{target['page_to']}"
                if target["page_to"] and target["page_to"] != target["page_from"]
                else ""
            )
            return {
                "found": True,
                "uri": f"hanrei:{hanrei_id}#{para_seq}",
                "source_type": "hanrei",
                "title": f"{d['short_name']} {d['title'] or ''}".strip(),
                "as_of": d["decided_on"],
                "page_ref": p_ref,
                **base_meta,
                **self._get_doc_meta(con, hanrei_id, target["page_from"]),
                "target_text": target["text"],
                "full_text": full_text,
            }

    def get_citations(self, hanrei_id: str, max_items: int = 20) -> dict[str, Any]:
        """先例（cites）・後続判例（cited_by: 最高裁優先）・原審リンク（lower_decision）を返す。"""
        if not self.available:
            return {"found": False, "error": "hanrei_db_unavailable"}
        with self._connect() as con:
            cites = [
                dict(r)
                for r in con.execute(
                    "SELECT c.para_id, c.raw, c.court, c.decided_on, c.case_no, c.cited_id, c.treatment "
                    "FROM citation c JOIN paragraph p USING(para_id) WHERE p.hanrei_id = ? LIMIT ?",
                    (hanrei_id, max_items),
                )
            ]
            cited_by = [
                dict(r)
                for r in con.execute(
                    "SELECT d.hanrei_id, d.short_name, d.decided_on, d.title, ct.level, c.para_id, c.treatment "
                    "FROM citation c JOIN paragraph p USING(para_id) JOIN decision d USING(hanrei_id) JOIN court ct USING(court_id) "
                    "WHERE c.cited_id = ? ORDER BY (ct.level = '最高裁') DESC, d.decided_on DESC LIMIT ?",
                    (hanrei_id, max_items),
                )
            ]
            lower = con.execute(
                "SELECT * FROM lower_decision WHERE hanrei_id = ?", (hanrei_id,)
            ).fetchone()
            upper = [
                dict(r)
                for r in con.execute(
                    "SELECT d.hanrei_id, d.short_name, d.decided_on, d.result FROM lower_decision l JOIN decision d USING(hanrei_id) WHERE l.lower_id = ?",
                    (hanrei_id,),
                )
            ]
            return {
                "found": True,
                "hanrei_id": hanrei_id,
                "cites": cites,
                "cited_by": cited_by,
                "lower_decision": dict(lower) if lower else None,
                "upper_decisions": upper,
            }
