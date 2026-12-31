"""Build lightweight synthetic sample SQLite DBs so anyone can test local-legal-ai offline in <1s."""

from __future__ import annotations

import datetime as dt
import json
import pathlib
import sqlite3


def build_sample_data(out_dir: pathlib.Path) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample e-Gov law master JSON
    laws_master = {
        "laws": [
            {
                "law_id": "356AC0000000059",
                "law_num": "昭和五十六年法律第五十九号",
                "title": "銀行法",
                "abbrev": "銀行法",
            },
            {
                "law_id": "323AC0000000025",
                "law_num": "昭和二十三年法律第二十五号",
                "title": "金融商品取引法",
                "abbrev": "金商法,証取法",
            },
            {"law_id": "129AC0000000089", "law_num": "明治二十九年法律第八十九号", "title": "民法", "abbrev": "民法"},
        ]
    }
    (out_dir / "laws_sample.json").write_text(json.dumps(laws_master, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Sample e-Gov API v2 local cache SQLite
    egov_db = out_dir / "egov_cache.sqlite"
    if egov_db.exists():
        egov_db.unlink()
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    with sqlite3.connect(egov_db) as con:
        con.executescript(
            """
            CREATE TABLE law_revisions_cache (law_id TEXT PRIMARY KEY, fetched_at TEXT NOT NULL, payload_json TEXT NOT NULL);
            CREATE TABLE law_data_cache (law_revision_id TEXT PRIMARY KEY, law_id TEXT NOT NULL, as_of TEXT, fetched_at TEXT NOT NULL, articles_json TEXT NOT NULL, parser_version TEXT);
            """
        )
        revs_bank = {
            "revisions": [
                {
                    "law_revision_id": "356AC0000000059_20260401_SAMPLE",
                    "law_title": "銀行法",
                    "amendment_enforcement_date": "2026-04-01",
                    "current_revision_status": "CurrentEnforced",
                }
            ]
        }
        arts_bank = {
            "12_2": {
                "num": "12_2",
                "caption": "（業務の適切性確保）",
                "title": "第十二条の二",
                "paragraphs": {
                    "1": "銀行は、内閣府令で定めるところにより、業務を第三者に委託する場合における当該業務の的確な遂行を確保するための措置を講じなければならない。"
                },
                "full_text": "（業務の適切性確保）\n第十二条の二\n銀行は、内閣府令で定めるところにより、業務を第三者に委託する場合における当該業務の的確な遂行を確保するための措置を講じなければならない。",
            }
        }
        con.execute(
            "INSERT INTO law_revisions_cache VALUES (?, ?, ?)",
            ("356AC0000000059", now_iso, json.dumps(revs_bank, ensure_ascii=False)),
        )
        con.execute(
            "INSERT INTO law_data_cache VALUES (?, ?, ?, ?, ?, ?)",
            (
                "356AC0000000059_20260401_SAMPLE",
                "356AC0000000059",
                "2026-04-01",
                now_iso,
                json.dumps(arts_bank, ensure_ascii=False),
                "v2_main_provision",
            ),
        )

    # 3. Sample fsa_pc.sqlite (matches fsa-pubcom-db schema)
    fsa_db = out_dir / "fsa_pc.sqlite"
    if fsa_db.exists():
        fsa_db.unlink()
    with sqlite3.connect(fsa_db) as con:
        con.executescript(
            """
            CREATE TABLE consultation (fsa_pc_id TEXT PRIMARY KEY, fiscal_year TEXT, fiscal_start INTEGER, category TEXT, kind TEXT, published_on TEXT, title TEXT, effective_on TEXT, qa_count INTEGER, page_url TEXT, md_path TEXT);
            CREATE TABLE qa_item (rid INTEGER PRIMARY KEY, qa_id TEXT UNIQUE, fsa_pc_id TEXT, seq INTEGER, source_pdf TEXT, orig_no TEXT, section_heading TEXT, target_ref TEXT, comment_text TEXT, comment_norm TEXT, answer_text TEXT, answer_norm TEXT, page_from INTEGER, page_to INTEGER, outcome_tag TEXT);
            CREATE VIEW qa_fts_src AS SELECT rid, coalesce(target_ref,'') AS target_ref, comment_norm, answer_norm FROM qa_item;
            CREATE VIRTUAL TABLE qa_fts USING fts5(target_ref, comment_norm, answer_norm, content='qa_fts_src', content_rowid='rid', tokenize='trigram');
            CREATE TABLE statute_ref (ref_id INTEGER PRIMARY KEY, fsa_pc_id TEXT, qa_id TEXT, law_id TEXT, article TEXT);
            CREATE TABLE guideline_ref (gref_id INTEGER PRIMARY KEY, fsa_pc_id TEXT, qa_id TEXT, guideline_name TEXT, section_no TEXT);
            CREATE TABLE coverage (fiscal_year TEXT PRIMARY KEY, ocr_waiting INTEGER);
            CREATE TABLE build_info (key TEXT PRIMARY KEY, value TEXT);
            """
        )
        con.execute(
            "INSERT INTO consultation VALUES ('P0000001','r8',2026,'ginkou','結果','2026-06-20','【サンプル】主要行等向け総合的な監督指針の一部改正パブコメ','2026-07-01',2,'https://example.invalid/fsa/1','03_MD/r8/sample.md')"
        )
        con.execute(
            "INSERT INTO qa_item VALUES (1,'P0000001#Q001','P0000001',1,'01.pdf','1','外部委託管理','銀行法第12条の2・外部委託関係',"
            "'クラウド外部委託において再委託先への実地監査をSOC2報告書で代替できるか。','クラウド外部委託において再委託先への実地監査をSOC2報告書で代替できるか。',"
            "'リスクの程度に応じ、第三者による外部監査報告書（SOC2等）を活用し実効的なモニタリングを行うことも考えられます。','リスクの程度に応じ、第三者による外部監査報告書（SOC2等）を活用し実効的なモニタリングを行うことも考えられます。',3,3,'解釈明確化')"
        )
        con.execute(
            "INSERT INTO qa_item VALUES (2,'P0000001#Q002','P0000001',2,'01.pdf','2','特定投資家','金商法第34条の2関係',"
            "'特定投資家から一般投資家への移行手続の書面交付要件を確認したい。','特定投資家から一般投資家への移行手続の書面交付要件を確認したい。',"
            "'法令の定める事項を明記した書面（電磁的方法を含む）により承諾を得る必要があります。','法令の定める事項を明記した書面（電磁的方法を含む）により承諾を得る必要があります。',5,5,'解釈明確化')"
        )
        con.execute("INSERT INTO statute_ref VALUES (1,'P0000001','P0000001#Q001','356AC0000000059','12の2')")
        con.execute("INSERT INTO statute_ref VALUES (2,'P0000001','P0000001#Q002','323AC0000000025','34の2')")
        con.execute(
            "INSERT INTO guideline_ref VALUES (1,'P0000001','P0000001#Q001','主要行等向け総合的な監督指針','III-3-3-4')"
        )
        con.execute("INSERT INTO coverage VALUES ('r8', 0)")
        con.execute("INSERT INTO build_info VALUES ('作成', '2026-12-30'), ('種別', 'synthetic_sample')")
        con.execute("INSERT INTO qa_fts(qa_fts) VALUES ('rebuild')")

    # 4. Sample hanrei.sqlite (matches hanrei_DB schema)
    hanrei_db = out_dir / "hanrei.sqlite"
    if hanrei_db.exists():
        hanrei_db.unlink()
    with sqlite3.connect(hanrei_db) as con:
        con.executescript(
            """
            CREATE TABLE court (court_id INTEGER PRIMARY KEY, name TEXT, level TEXT);
            CREATE TABLE decision (hanrei_id TEXT PRIMARY KEY, court_id INTEGER, decided_on TEXT, kind TEXT, result TEXT, title TEXT, short_name TEXT, headnote_state TEXT, unanimous INTEGER, md_path TEXT, text_method TEXT, human_check TEXT);
            CREATE TABLE collection (hanrei_id TEXT, name TEXT);
            CREATE TABLE headnote (hanrei_id TEXT, type TEXT, text TEXT, state TEXT);
            CREATE TABLE paragraph (para_id TEXT PRIMARY KEY, hanrei_id TEXT, seq INTEGER, section TEXT, opinion_by TEXT, heading TEXT, page_from INTEGER, page_to INTEGER, text TEXT, text_norm TEXT);
            CREATE VIRTUAL TABLE paragraph_fts USING fts5(text_norm, content='paragraph', content_rowid='rowid', tokenize='trigram');
            CREATE TABLE citation (cite_id INTEGER PRIMARY KEY, para_id TEXT, raw TEXT, court TEXT, decided_on TEXT, case_no TEXT, reporter TEXT, cited_id TEXT, treatment TEXT, state TEXT);
            CREATE TABLE lower_decision (hanrei_id TEXT PRIMARY KEY, court TEXT, case_no TEXT, decided_on TEXT, result TEXT, lower_id TEXT);
            CREATE TABLE statute_ref (ref_id INTEGER PRIMARY KEY, hanrei_id TEXT, para_id TEXT, source TEXT, law_id TEXT, law_title TEXT, article TEXT);
            CREATE TABLE coverage (collection TEXT PRIMARY KEY, held INTEGER);
            CREATE TABLE build_info (key TEXT PRIMARY KEY, value TEXT);
            """
        )
        con.execute("INSERT INTO court VALUES (1, '最高裁判所第一小法廷', '最高裁')")
        con.execute(
            "INSERT INTO decision VALUES ('H0000001',1,'2025-07-14','判決','棄却','【サンプル】損害賠償請求事件','最一小判令和7年7月14日','確定',1,'03_MD/sample1.md','文字データ','未')"
        )
        con.execute(
            "INSERT INTO decision VALUES ('H0000002',1,'2026-05-10','判決','破棄差戻','【サンプル】業務委託契約責任事件','最一小判令和8年5月10日','確定',1,'03_MD/sample2.md','文字データ','未')"
        )
        con.execute("INSERT INTO collection VALUES ('H0000001','最高裁'), ('H0000002','最高裁')")
        con.execute(
            "INSERT INTO headnote VALUES ('H0000001','判示事項','金融商品の勧誘における適合性原則及び説明義務違反の判断基準を示した架空サンプル事例','確定')"
        )
        con.execute(
            "INSERT INTO headnote VALUES ('H0000002','判示事項','外部委託先に対する金融機関の監督注意義務の射程を示した架空サンプル事例','確定')"
        )
        con.execute(
            "INSERT INTO paragraph VALUES ('H0000001#1','H0000001',1,'理由',NULL,NULL,2,2,'顧客の知識、経験及び財産の状況に照らし、適合性の原則から著しく逸脱した勧誘は不法行為法上違法となる。','顧客の知識、経験及び財産の状況に照らし、適合性の原則から著しく逸脱した勧誘は不法行為法上違法となる。')"
        )
        con.execute(
            "INSERT INTO paragraph VALUES ('H0000002#1','H0000002',1,'理由',NULL,NULL,3,3,'業務を第三者に外部委託する場合であっても、委託元には適切な管理及び監査を行う注意義務がある。','業務を第三者に外部委託する場合であっても、委託元には適切な管理及び監査を行う注意義務がある。')"
        )
        con.execute(
            "INSERT INTO citation VALUES (1,'H0000002#1','最一小判令和7年7月14日','最高裁','2025-07-14','令和6(受)100',NULL,'H0000001','参照','機械')"
        )
        con.execute("INSERT INTO statute_ref VALUES (1,'H0000001','H0000001#1','本文','129AC0000000089','民法','709')")
        con.execute(
            "INSERT INTO statute_ref VALUES (2,'H0000002','H0000002#1','本文','356AC0000000059','銀行法','12の2')"
        )
        con.execute("INSERT INTO coverage VALUES ('最高裁', 2)")
        con.execute("INSERT INTO build_info VALUES ('作成', '2026-12-30'), ('入れた件数', '2')")
        con.execute("INSERT INTO paragraph_fts(paragraph_fts) VALUES ('rebuild')")

    print(f"Sample DBs built in {out_dir}")
    return out_dir


if __name__ == "__main__":
    build_sample_data(pathlib.Path(__file__).resolve().parents[1] / "sample_data")
