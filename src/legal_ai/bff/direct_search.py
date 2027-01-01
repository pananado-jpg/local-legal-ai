"""Direct (0.1s non-LLM) cross-source legal search across primary DBs & e-Gov cache."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from legal_ai.bff.models import _extract_law_candidates_from_query
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService


async def run_quick_search(
    svc: PublicLegalService,
    *,
    query: str,
    sources: list[str],
    category: str | None = None,
    outcome_tag: str | None = None,
    date_from: str | None = None,
    limit: int = 20,
    offset: int = 0,
    sort: str = "relevance",
    matter_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """LLMを使わず 0.1秒で実DB（fsa_pc + hanrei + e-Gov API v2）＋シソーラス展開を横断検索する。"""
    raw_q = query.strip()
    syn_res = svc.synonyms.expand_text(raw_q)
    law_refs = _extract_law_candidates_from_query(raw_q, svc)

    # HIGH-5: 1文字クエリ（「株」等）や記号・ワイルドカードのみのクエリで全件走査 (WHERE 1) になる事故を防止
    raw_tokens = [t for t in re.split(r"[\s　、。,.?？!！/・%_＊*「」『』()（）\[\]【】\"'`]+", raw_q) if t]
    long_tokens = [t for t in raw_tokens if len(t) >= 2]
    tokens = long_tokens if long_tokens else raw_tokens
    if len(tokens) == 1 and len(tokens[0]) > 14 and syn_res["hits"]:
        search_words = [h["matched_in_query"] for h in syn_res["hits"]][:3]
    else:
        search_words = tokens[:4]

    primary_law_id = law_refs[0]["law_id"] if law_refs else None
    primary_article = law_refs[0].get("article") if law_refs else None

    # 有効な検索語も法令解決も0件の場合は全件走査せず安全に空結果を返す
    if not search_words and not primary_law_id:
        empty_bucket = {
            "available": True,
            "total": 0,
            "items": [],
            "note": "query_too_short",
        }
        return {
            "query": raw_q,
            "query_too_short": True,
            "synonyms_expanded": syn_res["hits"],
            "laws_resolved": law_refs,
            "egov_errors": [],
            "results": {
                "law": [],
                "fsa_gl": dict(empty_bucket),
                "fsa_qa": dict(empty_bucket),
                "fsa_pc": dict(empty_bucket),
                "reg_news": dict(empty_bucket),
                "hanrei": dict(empty_bucket),
            },
        }

    async def _fsa() -> dict[str, Any]:
        if "fsa_pc" not in sources:
            return {
                "available": False,
                "total": 0,
                "items": [],
                "note": "source_excluded",
            }
        use_kw = search_words if not (law_refs and len(tokens) <= 1) else None
        try:
            r = await asyncio.to_thread(
                svc.search_fsa_pc,
                actor="ui_direct",
                matter_id=matter_id,
                session_id=session_id,
                keywords=use_kw,
                law_id=primary_law_id if not use_kw else None,
                article=primary_article if not use_kw else None,
                category=category,
                outcome_tag=outcome_tag,
                date_from=date_from,
                limit=limit,
                offset=offset,
                sort=sort,
            )
            if r.get("available") and r.get("total", 0) == 0 and primary_law_id:
                r = await asyncio.to_thread(
                    svc.search_fsa_pc,
                    actor="ui_direct",
                    matter_id=matter_id,
                    session_id=session_id,
                    law_id=primary_law_id,
                    article=primary_article,
                    category=category,
                    outcome_tag=outcome_tag,
                    date_from=date_from,
                    limit=limit,
                    offset=offset,
                    sort=sort,
                )
            return r
        except Exception as exc:  # noqa: BLE001
            return {
                "available": False,
                "total": 0,
                "items": [],
                "error": f"fsa_pc_error: {type(exc).__name__}",
                "note": f"DB読込エラー ({type(exc).__name__})",
            }

    async def _hanrei() -> dict[str, Any]:
        if "hanrei" not in sources:
            return {
                "available": False,
                "total": 0,
                "items": [],
                "note": "source_excluded",
            }
        use_kw = search_words if not (law_refs and len(tokens) <= 1) else None
        try:
            return await asyncio.to_thread(
                svc.search_hanrei,
                actor="ui_direct",
                matter_id=matter_id,
                session_id=session_id,
                keywords=use_kw,
                law_id=primary_law_id if not use_kw else None,
                article=primary_article if not use_kw else None,
                date_from=date_from,
                limit=limit,
                offset=offset,
                sort=sort,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "available": False,
                "total": 0,
                "items": [],
                "error": f"hanrei_error: {type(exc).__name__}",
                "note": f"DB読込エラー ({type(exc).__name__})",
            }

    async def _laws() -> tuple[list[dict[str, Any]], list[str]]:
        if "law" not in sources or not law_refs:
            return [], []
        out: list[dict[str, Any]] = []
        egov_errs: list[str] = []
        for lr in law_refs[:3]:
            try:
                res = await asyncio.to_thread(
                    svc.egov.get_article,
                    law_id=lr["law_id"],
                    article=lr.get("article"),
                    paragraph=lr.get("paragraph"),
                    include_unenforced=True,
                )
            except Exception as exc:  # noqa: BLE001
                egov_errs.append(f"e-Gov取得エラー: {lr.get('title') or lr['law_id']} ({type(exc).__name__})")
                continue
            if res.get("found"):
                out.append(
                    {
                        "uri": res["uri"],
                        "source_type": "law",
                        "title": f"{res.get('law_title')} {res.get('title') or ''}".strip(),
                        "as_of": res.get("as_of"),
                        "upcoming_count": len(res.get("upcoming_amendments") or []),
                        "snippet": (res.get("full_text") or f"収録条数: {res.get('article_count')}条")[:200],
                    }
                )
            elif res.get("error_kind") in ("network", "offline"):
                egov_errs.append(f"e-Gov取得失敗: {lr.get('title') or lr['law_id']} ({res.get('error', 'network')})")
        return out, egov_errs

    async def _fsa_gl() -> dict[str, Any]:
        if "fsa_gl" not in sources:
            return {
                "available": False,
                "total": 0,
                "items": [],
                "note": "source_excluded",
            }
        use_kw = search_words if not (law_refs and len(tokens) <= 1) else None
        try:
            r = await asyncio.to_thread(
                svc.search_fsa_gl,
                actor="ui_direct",
                matter_id=matter_id,
                session_id=session_id,
                keywords=use_kw,
                law_id=primary_law_id if not use_kw else None,
                article=primary_article if not use_kw else None,
                limit=limit,
                offset=offset,
                sort=sort,
            )
            if r.get("available") and r.get("total", 0) == 0 and primary_law_id:
                r = await asyncio.to_thread(
                    svc.search_fsa_gl,
                    actor="ui_direct",
                    matter_id=matter_id,
                    session_id=session_id,
                    law_id=primary_law_id,
                    article=primary_article,
                    limit=limit,
                    offset=offset,
                    sort=sort,
                )
            return r
        except Exception as exc:  # noqa: BLE001
            return {
                "available": False,
                "total": 0,
                "items": [],
                "error": f"fsa_gl_error: {type(exc).__name__}",
                "note": f"DB読込エラー ({type(exc).__name__})",
            }

    async def _fsa_qa() -> dict[str, Any]:
        if "fsa_qa" not in sources:
            return {
                "available": False,
                "total": 0,
                "items": [],
                "note": "source_excluded",
            }
        use_kw = search_words if not (law_refs and len(tokens) <= 1) else None
        try:
            r = await asyncio.to_thread(
                svc.search_fsa_qa,
                actor="ui_direct",
                matter_id=matter_id,
                session_id=session_id,
                keywords=use_kw,
                law_id=primary_law_id if not use_kw else None,
                article=primary_article if not use_kw else None,
                limit=limit,
                offset=offset,
                sort=sort,
            )
            if r.get("available") and r.get("total", 0) == 0 and primary_law_id:
                r = await asyncio.to_thread(
                    svc.search_fsa_qa,
                    actor="ui_direct",
                    matter_id=matter_id,
                    session_id=session_id,
                    law_id=primary_law_id,
                    article=primary_article,
                    limit=limit,
                    offset=offset,
                    sort=sort,
                )
            return r
        except Exception as exc:  # noqa: BLE001
            return {
                "available": False,
                "total": 0,
                "items": [],
                "error": f"fsa_qa_error: {type(exc).__name__}",
                "note": f"DB読込エラー ({type(exc).__name__})",
            }

    async def _reg_news() -> dict[str, Any]:
        if "reg_news" not in sources:
            return {
                "available": False,
                "total": 0,
                "items": [],
                "note": "source_excluded",
            }
        use_kw = search_words if search_words else None
        if not use_kw and law_refs:
            use_kw = [law_refs[0]["title"]]
        try:
            return await asyncio.to_thread(
                svc.search_reg_news,
                actor="ui_direct",
                matter_id=matter_id,
                session_id=session_id,
                keywords=use_kw,
                date_from=date_from,
                limit=limit,
                offset=offset,
                sort=sort,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "available": False,
                "total": 0,
                "items": [],
                "error": f"reg_news_error: {type(exc).__name__}",
                "note": f"DB読込エラー ({type(exc).__name__})",
            }

    (
        fsa_res,
        fsa_gl_res,
        fsa_qa_res,
        reg_news_res,
        hanrei_res,
        (law_items, egov_errors),
    ) = await asyncio.gather(_fsa(), _fsa_gl(), _fsa_qa(), _reg_news(), _hanrei(), _laws())
    return {
        "query": raw_q,
        "synonyms_expanded": syn_res["hits"],
        "laws_resolved": law_refs,
        "egov_errors": egov_errors,
        "results": {
            "law": law_items,
            "fsa_gl": fsa_gl_res,
            "fsa_qa": fsa_qa_res,
            "fsa_pc": fsa_res,
            "reg_news": reg_news_res,
            "hanrei": hanrei_res,
        },
    }
