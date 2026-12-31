"""FastMCP Server exposing public-legal-mcp tools (Spec 3)."""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from legal_ai.config import load_config
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService


def create_mcp_server(service: PublicLegalService | None = None) -> FastMCP:
    svc = service or PublicLegalService(load_config())
    mcp = FastMCP("public-legal-mcp")

    @mcp.tool()
    def pub_expand_synonyms(query_text: str) -> dict[str, Any]:
        """金融・法務の実務俗語（例: アマ成り）を synonyms.yaml で正式表記へ展開する。"""
        return svc.synonyms.expand_text(query_text)

    @mcp.tool()
    def pub_law_resolve(name_or_id: str) -> dict[str, Any]:
        """法令名・略称（例: 金商法38条, 銀行法12条の2）をローカル名簿から e-Gov law_id へ解決する。"""
        return svc.egov.resolve(name_or_id)

    @mcp.tool()
    def pub_law_get_article(
        law_id: str,
        article: str | None = None,
        paragraph: str | None = None,
        as_of: str | None = None,
        include_unenforced: bool = True,
    ) -> dict[str, Any]:
        """e-Gov 法令API v2（ローカルキャッシュ優先）から law_id 指定で条文本文と未施行改正一覧を取得する。"""
        return svc.egov.get_article(
            law_id=law_id,
            article=article,
            paragraph=paragraph,
            as_of=as_of,
            include_unenforced=include_unenforced,
        )

    @mcp.tool()
    def pub_law_revisions(law_id: str) -> dict[str, Any]:
        """e-Gov 法令API v2 から指定法令の改正履歴一覧（現行・未施行含む）を取得する。"""
        data = svc.egov.get_revisions(law_id)
        revs = data.get("revisions") or []
        return {
            "law_id": law_id,
            "count": len(revs),
            "revisions": [
                {
                    "law_revision_id": r.get("law_revision_id"),
                    "status": r.get("current_revision_status"),
                    "enforcement_date": r.get("amendment_enforcement_date"),
                    "amendment_law_title": r.get("amendment_law_title"),
                }
                for r in revs[:15]
            ],
        }

    @mcp.tool()
    def pub_hanrei_search(
        keywords: list[str] | None = None,
        court: str | None = None,
        collection: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """判例DB（hanrei_DB）を検索し、1次トリアージ用の見出し・要旨一覧を返す。"""
        res = svc.hanrei.search(
            keywords=keywords,
            court=court,
            collection=collection,
            law_id=law_id,
            article=article,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
        )
        svc.log_search(
            "mcp",
            "pub:hanrei",
            " ".join(keywords or []) or (law_id or ""),
            res.get("total", 0),
        )
        return res

    @mcp.tool()
    def pub_hanrei_citations(hanrei_id: str, max_items: int = 20) -> dict[str, Any]:
        """判例の引用グラフ（先例・後続判例［最高裁優先］・原審/上告審リンク）を取得する。"""
        return svc.hanrei.get_citations(hanrei_id, max_items=max_items)

    @mcp.tool()
    def pub_fsa_pc_search(
        keywords: list[str] | None = None,
        law_id: str | None = None,
        article: str | None = None,
        guideline: str | None = None,
        category: str | None = None,
        outcome_tag: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """金融庁パブコメDB（fsa_pc_DB）をシソーラス展開付きで検索し、Q&A候補一覧を返す。"""
        res = svc.fsa_pc.search(
            keywords=keywords,
            law_id=law_id,
            article=article,
            guideline=guideline,
            category=category,
            outcome_tag=outcome_tag,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
        )
        svc.log_search(
            "mcp",
            "pub:fsa_pc",
            " ".join(keywords or []) or (law_id or ""),
            res.get("total", 0),
        )
        return res

    @mcp.tool()
    def pub_fsa_gl_search(
        keywords: list[str] | None = None,
        doc_slug: str | None = None,
        category: str | None = None,
        sector: str | None = None,
        node_role: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """金融庁監督指針・事務ガイドライン・開示ガイドラインDB（fsa_gl_DB）を検索する。"""
        return svc.search_fsa_gl(
            actor="mcp",
            keywords=keywords,
            doc_slug=doc_slug,
            category=category,
            sector=sector,
            node_role=node_role,
            law_id=law_id,
            article=article,
            limit=limit,
        )

    @mcp.tool()
    def pub_fsa_qa_search(
        keywords: list[str] | None = None,
        doc_slug: str | None = None,
        sector: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """金融庁公式Q&A/FAQ DB（fsa_qa_DB：TOB・大量保有・バーゼル・AML・個人情報・eKYC等）を検索する。"""
        return svc.search_fsa_qa(
            actor="mcp",
            keywords=keywords,
            doc_slug=doc_slug,
            sector=sector,
            law_id=law_id,
            article=article,
            limit=limit,
        )

    @mcp.tool()
    def pub_get_text(uri: str, context_window: int = 1) -> dict[str, Any]:
        """統一URI（hanrei:... / fsa_pc:... / fsa_gl:... / fsa_qa:... / law:...）から原文全文を取得する。"""
        return svc.get_text(uri, context_window=context_window)

    @mcp.tool()
    def pub_coverage_status() -> dict[str, Any]:
        """判例DB・パブコメDB・監督指針DB・公式Q&A DBの収録件数・期間・利用可否を返す。"""
        return {
            "hanrei": svc.hanrei.coverage(),
            "fsa_pc": svc.fsa_pc.coverage(),
            "fsa_gl": svc.fsa_gl.coverage(),
            "fsa_qa": svc.fsa_qa.coverage(),
        }

    @mcp.tool()
    def gate_verify_citations(citations: list[dict[str, Any]]) -> dict[str, Any]:
        """非AI関所: 引用URIリストのDB実在・抜粋原文一致を検証し、原文全文(full_text)を自動添付する。"""
        return svc.verify_and_hydrate_citations(citations)

    return mcp


if __name__ == "__main__":
    create_mcp_server().run()
