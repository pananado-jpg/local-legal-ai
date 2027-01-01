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
    def pub_law_revisions(law_id: str, limit: int = 15) -> dict[str, Any]:
        """e-Gov 法令API v2 から指定法令の改正履歴一覧（現行・未施行含む）を取得する。"""
        return svc.get_law_history(law_id, limit=limit, actor="mcp")

    @mcp.tool()
    def pub_law_history(law_id: str, limit: int = 15) -> dict[str, Any]:
        """e-Gov 法令API v2 から指定法令の改正履歴（施行日・公布日・改正法令名・未施行改正）を取得する。"""
        return svc.get_law_history(law_id, limit=limit, actor="mcp")

    @mcp.tool()
    def pub_law_diff(
        law_id: str,
        article: str,
        before_as_of: str | None = None,
        after_as_of: str | None = None,
        before_revision_id: str | None = None,
        after_revision_id: str | None = None,
        include_unenforced: bool = False,
    ) -> dict[str, Any]:
        """e-Gov 法令API v2 の2時点を比較し、指定条文の新旧対照（項ごとの差分・unified diff・改正法令情報）を返す。"""
        return svc.diff_law_article(
            law_id=law_id,
            article=article,
            before_as_of=before_as_of,
            after_as_of=after_as_of,
            before_revision_id=before_revision_id,
            after_revision_id=after_revision_id,
            include_unenforced=include_unenforced,
            actor="mcp",
        )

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
    def pub_reg_news_search(
        keywords: list[str] | None = None,
        site_id: str | None = None,
        site_group: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """金融規制・当局・自主規制機関26サイト新着アーカイブDB（reg_news_DB：金融庁・SESC・財務局・JPX・日証協・全銀協・閣議・国会等）を検索する。"""
        return svc.search_reg_news(
            actor="mcp",
            keywords=keywords,
            site_id=site_id,
            site_group=site_group,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
        )

    @mcp.tool()
    def pub_get_text(uri: str, context_window: int = 1) -> dict[str, Any]:
        """統一URI（hanrei:... / fsa_pc:... / fsa_gl:... / fsa_qa:... / reg_news:... / law:...）から原文全文を取得する。"""
        return svc.get_text(uri, context_window=context_window)

    @mcp.tool()
    def pub_coverage_status() -> dict[str, Any]:
        """判例DB・パブコメDB・監督指針DB・公式Q&A DB・当局新着DBの収録件数・期間・利用可否を返す。"""
        return {
            "hanrei": svc.hanrei.coverage(),
            "fsa_pc": svc.fsa_pc.coverage(),
            "fsa_gl": svc.fsa_gl.coverage(),
            "fsa_qa": svc.fsa_qa.coverage(),
            "reg_news": svc.reg_news.coverage(),
        }

    @mcp.tool()
    def gate_verify_citations(citations: list[dict[str, Any]]) -> dict[str, Any]:
        """非AI関所: 引用URIリストのDB実在・抜粋原文一致を検証し、原文全文(full_text)を自動添付する。"""
        return svc.verify_and_hydrate_citations(citations)

    return mcp


if __name__ == "__main__":
    create_mcp_server().run()
