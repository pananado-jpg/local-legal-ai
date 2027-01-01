"""ADK FunctionTool builders for the Autonomous Legal Researcher."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from google.adk.tools.tool_context import ToolContext

from legal_ai.config import RuntimeConfig
from legal_ai.harness.web_query_screener import screen_web_query_via_local_llm
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService


def _session_id_from_tool_context(tool_context: ToolContext | None) -> str | None:
    if tool_context is None:
        return None
    sess = getattr(tool_context, "session", None)
    if sess is not None and getattr(sess, "id", None):
        return str(sess.id)
    inv = getattr(tool_context, "_invocation_context", None)
    if inv is not None and getattr(getattr(inv, "session", None), "id", None):
        return str(inv.session.id)
    return None


def build_autonomous_research_tools(
    cfg: RuntimeConfig,
    service: PublicLegalService,
) -> list[Callable[..., Any]]:
    """Build the full suite of primary legal DB, e-Gov diff, regulatory news, and screened Web tools."""

    def pub_expand_synonyms(query_text: str) -> dict[str, Any]:
        """金融・法務の実務俗語（例: アマ成り, 5%ルール, 銀証ファイアウォール）を synonyms.yaml で正式表記へ展開する。"""
        return service.synonyms.expand_text(query_text)

    def pub_fsa_search(
        keywords: list[str] | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融庁パブコメDB（1,394案件 / 34,753 Q&A）を検索する。
        戻り値の `related_laws` にヒット群が参照する頻出法令・条文ヒントが付くため、必要に応じ pub_law_get_article で条文確認せよ。
        """
        return service.search_fsa_pc(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_fsa_gl_search(
        keywords: list[str] | None = None,
        doc_slug: str | None = None,
        sector: str | None = None,
        node_role: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融庁監督指針・事務ガイドライン・開示ガイドラインDB（57文書 / 5,376セクション）を検索する。
        node_role: 'checkpoints'(主な着眼点) / 'supervision_method'(監督手法) / 'significance'(意義) / 'notes'(留意事項) 等で絞込可。
        """
        return service.search_fsa_gl(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            doc_slug=doc_slug,
            sector=sector,
            node_role=node_role,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_fsa_qa_search(
        keywords: list[str] | None = None,
        doc_slug: str | None = None,
        sector: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融庁公式Q&A/FAQ DB（30文書 / 1,414問：TOB・大量保有・バーゼル自己資本/流動性/TLAC・AML/CFT・eKYC・個人情報・投資信託・貸金/立替・企業価値担保権等）を検索する。"""
        return service.search_fsa_qa(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            doc_slug=doc_slug,
            sector=sector,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_reg_news_search(
        keywords: list[str] | None = None,
        site_id: str | None = None,
        site_group: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融規制・当局・自主規制機関26サイトの新着・公表資料アーカイブDB（金融庁・SESC・財務局・財務省・JPX規則/パブコメ・JSCC・ほふり・日証協・全銀協・資産運用業協会・二種協・先物協・STO協・貸金協・個情委・公取委・閣議・国会・会社法制部会・日銀等）を検索する。
        site_group: 'regulator'(当局) / 'sro'(自主規制・業界団体) / 'market'(取引所・清算・振替) / 'diet_gov'(国会・閣議・法制審・日銀)。
        """
        return service.search_reg_news(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            site_id=site_id,
            site_group=site_group,
            date_from=date_from,
            date_to=date_to,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_hanrei_search(
        keywords: list[str] | None = None,
        court: str | None = None,
        division: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """判例DB（最高裁・高裁・地裁等 68,000件超）を検索する。
        division: '民事' / '刑事' / '行政' / 'その他'。court: '最高裁' 等。
        戻り値の `related_laws` に頻出参照条文ヒントが付く。
        """
        return service.search_hanrei(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            court=court,
            division=division,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_hanrei_citations(hanrei_id: str) -> dict[str, Any]:
        """判例（例: 'H0000001'）の引用グラフ（先例・後続の最高裁判例・原審リンク）を取得する。"""
        return service.hanrei.get_citations(hanrei_id, max_items=10)

    def pub_law_resolve(name_or_id: str) -> dict[str, Any]:
        """法令名・略称（例: 金商法38条, 銀行法12条の2, 金商業等府令123条, 民法709条）をローカル名簿から e-Gov law_id へ解決する。"""
        return service.egov.resolve(name_or_id)

    def pub_law_get_article(
        law_id: str,
        article: str | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """e-Gov 法令API v2（ローカルキャッシュ）から law_id 指定で条文全文と公布済み未施行改正一覧を取得する。as_of='YYYY-MM-DD' で過去版・未施行版の時点指定取得も可。"""
        return service.egov.get_article(law_id=law_id, article=article, as_of=as_of, include_unenforced=True)

    def pub_law_history(
        law_id: str,
        limit: int = 12,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """e-Gov 法令API v2 から指定法令の改正履歴一覧（施行日・公布日・改正法令名・未施行改正）を取得する。"""
        return service.get_law_history(
            law_id=law_id,
            limit=limit,
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
        )

    def pub_law_diff(
        law_id: str,
        article: str,
        before_as_of: str | None = None,
        after_as_of: str | None = None,
        include_unenforced: bool = False,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """e-Gov 法令API v2 の2時点を比較し、指定条文の改正前後（新旧対照）差分・改正法令名・before/after の ref を取得する。
        before_as_of / after_as_of を省略すると、現行施行版から過去へ自動探索し直近で当該条文が変わった改正前後を返す。
        未施行改正との比較は include_unenforced=True または after_as_of='YYYY-MM-DD' を指定する。
        """
        return service.diff_law_article(
            law_id=law_id,
            article=article,
            before_as_of=before_as_of,
            after_as_of=after_as_of,
            include_unenforced=include_unenforced,
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
        )

    def web_legal_search(
        query: str,
        limit: int = 6,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Web検索（法律事務所ニュースレター・最新解説記事・官公庁Web等）を実行する。
        クエリは送信前にローカルLLMで一般法務用語へ自動抽象化される。UIのWeb検索トグルがONのときのみ利用可。
        """
        allow_ws = bool(
            cfg.web_search.enabled and tool_context is not None and tool_context.state.get("session:allow_web_search")
        )
        if not allow_ws:
            return {
                "available": False,
                "disabled": True,
                "total": 0,
                "items": [],
                "note": "Web検索は現在OFFです（ローカルDBとe-Govのみで調査を完了してください）。",
            }
        screened = screen_web_query_via_local_llm(cfg, query)
        safe_q = screened["safe_query"]
        if not screened.get("ok") or not safe_q:
            return {
                "available": True,
                "blocked": True,
                "total": 0,
                "items": [],
                "screened_query": "",
                "screening_method": screened.get("method"),
                "error": screened.get("error") or "query_screening_blocked",
                "note": "ローカルLLMによるクエリ匿名化が完了しなかったため外部Web検索を安全側で中止しました（ローカルDBとe-Govのみで調査を完了してください）。",
            }
        res = service.search_web(
            safe_q,
            limit=min(max(limit, 1), 8),
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
        )
        res["screened_query"] = safe_q
        res["screening_method"] = screened["method"]
        if screened["redacted"]:
            res["redacted_count"] = len(screened["redacted"])
        return res

    def web_fetch_page(
        uri: str,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """web_legal_search で取得した `web:W...` 記事（HTML/PDF）の本文テキストを取得・精読する。"""
        allow_ws = bool(
            cfg.web_search.enabled and tool_context is not None and tool_context.state.get("session:allow_web_search")
        )
        if not allow_ws:
            return {
                "found": False,
                "disabled": True,
                "error": "web_search_disabled",
            }
        return service.fetch_web_page(
            uri,
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
        )

    def pub_get_text(uri: str, context_window: int = 1) -> dict[str, Any]:
        """統一URI（law:... / fsa_gl:... / fsa_qa:... / fsa_pc:... / reg_news:... / web:... / hanrei:...）の完全な原文を取得する。重要な資料は必ず精読すること。"""
        return service.get_text(uri, context_window=context_window)

    def pub_coverage_status() -> dict[str, Any]:
        """判例DB・金融庁パブコメDB・監督指針DB・公式Q&A DB・当局新着DB・Web検索の収録状況を返す。"""
        return {
            "hanrei": service.hanrei.coverage(),
            "fsa_pc": service.fsa_pc.coverage(),
            "fsa_gl": service.fsa_gl.coverage(),
            "fsa_qa": service.fsa_qa.coverage(),
            "reg_news": service.reg_news.coverage(),
            "web_search": service.web_search.coverage(),
        }

    return [
        pub_expand_synonyms,
        pub_fsa_gl_search,
        pub_fsa_qa_search,
        pub_fsa_search,
        pub_reg_news_search,
        pub_hanrei_search,
        pub_hanrei_citations,
        pub_law_resolve,
        pub_law_get_article,
        pub_law_history,
        pub_law_diff,
        web_legal_search,
        web_fetch_page,
        pub_get_text,
        pub_coverage_status,
    ]
