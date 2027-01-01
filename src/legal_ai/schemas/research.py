"""Pydantic schemas for ResearchPipeline intermediate artifacts (Spec 1 & Spec 5)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LawTarget(BaseModel):
    law_name: str = Field(description="法令名または略称")
    law_id: str | None = Field(default=None, description="解決済みの e-Gov law_id")
    articles: list[str] = Field(
        default_factory=list, description="対象条番号（例: '12の2', '38'）"
    )


class SearchPlan(BaseModel):
    """Step 1 (QueryPlanner) の出力。生の相談文を構造化検索計画へ翻訳したもの。"""

    query_summary: str = Field(description="調査対象を1〜2文で要約したもの")
    domain_focus: Literal["fsa_regulation", "civil_precedent", "hybrid"] = (
        "fsa_regulation"
    )
    keywords: list[str] = Field(
        default_factory=list, description="厳密検索用キーワード（2〜8語）"
    )
    expanded_terms: list[str] = Field(
        default_factory=list, description="synonyms.yaml 等で展開した正式表記"
    )
    semantic_query: str = Field(
        description="意味検索用の自然文クエリ（案件の具体事実を保持）"
    )
    law_targets: list[LawTarget] = Field(
        default_factory=list, description="対象法令と条番号"
    )
    guideline_hints: list[str] = Field(
        default_factory=list, description="監督指針・ガイドライン名のヒント"
    )
    fsa_category: str | None = Field(
        default=None, description="shouken/ginkou/hoken/kinyu/kashikin/sonota"
    )
    date_from: str | None = Field(default=None, description="絞り込み開始日 YYYY-MM-DD")


class CandidateHit(BaseModel):
    """Step 2 (MultiSourceRetriever) が返す軽量な1次トリアージ候補（目次・要旨のみ）。"""

    uri: str
    source_type: str
    title: str
    date: str | None = None
    meta: str = ""
    snippet: str = ""
    score: float = 0.0


class TriageSelection(BaseModel):
    uri: str = Field(description="精読対象に選んだ統一URI")
    reason: str = Field(description="選定理由（権威・新しさ・論点網羅の観点）")
    priority: int = Field(default=1, ge=1, le=3, description="1=最優先, 2=重要, 3=補足")


class TriageList(BaseModel):
    """Step 3 (TriageSelector) の出力。40件の見出しから精読すべき上位5〜8件を厳選。"""

    selected: list[TriageSelection] = Field(default_factory=list, max_length=10)
    dropped_summary: str = Field(default="", description="除外した候補の傾向メモ")
    needs_web_supplement: bool = Field(
        default=False, description="ローカルDB収録以降の最新情報補完が必要か"
    )


class CitationCheck(BaseModel):
    overruled_or_limited: bool = False
    later_supreme_court_refs: list[str] = Field(default_factory=list)
    lower_court_note: str | None = None


class AuthorityItem(BaseModel):
    """検証済み一次資料1件。LLMは uri/excerpt/relevance までを出力し、full_text は関所1がDBから自動添付する。"""

    uri: str = Field(
        description="統一URI (hanrei:H...#24 / fsa_pc:P...#Q001 / law:323AC...#38)"
    )
    source_type: str = Field(
        description="ソース種別 (hanrei / fsa_pc / law / fsa_gl / knowhow)"
    )
    title: str
    as_of: str | None = None
    law_revision_id: str | None = Field(
        default=None, description="法令リビジョンID（e-Gov API v2）"
    )
    freshness: Literal["現行有効", "旧法下・要注意", "後続更新あり", "未施行改正"] = (
        "現行有効"
    )
    page_ref: str | None = None
    excerpt: str = Field(
        description="原文からの正確な連続部分文字列（要約・言い換え禁止）"
    )
    relevance: str = Field(description="本件のどの論点にどう効くかの簡潔な説明")
    full_text: str | None = Field(
        default=None,
        description="関所1（非AI）がDBから無改変で自動添付（ハイドレート）する原文全文",
    )
    citation_check: CitationCheck | None = None


class SearchTraceItem(BaseModel):
    source: str
    queries: list[str]
    hits_total: int
    coverage_note: str


class ResearchPacket(BaseModel):
    """Step 4 (PacketSynthesizer -> 関所1) の最終成果物。④法的分析・②書く・③レビュー・右ペインUIの共通入力。"""

    schema_version: str = Field(
        default="1.0", description="ResearchPacket スキーマバージョン"
    )
    packet_id: str
    matter_id: str | None = None
    query_summary: str
    gate_status: str = Field(
        default="pending",
        description="passed / clarification / verification_unavailable / escalated_to_human",
    )
    search_trace: list[SearchTraceItem] = Field(default_factory=list)
    authorities: list[AuthorityItem] = Field(default_factory=list)
    missing_or_uncertain: list[str] = Field(default_factory=list)
    hydrated: bool = Field(
        default=False, description="関所1による実在検証＋原文自動添付が完了したか"
    )
