"""Structured JSON schema for the default `legal_memo` (Legal Memorandum) template."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class CitationRef(BaseModel):
    """脚注（ページ下部）へ出力される引用文献・条文引用1件。"""

    uri: str | None = Field(
        default=None,
        description="統一URIまたは参照番号（例: S1 / law:... / fsa_gl:... / fsa_qa:... / fsa_pc:... / reg_news:... / web:... / hanrei:...）",
    )
    label: str | None = Field(
        default=None,
        description="URI以外の文献名・補足タイトル（原則は統一URIを使用）",
    )
    note: str | None = Field(
        default=None,
        description="脚注に添える簡潔な補足・条文趣旨（任意、本当に必要な場合のみ簡潔に記載）",
    )


class MemoParagraph(BaseModel):
    """本文段落または箇条書き項目1件。引用は本文に羅列せず citations へ格納し脚注化する。"""

    text: str = Field(description="段落本文（生URIを羅列せず自然な法務文体で記述）")
    citations: list[CitationRef] = Field(
        default_factory=list,
        description='この段落の根拠となる参照番号または統一URI（例: ["S1", "S2"] または [{"uri": "S1", "note": "補足"}]）',
    )

    @field_validator("citations", mode="before")
    @classmethod
    def _coerce_shorthand_citations(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        out: list[Any] = []
        for item in value:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append({"uri": s})
            else:
                out.append(item)
        return out


class MemoTable(BaseModel):
    """整理・比較用の構造化テーブル（任意）。"""

    caption: str | None = Field(default=None, description="表タイトル（任意）")
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)


class MemoSection(BaseModel):
    """再帰的な4階層セクション（1. -> (1) -> (i) -> (a)）。
    番号はレンダラーが自動採番するため、heading の先頭に番号を含めないこと。
    """

    heading: str = Field(description="小見出し（先頭に 1. や (1) 等の番号は付けない）")
    paragraphs: list[MemoParagraph] = Field(default_factory=list)
    bullets: list[MemoParagraph] = Field(default_factory=list)
    table: MemoTable | None = None
    subsections: list[MemoSection] = Field(
        default_factory=list,
        description="配下サブセクション（最大4階層: 1. -> (1) -> (i) -> (a)）",
    )


class LegalMemoDocument(BaseModel):
    """標準 Legal Memorandum テンプレートの構造化出力契約（schema.json と完全同期）。"""

    title: str = Field(description="メモ件名（簡潔かつ論点が明確なタイトル）")
    to: str = Field(
        default="関係者各位",
        description="宛先（敬称『御中』不要。例: 経営会議 / 法務部長 / [[要記入: 宛先]]）",
    )
    from_: str = Field(
        default="法務部",
        alias="from",
        description="作成者（例: 法務部 / 担当者）",
    )
    date: str = Field(default="", description="作成日（例: 2027年1月1日）")
    sections: list[MemoSection] = Field(
        min_length=1,
        description="本文セクション群（章立て・見出し名は固定せず、案件・調査内容に応じて最も読みやすい自然な構成を自律設計すること。冒頭に結論・要旨を置くのが基本）",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="素材に不足しており確認が必要な前提事実・未確認論点の一覧",
    )

    model_config = {"populate_by_name": True}
