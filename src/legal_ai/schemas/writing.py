"""Pydantic schemas for the template-agnostic Legal Writing Agent (DraftingBundle -> Structured JSON -> Docx)."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .research import AuthorityItem


class MaterialItem(BaseModel):
    """上流エージェント（調べる／聞き取る／契約審査／ユーザー直入力）から渡される自由素材1件。"""

    source: Literal["user", "researcher", "interview", "reviewer", "attachment", "other"] = "user"
    title: str = Field(default="", description="素材の見出し・出所")
    text: str = Field(description="自由記述テキスト（要約・加工せずそのまま格納）")
    at: str | None = Field(default=None, description="取得・入力日時 ISO8601")


class DocMetaHints(BaseModel):
    """起案文書の標題メタ情報（任意指定）。"""

    title: str | None = Field(default=None, description="文書件名・タイトル")
    to: str | None = Field(default=None, description="宛先（例: 経営会議 / 法務部長）")
    from_: str | None = Field(default=None, alias="from", description="作成者（例: 法務部）")
    date: str | None = Field(default=None, description="作成日（未指定時は当日 YYYY年M月D日）")

    model_config = {"populate_by_name": True}


class DraftingBundle(BaseModel):
    """テンプレート非依存の共通素材封筒（データ構造でありエージェントではない）。
    あらゆる上流エージェントやユーザー直入力の成果物をそのまま格納し、書くエージェントへ渡す。
    """

    schema_version: str = Field(default="1.0")
    bundle_id: str = Field(default_factory=lambda: f"BDL-{uuid.uuid4().hex[:8]}")
    instruction: str = Field(description="今回の起案依頼・目的")
    template_hint: str | None = Field(default=None, description="テンプレートID（未指定時は既定: legal_memo）")
    doc_meta: DocMetaHints = Field(default_factory=DocMetaHints)
    materials: list[MaterialItem] = Field(default_factory=list)
    authorities: list[AuthorityItem] = Field(default_factory=list)
    upstream_warnings: list[str] = Field(
        default_factory=list,
        description="上流エージェント（調査等）で未解決だった検証警告・要確認事項",
    )
    session_id: str | None = None
    matter_id: str | None = None

    def append_material(
        self,
        text: str,
        *,
        source: Literal["user", "researcher", "interview", "reviewer", "attachment", "other"] = "user",
        title: str = "",
        at: str | None = None,
    ) -> None:
        cleaned = (text or "").strip()
        if cleaned:
            self.materials.append(MaterialItem(source=source, title=title, text=cleaned, at=at))

    def add_authorities(self, items: list[AuthorityItem | dict[str, Any]]) -> None:
        seen = {a.uri for a in self.authorities}
        for it in items:
            if isinstance(it, AuthorityItem):
                model = it
            elif isinstance(it, dict) and it.get("uri"):
                model = AuthorityItem(
                    uri=str(it["uri"]),
                    source_type=str(it.get("source_type") or str(it["uri"]).split(":", 1)[0]),
                    title=str(it.get("title") or it["uri"]),
                    as_of=it.get("as_of"),
                    law_revision_id=it.get("law_revision_id"),
                    page_ref=it.get("page_ref"),
                    excerpt=str(it.get("excerpt") or ""),
                    relevance=str(it.get("relevance") or ""),
                    full_text=it.get("full_text"),
                )
            else:
                continue
            if model.uri not in seen:
                seen.add(model.uri)
                self.authorities.append(model)

    @classmethod
    def from_session_messages(
        cls,
        messages: list[dict[str, Any]],
        *,
        instruction: str = "",
        template_hint: str | None = None,
        doc_meta: DocMetaHints | dict[str, Any] | None = None,
        extra_materials: list[MaterialItem | dict[str, Any]] | None = None,
        session_id: str | None = None,
        matter_id: str | None = None,
    ) -> DraftingBundle:
        """既存セッションの会話・ResearchPacket・引用一覧から非AIで決定論的に DraftingBundle を組み立てる。"""
        meta_obj = doc_meta if isinstance(doc_meta, DocMetaHints) else DocMetaHints.model_validate(doc_meta or {})
        # R7-M1: Identify user turns whose immediate assistant reply was purely conversational (`gate_status == 'chat'`)
        chat_user_indices: set[int] = set()
        for i, m in enumerate(messages):
            if (
                m.get("role") == "user"
                and i + 1 < len(messages)
                and messages[i + 1].get("role") != "user"
                and str(messages[i + 1].get("gate_status") or "").strip() == "chat"
            ):
                chat_user_indices.add(i)

        substantive_user_qs = [
            str(m.get("text") or "").strip()
            for i, m in enumerate(messages)
            if m.get("role") == "user" and i not in chat_user_indices and str(m.get("text") or "").strip()
        ]
        first_user_q = (
            substantive_user_qs[0]
            if substantive_user_qs
            else next(
                (
                    str(m.get("text") or "").strip()
                    for m in reversed(messages)
                    if m.get("role") == "user" and str(m.get("text") or "").strip()
                ),
                "",
            )
        )
        eff_instruction = (
            instruction.strip()
            or f"以下の調査結果および一次資料に基づき、実務的な法務メモ（Legal Memorandum）を作成してください。対象テーマ: {first_user_q[:160]}"
        )
        if not meta_obj.title and first_user_q:
            meta_obj.title = first_user_q[:60]
        if not meta_obj.date:
            now_jst = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
            meta_obj.date = f"{now_jst.year}年{now_jst.month}月{now_jst.day}日"

        bundle = cls(
            instruction=eff_instruction,
            template_hint=template_hint,
            doc_meta=meta_obj,
            session_id=session_id,
            matter_id=matter_id,
        )
        for idx, m in enumerate(messages, 1):
            role = m.get("role")
            txt = str(m.get("text") or "").strip()
            at = m.get("at")
            gs = str(m.get("gate_status") or "").strip()
            # R7-M1, R8-M1 & R10-H7: Skip chat assistant replies and past writing-output cards
            # (so prior Word drafting escalations never pollute subsequent memos or upstream_warnings).
            msg_mode = str(m.get("mode") or "").strip()
            if role != "user" and (gs == "chat" or msg_mode == "writing"):
                continue
            msg_agent = str(m.get("agent") or "").strip()
            if role == "user":
                mat_source: Literal["user", "researcher", "interview", "reviewer", "attachment", "other"] = "user"
            elif msg_agent in ("reviewer", "interview", "researcher"):
                mat_source = msg_agent  # type: ignore[assignment]
            else:
                mat_source = "researcher"
            if txt:
                if role == "user":
                    bundle.append_material(txt, source="user", title=f"相談・質問 #{idx}", at=at)
                else:
                    label_prefix = {
                        "reviewer": "レビュー結果",
                        "interview": "ヒアリング結果",
                    }.get(mat_source, "調査結果")
                    bundle.append_material(
                        txt,
                        source=mat_source,
                        title=f"{label_prefix} #{idx} ({msg_mode or 'research'})",
                        at=at,
                    )
            pkt = m.get("research_packet")
            if isinstance(pkt, dict):
                if isinstance(pkt.get("authorities"), list):
                    bundle.add_authorities(pkt["authorities"])
                if isinstance(pkt.get("supplementary_authorities"), list):
                    bundle.add_authorities(pkt["supplementary_authorities"])
            cites = m.get("citations")
            if isinstance(cites, list):
                bundle.add_authorities(cites)
            g_errs = m.get("gate_errors")
            if gs and gs not in ("passed", "direct_verified"):
                warn_msg = (
                    "上流の法務調査で一部ソースの接続・検証が完了していません（原文をご確認ください）。"
                    if gs == "verification_unavailable"
                    else "上流の法務調査に一部未確認の箇所があります（該当箇所は原文をご確認ください）。"
                )
                if warn_msg not in bundle.upstream_warnings:
                    bundle.upstream_warnings.append(warn_msg)
            if isinstance(g_errs, list):
                for ge in g_errs:
                    s_ge = str(ge or "").strip()
                    if s_ge and s_ge not in bundle.upstream_warnings:
                        bundle.upstream_warnings.append(s_ge)

        for ex in extra_materials or []:
            if isinstance(ex, MaterialItem):
                bundle.materials.append(ex)
            elif isinstance(ex, dict) and ex.get("text"):
                bundle.materials.append(MaterialItem.model_validate(ex))
        return bundle


class CriticIssue(BaseModel):
    severity: Literal["critical", "major", "minor"] = "major"
    section_ref: str = Field(default="全体", description="指摘対象の節番号・箇所")
    problem: str = Field(description="問題点（根拠不足・論理飛躍・論点漏れ・書式違反）")
    fix_instruction: str = Field(description="具体的な修正指示")

    @field_validator("severity", mode="before")
    @classmethod
    def _normalize_severity(cls, v: Any) -> str:
        s = str(v or "major").strip().lower()
        if s in ("critical", "major", "minor"):
            return s
        if s in ("high", "blocker", "error"):
            return "critical"
        if s in ("low", "info", "suggestion"):
            return "minor"
        return "major"


class CriticReview(BaseModel):
    """書くエージェント内部の敵対的 Critic チェック出力。"""

    approved: bool = Field(description="critical/major な欠陥がなくそのまま Docx 化してよい場合のみ True")
    overall_assessment: str = Field(default="", description="総評（1〜2文）")
    issues: list[CriticIssue] = Field(default_factory=list)


class FootnoteEntry(BaseModel):
    """ページ下部脚注（Word Footnote）1件。"""

    index: int
    uri: str | None = None
    source_type: str | None = None
    title: str = ""
    citation_text: str
    source_url: str | None = None


class DraftingResult(BaseModel):
    """書くエージェントの最終成果物（構造化JSON＋検証状態＋決定論Docxパス＋プレビュー）。"""

    draft_id: str = Field(default_factory=lambda: f"D-{uuid.uuid4().hex[:8]}")
    template_id: str
    title: str
    structured_json: dict[str, Any] = Field(default_factory=dict)
    footnotes: list[FootnoteEntry] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    gate_status: str = Field(default="passed")
    gate_errors: list[str] = Field(default_factory=list)
    critic_rounds: int = 0
    critic_notes: list[str] = Field(default_factory=list)
    docx_filename: str | None = None
    docx_path: str | None = None
    preview_markdown: str = ""
    created_at: str = Field(
        default_factory=lambda: dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
    )
