"""Root Orchestrator (⑤ 司令塔) routing user requests to ResearchPipeline and summarizing verified evidence."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent
from google.adk.tools.tool_context import ToolContext

from legal_ai.config import RuntimeConfig
from legal_ai.harness.agents.research_pipeline import build_research_pipeline
from legal_ai.harness.callbacks.guards import (
    make_before_model_guard,
    make_before_tool_guard,
)
from legal_ai.harness.model_factory import build_model
from legal_ai.harness.skill_loader import SkillLoader
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService


def build_orchestrator(
    cfg: RuntimeConfig,
    service: PublicLegalService | None = None,
    override_model: Any = None,
) -> tuple[LlmAgent, PublicLegalService]:
    """⑤司令塔（Orchestrator）と ①調査パイプライン（ResearchPipeline）を束ねたルートエージェントを構築する。"""
    svc = service or PublicLegalService(cfg)
    skill_loader = SkillLoader(cfg.resolve_path(cfg.paths.skills_dir))
    model = build_model(cfg, override_model=override_model)

    research_pipeline = build_research_pipeline(
        cfg=cfg,
        service=svc,
        skill_loader=skill_loader,
        override_model=override_model,
    )

    def set_research_context(
        domain_skill: str,
        matter_id: str | None = None,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """調査に適用する個別業務Skillと案件IDを session.state に設定する。
        domain_skill: 'domain/research/fsa_regulation' または 'domain/research/civil_precedent'
        """
        allowed = {"domain/research/fsa_regulation", "domain/research/civil_precedent"}
        chosen = (
            domain_skill
            if domain_skill in allowed
            else "domain/research/fsa_regulation"
        )
        if tool_context is not None:
            tool_context.state["active_domain_skill"] = chosen
            tool_context.state["matter_id"] = matter_id
            tool_context.state["research:tool_calls"] = 0
            tool_context.state["research:used_tools"] = False
            tool_context.state["research:seen_uris"] = []
            tool_context.state["research:any_hits"] = False
            tool_context.state["research:search_traces"] = []
            tool_context.state["gate:attempt"] = 0
            tool_context.state["gate:errors"] = []
            tool_context.state["gate:status"] = "pending"
        return {"active_domain_skill": chosen, "matter_id": matter_id}

    def get_verified_research_packet(
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """関所1を通過した確定済み ResearchPacket（原文全文ハイドレート済み）を取得する。"""
        if tool_context is None:
            return {"status": "no_context"}
        return {
            "gate_status": tool_context.state.get("gate:status"),
            "gate_errors": tool_context.state.get("gate:errors", []),
            "packet": tool_context.state.get("artifact:research_packet"),
        }

    orchestrator = LlmAgent(
        name="LegalOrchestrator",
        model=model,
        description="企業法務・金融機関インハウス向け法務AIエージェント ⑤司令塔",
        instruction=skill_loader.make_instruction_provider(
            base_skill_id=None,
            role_appendix=(
                "## あなたの役割：⑤ 司令塔（LegalOrchestrator）\n"
                "あなたは企業法務・金融機関インハウス向け法務AIの窓口である。\n"
                "1. 法令・金融庁パブコメ・判例の調査が必要な相談を受けたら、まず `set_research_context` で適切な個別Skillを設定する：\n"
                "   - 金融規制・監督指針・パブコメ・業法照会 → `domain/research/fsa_regulation`\n"
                "   - 民事紛争・損害賠償・契約解釈・判例深掘り → `domain/research/civil_precedent`\n"
                "2. 続いて直ちにサブエージェント `ResearchPipeline` へ委譲する（司令塔自身で記憶から法令や判例を答えてはならない）。\n"
                "3. `ResearchPipeline` 完了後、`get_verified_research_packet` で関所1通過済みの `ResearchPacket` を確認し、\n"
                "   - 見つかった一次資料を必ず統一URI（`[law:...]` `[fsa_pc:...]` `[hanrei:...]`）付きで整理して報告する。\n"
                "   - 検索範囲（`search_trace`）と未収録・要確認事項（`missing_or_uncertain`）を必ず明記する。\n"
                "   - もし `gate_status == 'escalated_to_human'` の場合は、未検証エラー内容を正直に報告し人の確認を求めること。"
            ),
        ),
        tools=[set_research_context, get_verified_research_packet],
        sub_agents=[research_pipeline],
        before_model_callback=make_before_model_guard(cfg),
        before_tool_callback=make_before_tool_guard(cfg),
    )

    return orchestrator, svc
