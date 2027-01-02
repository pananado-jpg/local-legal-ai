"""Modular BFF specialist agent runners plugged into `AgentRegistry` (R10-M7).

Adding a new specialist agent (e.g., `review.py` for Contract/Document Reviewer) requires:
  1. Creating `bff/agent_runners/review.py`
  2. Registering one `AgentSpec` entry in `build_default_registry()` below.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from legal_ai.bff.agent_runners.chat import run_chat_agent
from legal_ai.bff.agent_runners.research import run_research_agent
from legal_ai.bff.agent_runners.write import run_write_agent
from legal_ai.bff.models import ChatMessageRequest, SessionRecord
from legal_ai.bff.session_store import SessionStore
from legal_ai.config import RuntimeConfig
from legal_ai.harness.agents.orchestrator import AgentRegistry, AgentSpec
from legal_ai.harness.agents.writing_pipeline import LegalWriterApp
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService


@dataclass
class RunnerContext:
    runtime_cfg: RuntimeConfig
    svc: PublicLegalService
    store: SessionStore
    rec: SessionRecord
    prior_messages: list[dict[str, Any]]
    req: ChatMessageRequest
    session_id: str
    job_state: dict[str, Any]
    adk_init_lock: asyncio.Lock
    adk_app_holder: dict[str, Any]
    get_writer_app: Callable[[bool], Awaitable[tuple[LegalWriterApp, bool]]]
    fallback_to_direct: bool = False

    def is_cancelled(self) -> bool:
        return self.session_id in self.store.deleted_sessions or bool(self.job_state.get("cancelled"))


def build_default_registry(ctx: RunnerContext) -> AgentRegistry:
    """Build the default specialist agent registry with declarative material dependencies."""
    registry = AgentRegistry()
    registry.register(
        AgentSpec(
            name="chat",
            description="挨拶・お礼・雑談・進め方の相談・前提整理など、一次資料調査を伴わない自然な対話応答",
            runner=partial(run_chat_agent, ctx),
            produces_material=False,
            requires_material=False,
        )
    )
    registry.register(
        AgentSpec(
            name="research",
            description="法令・改正新旧対照・監督指針・公式Q&A・パブコメ・当局新着・判例・Web検索を用いた厳格な法務調査と引用検証",
            runner=partial(run_research_agent, ctx),
            produces_material=True,
            requires_material=False,
        )
    )
    registry.register(
        AgentSpec(
            name="write",
            description="セッション内の調査結果や提供素材から DraftingBundle を組み立て、構造化起案・レビューを経て Word (.docx) を生成",
            runner=partial(run_write_agent, ctx),
            produces_material=False,
            requires_material=True,
            planner_hint="上流素材または先行エージェントの成果物が必要",
        )
    )
    return registry


__all__ = ["RunnerContext", "build_default_registry"]
