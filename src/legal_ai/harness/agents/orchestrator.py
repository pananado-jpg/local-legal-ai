"""LegalOrchestrator: Thin Planner + Specialist Agent Registry + SessionWorkspace (Blackboard).

Architecture principles:
  1. The orchestrator ONLY decides the execution sequence (`ExecutionPlan`) and manages
     step handoffs / early stops / dynamic replanning (`next_override`).
  2. It NEVER re-summarizes or rewrites verified outputs from specialist agents
     (preventing double-LLM latency and citation URI drift).
  3. Data flows across agents via the shared `SessionWorkspace` (messages + verified
     authorities + optional `active_workflow` state for future multi-turn workflows).
  4. New specialist agents (`interview`, `review`, `template_ingest`, etc.) plug into
     `AgentRegistry` with one registration call—no brittle regex branching.
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.request
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from google.adk.agents import LlmAgent
from google.adk.tools.tool_context import ToolContext

from legal_ai.config import RuntimeConfig
from legal_ai.harness.agents.research_pipeline import build_research_pipeline
from legal_ai.harness.callbacks.guards import (
    make_before_model_guard,
    make_before_tool_guard,
)
from legal_ai.harness.citation_scanner import (
    _ANY_ARTICLE_RE,
    _COURT_CASE_RE,
    _FSA_CLAIM_RE,
    _has_legal_conclusion,
    _normalize_for_legal_scan,
)
from legal_ai.harness.intent import detect_review_intent, detect_writing_intent
from legal_ai.harness.local_json_client import _NO_PROXY_OPENER, call_local_llm_json
from legal_ai.harness.model_factory import build_model, probe_local_openai_model
from legal_ai.harness.skill_loader import SkillLoader
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Thin Multi-Agent Contracts (Blackboard + Dynamic Sequence Hooks)
# ---------------------------------------------------------------------------


@dataclass
class ExecutionPlan:
    """Ordered sequence of specialist agents chosen by the Orchestrator Planner."""

    steps: list[str]
    reason: str = ""
    method: Literal["local_llm", "fallback"] = "local_llm"
    domain_skill: str | None = None


@dataclass
class AgentResult:
    """Standardized return envelope from any registered specialist agent."""

    agent: str
    status: Literal["completed", "needs_input", "blocked", "retry_step", "failed"] = "completed"
    skip_remaining: bool = False
    # Thin hooks for dynamic replanning:
    # - replace_step: replace ONLY the current step while keeping the remaining queue (e.g. chat -> research before write)
    # - next_override: replace the ENTIRE remaining queue (e.g. extra loop or full shortcut)
    replace_step: list[str] | None = None
    next_override: list[str] | None = None
    message: dict[str, Any] | None = None
    draft: dict[str, Any] | None = None
    gate_status: str | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""


@dataclass
class SessionWorkspace:
    """Shared Blackboard passed across agents within a turn and across multi-turn workflows."""

    session_id: str
    user_message: str
    messages: list[dict[str, Any]]
    matter_id: str | None = None
    allow_web_search: bool = False
    # R10-H6: Attached document payload seam for Reviewer / Contract analysis (bypasses 4,000-char chat input cap)
    documents: list[dict[str, Any]] = field(default_factory=list)
    # R10-H8: Dynamically selected optional domain skill (0..1 from skills/domain/**, None if general)
    active_domain_skill: str | None = None
    # Thin hook for future multi-turn stateful workflows (e.g. {"name": "interview", "stage": "gathering_facts"})
    active_workflow: dict[str, Any] | None = None
    step_results: list[AgentResult] = field(default_factory=list)

    @property
    def has_prior_assistant(self) -> bool:
        return any(m.get("role") == "assistant" for m in self.messages)

    @property
    def has_attached_documents(self) -> bool:
        return any(str(d.get("text") or "").strip() for d in self.documents if isinstance(d, dict))

    @property
    def has_prior_material(self) -> bool:
        return (
            self.has_attached_documents
            or any(
                m.get("role") == "assistant"
                and str(m.get("gate_status") or "") != "chat"
                and str(m.get("mode") or "") != "writing"
                for m in self.messages
            )
            or sum(1 for m in self.messages if m.get("role") == "user") > 1
        )

    @property
    def has_verified_primary_citations(self) -> bool:
        for m in self.messages:
            for c in m.get("citations") or []:
                uri = str(c.get("uri") or "")
                if uri and not uri.startswith("web:"):
                    return True
        return False


AgentRunner = Callable[
    [SessionWorkspace, Callable[[str, dict[str, Any]], Awaitable[None]]],
    Awaitable[AgentResult],
]


@dataclass
class AgentSpec:
    """Declarative plugin entry for a specialist agent in the Orchestrator Registry."""

    name: str
    description: str
    runner: AgentRunner
    # R10-H6: Declarative material flow & Planner hints so new agents (e.g. `review`) plug in with 1 registration
    produces_material: bool = False
    requires_material: bool = False
    planner_hint: str = ""


class AgentRegistry:
    """Extensible catalog of specialist agents available to the LegalOrchestrator."""

    def __init__(self) -> None:
        self._specs: dict[str, AgentSpec] = {}

    def register(self, spec: AgentSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> AgentSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return list(self._specs.keys())

    def default_material_producer(self) -> str | None:
        if "research" in self._specs and self._specs["research"].produces_material:
            return "research"
        for s in self._specs.values():
            if s.produces_material:
                return s.name
        return "research" if "research" in self._specs else None

    def catalog_prompt(self) -> str:
        lines: list[str] = []
        for s in self._specs.values():
            hint = f"（{s.planner_hint}）" if s.planner_hint else ""
            lines.append(f'- "{s.name}": {s.description}{hint}')
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Thin Local-LLM Prefill Planner (~1s, zero brittle regex intent rules)
# ---------------------------------------------------------------------------

_PLANNER_SYSTEM_PROMPT = (
    "あなたは企業法務・金融法務向けマルチエージェントシステムの「司令塔（Planner）」である。\n"
    "あなたの仕事は、ユーザー発言とセッション状況を見て、利用可能なエージェント一覧から**今回実行すべき最小限のステップ列（steps）**と、"
    "該当する場合のみ個別専門Skill（`domain_skill`、該当なければ `null`）を決めることだけである。\n"
    '必ず次のJSONオブジェクト1個のみを出力せよ: {"steps": ["..."], "domain_skill": null, "reason": "簡潔な理由"}\n\n'
    "判断原則：\n"
    '1. 挨拶（おはよう・こんにちは・ありがとう等）、雑談、進め方の相談、操作質問、または法務調査を伴わない単純な返事・確認だけなら `["chat"]` を選ぶ。\n'
    '2. 法令・条文・改正内容・監督指針・公式Q&A・パブコメ・判例・規制要件・適法性・実務論点についての質問・調査依頼なら `["research"]` を選ぶ。\n'
    '3. 添付文書や契約書等の審査・レビュー依頼で利用可能なエージェントに `review` がある場合は `["review"]`（文書化も求めるなら `["review", "write"]`）を選ぶ。\n'
    '4. すでにセッション内に十分な調査結果や素材があり、それをWordメモ・文書にまとめる依頼（「今の内容をメモにして」「Wordにして」等）なら `["write"]` を選ぶ。\n'
    '5. 新たな法務テーマの調査と文書化を同時に依頼された場合（「〇〇の規制改正を調べてメモにして」「〇〇についてまとめてWord化して」等）は `["research", "write"]` を選ぶ。\n'
    '6. 法的判断・規制内容に関わるか微妙な場合は、記憶回答を避けるため安全側として `["research"]` を選ぶこと。\n'
    "7. `domain_skill` は、提示された個別専門Skill一覧に明確に該当する専門分野があるときだけそのIDを選び、該当しない一般法務・労働法・知財等では必ず `null` にすること。\n"
    "8. JSON以外のテキスト・Markdown記号は出力しないこと。"
)


def _summarize_workspace_for_planner(ws: SessionWorkspace) -> str:
    lines = [
        f"- 既存メッセージ数: {len(ws.messages)}件（AI調査結果あり: {'はい' if ws.has_prior_assistant else 'いいえ'} / 検証済一次資料あり: {'はい' if ws.has_verified_primary_citations else 'いいえ'}）"
    ]
    if ws.has_attached_documents:
        doc_titles = [str(d.get("title") or d.get("doc_id") or "添付文書")[:48] for d in ws.documents[:5]]
        lines.append(f"- 添付文書あり ({len(ws.documents)}件): {', '.join(doc_titles)}")
    if ws.active_workflow:
        lines.append(f"- 進行中ワークフロー: {json.dumps(ws.active_workflow, ensure_ascii=False)}")
    recent = ws.messages[-4:]
    if recent:
        lines.append("- 直近の会話:")
        for m in recent:
            role = "ユーザー" if m.get("role") == "user" else "AI"
            snippet = str(m.get("text") or "").replace("\n", " ").strip()[:120]
            if snippet:
                lines.append(f"  - {role}: {snippet}")
    return "\n".join(lines)


def _enforce_step_dependencies(
    steps: list[str],
    registry: AgentRegistry,
    ws: SessionWorkspace,
) -> list[str]:
    """R10-H6: Declarative dependency check replacing hardcoded `['research', 'write']` overwrite.

    If a step requires material (`spec.requires_material` or default `"write"`) and the workspace has
    no prior material AND no preceding step produces material (`spec.produces_material` or default
    `"research"`), insert the default material producer right before it (replacing a redundant leading
    `"chat"` step). Thus `['review', 'write']` (where `review` produces material) is preserved untouched!
    """
    out: list[str] = []
    has_mat = ws.has_prior_material
    producer = registry.default_material_producer()
    for name in steps:
        spec = registry.get(name)
        if spec is None:
            continue
        needs_mat = spec.requires_material or (spec.name == "write")
        makes_mat = spec.produces_material or (spec.name == "research")
        if needs_mat and not has_mat:
            if producer and producer != name and producer not in out:
                if out == ["chat"]:
                    out = [producer]
                else:
                    out.append(producer)
                has_mat = True
        if not out or out[-1] != name:
            out.append(name)
        if makes_mat:
            has_mat = True
    return out[:4]


def _fallback_plan(ws: SessionWorkspace, registry: AgentRegistry) -> ExecutionPlan:
    """Offline / non-local fallback when the local Planner LLM is unreachable (R10-H6 + R10-M9)."""
    available = set(registry.names())
    w_intent = detect_writing_intent(ws.user_message, ws.has_prior_material)
    if "review" in available and detect_review_intent(ws.user_message, ws.has_attached_documents):
        steps = ["review", "write"] if (w_intent and "write" in available) else ["review"]
        return ExecutionPlan(steps=steps, reason="fallback:review", method="fallback")
    if w_intent == "write_only" and "write" in available:
        steps = _enforce_step_dependencies(["write"], registry, ws)
        return ExecutionPlan(steps=steps, reason="fallback:write_only", method="fallback")
    if w_intent == "research_then_write" and {"research", "write"} <= available:
        return ExecutionPlan(
            steps=["research", "write"],
            reason="fallback:research_and_write",
            method="fallback",
        )
    default_step = "research" if "research" in available else next(iter(available))
    return ExecutionPlan(steps=[default_step], reason="fallback:default", method="fallback")


def plan_execution(
    cfg: RuntimeConfig,
    registry: AgentRegistry,
    ws: SessionWorkspace,
    *,
    timeout_sec: float = 10.0,
    domain_skills: list[dict[str, str]] | None = None,
) -> ExecutionPlan:
    """Decide the ordered specialist agent sequence and optional domain skill via fast local-LLM JSON prefill (~1s)."""
    available = set(registry.names())
    if not available:
        raise ValueError("AgentRegistry has no registered agents")

    if domain_skills is None:
        try:
            domain_skills = SkillLoader(cfg.resolve_path(cfg.paths.skills_dir)).list_domain_skills()
        except Exception:  # noqa: BLE001
            domain_skills = []
    valid_domain_ids = {d["skill_id"] for d in domain_skills if d.get("skill_id")}
    domain_block = ""
    if domain_skills:
        dom_lines = "\n".join(f'- "{d["skill_id"]}": {d["description"]}' for d in domain_skills)
        domain_block = f"\n\n## 利用可能な個別専門Skill（該当なしなら null）\n{dom_lines}"

    user_prompt = (
        f"## 利用可能なエージェント\n{registry.catalog_prompt()}"
        f"{domain_block}\n\n"
        f"## 現在のセッション状況\n{_summarize_workspace_for_planner(ws)}\n\n"
        f"## 今回のユーザー発言\n{ws.user_message[:800]}"
    )
    parsed = call_local_llm_json(
        cfg,
        system_prompt=_PLANNER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        prefill='{"steps": ["',
        max_tokens=200,
        timeout_sec=timeout_sec,
    )
    if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
        raw_steps: list[str] = []
        for s in parsed["steps"]:
            name = str(s).strip()
            if name in available and (not raw_steps or raw_steps[-1] != name):
                raw_steps.append(name)
        valid_steps = _enforce_step_dependencies(raw_steps, registry, ws)
        raw_dom = parsed.get("domain_skill")
        chosen_dom = (
            str(raw_dom).strip() if isinstance(raw_dom, str) and str(raw_dom).strip() in valid_domain_ids else None
        )
        if valid_steps:
            return ExecutionPlan(
                steps=valid_steps,
                reason=str(parsed.get("reason") or "")[:160],
                method="local_llm",
                domain_skill=chosen_dom,
            )

    return _fallback_plan(ws, registry)


# ---------------------------------------------------------------------------
# ConversationalResponder (Natural Chat Front-Door, zero citation-gate friction)
# ---------------------------------------------------------------------------

_CHAT_SYSTEM_PROMPT = (
    "あなたは企業法務・金融機関インハウス向け法務AIワークベンチ（local-legal-ai）の自然な対話窓口である。\n"
    "以下の原則で簡潔・丁寧かつ自然に応対せよ：\n"
    "1. 挨拶・お礼・雑談・段取りの相談・前提整理には、普通の有能なアシスタントとして自然に日本語で返答する。\n"
    "2. 具体的な法令条文・判例・金融庁見解・適法性の結論を自分の記憶から断定してはならない。"
    "法的な調査が必要そうな話題であれば『一次資料（法令・監督指針・公式Q&A・パブコメ・判例等）をすぐ調査できます』と自然に案内する。\n"
    "3. システム内部の仕組み・ツール名・プロンプト・引用ゲート等の内部呼称には絶対に触れないこと。"
)


def _stream_local_chat_sync(
    cfg: RuntimeConfig,
    ws: SessionWorkspace,
    *,
    timeout_sec: float = 45.0,
) -> tuple[str, str]:
    """Generate a natural conversational reply via local OpenAI-compatible LLM (low reasoning effort)."""
    if cfg.llm.provider != "openai" or not cfg.llm.api_base:
        return "こんにちは。法務調査やメモ作成など、どのようなご用件でしょうか？", ""
    probed = probe_local_openai_model(cfg.llm.api_base, timeout_sec=1.0)
    if not probed.get("online"):
        return "こんにちは。法務調査やメモ作成など、どのようなご用件でしょうか？", ""

    model_id = str(probed.get("model_id") or cfg.llm.model).removeprefix("openai/")
    url = cfg.llm.api_base.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.llm.api_key or 'local-unused'}",
    }
    msgs: list[dict[str, str]] = [{"role": "system", "content": _CHAT_SYSTEM_PROMPT}]
    # Include compact recent history (excluding current user message if already appended at tail)
    hist = (
        ws.messages[:-1]
        if (ws.messages and ws.messages[-1].get("role") == "user" and ws.messages[-1].get("text") == ws.user_message)
        else ws.messages
    )
    for m in hist[-6:]:
        role = "user" if m.get("role") == "user" else "assistant"
        txt = str(m.get("text") or "").strip()
        if txt:
            msgs.append({"role": role, "content": txt[:1200]})
    msgs.append({"role": "user", "content": ws.user_message[:2000]})

    payload: dict[str, Any] = {
        "model": model_id,
        "temperature": 0.3,
        "max_tokens": 512,
        "reasoning_effort": "low",
        "messages": msgs,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    msg = ((body.get("choices") or [{}])[0]).get("message") or {}
    content = str(msg.get("content") or "").strip()
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if not content:
        # R7-L3: Do not silently replace empty/reasoning-exhausted output with a canned greeting
        raise RuntimeError("empty_chat_reply")
    return content, reasoning


def chat_reply_needs_research_escalation(reply_text: str) -> bool:
    """R7-H4: Reuse citation_scanner's objective legal-claim detectors so unverified conclusions,
    bare article numbers, FSA guidance claims, or court cases in `chat` always escalate to `research`.
    """
    txt = (reply_text or "").strip()
    if not txt:
        return False
    norm = _normalize_for_legal_scan(txt)
    return bool(
        _ANY_ARTICLE_RE.search(norm)
        or _COURT_CASE_RE.search(norm)
        or _FSA_CLAIM_RE.search(norm)
        or _has_legal_conclusion(txt)
    )


# ---------------------------------------------------------------------------
# LegalOrchestrator Runtime
# ---------------------------------------------------------------------------


class LegalOrchestrator:
    """Thin multi-agent orchestrator executing dynamic sequences over `AgentRegistry`."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        registry: AgentRegistry,
        *,
        max_steps: int = 6,
    ) -> None:
        self.cfg = cfg
        self.registry = registry
        self.max_steps = max_steps

    async def plan(self, ws: SessionWorkspace) -> ExecutionPlan:
        return await asyncio.to_thread(plan_execution, self.cfg, self.registry, ws)

    async def run_turn(
        self,
        ws: SessionWorkspace,
        emit: Callable[[str, dict[str, Any]], Awaitable[None]],
        *,
        plan_override: ExecutionPlan | None = None,
    ) -> list[AgentResult]:
        """Plan & execute the agent sequence for one user turn with dynamic replanning support."""
        plan = plan_override or await self.plan(ws)
        if plan.domain_skill is not None:
            ws.active_domain_skill = plan.domain_skill
        queue: list[str] = list(plan.steps)
        executed = 0

        while queue and executed < self.max_steps:
            step_name = queue.pop(0)
            spec = self.registry.get(step_name)
            if spec is None:
                logger.warning("Orchestrator skipped unknown agent: %s", step_name)
                continue
            executed += 1
            res = await spec.runner(ws, emit)
            ws.step_results.append(res)

            if res.replace_step is not None:
                # R7-M2: Replace current step while preserving remaining queue (e.g. ["chat", "write"] -> ["research", "write"])
                queue = [n for n in res.replace_step if self.registry.get(n) is not None] + queue
                continue
            if res.next_override is not None:
                # Dynamic replanning hook (e.g., extra loop, shortcut, or full queue replacement)
                queue = [n for n in res.next_override if self.registry.get(n) is not None]
                continue
            if res.skip_remaining or res.status in ("needs_input", "blocked", "failed"):
                break

        return ws.step_results


# ---------------------------------------------------------------------------
# Legacy ADK Sub-Agent Topology Builder (preserved for backwards compatibility)
# ---------------------------------------------------------------------------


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

    available_domain_skills = skill_loader.list_domain_skills(agent="researcher")
    allowed_domain_ids = {d["skill_id"] for d in available_domain_skills}
    domain_catalog_lines = (
        "\n".join(f"   - {d['description']} → `{d['skill_id']}`" for d in available_domain_skills)
        or "   - 該当専門Skillなし → `null`（汎用調査）"
    )

    def set_research_context(
        domain_skill: str | None = None,
        matter_id: str | None = None,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """調査に適用する個別業務Skill（該当なし時は None）と案件IDを session.state に設定する。"""
        raw_dom = (domain_skill or "").strip()
        chosen: str | None = raw_dom if raw_dom in allowed_domain_ids else None
        if tool_context is not None:
            from legal_ai.harness.agents.research_pipeline import make_turn_reset_state

            tool_context.state["active_domain_skill"] = chosen
            tool_context.state["matter_id"] = matter_id
            for k, v in make_turn_reset_state().items():
                tool_context.state[k] = v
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
                "1. 法令・監督指針・パブコメ・判例等の調査が必要な相談を受けたら、まず `set_research_context` で適切な個別Skillを設定する（該当しない一般分野では空/未指定でよい）：\n"
                f"{domain_catalog_lines}\n"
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


__all__ = [
    "AgentRegistry",
    "AgentResult",
    "AgentSpec",
    "ExecutionPlan",
    "LegalOrchestrator",
    "SessionWorkspace",
    "_stream_local_chat_sync",
    "build_orchestrator",
    "chat_reply_needs_research_escalation",
    "plan_execution",
]
