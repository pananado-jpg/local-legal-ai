"""Offline CI-ready test suite for local-legal-ai (plus optional @pytest.mark.live e-Gov tests)."""

from __future__ import annotations

import importlib.util
import pathlib
from collections.abc import AsyncGenerator

import pytest
from google.adk.agents import BaseAgent, LoopAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import PrivateAttr

from legal_ai.config import RuntimeConfig, load_config
from legal_ai.harness.agents.orchestrator import build_orchestrator
from legal_ai.harness.agents.research_pipeline import (
    AnswerCitationGateAgent,
    CitationGateAgent,
    MultiSourceRetrieverAgent,
)
from legal_ai.harness.model_factory import assert_local_only_if_required
from legal_ai.harness.skill_loader import SkillLoader
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService, format_law_uri, parse_unified_uri
from legal_ai.mcp_gateway.server import create_mcp_server
from legal_ai.schemas.research import AuthorityItem, LawTarget, ResearchPacket, SearchPlan, SearchTraceItem

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _build_samples(out_dir: pathlib.Path) -> None:
    spec = importlib.util.spec_from_file_location("build_sample_dbs", REPO_ROOT / "examples" / "build_sample_dbs.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.build_sample_data(out_dir)


@pytest.fixture
def sample_cfg(tmp_path: pathlib.Path) -> RuntimeConfig:
    sample_dir = tmp_path / "sample_data"
    _build_samples(sample_dir)
    cfg = load_config(REPO_ROOT / "config" / "runtime.example.yaml")
    cfg.paths.hanrei_db = str(sample_dir / "hanrei.sqlite")
    cfg.paths.fsa_pc_db = str(sample_dir / "fsa_pc.sqlite")
    cfg.paths.fsa_gl_db = str(sample_dir / "fsa_gl.sqlite")
    cfg.paths.fsa_qa_db = str(sample_dir / "fsa_qa.sqlite")
    cfg.paths.law_master_json = str(sample_dir / "laws_sample.json")
    cfg.paths.egov_cache_db = str(sample_dir / "egov_cache.sqlite")
    cfg.paths.audit_db = str(sample_dir / "audit_logs.sqlite")
    cfg.paths.synonyms_yaml = str(REPO_ROOT / "examples" / "synonyms.yaml")
    cfg.paths.skills_dir = str(REPO_ROOT / "skills")
    cfg.egov.allow_network = False
    return cfg


@pytest.fixture
def service(sample_cfg: RuntimeConfig) -> PublicLegalService:
    return PublicLegalService(sample_cfg)


def test_local_only_failsafe() -> None:
    local_cfg = load_config(REPO_ROOT / "config" / "runtime.local.yaml")
    assert_local_only_if_required(local_cfg)

    bad_host = local_cfg.model_copy(deep=True)
    bad_host.llm.api_base = "https://api.openai.com/v1"
    with pytest.raises(RuntimeError, match="FAILSAFE BLOCK"):
        assert_local_only_if_required(bad_host)

    bad_provider = local_cfg.model_copy(deep=True)
    bad_provider.llm.provider = "gemini"
    with pytest.raises(RuntimeError, match="FAILSAFE BLOCK"):
        assert_local_only_if_required(bad_provider)


def test_unified_uri_parser() -> None:
    h = parse_unified_uri("hanrei:H0000001#1")
    assert h["scheme"] == "hanrei" and h["supported"] is True and h["hanrei_id"] == "H0000001" and h["para_seq"] == 1
    f = parse_unified_uri("fsa_pc:P0000001#Q001")
    assert f["scheme"] == "fsa_pc" and f["supported"] is True and f["qa_id"] == "P0000001#Q001"
    g = parse_unified_uri("fsa_gl:city#III-3-3-4")
    assert g["scheme"] == "fsa_gl" and g["supported"] is True and g["section_uid"] == "city#III-3-3-4"
    q = parse_unified_uri("fsa_qa:tob_qa#Q001")
    assert q["scheme"] == "fsa_qa" and q["supported"] is True and q["qa_uid"] == "tob_qa#Q001"
    p = parse_unified_uri("law:356AC0000000059@2026-04-01#12-2:p1")
    assert p["supported"] is True and p["law_id"] == "356AC0000000059" and p["as_of"] == "2026-04-01"
    assert p["article"] == "12-2" and p["paragraph"] == "1"
    assert (
        format_law_uri("356AC0000000059", article="12_2", paragraph="1", as_of="2026-04-01")
        == "law:356AC0000000059@2026-04-01#12-2:p1"
    )
    assert parse_unified_uri("invalid")["scheme"] == "invalid"


async def test_answer_citation_gate_blocks_bypasses_offline(service: PublicLegalService) -> None:
    session_service = InMemorySessionService()
    gate = AnswerCitationGateAgent(name="CitationGate1", service=service, max_iterations=2)
    runner = Runner(agent=gate, app_name="test-gate", session_service=session_service)

    cases = [
        ("s-unk", True, "【unknown_src:bank#III-3-3(1)】を参照。"),
        ("s-fake-gl", True, "[fsa_gl:nonexistent#IX-9-9] を参照。"),
        ("s-claim", False, "民法第九百九十九条により適法です。ご確認ください。"),
        ("s-prefix", True, "したがって銀行法999条により適法です [law:356AC0000000059]。"),
        ("s-case", True, "最高裁平成99年1月1日判決により適法です [law:356AC0000000059]。"),
    ]
    for sid, used, draft in cases:
        await session_service.create_session(
            app_name="test-gate",
            user_id="u1",
            session_id=sid,
            state={"research:used_tools": used, "artifact:final_answer_draft": draft},
        )
        async for _ in runner.run_async(
            user_id="u1", session_id=sid, new_message=types.Content(role="user", parts=[types.Part(text="q")])
        ):
            pass
        st = (await session_service.get_session(app_name="test-gate", user_id="u1", session_id=sid)).state
        assert st["gate:status"] == "retry_needed", f"Failed to block {sid}: {st}"


def test_skill_loader_2layer_composition(sample_cfg: RuntimeConfig) -> None:
    loader = SkillLoader(sample_cfg.resolve_path(sample_cfg.paths.skills_dir))
    prompt = loader.compose(
        base_skill_id="core/01_research_base",
        domain_skill_id="domain/research/fsa_regulation",
        gate_errors=["URI不実在: fsa_pc:P9999999#Q999"],
    )
    assert "共通鉄則" in prompt
    assert "汎用法務調査" in prompt
    assert "金融庁規制・パブコメ調査" in prompt
    assert "再執筆指示" in prompt


def test_offline_search_hanrei_fsa_and_egov_cache(service: PublicLegalService) -> None:
    # Law resolve + cached article
    r_bank = service.egov.resolve("銀行法12条の2")
    assert r_bank["found"] is True and r_bank["law_id"] == "356AC0000000059"
    art = service.egov.get_article("356AC0000000059", article="12の2")
    assert art["found"] is True and "第三者に委託" in art["full_text"]

    # FSA Guidelines & Official Q&A search
    gl_res = service.fsa_gl.search(keywords=["外部委託"], limit=5)
    assert gl_res["total"] == 1
    assert gl_res["items"][0]["uri"] == "fsa_gl:city#III-3-3-4"
    qa_res = service.fsa_qa.search(keywords=["公開買付"], limit=5)
    assert qa_res["total"] == 1
    assert qa_res["items"][0]["uri"] == "fsa_qa:tob_qa#Q001"

    # FSA PubCom + synonym expansion
    fsa_res = service.fsa_pc.search(keywords=["アマ成り"], limit=5)
    assert fsa_res["total"] == 1
    assert fsa_res["items"][0]["uri"] == "fsa_pc:P0000001#Q002"

    # Hanrei search + citation graph
    h_res = service.hanrei.search(keywords=["外部委託"], limit=5)
    assert h_res["total"] == 1
    assert h_res["items"][0]["uri"] == "hanrei:H0000002#1"
    cites = service.hanrei.get_citations("H0000001")
    assert len(cites["cited_by"]) == 1
    assert cites["cited_by"][0]["hanrei_id"] == "H0000002"


def test_gate1_blocks_fabrication_and_hydrates_full_text(service: PublicLegalService) -> None:
    bad = ResearchPacket(
        packet_id="RP-BAD",
        query_summary="test",
        search_trace=[SearchTraceItem(source="pub:fsa_pc", queries=["外部委託"], hits_total=1, coverage_note="sample")],
        authorities=[
            AuthorityItem(
                uri="fsa_pc:P9999999#Q999",
                source_type="fsa_pc",
                title="架空",
                excerpt="存在しない",
                relevance="test",
            )
        ],
    )
    ok, errors, _ = service.verify_and_hydrate_packet(bad)
    assert ok is False and any("URI不実在" in e for e in errors)

    tampered = ResearchPacket(
        packet_id="RP-TAMPER",
        query_summary="test",
        search_trace=[SearchTraceItem(source="pub:fsa_pc", queries=["外部委託"], hits_total=1, coverage_note="sample")],
        authorities=[
            AuthorityItem(
                uri="fsa_pc:P0000001#Q001",
                source_type="fsa_pc",
                title="改ざんテスト",
                excerpt="原文に無い勝手な要約",
                relevance="test",
            )
        ],
    )
    ok, errors, _ = service.verify_and_hydrate_packet(tampered)
    assert ok is False and any("抜粋不一致" in e for e in errors)

    good = ResearchPacket(
        packet_id="RP-GOOD",
        query_summary="外部委託監査",
        search_trace=[SearchTraceItem(source="pub:fsa_pc", queries=["外部委託"], hits_total=1, coverage_note="sample")],
        authorities=[
            AuthorityItem(
                uri="fsa_pc:P0000001#Q001",
                source_type="fsa_pc",
                title="監督指針パブコメ",
                excerpt="第三者による外部監査報告書（SOC2等）を活用",
                relevance="SOC2代替の許容範囲",
            )
        ],
    )
    ok, errors, hydrated = service.verify_and_hydrate_packet(good)
    assert ok is True and errors == [] and hydrated.hydrated is True
    assert hydrated.authorities[0].full_text is not None
    assert "【金融庁の考え方】" in hydrated.authorities[0].full_text


async def test_adk_multi_source_retriever_and_gate_loop(service: PublicLegalService) -> None:
    session_service = InMemorySessionService()

    # Step 2: Non-AI MultiSourceRetriever across all 3 sources
    retriever = MultiSourceRetrieverAgent(name="MultiSourceRetriever", service=service, max_per_source=5)
    plan = SearchPlan(
        query_summary="銀行の外部委託監査",
        keywords=["外部委託"],
        expanded_terms=[],
        semantic_query="銀行の外部委託監査",
        law_targets=[LawTarget(law_name="銀行法", articles=["12の2"])],
    )
    await session_service.create_session(
        app_name="test-app",
        user_id="u1",
        session_id="s-ret",
        state={"plan:search_plan": plan.model_dump()},
    )
    runner1 = Runner(agent=retriever, app_name="test-app", session_service=session_service)
    async for _ in runner1.run_async(
        user_id="u1", session_id="s-ret", new_message=types.Content(role="user", parts=[types.Part(text="run")])
    ):
        pass
    s1 = await session_service.get_session(app_name="test-app", user_id="u1", session_id="s-ret")
    uris = {c["uri"] for c in s1.state["hits:candidates"]}
    assert "law:356AC0000000059#12-2" in uris
    assert "fsa_pc:P0000001#Q001" in uris
    assert "hanrei:H0000002#1" in uris

    # Step 4: LoopAgent self-repair (1st iteration fabricated -> Gate1 rejects -> 2nd iteration passes + hydrates)
    class FakeSynthesizer(BaseAgent):
        _dummy: bool = PrivateAttr(default=True)

        def __init__(self) -> None:
            super().__init__(name="FakeSynthesizer")

        async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
            errs = ctx.session.state.get("gate:errors") or []
            if not errs:
                pkt = ResearchPacket(
                    packet_id="RP-LOOP",
                    query_summary="loop test",
                    search_trace=[
                        SearchTraceItem(source="pub:law", queries=["銀行法"], hits_total=1, coverage_note="sample")
                    ],
                    authorities=[
                        AuthorityItem(
                            uri="hanrei:H9999999#99",
                            source_type="hanrei",
                            title="架空判例",
                            excerpt="存在しない",
                            relevance="1周目ミス",
                        )
                    ],
                )
            else:
                pkt = ResearchPacket(
                    packet_id="RP-LOOP",
                    query_summary="loop test",
                    search_trace=[
                        SearchTraceItem(source="pub:hanrei", queries=["外部委託"], hits_total=1, coverage_note="sample")
                    ],
                    authorities=[
                        AuthorityItem(
                            uri="hanrei:H0000002#1",
                            source_type="hanrei",
                            title="最一小判令和8年5月10日",
                            excerpt="委託元には適切な管理及び監査を行う注意義務がある",
                            relevance="2周目修復",
                        )
                    ],
                )
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text="synthesized")]),
                actions=EventActions(state_delta={"artifact:research_packet_raw": pkt.model_dump()}),
            )

    loop = LoopAgent(
        name="TestVerifyLoop",
        sub_agents=[FakeSynthesizer(), CitationGateAgent("CitationGate1", service=service, max_iterations=2)],
        max_iterations=2,
    )
    await session_service.create_session(
        app_name="test-app",
        user_id="u1",
        session_id="s-loop",
        state={"research:seen_uris": ["hanrei:H0000002#1"]},
    )
    runner2 = Runner(agent=loop, app_name="test-app", session_service=session_service)
    async for _ in runner2.run_async(
        user_id="u1", session_id="s-loop", new_message=types.Content(role="user", parts=[types.Part(text="verify")])
    ):
        pass
    s2 = await session_service.get_session(app_name="test-app", user_id="u1", session_id="s-loop")
    assert s2.state["gate:attempt"] == 2
    assert s2.state["gate:status"] == "passed"
    assert s2.state["artifact:research_packet"]["hydrated"] is True
    assert "適切な管理及び監査を行う注意義務" in s2.state["artifact:research_packet"]["authorities"][0]["full_text"]


def test_orchestrator_topology_and_mcp_server(sample_cfg: RuntimeConfig, service: PublicLegalService) -> None:
    orch, _ = build_orchestrator(sample_cfg, service=service)
    assert orch.name == "LegalOrchestrator"
    rp = orch.sub_agents[0]
    assert [a.name for a in rp.sub_agents] == [
        "QueryPlanner",
        "PlanStructurer",
        "MultiSourceRetriever",
        "TriageSelector",
        "DeepReadAndVerifyLoop",
    ]
    mcp = create_mcp_server(service)
    assert mcp.name == "public-legal-mcp"


@pytest.mark.live
def test_egov_live_api(sample_cfg: RuntimeConfig) -> None:
    sample_cfg.egov.allow_network = True
    svc = PublicLegalService(sample_cfg)
    art = svc.egov.get_article("323AC0000000025", article="38")
    assert art["found"] is True and len(art["full_text"]) > 20
