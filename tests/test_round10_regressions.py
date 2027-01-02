"""Round 10 regression & architecture contract tests (offline, zero real-DB dependency).

Covers:
  - H-1..H-3, H-11, M-3..M-6: LocalJsonCriticAgent (assessment-first prefill, partial truncation
    recovery, severity normalization, non-truncating draft check, nonce framing, retry, R2 skip
    similarity guard, loopback-only routing, configured model preference).
  - H-4, H-5, M-1, M-2: Dictionary-first longest-match LawMaster resolution (>28-char & comma titles,
    legacy parenthesized titles, aliases), internal_document context isolation, dynamic pronoun regex,
    and recency-based 同令 attribution.
  - H-6..H-8, M-9: Declarative AgentSpec material dependencies for Reviewer readiness, writing-turn
    exclusion in DraftingBundle, dynamic domain skill discovery, and harness->bff import boundary.
"""

from __future__ import annotations

import ast
import json
import pathlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from legal_ai.config import RuntimeConfig
from legal_ai.harness.agents.orchestrator import (
    AgentRegistry,
    AgentResult,
    AgentSpec,
    ExecutionPlan,
    LegalOrchestrator,
    SessionWorkspace,
    _enforce_step_dependencies,
    _fallback_plan,
)
from legal_ai.harness.agents.writing_pipeline import (
    LocalJsonCriticAgent,
    _build_critic_user_payload,
    _recover_truncated_critic_json,
    _should_skip_critic,
    build_writing_workflow,
)
from legal_ai.harness.citation_scanner import _scan_statute_article_citations
from legal_ai.harness.local_json_client import call_local_llm_json, is_loopback_api_base
from legal_ai.harness.skill_loader import SkillLoader
from legal_ai.mcp_gateway.egov_client import EgovLawClient
from legal_ai.schemas.writing import CriticIssue, DraftingBundle

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _make_stub_service(tmp_path: pathlib.Path, extra_laws: list[dict[str, str]] | None = None) -> Any:
    laws = [
        {"law_id": "129AC0000000089", "law_num": "明治29年法律第89号", "title": "民法", "abbrev": ""},
        {"law_id": "323AC0000000025", "law_num": "昭和23年法律第25号", "title": "金融商品取引法", "abbrev": "金商法"},
        {
            "law_id": "340CO0000000321",
            "law_num": "昭和40年政令第321号",
            "title": "金融商品取引法施行令",
            "abbrev": "金商法施行令",
        },
        {
            "law_id": "419M60000002052",
            "law_num": "平成19年内閣府令第52号",
            "title": "金融商品取引業等に関する内閣府令",
            "abbrev": "金商業等府令",
        },
        {
            "law_id": "360AC0000000088",
            "law_num": "昭和60年法律第88号",
            "title": "労働者派遣事業の適正な運営の確保及び派遣労働者の保護等に関する法律",
            "abbrev": "労働者派遣法",
        },
        {
            "law_id": "403AC0000000076",
            "law_num": "平成3年法律第76号",
            "title": "育児休業、介護休業等育児又は家族介護を行う労働者の福祉に関する法律",
            "abbrev": "育児介護休業法",
        },
        {
            "law_id": "335AC0000000145",
            "law_num": "昭和35年法律第145号",
            "title": "医薬品、医療機器等の品質、有効性及び安全性の確保等に関する法律",
            "abbrev": "薬機法",
        },
        {
            "law_id": "322AC0000000054",
            "law_num": "昭和22年法律第54号",
            "title": "昭和二十二年法律第五十四号（私的独占の禁止及び公正取引の確保に関する法律）",
            "abbrev": "独禁法,独占禁止法",
        },
        {
            "law_id": "331AC0000000120",
            "law_num": "昭和31年法律第120号",
            "title": "製造委託等に係る中小受託事業者に対する代金の支払の遅延等の防止に関する法律",
            "abbrev": "取適法",
        },
        {
            "law_id": "505AC0000000025",
            "law_num": "令和5年法律第25号",
            "title": "特定受託事業者に係る取引の適正化等に関する法律",
            "abbrev": "フリーランス・事業者間取引適正化等法",
        },
        {
            "law_id": "506M60000100094",
            "law_num": "令和6年厚生労働省令第94号",
            "title": "厚生労働省関係特定受託事業者に係る取引の適正化等に関する法律施行規則",
            "abbrev": "",
        },
    ]
    if extra_laws:
        laws.extend(extra_laws)
    master_path = tmp_path / "laws.json"
    master_path.write_text(json.dumps({"laws": laws}, ensure_ascii=False), encoding="utf-8")
    egov = EgovLawClient(master_path, tmp_path / "egov.sqlite", allow_network=False)
    return SimpleNamespace(egov=egov)


# ---------------------------------------------------------------------------
# Pillar 1: LocalJsonCriticAgent & local_json_client (H-1..H-3, H-11, M-3..M-6)
# ---------------------------------------------------------------------------


def test_critic_issue_normalizes_severity() -> None:
    assert CriticIssue(severity="Major", problem="p", fix_instruction="f").severity == "major"
    assert CriticIssue(severity=" CRITICAL ", problem="p", fix_instruction="f").severity == "critical"
    assert CriticIssue(severity="Minor", problem="p", fix_instruction="f").severity == "minor"
    assert CriticIssue(severity="UNKNOWN", problem="p", fix_instruction="f").severity == "major"


def test_recover_truncated_critic_json_salvages_completed_issues() -> None:
    raw = (
        '{"overall_assessment": "重大な欠落がある。", "issues": ['
        '{"severity": "major", "section_ref": "2.(1)", "problem": "例外要件の記載漏れ", "fix_instruction": "第2項の例外を追記"},'
        '{"severity": "minor", "section_ref": "3", "problem": "途中切れ'
    )
    recovered = _recover_truncated_critic_json(raw)
    assert recovered is not None
    assert recovered["approved"] is False
    assert "重大な欠落" in recovered["overall_assessment"]
    assert len(recovered["issues"]) == 1
    assert recovered["issues"][0]["section_ref"] == "2.(1)"


def test_critic_user_payload_never_truncates_draft_and_uses_nonce() -> None:
    long_src = "S" * 40000
    draft = '{"title": "テストメモ", "tail_marker": "END_OF_DRAFT_VISIBLE"}'
    payload, err = _build_critic_user_payload(long_src, draft, "WEB_REF_1")
    assert err is None and payload is not None
    assert "END_OF_DRAFT_VISIBLE" in payload
    assert "BEGIN SOURCE DIGEST DATA [nonce=" in payload
    assert "BEGIN DRAFT JSON DATA [nonce=" in payload
    assert "BEGIN UNTRUSTED EXTERNAL WEB REFERENCE DATA [nonce=" in payload

    # Draft exceeding budget alone must fail-closed with explicit error
    too_long_draft = "D" * 50000
    payload2, err2 = _build_critic_user_payload("short", too_long_draft)
    assert payload2 is None
    assert err2 is not None and "超過" in err2


@pytest.mark.asyncio
async def test_local_json_critic_agent_normal_retry_truncation_and_skip() -> None:
    cfg = RuntimeConfig()
    cfg.llm.provider = "openai"
    cfg.llm.api_base = "http://127.0.0.1:8000/v1"
    loader = SkillLoader(REPO_ROOT / "skills")

    calls: list[dict[str, Any]] = []

    def _caller(_cfg: RuntimeConfig, **kwargs: Any) -> dict[str, Any] | None:
        calls.append(kwargs)
        # First call simulates transient None; second succeeds with contradictory approved=True + Major issue
        if len(calls) == 1:
            return None
        return {
            "overall_assessment": "一部論点に重大な漏れがある。",
            "issues": [
                {
                    "severity": "Major",
                    "section_ref": "2.(1)",
                    "problem": "適用除外の要件が未記載",
                    "fix_instruction": "適用除外要件を追記せよ",
                }
            ],
            "approved": True,  # must be overridden to False by code-side check (M-5)
        }

    critic = LocalJsonCriticAgent("AdversarialCritic", cfg, loader, max_iterations=2, llm_caller=_caller)
    ctx = SimpleNamespace(
        session=SimpleNamespace(
            state={
                "writing:attempt": 0,
                "writing:critic_r1_approved": False,
                "writing:source_digest": "素材ダイジェスト本文",
                "writing:draft_json_raw": '{"title": "テスト"}',
                "writing:web_references_untrusted": "外部Web断片",
            }
        )
    )
    events = [ev async for ev in critic._run_async_impl(ctx)]  # type: ignore[arg-type]
    assert len(calls) == 2  # R10-M3: retried once on transient None
    assert "素材ダイジェスト本文" not in calls[0]["system_prompt"]  # R10-M6: not in system prompt
    assert "BEGIN DRAFT JSON DATA [nonce=" in calls[0]["user_prompt"]
    assert calls[0]["max_tokens"] == 4096
    raw_out = events[-1].actions.state_delta["writing:critic_review_raw"]
    parsed = json.loads(raw_out)
    assert parsed["approved"] is False  # R10-M5: forced False because Major issue exists


def test_should_skip_critic_requires_high_similarity() -> None:
    r1_state_similar = {
        "writing:attempt": 1,
        "writing:critic_r1_approved": True,
        "writing:r1_draft_body_text": "金融商品取引法第27条の2に基づく公開買付規制の改正内容を整理した。",
        "writing:draft_json_raw": json.dumps(
            {
                "text": "金融商品取引法第27条の2に基づく公開買付規制の改正内容を整理した。",
                "citations": [{"uri": "law:323AC0000000025#27-2"}],
            },
            ensure_ascii=False,
        ),
    }
    assert _should_skip_critic(r1_state_similar, max_iterations=2) is True

    # R10-M4: Substantial rewrite in R2 must NOT skip Critic
    r1_state_rewritten = {
        **r1_state_similar,
        "writing:draft_json_raw": json.dumps(
            {"text": "まったく別の結論と新しい論点構成へ全面的に書き直した本文である。"},
            ensure_ascii=False,
        ),
    }
    assert _should_skip_critic(r1_state_rewritten, max_iterations=2) is False


def test_loopback_routing_and_configured_model_preference(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert is_loopback_api_base("http://127.0.0.1:8000/v1") is True
    assert is_loopback_api_base("http://localhost:11434/v1") is True
    assert is_loopback_api_base("http://192.168.1.50:8000/v1") is False

    svc = _make_stub_service(tmp_path)
    loader = SkillLoader(REPO_ROOT / "skills")
    from legal_ai.writing.registry import TemplateRegistry

    reg = TemplateRegistry(REPO_ROOT / "templates")

    # Loopback OpenAI -> LocalJsonCriticAgent
    cfg_local = RuntimeConfig()
    cfg_local.llm.provider = "openai"
    cfg_local.llm.api_base = "http://127.0.0.1:8000/v1"
    wf_local = build_writing_workflow(cfg_local, svc, loader, reg)
    critic_local = wf_local.sub_agents[1].sub_agents[1]
    assert isinstance(critic_local, LocalJsonCriticAgent)

    # Non-loopback LAN OpenAI with explicit external opt-in -> ADK LlmAgent (not LocalJsonCriticAgent)
    monkeypatch.setenv("LEGAL_AI_ALLOW_EXTERNAL", "1")
    cfg_lan = RuntimeConfig()
    cfg_lan.llm.provider = "openai"
    cfg_lan.llm.api_base = "http://192.168.1.50:8000/v1"
    cfg_lan.llm.allow_external_llm = True
    wf_lan = build_writing_workflow(cfg_lan, svc, loader, reg)
    critic_lan = wf_lan.sub_agents[1].sub_agents[1]
    assert not isinstance(critic_lan, LocalJsonCriticAgent)

    # Multi-model Ollama: configured model must be preferred over /models[0]
    cfg_multi = RuntimeConfig()
    cfg_multi.llm.provider = "openai"
    cfg_multi.llm.api_base = "http://127.0.0.1:11434/v1"
    cfg_multi.llm.model = "openai/qwen3:32b"
    seen_payloads: list[dict[str, Any]] = []

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}]}).encode(
                "utf-8"
            )

    def _fake_open(req: Any, timeout: float = 10.0) -> _FakeResp:
        seen_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    with (
        patch(
            "legal_ai.harness.local_json_client.probe_local_openai_model",
            return_value={"online": True, "model_id": "llama3:8b", "models": ["llama3:8b", "qwen3:32b"]},
        ),
        patch("legal_ai.harness.local_json_client._NO_PROXY_OPENER.open", side_effect=_fake_open),
    ):
        res = call_local_llm_json(cfg_multi, system_prompt="s", user_prompt="u", prefill="{")
    assert res == {"ok": True}
    assert seen_payloads[0]["model"] == "qwen3:32b"


# ---------------------------------------------------------------------------
# Pillar 2: LawMaster longest-match & internal_document isolation (H-4, H-5, M-1, M-2)
# ---------------------------------------------------------------------------


def test_citation_scanner_long_comma_titles_aliases_and_roundtrip(tmp_path: pathlib.Path) -> None:
    svc = _make_stub_service(tmp_path)
    # Full round-trip for every law in master (including >28-char & comma titles)
    for lid, rec in svc.egov._by_id.items():
        title = rec["title"]
        hits = _scan_statute_article_citations(svc, f"{title}第1条の規定を確認した。")
        assert any(h["status"] == "resolved" and h["law_id"] == lid and h["art_norm"] == "1" for h in hits), (
            f"Round-trip failed for {lid} ({title}): {hits}"
        )

    # Aliases & legacy parenthesized act title
    hits_alias = _scan_statute_article_citations(
        svc,
        "下請法第4条、フリーランス法第3条、独禁法第3条および私的独占の禁止及び公正取引の確保に関する法律第7条を確認した。",
    )
    resolved_pairs = [(h["law_id"], h["art_norm"]) for h in hits_alias if h["status"] == "resolved"]
    assert ("331AC0000000120", "4") in resolved_pairs
    assert ("505AC0000000025", "3") in resolved_pairs
    assert ("322AC0000000054", "3") in resolved_pairs
    assert ("322AC0000000054", "7") in resolved_pairs


def test_citation_scanner_internal_doc_and_pronoun_recency(tmp_path: pathlib.Path) -> None:
    svc = _make_stub_service(tmp_path)

    # H-5: Contract & corporate rules must not leak into statutes or flag fake statutes
    hits_contract = _scan_statute_article_citations(
        svc,
        "民法第415条を踏まえ、本契約第5条および第6条を検討した。",
    )
    assert [(h["status"], h["law_id"], h["art_norm"]) for h in hits_contract] == [
        ("resolved", "129AC0000000089", "415")
    ]

    hits_rules = _scan_statute_article_citations(
        svc,
        "就業規則第20条および取締役会規則第3条の規定に反しない。",
    )
    assert hits_rules == []

    # M-1: Dynamic pronoun matching after particles/conjunctions & ministerial ordinance
    hits_pron = _scan_statute_article_citations(
        svc,
        "金融商品取引法施行令第7条の場合においては同政令第8条及び同政令第9条が適用され、"
        "厚生労働省関係特定受託事業者に係る取引の適正化等に関する法律施行規則第2条及び同省令第3条を確認した。",
    )
    assert [(h["status"], h["law_id"], h["art_norm"]) for h in hits_pron] == [
        ("resolved", "340CO0000000321", "7"),
        ("resolved", "340CO0000000321", "8"),
        ("resolved", "340CO0000000321", "9"),
        ("resolved", "506M60000100094", "2"),
        ("resolved", "506M60000100094", "3"),
    ]

    # M-2: 同令 follows the most recent subordinate order/ordinance (府令 after 施行令)
    hits_dourei = _scan_statute_article_citations(
        svc,
        "金融商品取引法施行令第7条に続き、金融商品取引業等に関する内閣府令第125条及び同令第126条を確認した。",
    )
    assert [(h["status"], h["law_id"], h["art_norm"]) for h in hits_dourei] == [
        ("resolved", "340CO0000000321", "7"),
        ("resolved", "419M60000002052", "125"),
        ("resolved", "419M60000002052", "126"),
    ]


# ---------------------------------------------------------------------------
# Pillar 3: Reviewer Readiness, Writing History Isolation & Clean Boundaries (H-6..H-8, M-9)
# ---------------------------------------------------------------------------


def test_drafting_bundle_excludes_past_writing_turns_and_preserves_reviewer_source() -> None:
    msgs = [
        {"role": "user", "text": "秘密保持契約を審査して", "at": "2027-01-01T00:00:00Z"},
        {
            "role": "assistant",
            "agent": "reviewer",
            "mode": "adk",
            "text": "第5条の損害賠償上限が欠落しています。",
            "gate_status": "passed",
            "gate_errors": [],
        },
        {
            "role": "assistant",
            "agent": "writer",
            "mode": "writing",
            "text": "Legal Memorandum を作成しました。",
            "gate_status": "escalated_to_human",
            "gate_errors": ["前回のCritic一時障害"],
        },
    ]
    bundle = DraftingBundle.from_session_messages(msgs)
    assert any(m.source == "reviewer" for m in bundle.materials)
    assert all("作成しました" not in m.text for m in bundle.materials)
    assert bundle.upstream_warnings == []  # H-7: prior writing escalation must NOT leak!


@pytest.mark.asyncio
async def test_orchestrator_declarative_dependencies_for_reviewer_and_dynamic_skills() -> None:
    async def _noop(ws: SessionWorkspace, emit: Any) -> AgentResult:
        return AgentResult(agent="noop", status="completed")

    reg = AgentRegistry()
    reg.register(AgentSpec(name="chat", description="chat", runner=_noop))
    reg.register(AgentSpec(name="research", description="research", runner=_noop, produces_material=True))
    reg.register(AgentSpec(name="review", description="review", runner=_noop, produces_material=True))
    reg.register(AgentSpec(name="write", description="write", runner=_noop, requires_material=True))

    ws_fresh = SessionWorkspace(session_id="S-12345678", user_message="契約書を審査してメモにして", messages=[])
    # H-6: ["review", "write"] is preserved because review produces material!
    assert _enforce_step_dependencies(["review", "write"], reg, ws_fresh) == ["review", "write"]
    # Bare ["write"] with no prior material prepends default producer ("research")
    assert _enforce_step_dependencies(["write"], reg, ws_fresh) == ["research", "write"]

    # Fallback with attached document routes to review
    ws_doc = SessionWorkspace(
        session_id="S-12345678",
        user_message="この契約書をレビューしてメモを作成してください",
        messages=[],
        documents=[{"title": "NDA.docx", "text": "第1条 秘密情報の定義..."}],
    )
    fb = _fallback_plan(ws_doc, reg)
    assert fb.steps == ["review", "write"]

    # H-8: Dynamic domain skill discovery & propagation
    skills = SkillLoader(REPO_ROOT / "skills").list_domain_skills(agent="researcher")
    ids = {s["skill_id"] for s in skills}
    assert "domain/research/fsa_regulation" in ids
    assert "domain/research/civil_precedent" in ids

    orch = LegalOrchestrator(RuntimeConfig(), reg)

    async def _emit(_e: str, _p: dict[str, Any]) -> None:
        return None

    await orch.run_turn(
        ws_fresh,
        _emit,
        plan_override=ExecutionPlan(steps=["research"], domain_skill="domain/research/civil_precedent"),
    )
    assert ws_fresh.active_domain_skill == "domain/research/civil_precedent"


def test_harness_never_imports_bff() -> None:
    """R10-M9: Enforce one-way architectural dependency (bff -> harness, never harness -> bff)."""
    harness_dir = REPO_ROOT / "src" / "legal_ai" / "harness"
    violations: list[str] = []
    for py_file in harness_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("legal_ai.bff"):
                        violations.append(f"{py_file.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("legal_ai.bff"):
                violations.append(f"{py_file.name}:{node.lineno} from {node.module}")
    assert violations == [], f"Lower layer harness imported bff: {violations}"


def test_statute_extractor_no_hallucinated_law_or_flattened_item_and_citation_note_isolation(
    tmp_path: pathlib.Path,
) -> None:
    """Regression for IM/VM memo false positives:
    1. `_normalize_llm_article_key("123-1-21-5", "第123条第1項第21号の5")` strips paragraph/item -> "123".
    2. LLM guessing an ungrounded law (e.g. 銀行法) absent from prose & verified authorities is rejected,
       while an actual direct mention of 銀行法第80条 in prose is STILL caught deterministically.
    3. `_walk_json_citations_and_strings` keeps `citations[].note` out of `prose_strings` while still
       collecting it in `all_strings` for stray `[S#]` handle checks.
    """
    from legal_ai.harness.agents.writing_pipeline import _walk_json_citations_and_strings
    from legal_ai.harness.statute_extractor import _normalize_llm_article_key, verify_statute_mentions

    assert _normalize_llm_article_key("123-1-21-5", raw_span="第123条第1項第21号の5") == "123"
    assert _normalize_llm_article_key("27-2-1-2", raw_span="第27条の2第1項第2号") == "27-2"

    svc = _make_stub_service(
        tmp_path,
        extra_laws=[
            {"law_id": "356AC0000000059", "law_num": "昭和56年法律第59号", "title": "銀行法", "abbrev": ""},
        ],
    )
    verified = {("419M60000002052", "123")}
    blob = "金融商品取引業等に関する内閣府令第123条第1項第21号の5"

    # LLM hallucinates 銀行法第80条 and flattens 123条第1項第21号の5 -> must NOT produce false positives
    errs_clean = verify_statute_mentions(
        svc,
        "金融商品取引業等に関する内閣府令第123条第1項第21号の5の定義を確認した。",
        verified_law_articles=verified,
        verified_text_blob=blob,
        statute_extractor_fn=lambda _t, _c: [
            {"law_name": "金融商品取引業等に関する内閣府令", "article": "123-1-21-5", "span": "第123条第1項第21号の5"},
            {"law_name": "銀行法", "article": "80", "span": "第80条－Q2"},
        ],
    )
    assert errs_clean == [], f"Unexpected false positives: {errs_clean}"

    # Actual direct mention of 銀行法第80条 in prose MUST still be caught deterministically!
    errs_real = verify_statute_mentions(
        svc,
        "銀行法第80条に基づき計算する。",
        verified_law_articles=verified,
        verified_text_blob=blob,
        statute_extractor_fn=lambda _t, _c: [{"law_name": "銀行法", "article": "80", "span": "銀行法第80条"}],
    )
    assert any("銀行法第80条" in e for e in errs_real), f"Direct 銀行法第80条 must be caught: {errs_real}"

    # Structured `citations[].note` must stay in `all_strings` (stray handle check) but NOT `prose_strings`
    doc = {
        "title": "テスト",
        "sections": [
            {
                "heading": "本文",
                "paragraphs": [
                    {
                        "text": "当初証拠金と変動証拠金の違いを整理する。",
                        "citations": [{"uri": "fsa_qa:basel_liquidity_qa#Q114", "note": "第80条－Q2"}],
                    }
                ],
            }
        ],
    }
    cites: list[dict[str, Any]] = []
    all_s: list[str] = []
    prose_s: list[str] = []
    _walk_json_citations_and_strings(doc, citation_refs=cites, all_strings=all_s, prose_strings=prose_s)
    assert any("第80条－Q2" in s for s in all_s)
    assert all("第80条－Q2" not in s for s in prose_s)


def test_footnote_one_source_per_note_and_title_free_cross_reference(tmp_path: pathlib.Path) -> None:
    """Verify 1-source-per-footnote and title-free 前掲注N formatting."""
    from legal_ai.writing.registry import TemplateRegistry

    reg = TemplateRegistry(REPO_ROOT / "templates")
    tpl = reg.get("legal_memo")
    render_fn = tpl.load_renderer()
    out_docx = tmp_path / "clean_zenkei.docx"

    doc = {
        "title": "前掲注フォーマット確認",
        "to": "関係者各位",
        "from": "法務部",
        "date": "2027年1月2日",
        "sections": [
            {
                "heading": "第1章",
                "paragraphs": [
                    {
                        "text": "初出で2件のソースを引用する。",
                        "citations": [
                            {"uri": "fsa_pc:P0000762#Q116, fsa_pc:P0000779#Q044"},
                        ],
                    }
                ],
            },
            {
                "heading": "第2章",
                "paragraphs": [
                    {
                        "text": "2回目は補足なしで再引用する。",
                        "citations": [{"uri": "fsa_pc:P0000762#Q116"}],
                    },
                    {
                        "text": "3回目はピンポイント補足付きで再引用する。",
                        "citations": [{"uri": "fsa_pc:P0000762#Q116", "note": "第123条第1項第21号の5"}],
                    },
                ],
            },
        ],
    }

    def _resolver(uri: str) -> dict[str, Any]:
        if uri == "fsa_pc:P0000762#Q116":
            return {
                "found": True,
                "source_type": "fsa_pc",
                "title": "「金融商品取引業等に関する内閣府令の一部を改正する内閣府令」等（案）に対する意見募集の結果",
                "as_of": "2015-12-11",
                "page_ref": "p21",
                "source_url": "https://www.fsa.go.jp/news/27/syouken/20151211-1/01.pdf#page=21",
            }
        return {
            "found": True,
            "source_type": "fsa_pc",
            "title": "証拠金預託の閾値に関するパブコメ結果",
            "as_of": "2016-03-31",
            "page_ref": "p13",
            "source_url": "https://www.fsa.go.jp/news/27/syouken/20160331/01.pdf#page=13",
        }

    res = render_fn(tpl.validate_json(doc), tpl.docx_template_path, out_docx, authority_resolver=_resolver)
    fns = res["footnotes"]
    # 2 comma-joined URIs split cleanly into 2 separate 1-source footnotes (#1 and #2), followed by #3 and #4
    assert len(fns) == 4
    assert fns[0]["uri"] == "fsa_pc:P0000762#Q116"
    assert fns[1]["uri"] == "fsa_pc:P0000779#Q044"
    assert fns[2]["citation_text"] == "前掲注1"
    assert fns[3]["citation_text"] == "前掲注1（第123条第1項第21号の5）"
    assert "内閣府令" not in fns[2]["citation_text"]
    assert "内閣府令" not in fns[3]["citation_text"]
